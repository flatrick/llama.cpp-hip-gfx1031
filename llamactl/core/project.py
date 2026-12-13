"""Memory projection via llama.cpp's own `llama-fit-params` — no server, no weights.

`llama-fit-params -fit off -lv 4` builds the model and context without
allocating and prints llama.cpp's breakdown per device:

    | - ROCm0 (RX 6700 XT) | 12272 = 12064 + ( 9166 =  7912 +   745 +   508) +  -8958 |
    | - Host               |                  17455 = 17375 +     0 +    80          |
                            total    free     self    model  context compute unaccounted

`self` on the GPU row is what the model would occupy: weights + KV/recurrent
state + compute buffers. One call takes ~0.3 s, so searches over n_cpu_moe and
context are cheap.

Not included (llama-fit-params has no flags for them): a speculative draft /
MTP context (`spec_type`, `model_draft`), a vision projector (mmproj) and the
MoE expert cache (`moe_cache_mib`). `Projector.project` adds an MTP draft
context computed from the GGUF and the settings (`gpu_draft`); callers add a
margin for the rest and confirm with a measured sweep.
"""
from __future__ import annotations

import re
import struct
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from llamactl.core.gguf import read_gguf_metadata
from llamactl.core.lifecycle import native_rocm_env
from llamactl.core.mapper import to_argv

# Settings llama-fit-params understands that change memory. Everything else in
# a model config (sampling, server, chat options) is irrelevant here and some of
# it would be rejected as an unknown argument.
MEMORY_KEYS: tuple[str, ...] = (
    "ctx_size", "n_gpu_layers", "n_cpu_moe", "cpu_moe", "cache_type_k",
    "cache_type_v", "flash_attn", "batch_size", "ubatch_size", "parallel",
    "override_tensor", "tensor_split", "swa_full",
)
# Settings that add memory the projection cannot see.
UNPROJECTED_KEYS: tuple[str, ...] = ("spec_type", "model_draft", "mmproj")

_ROW_RE = re.compile(
    r"\|\s+-\s+(?P<dev>\S+)(?: \((?P<desc>[^)]*)\))?\s+\|\s+(?P<total>-?\d+) =\s+(?P<free>-?\d+)"
    r" \+ \(\s*(?P<self>-?\d+) =\s+(?P<model>-?\d+) \+\s+(?P<ctx>-?\d+) \+\s+(?P<comp>-?\d+)\)"
)
_HOST_RE = re.compile(
    r"\|\s+-\s+Host\s+\|\s+(?P<self>-?\d+) =\s+(?P<model>-?\d+) \+\s+(?P<ctx>-?\d+)"
    r" \+\s+(?P<comp>-?\d+)"
)
_ERR_RE = re.compile(r"(?:^|\s)E (.+)$|error[: ](.+)$", re.MULTILINE | re.IGNORECASE)


@dataclass(frozen=True)
class Projection:
    """MiB. `gpu_*` is the first GPU device's share; host is system RAM."""
    gpu_device: str
    gpu_total: int
    gpu_self: int
    gpu_model: int
    gpu_context: int
    gpu_compute: int
    host_self: int
    # Host row columns: weights kept on the CPU (incl. any shard), host KV and
    # recurrent state, host compute buffers.
    host_model: int = 0
    host_context: int = 0
    host_compute: int = 0
    # MTP draft context added to gpu_self by Projector (llama-fit-params can't see it).
    gpu_draft: int = 0

    @property
    def gpu_self_gib(self) -> float:
        return self.gpu_self / 1024

    @property
    def host_self_gib(self) -> float:
        return self.host_self / 1024


class ProjectionError(RuntimeError):
    pass


def parse_breakdown(text: str) -> Projection:
    """First GPU row + Host row of the first memory breakdown in the output."""
    gpu = next((m for m in _ROW_RE.finditer(text) if m.group("dev") != "Host"), None)
    if gpu is None:
        err = _ERR_RE.search(text)
        detail = (err.group(1) or err.group(2)).strip() if err else "no memory breakdown in output"
        raise ProjectionError(detail)
    host = _HOST_RE.search(text)
    return Projection(
        gpu_device=gpu.group("dev"),
        gpu_total=int(gpu.group("total")),
        gpu_self=int(gpu.group("self")),
        gpu_model=int(gpu.group("model")),
        gpu_context=int(gpu.group("ctx")),
        gpu_compute=int(gpu.group("comp")),
        host_self=int(host.group("self")) if host else 0,
        host_model=int(host.group("model")) if host else 0,
        host_context=int(host.group("ctx")) if host else 0,
        host_compute=int(host.group("comp")) if host else 0,
    )


# load_mode values whose CPU-side weights are file-backed mmap pages the kernel
# may drop and read back (llama-server: "auto: mmap, unless a device does not
# support it"). Any other mode (none, dio) copies them into anonymous memory.
MMAP_LOAD_MODES: tuple[str | None, ...] = (None, "auto", "mmap")


def host_split(p: Projection, settings: dict[str, Any],
               shard_bytes: int = 0) -> tuple[float, float]:
    """Host memory (MiB) as (resident, streamed).

    Resident memory (anon + shmem: host KV, compute, pinned weights) must fit
    in RAM; streamed memory (file-backed weights, lazy shards) may exceed it at
    a speed cost. The Host model column already includes the shards (checked on
    b13111: 38615 MiB with a 20752 MiB engram), so they are subtracted from
    pinned weights, not added.
    """
    shards = shard_bytes / (1024 * 1024)
    resident = float(p.host_context + p.host_compute)
    if settings.get("load_mode") in MMAP_LOAD_MODES:
        return resident, float(p.host_model)
    pinned = max(0.0, p.host_model - shards)
    return resident + pinned, p.host_model - pinned


def projection_argv(settings: dict[str, Any]) -> list[str]:
    return to_argv({k: settings[k] for k in MEMORY_KEYS if k in settings})


def unprojected(settings: dict[str, Any]) -> list[str]:
    """Settings present that add memory llama-fit-params cannot account for."""
    out = [k for k in UNPROJECTED_KEYS if settings.get(k) not in (None, False, "none")]
    if moe_cache_mib(settings) > 0:
        out.append("moe_cache_mib")
    return out


def moe_cache_mib(settings: dict[str, Any]) -> int:
    """`--moe-cache-mib N`: a GPU cache for the MoE experts kept on the CPU
    (llama-server b13111, default 0). llama-fit-params does not count it."""
    v = settings.get("moe_cache_mib")
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


# ── MTP draft context ─────────────────────────────────────────────────────────
# llama-fit-params rejects --spec-type (b13111), so the MTP draft context is
# computed here. Measured on qwen4-35b-a3b-ple (b13111; design D8, load logs
# results/qwen4-35b-a3b-ple/20261213-draft-fit-*.log): draft KV = ctx × one
# attention layer's K+V (+ its compressed cache), compute ≈ ubatch × (A + B·ctx)
# MiB, h_nextn = n_embd × hyper-connections × batch × 4 B. A and B are fitted
# on that one model; other MTP models use them as an assumption.
DRAFT_COMPUTE_A_MIB = 0.1439       # per ubatch token
DRAFT_COMPUTE_B_MIB = 3.035e-6     # per ubatch token per context token
MTP_FALLBACK_MIB = 768             # GGUF without MTP dimensions: the old fixed margin
_MIB = 1024 * 1024
_KV_TYPE_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32,
                  "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}


@dataclass(frozen=True)
class MtpDims:
    """Dimensions of the MTP (nextn) layer that size its draft context."""
    n_head_kv: int
    key_length: int
    value_length: int
    compress_ratio: int   # 0: no compressed KV cache
    n_embd: int
    hc_count: int         # hyper-connections (1 when the model has none)


def mtp_dims(meta: dict[str, Any]) -> MtpDims | None:
    """MtpDims from GGUF metadata; None for a model without MTP layers."""
    arch = meta.get("general.architecture")

    def g(key: str) -> Any:
        v = meta.get(f"{arch}.{key}")
        return v[-1] if isinstance(v, list) and v else v   # per-layer: the last (nextn) layer

    if not g("nextn_predict_layers") or not g("embedding_length"):
        return None
    n_embd, heads = int(g("embedding_length")), int(g("attention.head_count") or 0)
    kv = int(g("attention.head_count_kv") or heads)
    if not kv or not heads:
        return None
    k = int(g("attention.key_length") or n_embd // heads)
    return MtpDims(kv, k, int(g("attention.value_length") or k),
                   int(g("attention.compress_ratios") or 0), n_embd,
                   int(g("hyper_connection.count") or 1))


def is_mtp(settings: dict[str, Any]) -> bool:
    """An MTP draft (spec_type draft-mtp) on the model itself, not a separate draft model."""
    return "mtp" in str(settings.get("spec_type") or "") and not settings.get("model_draft")


def mtp_draft_mib(settings: dict[str, Any], dims: MtpDims) -> float:
    """VRAM of the MTP draft context: draft KV + draft compute + h_nextn (MiB)."""
    ctx = int(settings.get("ctx_size") or 4096)
    batch = int(settings.get("batch_size") or 2048)
    ub = min(int(settings.get("ubatch_size") or 512), batch)
    kb = _KV_TYPE_BYTES.get(str(settings.get("cache_type_k_draft") or "f16"), 2.0)
    vb = _KV_TYPE_BYTES.get(str(settings.get("cache_type_v_draft") or "f16"), 2.0)
    per_token = dims.n_head_kv * (dims.key_length * kb + dims.value_length * vb)
    if dims.compress_ratio > 0:
        per_token *= 1 + 1 / dims.compress_ratio
    kv = ctx * per_token / _MIB
    compute = ub * (DRAFT_COMPUTE_A_MIB + DRAFT_COMPUTE_B_MIB * ctx)
    h_nextn = dims.n_embd * dims.hc_count * batch * 4 / _MIB
    return kv + compute + h_nextn


Runner = Callable[[list[str], dict[str, str]], str]


def _default_runner(cmd: list[str], env_extra: dict[str, str]) -> str:
    import os
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                       env={**os.environ, **env_extra})
    return r.stdout + r.stderr


class Projector:
    """Memoised llama-fit-params calls for one model: its main file plus any
    extra shards (e.g. an engram), which are identity, not a memory setting."""

    _UNREAD = object()

    def __init__(self, binary: str, gguf: Path, *, shards: Sequence[Path] = (),
                 backend: str = "rocm", runner: Runner = _default_runner,
                 mtp: MtpDims | None | object = _UNREAD) -> None:
        self.binary = binary
        self.gguf = gguf
        self.model_args = ["-m", str(gguf)]
        if shards:
            self.model_args += ["--shard", ",".join(str(p) for p in shards)]
        self.runner = runner
        self.env = native_rocm_env(binary) if backend == "rocm" else {}
        self.calls = 0
        self._cache: dict[tuple[str, ...], Projection] = {}
        self._mtp = mtp

    def mtp_dims(self) -> MtpDims | None:
        """The model's MTP dimensions, read from the GGUF once (None: unreadable or no MTP)."""
        if self._mtp is Projector._UNREAD:
            try:
                self._mtp = mtp_dims(read_gguf_metadata(self.gguf))
            except (OSError, ValueError, UnicodeDecodeError, struct.error):
                self._mtp = None
        return self._mtp if isinstance(self._mtp, MtpDims) else None

    def draft_mib(self, settings: dict[str, Any]) -> int:
        """MTP draft context for these settings; 0 without an MTP draft."""
        if not is_mtp(settings):
            return 0
        dims = self.mtp_dims()
        return round(mtp_draft_mib(settings, dims)) if dims else MTP_FALLBACK_MIB

    def project(self, settings: dict[str, Any]) -> Projection:
        args = projection_argv(settings)
        key = tuple(args)
        if key not in self._cache:
            cmd = [self.binary, *self.model_args, *args, "-fit", "off", "-lv", "4"]
            self.calls += 1
            self._cache[key] = parse_breakdown(self.runner(cmd, self.env))
        p = self._cache[key]
        draft = self.draft_mib(settings)
        return replace(p, gpu_self=p.gpu_self + draft, gpu_draft=draft) if draft else p


# ── searches ──────────────────────────────────────────────────────────────────

def fits(p: Projection, budget_mib: float) -> bool:
    return p.gpu_self <= budget_mib


def min_n_cpu_moe(proj: Projector, base: dict[str, Any], budget_mib: float,
                  max_n: int, lo_hint: int = 0) -> tuple[int, Projection] | None:
    """Smallest n_cpu_moe whose projection fits, i.e. the most experts in VRAM.

    VRAM falls monotonically as n grows, so bisect over [lo_hint, max_n]. Pass
    the answer for a smaller context as `lo_hint`: a larger context never needs
    fewer CPU layers. None when even max_n (all experts on CPU) does not fit.
    """
    def at(n: int) -> Projection:
        return proj.project({**base, "n_cpu_moe": n, "cpu_moe": False})

    if not fits(at(max_n), budget_mib):
        return None
    lo, hi = max(0, min(lo_hint, max_n)), max_n   # invariant: at(hi) fits
    if fits(at(lo), budget_mib):
        return lo, at(lo)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(at(mid), budget_mib):
            hi = mid
        else:
            lo = mid
    return hi, at(hi)


def max_ctx(proj: Projector, base: dict[str, Any], budget_mib: float, *,
            ctx_cap: int, step: int = 4096) -> tuple[int, Projection] | None:
    """Largest context (multiple of `step`, ≤ ctx_cap) whose projection fits."""
    def at(c: int) -> Projection:
        return proj.project({**base, "ctx_size": c})

    lo_c, hi_c = 1, max(1, ctx_cap // step)   # in units of `step`
    if not fits(at(lo_c * step), budget_mib):
        return None
    if fits(at(hi_c * step), budget_mib):
        return hi_c * step, at(hi_c * step)
    while hi_c - lo_c > 1:                     # invariant: lo fits, hi doesn't
        mid = (lo_c + hi_c) // 2
        if fits(at(mid * step), budget_mib):
            lo_c = mid
        else:
            hi_c = mid
    return lo_c * step, at(lo_c * step)
