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
MoE expert cache (`moe_cache_mib`).
Callers add a margin for those and confirm with a measured sweep.
"""
from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


Runner = Callable[[list[str], dict[str, str]], str]


def _default_runner(cmd: list[str], env_extra: dict[str, str]) -> str:
    import os
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                       env={**os.environ, **env_extra})
    return r.stdout + r.stderr


class Projector:
    """Memoised llama-fit-params calls for one model: its main file plus any
    extra shards (e.g. an engram), which are identity, not a memory setting."""

    def __init__(self, binary: str, gguf: Path, *, shards: Sequence[Path] = (),
                 backend: str = "rocm", runner: Runner = _default_runner) -> None:
        self.binary = binary
        self.gguf = gguf
        self.model_args = ["-m", str(gguf)]
        if shards:
            self.model_args += ["--shard", ",".join(str(p) for p in shards)]
        self.runner = runner
        self.env = native_rocm_env(binary) if backend == "rocm" else {}
        self.calls = 0
        self._cache: dict[tuple[str, ...], Projection] = {}

    def project(self, settings: dict[str, Any]) -> Projection:
        args = projection_argv(settings)
        key = tuple(args)
        if key not in self._cache:
            cmd = [self.binary, *self.model_args, *args, "-fit", "off", "-lv", "4"]
            self.calls += 1
            self._cache[key] = parse_breakdown(self.runner(cmd, self.env))
        return self._cache[key]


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
