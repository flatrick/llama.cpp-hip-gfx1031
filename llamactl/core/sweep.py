"""Measured setting sweeps: launch llama-server per arm, record real VRAM and speed.

Equivalent of lemonade-server-api-scripts' sweep_ctx.py / sweep_moe.py, driven
through llamactl's own launch path (container or native) instead of Lemonade's
/load API. Three sweeps:

  ctx  — same model at several context sizes; fits VRAM = base + rate * ctx/64k
         on the two smallest honoured points and reports the largest context
         inside the budget. Points that stop tracking the line are flagged.
  moe  — walks n_cpu_moe from high to low at a fixed context and reports the
         smallest value inside the budget (`llamactl plan` projects the
         same thing in seconds; this confirms it with real launches).
  fit  — one launch with upstream's --fit doing the sizing (ctx_size,
         n_gpu_layers, n_cpu_moe left unset); reports what it chose.

Every guard below exists because its absence gives a plausible wrong answer:

- Refuse when anything already answers on the port: a foreign server would
  pass the health check and be measured instead of ours.
- Read the granted context from /props: llama.cpp's --fit (and the server) can
  run a smaller context than requested without failing; such arms are
  CLAMPED and excluded from the line fit.
- Report GTT next to VRAM: once allocations spill to system RAM, VRAM plateaus
  while throughput collapses, so VRAM alone cannot tell a fit from a spill.
- Parse the load log for per-device buffer sizes and the fit warning: --fit
  only *warns* when it cannot fit, and never exits non-zero.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from llamactl.core.config import GlobalConfig, ModelConfig, resolve_settings
from llamactl.core.project import ProjectionError, Projector
from llamactl.core.lifecycle import (
    ServerInfo,
    ServerState,
    _is_pid_alive,
    launch_container,
    launch_native,
    resolve_image,
    stop_server,
)
from llamactl.core.machine import GpuMem, read_gpu_mem
from llamactl.core.monitor import VramSnapshot, check_health, read_server_vram_snapshot
from llamactl.core.runtime import _default_runner, container_state, find_runtime

GIB_KIB = 1024 * 1024
CTX_UNIT = 65536  # the fitted rate is expressed per 64k tokens

# A measured point this far (GiB) below the fitted line has stopped tracking it.
LINE_TOLERANCE_GIB = 0.15
# GTT growth (GiB) over the sweep's lowest reading that marks a spill.
SPILL_GTT_GIB = 0.25

LOAD_LOG_VERBOSITY = 4

# Keys that disable or pre-empt upstream --fit when set (fit.cpp aborts with
# "already set by user"); the fit probe drops them.
FIT_BLOCKING_KEYS: tuple[str, ...] = (
    "ctx_size", "n_gpu_layers", "n_cpu_moe", "cpu_moe", "override_tensor",
    "tensor_split",
)

CODE_PROMPT = (
    "Write a Python function `merge_spans(spans)` that merges overlapping "
    "(start, end) integer tuples and returns them sorted. Output only code."
)
_FILLER_SENTENCE = (
    "The archive lists each shipment by date, origin, carrier and weight, "
    "and notes any delay together with its stated cause. "
)


class SweepError(RuntimeError):
    """A precondition failed; nothing was measured."""


# ── Load-log parsing ──────────────────────────────────────────────────────────

_OFFLOADED_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
# e.g. "load_tensors:        ROCm0 model buffer size =  6012.34 MiB"; not anchored,
# so log prefixes (timestamps, level letters) don't break the match.
_BUFFER_RE = re.compile(r":\s+(\S+) (model|KV|compute) buffer size\s*=\s*([\d.]+) MiB")
_FIT_FAIL_RE = re.compile(r"failed to fit params to free device memory: (.+)")
_FIT_CTX_RE = re.compile(r"context size reduced from (\d+) to (\d+)")
# The server's own fit projection; unlike llama-fit-params it includes a draft/MTP context.
_SERVER_PROJ_RE = re.compile(r"projected to use (\d+) MiB of device memory")


@dataclass
class LoadFacts:
    """What llama.cpp reported while loading. Sizes are MiB per buffer name."""

    offloaded: tuple[int, int] | None = None
    model_mib: dict[str, float] = field(default_factory=dict)
    kv_mib: dict[str, float] = field(default_factory=dict)
    compute_mib: dict[str, float] = field(default_factory=dict)
    fit_failure: str | None = None
    fit_ctx_reduced: tuple[int, int] | None = None  # (from, to), --fit trace line
    server_projected_mib: int | None = None  # server's own projection at load

    def cpu_model_mib(self) -> float:
        """Model weights held in host memory: CPU / CPU_Mapped buffers, and the
        pinned `<backend>_Host` buffer (e.g. ROCm_Host) that n_cpu_moe experts use."""
        return sum(v for k, v in self.model_mib.items()
                   if k.upper().startswith("CPU") or k.endswith("_Host"))


def parse_load_log(text: str) -> LoadFacts:
    facts = LoadFacts()
    m = None
    for m in _OFFLOADED_RE.finditer(text):
        pass
    if m is not None:  # last occurrence wins (a draft model logs its own line first or after)
        facts.offloaded = (int(m.group(1)), int(m.group(2)))
    targets = {"model": facts.model_mib, "KV": facts.kv_mib, "compute": facts.compute_mib}
    for buf, kind, mib in _BUFFER_RE.findall(text):
        bucket = targets[kind]
        bucket[buf] = bucket.get(buf, 0.0) + float(mib)
    fail = _FIT_FAIL_RE.search(text)
    if fail:
        facts.fit_failure = fail.group(1).strip()
    proj = _SERVER_PROJ_RE.search(text)
    if proj:
        facts.server_projected_mib = int(proj.group(1))
    reduced = _FIT_CTX_RE.findall(text)
    if reduced:
        facts.fit_ctx_reduced = (int(reduced[-1][0]), int(reduced[-1][1]))
    return facts


# ── HTTP helpers ──────────────────────────────────────────────────────────────

def _http_json(url: str, payload: dict[str, Any] | None, timeout: float) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def filler_prompt(approx_tokens: int) -> str:
    """Neutral text of roughly `approx_tokens` tokens (~1.3 tokens per word)."""
    if approx_tokens <= 0:
        return ""
    words_per_sentence = len(_FILLER_SENTENCE.split())
    reps = max(1, round(approx_tokens / (words_per_sentence * 1.3)))
    return _FILLER_SENTENCE * reps


# ── Environment (all side effects, injectable for tests) ──────────────────────

@dataclass
class SweepEnv:
    launch: Callable[[dict[str, Any]], ServerInfo]
    stop: Callable[[ServerInfo], None]
    alive: Callable[[ServerInfo], bool]
    health: Callable[[int], ServerState]
    logs: Callable[[ServerInfo], str]
    vram: Callable[[ServerInfo], VramSnapshot | None]
    gpu_mem: Callable[[], GpuMem | None]
    http: Callable[[str, dict[str, Any] | None, float], Any] = _http_json
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic


def make_env(
    *,
    global_cfg: GlobalConfig,
    model: ModelConfig,
    backend: str,
    mode: str,
    state_dir: Path,
    image: str | None = None,
    binary: str | None = None,
) -> SweepEnv:
    """Real environment: llamactl's own launch/stop/VRAM paths."""
    if mode == "container":
        runtime = find_runtime()
        if runtime is None:
            raise SweepError("no container runtime (podman/docker) found")
        resolved_image = resolve_image(model, backend, image)

        def launch(settings: dict[str, Any]) -> ServerInfo:
            return launch_container(runtime, global_cfg, model, settings, backend, "sweep",
                                    resolved_image)

        def alive(info: ServerInfo) -> bool:
            return container_state(runtime, info.container_name or "") == "running"

        def logs(info: ServerInfo) -> str:
            r = _default_runner([runtime, "logs", info.container_name or ""])
            return (r.stdout or "") + (r.stderr or "")

        def stop(info: ServerInfo) -> None:
            stop_server(info, runtime)

        def vram(info: ServerInfo) -> VramSnapshot | None:
            return read_server_vram_snapshot(info, runtime)
    else:
        exe = binary or shutil.which("llama-server")
        if not exe:
            raise SweepError("llama-server not found in PATH (pass --binary)")

        def launch(settings: dict[str, Any]) -> ServerInfo:
            return launch_native(global_cfg, model, settings, backend, "sweep", exe, state_dir)

        def alive(info: ServerInfo) -> bool:
            return info.pid is not None and _is_pid_alive(info.pid)

        def logs(info: ServerInfo) -> str:
            try:
                return Path(info.log_path or "").read_text(errors="replace")
            except OSError:
                return ""

        def stop(info: ServerInfo) -> None:
            stop_server(info)
            deadline = time.monotonic() + 30
            while info.pid is not None and _is_pid_alive(info.pid):
                if time.monotonic() > deadline:
                    try:
                        os.kill(info.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
                time.sleep(0.5)
            if info.pid is not None:  # we spawned it: reap so no zombie lingers
                try:
                    os.waitpid(info.pid, 0)
                except ChildProcessError:
                    pass

        def vram(info: ServerInfo) -> VramSnapshot | None:
            return read_server_vram_snapshot(info, None)

    return SweepEnv(launch=launch, stop=stop, alive=alive, health=check_health, logs=logs,
                    vram=vram, gpu_mem=read_gpu_mem)


# ── One arm ───────────────────────────────────────────────────────────────────

@dataclass
class Arm:
    label: str
    overrides: dict[str, Any] = field(default_factory=dict)
    drop: tuple[str, ...] = ()


@dataclass
class ArmResult:
    label: str
    settings: dict[str, Any]
    ok: bool
    error: str | None = None
    load_s: float | None = None
    requested_ctx: int | None = None
    granted_ctx: int | None = None
    vram_gib: float | None = None       # this server's drm-memory-vram
    gtt_gib: float | None = None        # this server's drm-memory-gtt
    gpu_free_gib: float | None = None   # whole GPU, after load
    estimate_gib: float | None = None
    prompt_n: int | None = None
    prompt_tps: float | None = None
    gen_tps: float | None = None
    draft: str | None = None            # "accepted/drafted"
    # --fill: the same server after a prompt filling `fill_pct` of the context
    fill_tokens: int | None = None      # prompt tokens the server actually processed
    fill_vram_gib: float | None = None
    fill_gtt_gib: float | None = None
    fill_pp_tps: float | None = None
    fill_tg_tps: float | None = None
    fill_error: str | None = None
    facts: LoadFacts = field(default_factory=LoadFacts)
    verdict: str = ""

    @property
    def clamped(self) -> bool:
        return (self.requested_ctx is not None and self.granted_ctx is not None
                and self.granted_ctx != self.requested_ctx)


@dataclass
class SweepOptions:
    budget_gib: float
    min_free_gib: float = 1.2
    max_tokens: int = 160
    prompt_tokens: int = 2048
    generate: bool = True
    load_timeout_s: float = 900.0
    poll_s: float = 1.0
    fill_pct: float | None = None       # fill this % of the granted context after load
    fill_timeout_s: float = 3600.0


def _tail(text: str, n: int = 12) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def _granted_ctx(env: SweepEnv, port: int) -> int | None:
    try:
        props = env.http(f"http://127.0.0.1:{port}/props", None, 10)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    if not isinstance(props, dict):
        return None
    dgs = props.get("default_generation_settings")
    if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int):
        return dgs["n_ctx"]
    n_ctx = props.get("n_ctx")
    return n_ctx if isinstance(n_ctx, int) else None


def _measure_speed(env: SweepEnv, port: int, opts: SweepOptions, result: ArmResult) -> None:
    prompt = filler_prompt(opts.prompt_tokens)
    content = (prompt + "\n\n" + CODE_PROMPT) if prompt else CODE_PROMPT
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": opts.max_tokens,
        "temperature": 0,
    }
    try:
        resp = env.http(f"http://127.0.0.1:{port}/v1/chat/completions", payload,
                        opts.load_timeout_s)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        result.error = f"request failed: {exc}"
        return
    t = resp.get("timings") if isinstance(resp, dict) else None
    if not isinstance(t, dict):
        return
    result.prompt_n = t.get("prompt_n")
    result.prompt_tps = t.get("prompt_per_second")
    result.gen_tps = t.get("predicted_per_second")
    dn, da = t.get("draft_n"), t.get("draft_n_accepted")
    if dn:
        result.draft = f"{da}/{dn}"


FILL_SAFETY_TOKENS = 96  # chat template + question; keeps the prompt below the context


def _count_tokens(env: SweepEnv, port: int, text: str) -> int | None:
    try:
        r = env.http(f"http://127.0.0.1:{port}/tokenize", {"content": text}, 60)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    toks = r.get("tokens") if isinstance(r, dict) else None
    return len(toks) if isinstance(toks, list) else None


def fill_prompt(env: SweepEnv, port: int, target_tokens: int) -> str:
    """Filler of about `target_tokens` tokens, measured with the server's tokenizer
    so the prompt can't overshoot the context (which would be an HTTP 400)."""
    sample = _FILLER_SENTENCE * 20
    n = _count_tokens(env, port, sample)
    per_sentence = (n / 20) if n else len(_FILLER_SENTENCE.split()) * 1.6  # pessimistic
    reps = max(1, int(target_tokens / per_sentence))
    return _FILLER_SENTENCE * reps


def _measure_fill(env: SweepEnv, info: ServerInfo, port: int, opts: SweepOptions,
                  result: ArmResult) -> None:
    ctx = result.granted_ctx or result.requested_ctx
    if not ctx or not opts.fill_pct:
        return
    target = int(ctx * opts.fill_pct / 100) - opts.max_tokens - FILL_SAFETY_TOKENS
    if target <= 0:
        result.fill_error = "context too small to fill"
        return
    text = fill_prompt(env, port, target) + "\n\nIn one sentence: what does the archive list?"
    payload = {"model": "local", "messages": [{"role": "user", "content": text}],
               "max_tokens": opts.max_tokens, "temperature": 0}
    try:
        resp = env.http(f"http://127.0.0.1:{port}/v1/chat/completions", payload,
                        opts.fill_timeout_s)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        result.fill_error = f"fill request failed: {exc}"
        return
    t = resp.get("timings") if isinstance(resp, dict) else None
    if isinstance(t, dict):
        result.fill_tokens = t.get("prompt_n")
        result.fill_pp_tps = t.get("prompt_per_second")
        result.fill_tg_tps = t.get("predicted_per_second")
    snap = env.vram(info)
    if snap is not None:
        result.fill_vram_gib = snap.by_field.get("drm-memory-vram", 0) / GIB_KIB
        result.fill_gtt_gib = snap.by_field.get("drm-memory-gtt", 0) / GIB_KIB


def apply_arm(base: dict[str, Any], arm: Arm) -> dict[str, Any]:
    settings = {k: v for k, v in base.items() if k not in arm.drop}
    settings.update(arm.overrides)
    return settings


def run_arm(
    env: SweepEnv,
    base_settings: dict[str, Any],
    arm: Arm,
    port: int,
    opts: SweepOptions,
    estimate: Callable[[dict[str, Any]], float | None] = lambda s: None,
) -> ArmResult:
    """Launch with this arm's settings, wait for READY, measure, always stop."""
    settings = apply_arm(base_settings, arm)
    # llama.cpp maps library INFO (buffer sizes, "offloaded N/M layers", fit's
    # decisions) to verbosity 4; the server default of 3 hides all of it.
    settings.setdefault("verbosity", LOAD_LOG_VERBOSITY)
    req = settings.get("ctx_size")
    result = ArmResult(label=arm.label, settings=settings, ok=False,
                       requested_ctx=req if isinstance(req, int) and req > 0 else None,
                       estimate_gib=estimate(settings))
    t0 = env.clock()
    try:
        info = env.launch(settings)
    except Exception as exc:  # launch command itself failed
        result.error = f"launch failed: {exc}"
        result.verdict = "fail"
        return result
    try:
        while True:
            state = env.health(port)
            if state == ServerState.READY:
                break
            if not env.alive(info):
                log = env.logs(info)
                result.facts = parse_load_log(log)
                result.error = "server exited during load:\n" + _tail(log)
                result.verdict = "fail"
                return result
            if env.clock() - t0 > opts.load_timeout_s:
                result.error = f"not ready after {opts.load_timeout_s:.0f}s"
                result.verdict = "fail"
                return result
            env.sleep(opts.poll_s)
        result.load_s = env.clock() - t0
        result.granted_ctx = _granted_ctx(env, port)
        result.facts = parse_load_log(env.logs(info))
        snap = env.vram(info)
        if snap is not None:
            result.vram_gib = snap.by_field.get("drm-memory-vram", 0) / GIB_KIB
            result.gtt_gib = snap.by_field.get("drm-memory-gtt", 0) / GIB_KIB
        gpu = env.gpu_mem()
        if gpu is not None:
            result.gpu_free_gib = gpu.vram_free_gib
        if opts.generate:
            _measure_speed(env, port, opts, result)
        if opts.fill_pct and result.error is None:
            _measure_fill(env, info, port, opts, result)
        result.ok = result.error is None
        return result
    finally:
        env.stop(info)


def classify(result: ArmResult, opts: SweepOptions, gtt_floor: float | None) -> str:
    if not result.ok:
        return "fail"
    if result.facts.fit_failure:
        return "fit-failed"
    if result.clamped:
        return "clamped"
    gtt = max((g for g in (result.gtt_gib, result.fill_gtt_gib) if g is not None), default=None)
    if gtt_floor is not None and gtt is not None and gtt - gtt_floor > SPILL_GTT_GIB:
        return "spill?"
    vram = max((v for v in (result.vram_gib, result.fill_vram_gib) if v is not None),
               default=None)
    if vram is not None and vram > opts.budget_gib:
        return "over"
    if result.gpu_free_gib is not None and result.gpu_free_gib < opts.min_free_gib:
        return "tight"
    return "ok"


def _classify_all(results: Sequence[ArmResult], opts: SweepOptions) -> None:
    gtts = [r.gtt_gib for r in results if r.ok and r.gtt_gib is not None]
    floor = min(gtts) if gtts else None
    for r in results:
        r.verdict = classify(r, opts, floor)


# ── Pre-flight ────────────────────────────────────────────────────────────────

def preflight(env: SweepEnv, port: int) -> None:
    if env.health(port) != ServerState.STARTING:
        raise SweepError(
            f"something already answers on port {port}; stop it first (a foreign server "
            "would be measured instead of ours)"
        )


def run_arms(
    env: SweepEnv,
    base_settings: dict[str, Any],
    arms: Iterable[Arm],
    port: int,
    opts: SweepOptions,
    *,
    estimate: Callable[[dict[str, Any]], float | None] = lambda s: None,
    on_result: Callable[[ArmResult], None] = lambda r: None,
    stop_when: Callable[[ArmResult], bool] = lambda r: False,
) -> list[ArmResult]:
    preflight(env, port)
    results: list[ArmResult] = []
    for arm in arms:
        r = run_arm(env, base_settings, arm, port, opts, estimate)
        results.append(r)
        _classify_all(results, opts)
        on_result(r)
        if stop_when(r):
            break
    _classify_all(results, opts)
    return results


# ── ctx sweep: line fit ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class LineFit:
    base_gib: float
    rate_gib_per_64k: float

    def predict(self, ctx: int) -> float:
        return self.base_gib + self.rate_gib_per_64k * (ctx / CTX_UNIT)

    def max_ctx(self, budget_gib: float, round_to: int = 4096) -> int | None:
        if self.rate_gib_per_64k <= 0:
            return None
        raw = int(CTX_UNIT * (budget_gib - self.base_gib) / self.rate_gib_per_64k)
        return max(0, raw // round_to * round_to)


def fit_line(points: Sequence[tuple[int, float]]) -> LineFit | None:
    """Fit on the two smallest contexts, which are the ones assumed to really fit.

    Fitting through a spilled point would bend the line toward the plateau and
    hide the very problem the comparison is for.
    """
    pts = sorted(points)
    if len(pts) < 2 or pts[0][0] == pts[1][0]:
        return None
    (c0, m0), (c1, m1) = pts[0], pts[1]
    rate = (m1 - m0) / ((c1 - c0) / CTX_UNIT)
    return LineFit(base_gib=m0 - rate * (c0 / CTX_UNIT), rate_gib_per_64k=rate)


def line_points(results: Sequence[ArmResult]) -> list[tuple[int, float]]:
    return [(r.granted_ctx, r.vram_gib) for r in results
            if r.ok and not r.clamped and r.granted_ctx and r.vram_gib is not None]


def ctx_arms(values: Sequence[int]) -> list[Arm]:
    return [Arm(str(v), {"ctx_size": v}) for v in sorted(values)]


# ── moe sweep ─────────────────────────────────────────────────────────────────

def moe_arms(values: Sequence[int], ctx_size: int | None, floor: bool) -> list[Arm]:
    extra = {"ctx_size": ctx_size} if ctx_size else {}
    arms: list[Arm] = []
    if floor:
        arms.append(Arm("cpu-moe", {**extra, "cpu_moe": True}, drop=("n_cpu_moe",)))
    arms += [Arm(str(n), {**extra, "n_cpu_moe": n}, drop=("cpu_moe",))
             for n in sorted(values, reverse=True)]
    return arms


def best_moe(results: Sequence[ArmResult]) -> ArmResult | None:
    """Smallest n_cpu_moe (most experts on GPU) whose verdict is ok."""
    ok = [r for r in results if r.verdict == "ok" and r.label.isdigit()]
    return min(ok, key=lambda r: int(r.label)) if ok else None


def moe_should_stop(r: ArmResult) -> bool:
    # Lower N only moves more onto the GPU, so once an arm is over budget,
    # spilling or failing to load, every later arm will be worse.
    return r.verdict in ("over", "spill?", "fail")


# ── fit probe ─────────────────────────────────────────────────────────────────

def fit_arm(fit_target_mib: int, fit_ctx: int) -> Arm:
    return Arm(
        f"fit({fit_target_mib}MiB)",
        {"fit": "on", "fit_target": fit_target_mib, "fit_ctx": fit_ctx},
        drop=FIT_BLOCKING_KEYS,
    )


# ── Glue for CLI callers ──────────────────────────────────────────────────────

def projection_estimator(projector: Projector | None) -> Callable[[dict[str, Any]], float | None]:
    """llama-fit-params' GPU projection (GiB) for an arm's settings, or None."""
    def _est(settings: dict[str, Any]) -> float | None:
        if projector is None or not settings.get("ctx_size"):
            return None
        try:
            return projector.project(settings).gpu_self_gib
        except ProjectionError:
            return None
    return _est


def base_settings_for(model: ModelConfig, preset: str | None, backend: str,
                      overrides: dict[str, Any]) -> dict[str, Any]:
    return resolve_settings(model, preset, backend, overrides)


def results_to_json(results: Sequence[ArmResult], extra: dict[str, Any] | None = None) -> str:
    rows = []
    for r in results:
        d = asdict(r)
        d["clamped"] = r.clamped
        rows.append(d)
    return json.dumps({**(extra or {}), "arms": rows}, indent=2, default=str)
