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
- Read host memory from the server's own cgroup (native launches run in a
  `systemd-run --user --scope`): process RSS counts mapped pages charged to
  other cgroups, and weights streamed from storage show up only as lower tok/s
  unless the bytes read per request are measured.
"""
from __future__ import annotations

import itertools
import json
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
import os
import re
import shutil
import signal
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from llamactl.core.config import GlobalConfig, ModelConfig, resolve_settings
from llamactl.core.filler import EditAnchor
from llamactl.core.hostmem import (
    GIB,
    CgroupReader,
    HostAbsent,
    HostEvidence,
    HostMonitor,
    RequestReads,
    ScopeSpec,
    cached_bytes,
    weights_probe,
    cgroup_of,
    drop_page_cache,
    request_reads,
    scope_unavailable,
    scope_unit,
)
from llamactl.core.project import ProjectionError, Projector
from llamactl.core.lifecycle import (
    ServerInfo,
    ServerState,
    _is_pid_alive,
    launch_container,
    launch_native,
    log_tail,
    resolve_image,
    stop_server,
)
from llamactl.core.machine import GpuMem, read_gpu_mem
from llamactl.core.monitor import VramSnapshot, check_health, read_server_vram_snapshot
from llamactl.core.runtime import _default_runner, container_state, find_runtime
from llamactl.core.serverapi import (  # filler_prompt: the speed sample's prompt
    REQUEST_ERRORS,
    Timings,
    filler_prompt,
    count_tokens,
    granted_ctx,
    http_json,
    idle_slots,
    server_slots,
    parse_timings,
    text_prefix,
)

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

# fit.cpp's abort reason when a blocking key is set, e.g.
# "model_params::tensor_buft_overrides already set by user, abort".
FIT_SKIPPED_MARK = "already set by user"

CODE_PROMPT = (
    "Write a Python function `merge_spans(spans)` that merges overlapping "
    "(start, end) integer tuples and returns them sorted. Output only code."
)


class SweepError(RuntimeError):
    """A precondition failed; nothing was measured."""


# ── Load-log parsing ──────────────────────────────────────────────────────────

_OFFLOADED_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
# e.g. "load_tensors:        ROCm0 model buffer size =  6012.34 MiB"; not anchored,
# so log prefixes (timestamps, level letters) don't break the match. RS is the
# recurrent state of hybrid models ("llama_memory_recurrent: ROCm0 RS buffer size"),
# one per slot.
_BUFFER_RE = re.compile(r":\s+(\S+) (model|KV|compute|RS) buffer size\s*=\s*([\d.]+) MiB")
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
    rs_mib: dict[str, float] = field(default_factory=dict)  # recurrent state (hybrid models)
    fit_failure: str | None = None
    fit_ctx_reduced: tuple[int, int] | None = None  # (from, to), --fit trace line
    server_projected_mib: int | None = None  # server's own projection at load

    def cpu_model_mib(self) -> float:
        """Model weights held in host memory: CPU / CPU_Mapped buffers, and the
        pinned `<backend>_Host` buffer (e.g. ROCm_Host) that n_cpu_moe experts use."""
        return sum(v for k, v in self.model_mib.items()
                   if k.upper().startswith("CPU") or k.endswith("_Host"))


    def mapped_model_mib(self) -> float:
        """Weights in CPU_Mapped buffers: file pages of mmap'd weights (shards included)."""
        return sum(v for k, v in self.model_mib.items() if k.upper().startswith("CPU_MAPPED"))


def weights_needed_bytes(facts: LoadFacts, page_files: Sequence[Path],
                         weight_files: Sequence[Path]) -> int | None:
    """Bytes of the weight files that requests read: the mmap'd CPU-side weights
    minus the shards (their rows are CPU_Mapped too). None without CPU_Mapped buffers."""
    mapped = facts.mapped_model_mib()
    if mapped <= 0:
        return None
    weights = {str(p) for p in weight_files}
    shards = sum(p.stat().st_size for p in page_files if str(p) not in weights and p.is_file())
    return max(0, int(mapped * 1024 * 1024) - shards)


def parse_load_log(text: str) -> LoadFacts:
    facts = LoadFacts()
    m = None
    for m in _OFFLOADED_RE.finditer(text):
        pass
    if m is not None:  # last occurrence wins (a draft model logs its own line first or after)
        facts.offloaded = (int(m.group(1)), int(m.group(2)))
    targets = {"model": facts.model_mib, "KV": facts.kv_mib, "compute": facts.compute_mib,
               "RS": facts.rs_mib}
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


# ── Environment (all side effects, injectable for tests) ──────────────────────

HOST_CONTAINER = "container"


def _no_host(info: ServerInfo) -> HostMonitor:
    raise HostAbsent("no host monitor")


@dataclass
class SweepEnv:
    # launch(settings) or launch(settings, ram_cap_gib=GIB): the cap runs the
    # server under MemoryMax (no swap) in its scope
    launch: Callable[..., ServerInfo]
    stop: Callable[[ServerInfo], None]
    alive: Callable[[ServerInfo], bool]
    health: Callable[[int], ServerState]
    logs: Callable[[ServerInfo], str]
    vram: Callable[[ServerInfo], VramSnapshot | None]
    gpu_mem: Callable[[], GpuMem | None]
    http: Callable[[str, dict[str, Any] | None, float], Any] = http_json
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    # Host memory of a launched server; raises HostAbsent(reason) when it cannot
    # be measured (container, no scope, no memory controller).
    host: Callable[[ServerInfo], HostMonitor] = _no_host
    # Page cache of the model files: drop (--cold) and read (fincore) before launch
    drop_cache: Callable[[Sequence[Path]], None] = drop_page_cache
    cached: Callable[[Sequence[Path]], dict[str, int | None]] = cached_bytes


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

        def launch(settings: dict[str, Any], ram_cap_gib: float | None = None) -> ServerInfo:
            if ram_cap_gib is not None:
                raise SweepError("--ram-cap needs a native launch (containers run in the "
                                 "runtime's cgroup)")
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

        def host(info: ServerInfo) -> HostMonitor:
            # the container's cgroup belongs to the runtime; containers are A/B only
            raise HostAbsent(HOST_CONTAINER)
    else:
        exe = binary or shutil.which("llama-server")
        if not exe:
            raise SweepError("llama-server not found in PATH (pass --binary)")

        no_scope = scope_unavailable()
        launches = itertools.count(1)

        def launch(settings: dict[str, Any], ram_cap_gib: float | None = None) -> ServerInfo:
            if ram_cap_gib is not None and no_scope:
                raise SweepError(f"--ram-cap needs a memory-controlled scope: {no_scope}")
            scope = (None if no_scope
                     else ScopeSpec(scope_unit(model.id, next(launches)), ram_cap_gib))
            return launch_native(global_cfg, model, settings, backend, "sweep", exe, state_dir,
                                 scope=scope)

        def host(info: ServerInfo) -> HostMonitor:
            if info.scope is None or info.pid is None:
                raise HostAbsent(no_scope or "launched without a scope")
            return HostMonitor(CgroupReader(info.pid, cgroup_of(info.pid, info.scope.unit)))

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
                    vram=vram, gpu_mem=read_gpu_mem, host=host)


# ── One arm ───────────────────────────────────────────────────────────────────

@dataclass
class Arm:
    label: str
    overrides: dict[str, Any] = field(default_factory=dict)
    drop: tuple[str, ...] = ()
    ram_cap_gib: float | None = None    # MemoryMax of the server's scope (no swap)


def cap_label(cap_gib: float) -> str:
    return f"cap{cap_gib:g}G"


def with_caps(arms: Sequence[Arm], caps: Sequence[float] | None) -> list[Arm]:
    """Each arm once per RAM cap, labelled `<label> cap<N>G`; no caps: unchanged."""
    if not caps:
        return list(arms)
    return [Arm(f"{a.label} {cap_label(c)}", dict(a.overrides), a.drop, c)
            for a in arms for c in caps]


@dataclass
class ConcurrentReport:
    """N simultaneous requests: what the agents see and what the GPU decodes."""

    requests: int
    tokens: int                         # summed timings.predicted_n
    wall_s: float                       # first send to last response
    e2e_tps: float | None               # tokens / wall_s, prefill included
    decode_tps: float | None            # summed per-request predicted_per_second
    tg_min: float | None
    tg_mean: float | None
    pp_mean: float | None
    draft: str | None                   # summed accepted / summed drafted
    prompt_n_min: int | None = None     # smallest prompt any request processed
    reasoning_chars: int = 0            # summed length of the returned reasoning_content


def reasoning_chars(resp: Any) -> int:
    """Length of the first choice's `reasoning_content` (0 when absent)."""
    try:
        text = resp["choices"][0]["message"].get("reasoning_content")
    except (KeyError, IndexError, TypeError, AttributeError):
        return 0
    return len(text) if isinstance(text, str) else 0


def concurrent_report(timings: Sequence[Timings], wall_s: float,
                      reasoning: int = 0) -> ConcurrentReport:
    tg = [t.predicted_per_second for t in timings if t.predicted_per_second is not None]
    pp = [t.prompt_per_second for t in timings if t.prompt_per_second is not None]
    tokens = sum(t.predicted_n or 0 for t in timings)
    drafted = sum(t.draft_n or 0 for t in timings)
    accepted = sum(t.draft_n_accepted or 0 for t in timings)
    return ConcurrentReport(
        requests=len(timings), tokens=tokens, wall_s=wall_s,
        e2e_tps=tokens / wall_s if wall_s > 0 and tokens else None,
        decode_tps=sum(tg) if tg else None,
        tg_min=min(tg) if tg else None,
        tg_mean=statistics.fmean(tg) if tg else None,
        pp_mean=statistics.fmean(pp) if pp else None,
        draft=f"{accepted}/{drafted}" if drafted else None,
        prompt_n_min=min((t.prompt_n for t in timings if t.prompt_n is not None), default=None),
        reasoning_chars=reasoning,
    )


def agent_line(i: int, n: int) -> str:
    """Distinct first line per concurrent request, so no slot reuses another's prefix."""
    return f"Agent {i + 1} of {n}."


class ConcurrentError(RuntimeError):
    """A concurrent batch could not be measured."""


def run_concurrent(env: SweepEnv, port: int, payloads: Sequence[dict[str, Any]],
                   timeout: float) -> ConcurrentReport:
    """Send all payloads at once to /v1/chat/completions; raises ConcurrentError when
    fewer slots are idle than requests, or when any request fails."""
    n = len(payloads)
    idle = idle_slots(env.http, port)
    if idle is not None and idle < n:
        raise ConcurrentError(f"only {idle} of the server's slots are idle, need {n}")
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    t0 = env.clock()
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(env.http, url, p, timeout) for p in payloads]
        responses: list[Any] = []
        for i, fut in enumerate(futures):
            try:
                responses.append(fut.result())
            except REQUEST_ERRORS as exc:
                raise ConcurrentError(f"request {i + 1} of {n} failed: {exc}") from exc
    wall = env.clock() - t0
    timings = [t for t in (parse_timings(r) for r in responses) if t is not None]
    return concurrent_report(timings, wall, sum(reasoning_chars(r) for r in responses))


THINKING_CHOICES: tuple[str, ...] = ("off", "on", "both")


def thinking_modes(thinking: str | None) -> list[bool | None]:
    """enable_thinking per measurement: None = send nothing (the default)."""
    modes: dict[str | None, list[bool | None]] = {
        None: [None], "off": [False], "on": [True], "both": [False, True]}
    return modes[thinking]


def with_thinking(payload: dict[str, Any], thinking: bool | None) -> dict[str, Any]:
    """The per-request thinking switch; without --thinking the payload is unchanged."""
    if thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": thinking}
    return payload


@dataclass
class ThinkingRun:
    """One thinking mode's speed sample and fill, on the same loaded server."""
    mode: str                           # off | on
    prompt_n: int | None = None
    prompt_tps: float | None = None
    gen_tps: float | None = None
    draft: str | None = None
    reasoning_chars: int | None = None
    concurrent: ConcurrentReport | None = None
    fill_tokens: int | None = None
    fill_vram_gib: float | None = None
    fill_gtt_gib: float | None = None
    fill_pp_tps: float | None = None
    fill_tg_tps: float | None = None
    fill_draft: str | None = None
    fill_reasoning_chars: int | None = None
    fill_error: str | None = None
    fill_concurrent: ConcurrentReport | None = None


SPEED_FIELDS = ("prompt_n", "prompt_tps", "gen_tps", "draft", "reasoning_chars", "concurrent")
FILL_FIELDS = ("fill_tokens", "fill_vram_gib", "fill_gtt_gib", "fill_pp_tps", "fill_tg_tps",
               "fill_draft", "fill_reasoning_chars", "fill_error", "fill_concurrent")


def _copy_fields(src: Any, dst: Any, names: Sequence[str]) -> None:
    for n in names:
        setattr(dst, n, getattr(src, n))


def _clear_fields(obj: Any, names: Sequence[str]) -> None:
    for n in names:
        setattr(obj, n, None)


@dataclass
class ArmResult:
    label: str
    settings: dict[str, Any]
    ok: bool
    error: str | None = None
    load_s: float | None = None
    requested_ctx: int | None = None
    granted_ctx: int | None = None      # per slot (/props default_generation_settings.n_ctx)
    slots: int | None = None            # as the server reports them (/props total_slots, /slots)
    vram_gib: float | None = None       # this server's drm-memory-vram
    gtt_gib: float | None = None        # this server's drm-memory-gtt
    gpu_free_gib: float | None = None   # whole GPU, after load
    estimate_gib: float | None = None
    prompt_n: int | None = None
    prompt_tps: float | None = None
    gen_tps: float | None = None
    draft: str | None = None            # "accepted/drafted"
    reasoning_chars: int | None = None  # length of the returned reasoning_content
    concurrent: ConcurrentReport | None = None  # N > 1 slots: the N-request batch
    # --fill: the same server after a prompt filling `fill_pct` of the context
    fill_tokens: int | None = None      # prompt tokens the server actually processed
    fill_vram_gib: float | None = None
    fill_gtt_gib: float | None = None
    fill_pp_tps: float | None = None
    fill_tg_tps: float | None = None
    fill_error: str | None = None
    fill_concurrent: ConcurrentReport | None = None  # N > 1 slots: all slots filled at once
    fill_draft: str | None = None       # "accepted/drafted" of the fill request(s)
    fill_reasoning_chars: int | None = None
    # --filler code: the function the edit request names, and how far back it starts
    fill_edit_source: str | None = None
    fill_edit_function: str | None = None
    fill_edit_distance_tokens: int | None = None
    facts: LoadFacts = field(default_factory=LoadFacts)
    verdict: str = ""
    # --thinking: one entry per mode (off before on); the fields above then hold the
    # first mode, except fill VRAM/GTT, which hold the highest reading
    thinking: str | None = None
    thinking_runs: list[ThinkingRun] = field(default_factory=list)
    # Host memory from the server's cgroup, or why it is absent
    host: HostEvidence | None = None
    host_absent: str | None = None
    # Bytes of each model file in the page cache just before launch (after a
    # --cold drop); None per file when fincore cannot tell
    page_cache_before: dict[str, int | None] = field(default_factory=dict)

    @property
    def clamped(self) -> bool:
        """The server granted less context than asked. Rounding up (llama.cpp pads
        n_ctx to a multiple of 256) gives at least what was asked, so it is not a clamp."""
        target = self.target_ctx
        return target is not None and self.granted_ctx is not None and self.granted_ctx < target

    @property
    def target_ctx(self) -> int | None:
        """Context each slot should get: ctx_size / slots for a split KV cache,
        kv_unified_per_slot (else ctx_size) for a unified one. One slot: ctx_size."""
        if self.requested_ctx is None:
            return None
        if self.settings.get("kv_unified") is True:
            per = self.settings.get("kv_unified_per_slot")
            return per if isinstance(per, int) and per > 0 else self.requested_ctx
        return self.requested_ctx // (self.slots or explicit_parallel(self.settings) or 1)

    @property
    def fit_skipped(self) -> bool:
        """--fit switched itself off because the arm pins what it would size
        ("... already set by user ..., abort"). Intended in ctx/moe sweeps, not a failure."""
        return (self.facts.fit_failure is not None
                and FIT_SKIPPED_MARK in self.facts.fit_failure
                and any(k in self.settings for k in FIT_BLOCKING_KEYS))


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
    fill_text: str | None = None        # what to fill with: a filler's text (core/filler.py)
    fill_anchors: tuple[EditAnchor, ...] = ()  # code filler: ask the edit task instead
    thinking: str | None = None         # off | on | both; None sends no template kwargs
    # Host verdicts: resident memory above host_budget_gib is `ram-over`; a
    # measured request reading more than stream_gib from storage while the
    # weight files (weight_files: main GGUF, model_draft; not shards) are not
    # fully cached is `streaming`.
    host_budget_gib: float | None = None
    stream_gib: float = 3.0
    allow_streaming: bool = False       # find: a `streaming` arm may win
    # Model file, shards, model_draft: dropped from the page cache before every
    # launch with `cold`; their cached bytes are recorded before every launch.
    page_files: tuple[Path, ...] = ()
    weight_files: tuple[Path, ...] = ()
    cold: bool = False

    @property
    def page_cache(self) -> str:
        return "cold" if self.cold else "warm"


def _measure_speed(env: SweepEnv, port: int, opts: SweepOptions, result: ArmResult,
                   thinking: bool | None = None) -> None:
    prompt = filler_prompt(opts.prompt_tokens)
    content = (prompt + "\n\n" + CODE_PROMPT) if prompt else CODE_PROMPT
    n = result.slots or 1
    if n > 1:
        _measure_concurrent_speed(env, port, opts, result, content, n, thinking)
        return
    payload = with_thinking({
        "model": "local",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": opts.max_tokens,
        "temperature": 0,
    }, thinking)
    try:
        resp = env.http(f"http://127.0.0.1:{port}/v1/chat/completions", payload,
                        opts.load_timeout_s)
    except REQUEST_ERRORS as exc:
        result.error = f"request failed: {exc}"
        return
    result.reasoning_chars = reasoning_chars(resp)
    t = parse_timings(resp)
    if t is None:
        return
    result.prompt_n = t.prompt_n
    result.prompt_tps = t.prompt_per_second
    result.gen_tps = t.predicted_per_second
    result.draft = t.draft


def _measure_concurrent_speed(env: SweepEnv, port: int, opts: SweepOptions,
                              result: ArmResult, content: str, n: int,
                              thinking: bool | None = None) -> None:
    """N requests at once, equal length (ignore_eos), distinct first lines. The row's
    tg is the decode rate, pp the mean per-request prefill, draft the summed counts."""
    payloads = [with_thinking(
        {"model": "local",
         "messages": [{"role": "user", "content": agent_line(i, n) + "\n\n" + content}],
         "max_tokens": opts.max_tokens, "temperature": 0, "ignore_eos": True}, thinking)
        for i in range(n)]
    try:
        rep = run_concurrent(env, port, payloads, opts.load_timeout_s)
    except ConcurrentError as exc:
        result.error = str(exc)
        return
    result.concurrent = rep
    result.prompt_tps = rep.pp_mean
    result.gen_tps = rep.decode_tps
    result.draft = rep.draft
    result.reasoning_chars = rep.reasoning_chars


FILL_SAFETY_TOKENS = 96  # chat template + question; keeps the prompt below the context
FILL_QUESTION = "In one sentence: what happens in the last paragraph above?"
# Code fill: the request names a function that starts at least this far before the
# end of the code, so the whole function is likely in context.
EDIT_MIN_CHARS_BEFORE_END = 6000
EDIT_EXTRA_TOKENS = 64   # the edit request is longer than FILL_QUESTION
EDIT_QUESTION = ("Return the complete `{line}` definition from above unchanged except: "
                 "rename its first local variable to a more descriptive name everywhere "
                 "it is used. Output only code.")


def pick_anchor(anchors: Sequence[EditAnchor], prefix_chars: int) -> EditAnchor | None:
    """The last anchor starting at least EDIT_MIN_CHARS_BEFORE_END before the end."""
    ok = [a for a in anchors if a.offset <= prefix_chars - EDIT_MIN_CHARS_BEFORE_END]
    return max(ok, key=lambda a: a.offset) if ok else None


def min_fill_pct(env: SweepEnv, port: int, opts: SweepOptions, ctx: int, anchor: EditAnchor,
                 prefix: str, target: int) -> int:
    """Smallest --fill whose prefix holds `anchor` plus EDIT_MIN_CHARS_BEFORE_END: tokens of
    that much filler (server's count, else the prefix's ratio) plus the fill's reserve, and
    3% for text_prefix's undershoot."""
    need_chars = anchor.offset + EDIT_MIN_CHARS_BEFORE_END
    text = opts.fill_text or ""
    n = count_tokens(env.http, port, text[:need_chars])
    if n is None:
        n = math.ceil(need_chars * target / max(len(prefix), 1))
    reserve = opts.max_tokens + FILL_SAFETY_TOKENS + EDIT_EXTRA_TOKENS
    return math.ceil((n + reserve) / 0.97 * 100 / ctx)


def _fill_content(env: SweepEnv, port: int, opts: SweepOptions,
                  result: ArmResult) -> str | None:
    """The fill prompt (filler prefix + question or edit request), or None with
    result.fill_error set. Code: records the named function and its distance."""
    ctx = result.granted_ctx or result.target_ctx  # per slot
    if not ctx or not opts.fill_pct:
        return None
    code = bool(opts.fill_anchors)
    target = (int(ctx * opts.fill_pct / 100) - opts.max_tokens - FILL_SAFETY_TOKENS
              - (EDIT_EXTRA_TOKENS if code else 0))
    if target <= 0:
        result.fill_error = "context too small to fill"
        return None
    if not opts.fill_text:
        result.fill_error = "no filler text (load it with core/filler.py)"
        return None
    prefix = text_prefix(env.http, port, opts.fill_text, target)
    if not code:
        return prefix + "\n\n" + FILL_QUESTION
    anchor = pick_anchor(opts.fill_anchors, len(prefix))
    if anchor is None:
        first = min(opts.fill_anchors, key=lambda a: a.offset)
        pct = min_fill_pct(env, port, opts, ctx, first, prefix, target)
        result.fill_error = (f"fill too small for the code edit task: the first function "
                             f"({first.source}) needs --fill {pct} or more")
        return None
    text = prefix + "\n\n" + EDIT_QUESTION.format(line=anchor.line)
    result.fill_edit_source, result.fill_edit_function = anchor.source, anchor.line
    result.fill_edit_distance_tokens = count_tokens(env.http, port, text[anchor.offset:])
    return text


def _send_fill(env: SweepEnv, info: ServerInfo, port: int, opts: SweepOptions,
               result: ArmResult, text: str, thinking: bool | None = None) -> None:
    n = result.slots or 1
    if n > 1:
        _measure_concurrent_fill(env, info, port, opts, result, text, n, thinking)
        return
    payload = with_thinking({"model": "local", "messages": [{"role": "user", "content": text}],
                             "max_tokens": opts.max_tokens, "temperature": 0}, thinking)
    try:
        resp = env.http(f"http://127.0.0.1:{port}/v1/chat/completions", payload,
                        opts.fill_timeout_s)
    except REQUEST_ERRORS as exc:
        result.fill_error = f"fill request failed: {exc}"
        return
    result.fill_reasoning_chars = reasoning_chars(resp)
    t = parse_timings(resp)
    if t is not None:
        result.fill_tokens = t.prompt_n
        result.fill_pp_tps = t.prompt_per_second
        result.fill_tg_tps = t.predicted_per_second
        result.fill_draft = t.draft
    _read_fill_memory(env, info, result)


def _read_fill_memory(env: SweepEnv, info: ServerInfo, result: ArmResult) -> None:
    snap = env.vram(info)
    if snap is not None:
        result.fill_vram_gib = snap.by_field.get("drm-memory-vram", 0) / GIB_KIB
        result.fill_gtt_gib = snap.by_field.get("drm-memory-gtt", 0) / GIB_KIB


def _measure_concurrent_fill(env: SweepEnv, info: ServerInfo, port: int, opts: SweepOptions,
                             result: ArmResult, text: str, n: int,
                             thinking: bool | None = None) -> None:
    """Fill every slot at once (each agent deep in its context); memory after the last."""
    payloads = [with_thinking(
        {"model": "local",
         "messages": [{"role": "user", "content": agent_line(i, n) + "\n\n" + text}],
         "max_tokens": opts.max_tokens, "temperature": 0, "ignore_eos": True}, thinking)
        for i in range(n)]
    try:
        rep = run_concurrent(env, port, payloads, opts.fill_timeout_s)
    except ConcurrentError as exc:
        result.fill_error = f"fill: {exc}"
        return
    result.fill_concurrent = rep
    result.fill_pp_tps = rep.pp_mean
    result.fill_tg_tps = rep.decode_tps
    result.fill_tokens = rep.prompt_n_min
    result.fill_draft = rep.draft
    result.fill_reasoning_chars = rep.reasoning_chars
    _read_fill_memory(env, info, result)


def _larger(a: RequestReads | None, b: RequestReads) -> RequestReads:
    return b if a is None or b.read_bytes > a.read_bytes else a


def _measure_modes(env: SweepEnv, info: ServerInfo, port: int, opts: SweepOptions,
                   result: ArmResult, monitor: HostMonitor | None = None) -> None:
    """Speed sample, then fill, once per thinking mode on the loaded server: with
    `both`, speed off, speed on, fill off, fill on. The fill prompt is built once.
    With a host monitor, each request's storage reads are a delta of their own
    (a concurrent batch: divided by its N); the largest per kind is kept."""
    host = result.host
    n = result.slots or 1
    modes = thinking_modes(opts.thinking)
    runs = ([ThinkingRun("on" if m else "off") for m in modes]
            if opts.thinking is not None else [])
    result.thinking, result.thinking_runs = opts.thinking, runs
    if opts.generate:
        for i, mode in enumerate(modes):
            _clear_fields(result, SPEED_FIELDS)
            if monitor is not None:
                monitor.mark()
            _measure_speed(env, port, opts, result, mode)
            if monitor is not None and host is not None:
                host.speed = _larger(host.speed, monitor.since_mark(n))
            if runs:
                _copy_fields(result, runs[i], SPEED_FIELDS)
            if result.error is not None:
                return
    if opts.fill_pct:
        text = _fill_content(env, port, opts, result)
        for i, mode in enumerate(modes):
            if text is not None:
                _clear_fields(result, FILL_FIELDS)
                if monitor is not None:
                    monitor.mark()
                _send_fill(env, info, port, opts, result, text, mode)
                if monitor is not None and host is not None:
                    host.fill = _larger(host.fill, monitor.since_mark(n))
            if runs:
                _copy_fields(result, runs[i], FILL_FIELDS)
    if len(runs) > 1:  # the row shows the first mode; the fill's peak memory counts
        _copy_fields(runs[0], result, SPEED_FIELDS + FILL_FIELDS)
        result.fill_vram_gib = max((r.fill_vram_gib for r in runs
                                    if r.fill_vram_gib is not None), default=None)
        result.fill_gtt_gib = max((r.fill_gtt_gib for r in runs
                                   if r.fill_gtt_gib is not None), default=None)


def explicit_parallel(settings: dict[str, Any]) -> int | None:
    """The settings' `parallel` when it names a slot count; None for unset or auto (≤ 0)."""
    n = settings.get("parallel")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None


def apply_arm(base: dict[str, Any], arm: Arm) -> dict[str, Any]:
    settings = {k: v for k, v in base.items() if k not in arm.drop}
    settings.update(arm.overrides)
    return settings


def prepare_page_cache(env: SweepEnv, files: Sequence[Path],
                       cold: bool) -> dict[str, int | None]:
    """Before a launch: drop `files` from the page cache when `cold` (raises
    OSError when a file cannot be opened), then their cached bytes per file."""
    if not files:
        return {}
    if cold:
        env.drop_cache(files)
    return env.cached(files)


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
    try:
        result.page_cache_before = prepare_page_cache(env, opts.page_files, opts.cold)
    except OSError as exc:
        result.error = f"page-cache drop failed: {exc}"
        result.verdict = "fail"
        return result
    t0 = env.clock()
    try:
        info = (env.launch(settings) if arm.ram_cap_gib is None
                else env.launch(settings, ram_cap_gib=arm.ram_cap_gib))
    except Exception as exc:  # launch command itself failed
        result.error = f"launch failed: {exc}"
        result.verdict = "fail"
        return result
    monitor: HostMonitor | None = None
    try:
        try:
            monitor = env.host(info)
            monitor.weights = weights_probe(opts.weight_files, env.cached)
            result.host = HostEvidence()
        except HostAbsent as exc:
            result.host_absent = str(exc)
        while True:
            state = env.health(port)
            if state == ServerState.READY:
                break
            if not env.alive(info):
                log = env.logs(info)
                result.facts = parse_load_log(log)
                result.error = "server exited during load:\n" + log_tail(log)
                result.verdict = "fail"
                return result
            if env.clock() - t0 > opts.load_timeout_s:
                result.error = f"not ready after {opts.load_timeout_s:.0f}s"
                result.verdict = "fail"
                return result
            env.sleep(opts.poll_s)
        result.load_s = env.clock() - t0
        if monitor is not None and result.host is not None:
            # a fresh process: its totals so far are the load's reads
            result.host.load = request_reads(monitor.counters())
        result.granted_ctx = granted_ctx(env.http, port)
        result.slots = server_slots(env.http, port) or explicit_parallel(settings)
        result.facts = parse_load_log(env.logs(info))
        if monitor is not None:
            monitor.weights_needed = weights_needed_bytes(result.facts, opts.page_files,
                                                          opts.weight_files)
        asked = explicit_parallel(settings)
        if asked is not None and result.slots is not None and result.slots != asked:
            result.error = (f"server runs {result.slots} slots, settings ask for "
                            f"parallel = {asked}")
            return result
        snap = env.vram(info)
        if snap is not None:
            result.vram_gib = snap.by_field.get("drm-memory-vram", 0) / GIB_KIB
            result.gtt_gib = snap.by_field.get("drm-memory-gtt", 0) / GIB_KIB
        gpu = env.gpu_mem()
        if gpu is not None:
            result.gpu_free_gib = gpu.vram_free_gib
        _measure_modes(env, info, port, opts, result, monitor)
        result.ok = result.error is None
        return result
    finally:
        if monitor is not None and result.host is not None:
            finish_host(monitor, result.host)
            if result.host.oom_kill > 0:
                _killed_by_cap(result, arm.ram_cap_gib)
        env.stop(info)


def _killed_by_cap(result: ArmResult, cap_gib: float | None) -> None:
    """An OOM kill in the scope fails the arm whatever else happened."""
    cap = f"the {cap_gib:g} GiB RAM cap" if cap_gib is not None else "its memory limit"
    msg = f"killed by {cap} (oom_kill {result.host.oom_kill if result.host else '?'})"
    result.ok = False
    result.error = msg + (f"\n{result.error}" if result.error else "")
    result.verdict = "fail"


def finish_host(monitor: HostMonitor, host: HostEvidence) -> None:
    """Run totals into `host`, keeping the request deltas already recorded.
    Read before the server stops: systemd removes the scope when it exits."""
    final = monitor.final()
    for name in ("memory_peak", "resident_gib", "file_gib", "majflt", "read_bytes",
                 "refault_file_pages", "oom_kill", "memory_max"):
        setattr(host, name, getattr(final, name))


def classify(result: ArmResult, opts: SweepOptions, gtt_floor: float | None) -> str:
    if not result.ok:
        return "fail"
    if result.facts.fit_failure and not result.fit_skipped:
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
    host = host_verdict(result, opts)
    if host is not None:
        return host
    if result.gpu_free_gib is not None and result.gpu_free_gib < opts.min_free_gib:
        return "tight"
    return "ok"


def host_verdict(result: ArmResult, opts: SweepOptions) -> str | None:
    """`ram-over` or `streaming`, or None. Arms without host evidence get neither;
    load-time reads never count toward `streaming`."""
    h = result.host
    if h is None:
        return None
    if (opts.host_budget_gib is not None and h.resident_gib is not None
            and h.resident_gib > opts.host_budget_gib):
        return "ram-over"
    if h.streaming_request(opts.stream_gib * GIB) is not None:
        return "streaming"
    return None


def classify_all(results: Sequence[ArmResult], opts: SweepOptions) -> None:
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
        classify_all(results, opts)
        on_result(r)
        if stop_when(r):
            break
    classify_all(results, opts)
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


# ── slot sweep ────────────────────────────────────────────────────────────────

LAYOUTS: tuple[str, ...] = ("split", "unified")


def layout_keys(layout: str) -> dict[str, Any]:
    """Explicit KV layout flags: split → --no-kv-unified, unified → --kv-unified. Neither
    relies on llama-server's default (unified only when --parallel is auto)."""
    if layout == "split":
        return {"kv_unified": False, "no_kv_unified": True}
    if layout == "unified":
        return {"kv_unified": True, "no_kv_unified": False}
    raise ValueError(f"unknown KV layout {layout!r} (expected one of {', '.join(LAYOUTS)})")


def slot_overrides(slots: int, slot_ctx: int, layout: str) -> dict[str, Any]:
    """Settings for `slots` slots with `slot_ctx` tokens each: the total ctx_size is
    slots × slot_ctx in both layouts, so they hold the same KV."""
    return {"parallel": slots, "ctx_size": slots * slot_ctx, **layout_keys(layout)}


def slot_arms(slots: Sequence[int], slot_ctx: int, layouts: Sequence[str]) -> list[Arm]:
    """One arm per slot count and layout, ascending slot count, split before unified."""
    order = sorted(set(layouts), key=LAYOUTS.index)
    return [Arm(f"{n} {lay}", slot_overrides(n, slot_ctx, lay))
            for n in sorted(set(slots)) for lay in order]


# ── moe sweep ─────────────────────────────────────────────────────────────────

def moe_arms(values: Sequence[int], ctx_size: int | None, floor: bool,
             slots: dict[str, Any] | None = None) -> list[Arm]:
    """`slots`: slot_overrides(...) to measure every arm with N parallel slots; it
    carries the total ctx_size, so `ctx_size` is ignored then."""
    extra = dict(slots) if slots else ({"ctx_size": ctx_size} if ctx_size else {})
    arms: list[Arm] = []
    if floor:
        arms.append(Arm("cpu-moe", {**extra, "cpu_moe": True}, drop=("n_cpu_moe",)))
    arms += [Arm(str(n), {**extra, "n_cpu_moe": n}, drop=("cpu_moe",))
             for n in sorted(values, reverse=True)]
    return arms


def slot_settings_lines(settings: dict[str, Any]) -> list[str]:
    """The slot keys worth persisting: parallel, the layout flag that is on, ctx_size."""
    lines = []
    for key in ("parallel", "kv_unified", "no_kv_unified", "ctx_size"):
        v = settings.get(key)
        if v is True:
            lines.append(f"{key} = true")
        elif isinstance(v, int) and not isinstance(v, bool):
            lines.append(f"{key} = {v}")
    return lines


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


def arm_dicts(results: Sequence[ArmResult]) -> list[dict[str, Any]]:
    """Arms as stored: the dataclass fields plus the derived `clamped` and
    `target_ctx` (properties, which asdict leaves out)."""
    rows = []
    for r in results:
        d = asdict(r)
        d["clamped"] = r.clamped
        d["target_ctx"] = r.target_ctx
        rows.append(d)
    return rows


def results_to_json(results: Sequence[ArmResult], extra: dict[str, Any] | None = None) -> str:
    return json.dumps({**(extra or {}), "arms": arm_dicts(results)}, indent=2, default=str)
