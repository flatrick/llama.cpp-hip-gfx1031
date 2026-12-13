"""Bench server engine: prefill and generation speed at depth, through llama-server.

llama-bench has no speculative decoding, so it under-reports MTP models. This
engine launches `llama-server` once per settings variant (MTP included,
`parallel = 1`), and for each depth `d`, ascending:

  warm     send filler tokens T[0:d] with n_predict 1, so d tokens are cached;
  measure  send T[0:d+N] with n_predict M and ignore_eos: `pp<N> @ d` from
           `timings.prompt_per_second`, `tg<M> @ d` from `predicted_per_second`,
           MTP acceptance from the draft counts, cache reuse from `cache_n`;
  snapshot the server's VRAM/GTT.

Prompts are append-only token arrays on `/completion`, so each depth reuses the
previous one's cache: the run pays about the deepest prefill once, not the sum.

A row is valid only if the cache hit: `prompt_n > N` or `cache_n < d` means the
server reprocessed the prefix, so pp is not `pp<N> @ d`. Such a row is marked
`cache miss` and has no pp; its tg still holds.

Repetitions: each one is preceded by its own warm request (at depth 0: sent
without the prompt cache), so every repetition processes N new tokens again.
An identical repeat would hit the cache almost completely and its pp would
time only a handful of tokens.

Fillers: the books (default) are tokenized as one text. The code filler is
tokenized one source at a time and the token arrays are concatenated, so every
token belongs to exactly one source; each row records the source and language
of its last prompt token (position `d + N - 1`), since depth moves the cut
point from one file to the next.
"""
from __future__ import annotations

import bisect
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llamactl.core import sweep as sw
from llamactl.core.filler import AnyFiller, CodeFiller, take
from llamactl.core.hostmem import (
    GIB,
    HostAbsent,
    HostEvidence,
    HostMonitor,
    request_reads,
    weights_probe,
)
from llamactl.core.lifecycle import ServerInfo, ServerState, log_tail
from llamactl.core.serverapi import (
    REQUEST_ERRORS,
    Timings,
    granted_ctx,
    parse_timings,
    tokenize,
)

N_PROMPT = 512
N_GEN = 128
FIRST_DEPTH = 16384
CAP_FRACTION = 0.8
SAMPLERS = ("greedy", "config")
DEFAULT_REPS = {"greedy": 1, "config": 3}


def default_depths(granted_ctx: int, n_prompt: int = N_PROMPT, n_gen: int = N_GEN) -> list[int]:
    """0, then 16384 doubling while below the cap, then the cap,
    where cap = int(0.8 × granted) − N − M."""
    cap = int(CAP_FRACTION * granted_ctx) - n_prompt - n_gen
    if cap <= 0:
        return [0]
    depths = [0]
    d = FIRST_DEPTH
    while d < cap:
        depths.append(d)
        d *= 2
    depths.append(cap)
    return depths


def prefill_tokens(depths: Sequence[int], n_prompt: int, reps: int) -> int:
    """Prompt tokens the run processes: the deepest depth once (warm requests
    append), plus N per measure request."""
    return (max(depths) if depths else 0) + n_prompt * len(depths) * reps


def depth_plan(depths: Sequence[int], n_prompt: int, n_gen: int, reps: int) -> str:
    return (f"depths {', '.join(map(str, depths))} · pp{n_prompt} / tg{n_gen} at each · "
            f"{reps} rep{'s' if reps != 1 else ''} · about "
            f"{prefill_tokens(depths, n_prompt, reps)} prompt tokens to prefill")


# ── variants ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Variant:
    label: str
    overrides: dict[str, Any] = field(default_factory=dict)
    drop: tuple[str, ...] = ()
    draft: int | None = None    # --draft value: spec_draft_n_max, 0 = no speculative decoding


def draft_keys(n: int) -> tuple[dict[str, Any], tuple[str, ...]]:
    """(overrides, dropped keys) for one --draft value. 0 turns speculative decoding
    off (`spec_type = none`) rather than setting `spec_draft_n_max = 0`, whose
    behaviour is not documented."""
    if n == 0:
        return {"spec_type": "none"}, ("spec_draft_n_max",)
    return {"spec_draft_n_max": n}, ()


def variants(n_cpu_moe: Sequence[int] | None = None,
             caches: Sequence[str] | None = None,
             drafts: Sequence[int] | None = None) -> list[Variant]:
    """One launch per value (every combination when several are given), like
    llama-bench's comma lists. None given: one variant with the settings as is."""
    moes: list[int | None] = list(n_cpu_moe) if n_cpu_moe else [None]
    kvs: list[str | None] = list(caches) if caches else [None]
    dns: list[int | None] = list(drafts) if drafts else [None]
    out: list[Variant] = []
    for n in moes:
        for kv in kvs:
            for dn in dns:
                ov: dict[str, Any] = {}
                drop: tuple[str, ...] = ()
                parts = []
                if n is not None:
                    ov["n_cpu_moe"] = n
                    drop += ("cpu_moe",)
                    parts.append(f"n_cpu_moe={n}")
                if kv is not None:
                    ov["cache_type_k"] = ov["cache_type_v"] = kv
                    parts.append(f"kv={kv}")
                if dn is not None:
                    dov, ddrop = draft_keys(dn)
                    ov.update(dov)
                    drop += ddrop
                    parts.append(f"draft={dn}")
                out.append(Variant(" ".join(parts) or "settings", ov, drop, dn))
    return out


def variant_settings(base: dict[str, Any], v: Variant) -> dict[str, Any]:
    s = {k: val for k, val in base.items() if k not in v.drop}
    s.update(v.overrides)
    s["parallel"] = 1  # one slot owns the prompt cache
    return s


# ── results ───────────────────────────────────────────────────────────────────

@dataclass
class ServerBenchOptions:
    n_prompt: int = N_PROMPT
    n_gen: int = N_GEN
    depths: list[int] | None = None      # None: default_depths(granted ctx)
    samplers: str = "greedy"             # greedy: temperature 0 · config: server's samplers
    reps: int | None = None              # None: DEFAULT_REPS[samplers]
    load_timeout_s: float = 900.0
    poll_s: float = 1.0
    request_timeout_s: float = 3600.0
    stream_gib: float = 3.0              # a measure request reading more is `streaming`
    page_files: tuple[Path, ...] = ()    # model, shards, draft: cached bytes before launch
    weight_files: tuple[Path, ...] = ()  # main GGUF, draft (not shards): the streaming rule
    cold: bool = False                   # drop page_files from the page cache before launch

    @property
    def page_cache(self) -> str:
        return "cold" if self.cold else "warm"

    @property
    def effective_reps(self) -> int:
        return self.reps if self.reps is not None else DEFAULT_REPS[self.samplers]


@dataclass
class DepthRow:
    variant: str
    depth: int
    n_prompt: int
    n_gen: int
    n_cpu_moe: int | None = None
    type_k: str = ""
    type_v: str = ""
    reps: int = 0                    # measure requests that returned timings
    prompt_n: int | None = None      # first measure request
    cache_n: int | None = None       # first measure request
    pp_tps: float | None = None      # None on a cache miss
    pp_stddev: float | None = None
    tg_tps: float | None = None
    tg_stddev: float | None = None
    draft_n: int | None = None       # summed over repetitions
    draft_n_accepted: int | None = None
    vram_gib: float | None = None    # this server, after the measure request
    gtt_gib: float | None = None
    cache_miss: bool = False
    filler_wrapped: bool = False
    error: str | None = None
    rep_prompt_n: list[int | None] = field(default_factory=list)  # every repetition
    rep_cache_n: list[int | None] = field(default_factory=list)
    source: str | None = None        # code filler: source of the last prompt token
    language: str | None = None
    draft_max: int | None = None     # --draft value of the variant (0 = no MTP)
    # host evidence (scoped native launch): resident RAM after the measure request,
    # and the most bytes one measure request read from storage
    resident_gib: float | None = None
    read_bytes: int | None = None
    streaming: bool = False

    @property
    def acceptance(self) -> float | None:
        if not self.draft_n or self.draft_n_accepted is None:
            return None
        return self.draft_n_accepted / self.draft_n

    @property
    def draft(self) -> str | None:
        return f"{self.draft_n_accepted}/{self.draft_n}" if self.draft_n else None

    @property
    def flags(self) -> list[str]:
        out = []
        if self.cache_miss:
            out.append("cache miss")
        if self.filler_wrapped:
            out.append("filler_wrapped")
        if self.streaming:
            out.append("streaming")
        if self.error:
            out.append("error")
        return out


@dataclass
class VariantResult:
    label: str
    settings: dict[str, Any]
    granted_ctx: int | None = None
    depths: list[int] = field(default_factory=list)
    load_s: float | None = None
    rows: list[DepthRow] = field(default_factory=list)
    error: str | None = None
    host: HostEvidence | None = None     # the launch's cgroup evidence, or
    host_absent: str | None = None       # why there is none
    page_cache_before: dict[str, int | None] = field(default_factory=dict)


@dataclass
class ServerBenchResult:
    variants: list[VariantResult] = field(default_factory=list)
    interrupted: bool = False
    filler_sha256: str = ""
    filler_mismatches: tuple[int | str, ...] = ()  # eBook ids or code source names
    filler_tokens: int | None = None     # tokens of the whole filler (this model's tokenizer)
    filler_kind: str = "books"

    @property
    def rows(self) -> list[DepthRow]:
        return [r for v in self.variants for r in v.rows]


# ── the loop ──────────────────────────────────────────────────────────────────

def filler_tokens(env: sw.SweepEnv, port: int, text: str) -> list[int] | None:
    """Token ids of the whole filler, or None when /tokenize fails. Done once per
    run (about 0.5 s for the 2.6 MB filler on b13022): every result then records
    the filler's token count, and every depth's prompt is a prefix of the same
    ids whatever depths the run uses."""
    return tokenize(env.http, port, text, timeout=600)


def filler_token_parts(env: sw.SweepEnv, port: int,
                       filler: AnyFiller) -> tuple[list[int], list[int]] | None:
    """(token ids, cumulative end of each part). Books: one part, the whole text.
    Code: each source tokenized on its own and concatenated (it can differ from
    tokenizing the joined text at the joins; the server gets token arrays, so
    that does not matter). None when /tokenize fails or returns nothing."""
    texts = [p.text for p in filler.parts] if isinstance(filler, CodeFiller) else [filler.text]
    tokens: list[int] = []
    ends: list[int] = []
    for text in texts:
        toks = filler_tokens(env, port, text)
        if not toks:
            return None
        tokens.extend(toks)
        ends.append(len(tokens))
    return tokens, ends


def part_at(ends: Sequence[int], pos: int) -> int:
    """Index of the part holding token `pos` (wrapped like `take` past the end)."""
    return bisect.bisect_right(ends, pos % ends[-1])


def _wait_ready(env: sw.SweepEnv, info: ServerInfo, port: int, t0: float,
                opts: ServerBenchOptions) -> str | None:
    """None once the server is READY, else why it isn't."""
    while True:
        if env.health(port) == ServerState.READY:
            return None
        if not env.alive(info):
            return "server exited during load:\n" + log_tail(env.logs(info))
        if env.clock() - t0 > opts.load_timeout_s:
            return f"not ready after {opts.load_timeout_s:.0f}s"
        env.sleep(opts.poll_s)


def _complete(env: sw.SweepEnv, port: int, prompt: list[int], n_predict: int,
              opts: ServerBenchOptions, *, cache: bool = True) -> Timings | None:
    payload: dict[str, Any] = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": cache}
    if n_predict > 1:
        payload["ignore_eos"] = True
    if opts.samplers == "greedy":
        payload["temperature"] = 0
    return parse_timings(env.http(f"http://127.0.0.1:{port}/completion", payload,
                                  opts.request_timeout_s))


def _mean_sd(xs: list[float]) -> tuple[float | None, float | None]:
    if not xs:
        return None, None
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def measure_depth(env: sw.SweepEnv, info: ServerInfo, port: int, opts: ServerBenchOptions,
                  tokens: Sequence[int], depth: int, row: DepthRow,
                  monitor: HostMonitor | None = None) -> None:
    """Warm + measure `reps` times at `depth`, then snapshot VRAM/GTT. Request
    failures land in row.error. With a host monitor, each measure request's
    storage reads are a delta of their own (the warm-up request is excluded);
    the row keeps the largest."""
    n = opts.n_prompt
    prompt, row.filler_wrapped = take(tokens, depth + n)
    pps: list[float] = []
    tgs: list[float] = []
    dn = da = 0
    try:
        for rep in range(opts.effective_reps):
            if depth > 0:
                _complete(env, port, prompt[:depth], 1, opts)
            # depth 0 holds nothing worth caching; a repeat must not reuse the last prompt
            if monitor is not None:
                monitor.mark()
            t = _complete(env, port, prompt, opts.n_gen, opts, cache=depth > 0 or rep == 0)
            if monitor is not None:
                got = monitor.since_mark()
                row.read_bytes = max(got.read_bytes, row.read_bytes or 0)
                row.streaming = row.streaming or got.streams(opts.stream_gib * GIB)
            if t is None:
                row.error = "response has no timings"
                break
            row.reps += 1
            row.rep_prompt_n.append(t.prompt_n)
            row.rep_cache_n.append(t.cache_n)
            if rep == 0:
                row.prompt_n, row.cache_n = t.prompt_n, t.cache_n
            miss = ((t.prompt_n is not None and t.prompt_n > n)
                    or (depth > 0 and t.cache_n is not None and t.cache_n < depth))
            row.cache_miss = row.cache_miss or miss
            if (not miss and t.prompt_per_second is not None
                    and (t.prompt_n is None or t.prompt_n == n)):
                pps.append(t.prompt_per_second)
            if t.predicted_per_second is not None:
                tgs.append(t.predicted_per_second)
            if t.draft_n:
                dn += t.draft_n
                da += t.draft_n_accepted or 0
    except REQUEST_ERRORS as exc:
        row.error = f"request failed: {exc}"
    if not row.cache_miss:
        row.pp_tps, row.pp_stddev = _mean_sd(pps)
    row.tg_tps, row.tg_stddev = _mean_sd(tgs)
    if dn:
        row.draft_n, row.draft_n_accepted = dn, da
    snap = env.vram(info)
    if snap is not None:
        row.vram_gib = snap.by_field.get("drm-memory-vram", 0) / sw.GIB_KIB
        row.gtt_gib = snap.by_field.get("drm-memory-gtt", 0) / sw.GIB_KIB
    if monitor is not None:
        row.resident_gib = monitor.resident_gib_now()


def _tag(row_settings: dict[str, Any]) -> dict[str, Any]:
    ncmoe = row_settings.get("n_cpu_moe")
    return {"n_cpu_moe": ncmoe if isinstance(ncmoe, int) else None,
            "type_k": str(row_settings.get("cache_type_k", "f16")),
            "type_v": str(row_settings.get("cache_type_v", "f16"))}


def run_variant(env: sw.SweepEnv, base: dict[str, Any], variant: Variant, port: int,
                opts: ServerBenchOptions, filler: AnyFiller, result: ServerBenchResult,
                token_cache: dict[str, Any], *, log: Callable[[str], None],
                on_row: Callable[[DepthRow], None]) -> VariantResult:
    """One launch: wait, read the granted context, measure every depth, always stop.
    Rows are appended as they finish, so an interrupt keeps what was measured."""
    settings = variant_settings(base, variant)
    vr = VariantResult(variant.label, settings)
    result.variants.append(vr)
    try:
        vr.page_cache_before = sw.prepare_page_cache(env, opts.page_files, opts.cold)
    except OSError as exc:
        vr.error = f"page-cache drop failed: {exc}"
        return vr
    t0 = env.clock()
    try:
        info = env.launch(settings)
    except Exception as exc:  # launch command itself failed
        vr.error = f"launch failed: {exc}"
        return vr
    monitor: HostMonitor | None = None
    try:
        try:
            monitor = env.host(info)
            monitor.weights = weights_probe(opts.weight_files, env.cached)
            vr.host = HostEvidence()
        except HostAbsent as exc:
            vr.host_absent = str(exc)
        err = _wait_ready(env, info, port, t0, opts)
        if err:
            vr.error = err
            return vr
        vr.load_s = env.clock() - t0
        if monitor is not None and vr.host is not None:
            vr.host.load = request_reads(monitor.counters())
            monitor.weights_needed = sw.weights_needed_bytes(
                sw.parse_load_log(env.logs(info)), opts.page_files, opts.weight_files)
        vr.granted_ctx = granted_ctx(env.http, port)
        if opts.depths:
            depths = sorted(set(opts.depths))
        elif vr.granted_ctx:
            depths = default_depths(vr.granted_ctx, opts.n_prompt, opts.n_gen)
        else:
            vr.error = "granted context unknown (/props); pass --depths"
            return vr
        vr.depths = depths
        log(f"[{variant.label}] granted ctx {vr.granted_ctx or '?'} · "
            + depth_plan(depths, opts.n_prompt, opts.n_gen, opts.effective_reps))
        if "tokens" not in token_cache:  # once per run: the tokenizer is the model's
            got = filler_token_parts(env, port, filler)
            if got is None:
                vr.error = "could not tokenize the filler (/tokenize failed or empty)"
                return vr
            token_cache["tokens"], token_cache["ends"] = got
            result.filler_tokens = len(got[0])
            log(f"[{variant.label}] {filler.kind} filler: {len(got[0])} tokens "
                f"(sha256 {filler.sha256[:16]}…)")
        tokens: list[int] = token_cache["tokens"]
        ends: list[int] = token_cache["ends"]
        tag = _tag(settings)
        for depth in depths:
            row = DepthRow(variant.label, depth, opts.n_prompt, opts.n_gen, **tag,
                           draft_max=variant.draft)
            if vr.granted_ctx and depth + opts.n_prompt + opts.n_gen > vr.granted_ctx:
                row.error = (f"depth + {opts.n_prompt} + {opts.n_gen} exceeds the granted "
                             f"context {vr.granted_ctx}")
                vr.rows.append(row)
                on_row(row)
                continue
            measure_depth(env, info, port, opts, tokens, depth, row, monitor)
            if isinstance(filler, CodeFiller):
                part = filler.parts[part_at(ends, depth + opts.n_prompt - 1)]
                row.source, row.language = part.name, part.language
            vr.rows.append(row)
            on_row(row)
            if depth == 0 and row.pp_tps and len(depths) > 1:
                rest = prefill_tokens(depths[1:], opts.n_prompt, opts.effective_reps)
                log(f"[{variant.label}] estimated prefill for the deeper depths: at least "
                    f"{rest / row.pp_tps / 60:.1f} min (at depth-0 speed; deeper is slower)")
            if row.error and row.error.startswith("request failed"):
                vr.error = row.error  # the server is likely gone; skip the deeper depths
                break
        return vr
    finally:
        if monitor is not None and vr.host is not None:
            sw.finish_host(monitor, vr.host)
        env.stop(info)


def run_server_bench(env: sw.SweepEnv, base: dict[str, Any], variant_list: Sequence[Variant],
                     port: int, opts: ServerBenchOptions, filler: AnyFiller, *,
                     log: Callable[[str], None] = print,
                     on_row: Callable[[DepthRow], None] = lambda r: None) -> ServerBenchResult:
    """Measure every variant (one launch each). Ctrl-C stops the current server
    and returns the rows measured so far with `interrupted` set."""
    if opts.samplers not in SAMPLERS:
        raise ValueError(f"samplers must be one of {SAMPLERS}")
    sw.preflight(env, port)
    result = ServerBenchResult(filler_sha256=filler.sha256, filler_mismatches=filler.mismatches,
                               filler_kind=filler.kind)
    token_cache: dict[str, Any] = {}
    try:
        for v in variant_list:
            run_variant(env, base, v, port, opts, filler, result, token_cache,
                        log=log, on_row=on_row)
    except KeyboardInterrupt:
        result.interrupted = True
    return result
