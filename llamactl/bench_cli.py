"""`llamactl bench` — prefill/generation speed at context depths.

Two engines:
- `llama-bench`: the model's placement, KV types and batch sizes mapped to
  llama-bench flags; several n_cpu_moe values or KV types in one process. No
  speculative decoding.
- `server`: launches llama-server with the resolved settings (MTP included) and
  times pp/tg at each depth through `/completion`, with MTP acceptance and
  VRAM/GTT per depth (see core/serverbench.py).

`--engine auto` picks `server` when the settings use speculative decoding
(`spec_type`, `model_draft`) or the config has a `shard` (an engram; llama-bench
has no `--shard` flag), else `llama-bench`. Measures speed only; fit is
`plan` / `sweep`.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llamactl.cli_common import (
    CliError,
    ModelContext,
    add_filler_arg,
    add_model_args,
    build_tools,
    load_filler,
    load_model_context,
    local_model,
    model_files,
    page_files,
    weight_files,
    add_cold_arg,
)
from llamactl.core.hostmem import cached_bytes, drop_page_cache
from llamactl.core import bench as bn
from llamactl.core import results
from llamactl.core import serverbench as sb
from llamactl.core import sweep as sw
from llamactl.core.gguf import ModelFacts
from llamactl.core.lifecycle import ServerState
from llamactl.core.machine import read_gpu_mem
from llamactl.core.monitor import check_health

LLAMA_BENCH_REPS = 2


def add_parser(sub: argparse._SubParsersAction, repo_root: Path) -> None:
    p = sub.add_parser("bench", help="prefill/generation tok/s at context depths "
                                     "(llama-bench, or llama-server for MTP)")
    add_model_args(p)
    add_cold_arg(p)
    p.add_argument("--engine", choices=bn.ENGINES, default="auto",
                   help="auto (default): server when the settings use speculative decoding "
                        "(spec_type, model_draft) or the config sets shard (llama-bench has "
                        "no --shard), else llama-bench")
    p.add_argument("--depths", type=int, nargs="+", metavar="N",
                   help="tokens already in context per test (default: llama-bench 0 and 32768, "
                        "capped below ctx_size; server 0, then 16384 doubling up to 80%% of "
                        "the granted context)")
    p.add_argument("-p", "--prompt-tokens", type=int, default=512,
                   help="prompt tokens timed for prefill (default: 512)")
    p.add_argument("-n", "--gen-tokens", type=int, default=128,
                   help="tokens timed for generation (default: 128)")
    p.add_argument("-r", "--reps", type=int,
                   help="repetitions (default: llama-bench 2; server 1 greedy, 3 config)")
    p.add_argument("--samplers", choices=sb.SAMPLERS, default="greedy",
                   help="server engine: greedy (temperature 0, repeatable; default) or "
                        "config (the model's samplers; mean ± stddev)")
    p.add_argument("--n-cpu-moe", type=int, nargs="+", metavar="N",
                   help="compare several n_cpu_moe values (server engine: one launch each)")
    p.add_argument("--cache", nargs="+", metavar="TYPE",
                   help="compare KV cache types (sets K and V), e.g. --cache f16 q8_0")
    p.add_argument("--draft", type=int, nargs="+", metavar="N",
                   help="server engine, speculative models: one launch per MTP draft length "
                        "(spec_draft_n_max); 0 runs without speculative decoding, the "
                        "baseline for the MTP gain")
    add_filler_arg(p, "server engine: the text continued at each depth; each row then "
                      "names the source and language at the cut")
    p.add_argument("--binary", help="llama-bench path (default: PATH); the server engine uses "
                                    "llama-server from the same directory")
    p.add_argument("--build", metavar="SPEC",
                   help="use a registered build (see `llamactl builds`)")
    p.add_argument("--load-timeout", type=float, default=900.0, metavar="S",
                   help="server engine: seconds to wait for the model to load")
    p.add_argument("--no-save", action="store_true", help="don't write results/")
    p.set_defaults(repo_root=repo_root, func=run)


def default_depths(settings: dict[str, Any], n_prompt: int, n_gen: int,
                   ctx_cap: int) -> list[int]:
    limit = int(settings.get("ctx_size") or ctx_cap or 32768) - n_prompt - n_gen
    return sorted({0, max(0, min(32768, limit))})


def summary(rows: list[bn.BenchRow]) -> list[str]:
    """Pivot to one line per (n_cpu_moe, KV, depth) with pp and tg side by side."""
    table: dict[tuple[Any, str, int], dict[str, bn.BenchRow]] = {}
    for r in rows:
        kv = r.type_k if r.type_k == r.type_v else f"{r.type_k}/{r.type_v}"
        table.setdefault((r.n_cpu_moe, kv, r.depth), {})[r.test] = r
    out = [f"{'n_cpu_moe':>10}{'KV':>7}{'depth':>8}{'pp t/s':>12}{'tg t/s':>12}"]
    for (ncmoe, kv, depth), t in sorted(table.items(), key=lambda kv: (
            kv[0][0] if kv[0][0] is not None else -1, kv[0][1], kv[0][2])):
        def cell(test: str) -> str:
            r = t.get(test)
            return f"{r.tps:.1f}±{r.tps_stddev:.1f}" if r else "-"
        out.append(f"{ncmoe if ncmoe is not None else '-':>10}{kv:>7}{depth:>8}"
                   f"{cell('pp'):>12}{cell('tg'):>12}")
    return out


# ── server engine output ──────────────────────────────────────────────────────

SERVER_HEADER = (f"{'n_cpu_moe':>10}{'KV':>7}{'depth':>8}{'pp t/s':>12}{'tg t/s':>12}"
                 f"{'accept':>14}{'VRAM':>7}{'GTT':>6}{'RAM':>6}{'rd GB':>7}  flags")


def server_header(samplers: str, reps: int) -> str:
    return f"engine: server · samplers: {samplers} · {reps} rep{'s' if reps != 1 else ''}"


def _tps(v: float | None, sd: float | None, reps: int) -> str:
    if v is None:
        return "-"
    return f"{v:.1f}±{sd or 0:.1f}" if reps > 1 else f"{v:.1f}"


def format_server_row(r: sb.DepthRow) -> str:
    """One row; after the flags, the --draft value and the code source at the cut."""
    kv = r.type_k if r.type_k == r.type_v else f"{r.type_k}/{r.type_v}"
    acc = (f"{r.draft} {100 * r.acceptance:.0f}%" if r.draft and r.acceptance is not None
           else "-")
    vram = "-" if r.vram_gib is None else f"{r.vram_gib:.2f}"
    gtt = "-" if r.gtt_gib is None else f"{r.gtt_gib:.2f}"
    ram = "-" if r.resident_gib is None else f"{r.resident_gib:.1f}"
    read = "-" if r.read_bytes is None else f"{r.read_bytes / 1e9:.2f}"
    notes = list(r.flags)
    if r.draft_max is not None:
        notes.append(f"draft={r.draft_max}")
    if r.source:
        notes.append(f"{r.language}: {r.source}")
    line = (f"{r.n_cpu_moe if r.n_cpu_moe is not None else '-':>10}{kv:>7}{r.depth:>8}"
            f"{_tps(r.pp_tps, r.pp_stddev, r.reps):>12}{_tps(r.tg_tps, r.tg_stddev, r.reps):>12}"
            f"{acc:>14}{vram:>7}{gtt:>6}{ram:>6}{read:>7}  {', '.join(notes)}").rstrip()
    if r.error:
        line += f"\n{'':>10}| {r.error}"
    return line


def server_summary(res: sb.ServerBenchResult, samplers: str, reps: int) -> list[str]:
    """Header naming engine and sampler mode, then one line per variant and depth."""
    out = [server_header(samplers, reps), SERVER_HEADER]
    out += [format_server_row(r) for r in res.rows]
    for v in res.variants:
        if v.error and not v.rows:
            out.append(f"{v.label}: {v.error}")
        if v.host_absent:
            out.append(f"{v.label}: no host evidence ({v.host_absent})")
        elif v.host is not None and v.host.load is not None:
            out.append(f"{v.label}: host load read {v.host.load.read_bytes / 1e9:.1f} GB, "
                       f"resident peak {v.host.resident_gib or 0:.1f} GiB")
    return out


def server_payload(res: sb.ServerBenchResult, samplers: str, reps: int) -> dict[str, Any]:
    """Results-store fields for a server-engine run."""
    rows = []
    for r in res.rows:
        d = asdict(r)
        d["acceptance"] = r.acceptance
        d["flags"] = r.flags
        rows.append(d)
    return {
        "engine": "server", "samplers": samplers, "reps": reps, "rows": rows,
        "variants": [{"label": v.label, "settings": v.settings, "granted_ctx": v.granted_ctx,
                      "depths": v.depths, "load_s": v.load_s, "error": v.error,
                      "host": asdict(v.host) if v.host is not None else None,
                      "host_absent": v.host_absent,
                      "page_cache_before": v.page_cache_before}
                     for v in res.variants],
        "filler": {"kind": res.filler_kind, "sha256": res.filler_sha256,
                   "mismatches": list(res.filler_mismatches), "tokens": res.filler_tokens},
        "interrupted": res.interrupted,
    }


def server_options(args: argparse.Namespace, depths: list[int] | None,
                   stream_gib: float = 3.0) -> sb.ServerBenchOptions:
    return sb.ServerBenchOptions(n_prompt=args.prompt_tokens, n_gen=args.gen_tokens,
                                 depths=depths, samplers=args.samplers, reps=args.reps,
                                 load_timeout_s=args.load_timeout, stream_gib=stream_gib)


def _server_binary(args: argparse.Namespace) -> tuple[str, str | None, str | None]:
    """(mode, image, llama-server path or None for PATH) for the server engine."""
    if args.build:
        bt = build_tools(args.repo_root, args.build)
        return bt.mode, bt.image, bt.server
    if args.binary:
        given = Path(args.binary)
        server = given if given.name.startswith("llama-server") else given.with_name("llama-server")
        if not server.exists():
            raise CliError(f"no llama-server next to {given} (the server engine needs it)")
        return "native", None, str(server)
    return "native", None, None


def _run_server(args: argparse.Namespace, ctx: ModelContext, facts: ModelFacts) -> int:
    s = ctx.settings
    mode, image, binary = _server_binary(args)
    text_filler = load_filler(args.repo_root, args.filler)  # fails before anything is launched
    try:
        env = sw.make_env(global_cfg=ctx.global_cfg, model=ctx.model, backend=ctx.backend,
                          mode=mode, state_dir=args.repo_root / "state", image=image,
                          binary=binary)
    except sw.SweepError as exc:
        raise CliError(str(exc)) from exc
    opts = server_options(args, args.depths, ctx.global_cfg.stream_gb)
    opts.cold = bool(getattr(args, "cold", False))
    opts.page_files = page_files(ctx, facts.path)
    opts.weight_files = weight_files(ctx, facts.path)
    reps = opts.effective_reps
    gpu = read_gpu_mem()
    print(f"{ctx.model.id} · {facts.name} · {ctx.backend}/{mode} · llama-server "
          f"{binary or 'from PATH'}")
    print(server_header(args.samplers, reps) + f" · page cache {opts.page_cache}")
    if gpu:
        print(f"GPU VRAM in use before: {gpu.vram_used_gib:.2f}/{gpu.vram_total_gib:.2f} GiB")
    print(f"{text_filler.kind} filler sha256 {text_filler.sha256[:16]}…"
          + (f" ({list(text_filler.mismatches)} differ from the pinned text)"
             if text_filler.mismatches else ""))
    print(f"pp = {args.prompt_tokens} new prompt tokens on top of `depth` cached tokens, "
          f"tg = {args.gen_tokens} generated tokens at that depth; one launch per variant "
          "with parallel = 1. The deepest prefill is paid once and takes a while.\n")
    print(SERVER_HEADER)
    try:
        res = sb.run_server_bench(env, s, sb.variants(args.n_cpu_moe, args.cache, args.draft),
                                  ctx.global_cfg.port, opts, text_filler,
                                  on_row=lambda r: print(format_server_row(r), flush=True))
    except sw.SweepError as exc:
        raise CliError(str(exc)) from exc
    if res.interrupted:
        print("\ninterrupted (the server was stopped); keeping the rows measured so far",
              file=sys.stderr)
    print("\nsummary:")
    for line in server_summary(res, args.samplers, reps):
        print(line)
    if not args.no_save and res.variants:
        path = results.save(args.repo_root / "results", ctx.model.id, "bench", {
            "backend": ctx.backend, "mode": mode, "settings": s,
            "page_cache": opts.page_cache,
            **server_payload(res, args.samplers, reps),
        }, model_files=model_files(ctx, facts.path), evidence_fn=lambda: results.evidence(
            gpu, global_cfg=ctx.global_cfg))
        print(f"\nsaved {path.relative_to(args.repo_root)}")
    return 130 if res.interrupted else 0


# ── llama-bench engine ────────────────────────────────────────────────────────

def _run_llama_bench(args: argparse.Namespace, ctx: ModelContext, facts: ModelFacts) -> int:
    exe = args.binary or shutil.which("llama-bench")
    if args.build:
        bt = build_tools(args.repo_root, args.build)
        if not bt.bench:
            raise CliError(f"build {bt.label} has no llama-bench (image builds don't; rebuild "
                           "it as a native target)")
        exe = bt.bench
    if not exe:
        raise CliError("llama-bench not found in PATH (it ships with llama.cpp)")
    s = ctx.settings
    reps = args.reps if args.reps is not None else LLAMA_BENCH_REPS
    depths = args.depths or default_depths(s, args.prompt_tokens, args.gen_tokens,
                                           facts.ctx_train)
    vary: dict[str, list[Any]] = {}
    if args.n_cpu_moe:
        vary["n_cpu_moe"] = args.n_cpu_moe
    if args.cache:
        vary["cache_type_k"] = vary["cache_type_v"] = args.cache
    argv = bn.bench_argv(s, depths=depths, n_prompt=args.prompt_tokens,
                         n_gen=args.gen_tokens, reps=reps,
                         n_layers=facts.block_count, vary=vary)

    gpu = read_gpu_mem()
    print(f"{ctx.model.id} · {facts.name} · llama-bench {exe}")
    print("engine: llama-bench")
    if gpu:
        print(f"GPU VRAM in use before: {gpu.vram_used_gib:.2f}/{gpu.vram_total_gib:.2f} GiB")
    if check_health(ctx.global_cfg.port) != ServerState.STARTING:
        print(f"warning: something answers on port {ctx.global_cfg.port}; a running server "
              "shares the GPU and skews these numbers", file=sys.stderr)
    for k in bn.not_benched(s):
        print(f"note: {k} is not supported by llama-bench; MTP/draft speed-up is not included "
              "(--engine server measures it)")
    print(f"pp = {args.prompt_tokens} prompt tokens, tg = {args.gen_tokens} generated tokens, "
          f"after `depth` tokens already in context; {reps} reps. "
          "Deep tests prefill to the depth first and take a while.\n")
    print(f"{'n_cpu_moe':>10}{'KV':>7}{'test':>6}{'depth':>8}{'t/s':>10}{'±':>7}")

    cold = bool(getattr(args, "cold", False))
    files = page_files(ctx, facts.path)
    try:
        if cold:
            drop_page_cache(files)
    except OSError as exc:
        raise CliError(f"page-cache drop failed: {exc}") from exc
    cache_before = cached_bytes(files)
    rows: list[bn.BenchRow] = []
    try:
        for r in bn.run_bench(exe, str(facts.path), argv, backend=ctx.backend):
            rows.append(r)
            kv = r.type_k if r.type_k == r.type_v else f"{r.type_k}/{r.type_v}"
            print(f"{r.n_cpu_moe if r.n_cpu_moe is not None else '-':>10}{kv:>7}{r.test:>6}"
                  f"{r.depth:>8}{r.tps:>10.1f}{r.tps_stddev:>7.1f}", flush=True)
    except bn.BenchError as exc:
        raise CliError(str(exc)) from exc

    print("\nsummary:")
    for line in summary(rows):
        print(line)
    if not args.no_save and rows:
        path = results.save(args.repo_root / "results", ctx.model.id, "bench", {
            "engine": "llama-bench", "backend": ctx.backend, "settings": s, "argv": argv,
            "rows": rows, "not_benched": bn.not_benched(s),
            "page_cache": "cold" if cold else "warm", "page_cache_before": cache_before,
        }, model_files=model_files(ctx, facts.path), evidence_fn=lambda: results.evidence(
            gpu, global_cfg=ctx.global_cfg))
        print(f"\nsaved {path.relative_to(args.repo_root)}")
    return 0


def check_draft(settings: dict[str, Any], drafts: list[int]) -> None:
    """--draft varies the draft length of a speculative model; fail before launch otherwise."""
    if any(n < 0 for n in drafts):
        raise CliError("--draft values must be 0 or more")
    if settings.get("spec_type") in (None, "", "none"):
        raise CliError("--draft needs a speculative model: the settings have no spec_type "
                       "(e.g. spec_type = \"draft-mtp\")")


def run(args: argparse.Namespace) -> int:
    ctx = load_model_context(args, args.repo_root)
    shards = bool(ctx.model.shards)
    if shards and args.engine == "llama-bench":
        raise CliError("llama-bench has no --shard flag, so it cannot load this model's "
                       "engram; use --engine server (or auto)")
    facts = local_model(ctx)
    engine = bn.select_engine(ctx.settings, args.engine, shards=shards)
    if args.draft:
        check_draft(ctx.settings, args.draft)
        if engine != "server":
            raise CliError("--draft needs the server engine (llama-bench has no speculative "
                           "decoding)")
    if engine != "server" and args.filler != "books":
        raise CliError("--filler code needs the server engine (llama-bench uses its own "
                       "prompt); pass --engine server")
    if engine == "server":
        return _run_server(args, ctx, facts)
    return _run_llama_bench(args, ctx, facts)
