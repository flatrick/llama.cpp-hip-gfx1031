"""`llamactl bench` — prefill/generation speed at context depths via llama-bench.

Uses the model's resolved settings (placement, KV types, batch sizes) and can
compare several n_cpu_moe values or KV types in one run. Measures speed only;
fit is `plan` / `sweep`. MTP draft decoding is not part of llama-bench.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from llamactl.cli_common import (
    CliError,
    add_model_args,
    build_tools,
    load_model_context,
    local_model,
)
from llamactl.core import bench as bn
from llamactl.core import results
from llamactl.core.lifecycle import ServerState
from llamactl.core.machine import read_gpu_mem
from llamactl.core.monitor import check_health


def add_parser(sub: argparse._SubParsersAction, repo_root: Path) -> None:
    p = sub.add_parser("bench", help="prefill/generation tok/s at context depths (llama-bench)")
    add_model_args(p)
    p.add_argument("--depths", type=int, nargs="+", metavar="N",
                   help="tokens already in context per test (default: 0 and 32768, "
                        "capped below ctx_size)")
    p.add_argument("-p", "--prompt-tokens", type=int, default=512,
                   help="prompt tokens timed for prefill (default: 512)")
    p.add_argument("-n", "--gen-tokens", type=int, default=128,
                   help="tokens timed for generation (default: 128)")
    p.add_argument("-r", "--reps", type=int, default=2, help="repetitions (default: 2)")
    p.add_argument("--n-cpu-moe", type=int, nargs="+", metavar="N",
                   help="compare several n_cpu_moe values in one run")
    p.add_argument("--cache", nargs="+", metavar="TYPE",
                   help="compare KV cache types (sets K and V), e.g. --cache f16 q8_0")
    p.add_argument("--binary", help="llama-bench path (default: PATH)")
    p.add_argument("--build", metavar="SPEC",
                   help="use llama-bench from a registered native build (see `llamactl builds`)")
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


def run(args: argparse.Namespace) -> int:
    ctx = load_model_context(args, args.repo_root)
    facts = local_model(ctx)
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
    depths = args.depths or default_depths(s, args.prompt_tokens, args.gen_tokens,
                                           facts.ctx_train)
    vary: dict[str, list[Any]] = {}
    if args.n_cpu_moe:
        vary["n_cpu_moe"] = args.n_cpu_moe
    if args.cache:
        vary["cache_type_k"] = vary["cache_type_v"] = args.cache
    argv = bn.bench_argv(s, depths=depths, n_prompt=args.prompt_tokens,
                         n_gen=args.gen_tokens, reps=args.reps,
                         n_layers=facts.block_count, vary=vary)

    gpu = read_gpu_mem()
    print(f"{ctx.model.id} · {facts.name} · llama-bench {exe}")
    if gpu:
        print(f"GPU VRAM in use before: {gpu.vram_used_gib:.2f}/{gpu.vram_total_gib:.2f} GiB")
    if check_health(ctx.global_cfg.port) != ServerState.STARTING:
        print(f"warning: something answers on port {ctx.global_cfg.port}; a running server "
              "shares the GPU and skews these numbers", file=sys.stderr)
    for k in bn.not_benched(s):
        print(f"note: {k} is not supported by llama-bench; MTP/draft speed-up is not included "
              "(sweep measures it)")
    print(f"pp = {args.prompt_tokens} prompt tokens, tg = {args.gen_tokens} generated tokens, "
          f"after `depth` tokens already in context; {args.reps} reps. "
          "Deep tests prefill to the depth first and take a while.\n")
    print(f"{'n_cpu_moe':>10}{'KV':>7}{'test':>6}{'depth':>8}{'t/s':>10}{'±':>7}")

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
            "backend": ctx.backend, "settings": s, "argv": argv, "rows": rows,
            "not_benched": bn.not_benched(s),
        }, evidence_fn=lambda: results.evidence(gpu))
        print(f"\nsaved {path.relative_to(args.repo_root)}")
    return 0
