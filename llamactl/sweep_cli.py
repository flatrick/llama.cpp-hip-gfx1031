"""`llamactl sweep {ctx,moe,fit}` — measured fit/speed sweeps from the command line.

Each arm launches llama-server with the model's resolved settings plus the
arm's override, waits for it to load, records VRAM/GTT, granted context and
one request's speed, then stops it. See llamactl/core/sweep.py for the method.
"""
from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path
from typing import Any

from llamactl.core import sweep as sw
from llamactl.core.config import ConfigError, load_global, load_model


def _parse_set(items: list[str]) -> dict[str, Any]:
    """`key=value` pairs; values parsed as TOML scalars, else kept as strings."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        try:
            out[key.strip()] = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            out[key.strip()] = raw
    return out


def add_parser(sub: argparse._SubParsersAction, repo_root: Path) -> None:
    sp = sub.add_parser("sweep", help="Measure which settings fit and how fast they run")
    kinds = sp.add_subparsers(dest="sweep_kind", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("model", help="model id (configs/models/<id>.toml)")
        p.add_argument("--backend", help="rocm | vulkan (default: llamactl.toml)")
        p.add_argument("--mode", choices=["container", "native"],
                       help="default: llamactl.toml")
        p.add_argument("--preset", help="apply a model preset first")
        p.add_argument("--image", help="container image override")
        p.add_argument("--binary", help="native llama-server path (default: PATH)")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="extra setting for every arm, e.g. --set cache_type_k=q8_0")
        p.add_argument("--budget", type=float,
                       help="per-server VRAM budget in GiB (default: vram_budget_gb)")
        p.add_argument("--min-free", type=float, default=1.2,
                       help="GiB of whole-GPU VRAM to leave free (default: 1.2)")
        p.add_argument("--max-tokens", type=int, default=160)
        p.add_argument("--prompt-tokens", type=int, default=2048,
                       help="approx. prompt length for the prefill sample (default: 2048)")
        p.add_argument("--no-generate", action="store_true",
                       help="measure memory only, skip the speed sample")
        p.add_argument("--load-timeout", type=float, default=900.0, metavar="S")
        p.add_argument("--json", type=Path, metavar="PATH", help="also write results as JSON")
        p.set_defaults(repo_root=repo_root)

    ctx = kinds.add_parser("ctx", help="VRAM vs context size; largest context inside the budget")
    common(ctx)
    ctx.add_argument("--values", type=int, nargs="+",
                     default=[16384, 32768, 65536, 131072], help="context sizes to try")

    moe = kinds.add_parser("moe", help="smallest n_cpu_moe that fits the budget")
    common(moe)
    moe.add_argument("--values", type=int, nargs="+", default=[36, 33, 30, 27, 24, 20],
                     help="n_cpu_moe values to try (run high to low)")
    moe.add_argument("--ctx-size", type=int, help="fixed context (default: model's)")
    moe.add_argument("--floor", action="store_true",
                     help="also measure --cpu-moe (all experts on CPU) first")
    moe.add_argument("--keep-going", action="store_true",
                     help="don't stop at the first arm that is over budget / spills")

    fit = kinds.add_parser("fit", help="let upstream --fit size ctx/layers/MoE; report its choice")
    common(fit)
    fit.add_argument("--fit-target", type=int, default=1024, metavar="MIB",
                     help="VRAM to leave free per device (default: 1024)")
    fit.add_argument("--fit-ctx", type=int, default=4096, metavar="N",
                     help="never reduce context below this (default: 4096)")


# ── Output ────────────────────────────────────────────────────────────────────

def _f(v: float | None, fmt: str, dash: str = "-") -> str:
    return dash if v is None else format(v, fmt)


HEADER = (f"{'arm':>12}{'ctx':>9}{'load s':>8}{'VRAM':>7}{'GTT':>6}{'est':>7}"
          f"{'free':>6}{'pp t/s':>8}{'tg t/s':>8}{'draft':>9}  verdict")


def _row(r: sw.ArmResult) -> str:
    ctx = r.granted_ctx if r.granted_ctx is not None else r.requested_ctx
    cells = (f"{r.label:>12}{_f(ctx, 'd') if ctx else '-':>9}{_f(r.load_s, '.0f'):>8}"
             f"{_f(r.vram_gib, '.2f'):>7}{_f(r.gtt_gib, '.2f'):>6}{_f(r.estimate_gib, '.2f'):>7}"
             f"{_f(r.gpu_free_gib, '.2f'):>6}{_f(r.prompt_tps, '.0f'):>8}"
             f"{_f(r.gen_tps, '.1f'):>8}{r.draft or '-':>9}  {r.verdict}")
    notes = []
    if r.clamped:
        notes.append(f"asked {r.requested_ctx}, got {r.granted_ctx}")
    cpu = r.facts.cpu_model_mib()
    if cpu > 0:
        notes.append(f"{cpu / 1024:.2f} GiB weights on CPU")
    if r.facts.offloaded:
        n, total = r.facts.offloaded
        if n < total:
            notes.append(f"only {n}/{total} layers on GPU")
    if r.facts.fit_failure:
        notes.append(f"fit warning: {r.facts.fit_failure}")
    if notes:
        cells += "  (" + "; ".join(notes) + ")"
    if r.error:
        cells += "\n" + "\n".join("             | " + ln for ln in r.error.splitlines())
    return cells


def _print_ctx_summary(results: list[sw.ArmResult], budget: float) -> None:
    line = sw.fit_line(sw.line_points(results))
    if line is None:
        print("\nneed two honoured (not clamped, loaded) contexts to fit a line")
        return
    print(f"\nfitted on the two smallest contexts:  "
          f"VRAM(ctx) = {line.base_gib:.3f} + {line.rate_gib_per_64k:.3f} * (ctx / 65536) GiB")
    print(f"{'ctx':>9}{'measured':>10}{'predicted':>11}{'shortfall':>11}  note")
    for ctx, measured in sorted(sw.line_points(results)):
        pred = line.predict(ctx)
        short = pred - measured
        note = ("tracking" if abs(short) < sw.LINE_TOLERANCE_GIB
                else "stopped tracking the line — suspect spill / clamp")
        print(f"{ctx:>9}{measured:>10.3f}{pred:>11.3f}{short:>+11.3f}  {note}")
    best = line.max_ctx(budget)
    if best is not None:
        print(f"\nlargest context inside {budget:.2f} GiB (by the line): {best}")
        print("  only trust this inside the measured range; confirm with one more arm at "
              "that value. VRAM free on the GPU varies with the desktop.")


def _print_moe_summary(results: list[sw.ArmResult], model_id: str) -> None:
    best = sw.best_moe(results)
    if best is None:
        print("\nno n_cpu_moe arm was ok; try larger values or a smaller context")
        return
    print(f"\nsmallest n_cpu_moe inside budget: {best.label}  "
          f"({_f(best.vram_gib, '.2f')} GiB VRAM, {_f(best.gen_tps, '.1f')} tok/s)")
    print(f"persist it in configs/models/{model_id}.toml [settings]:")
    print(f"  n_cpu_moe = {best.label}")
    if best.requested_ctx:
        print(f"  ctx_size = {best.requested_ctx}")


def _print_fit_summary(results: list[sw.ArmResult], model_id: str, fit_target: int) -> None:
    if not results:
        return
    r = results[0]
    if not r.ok:
        return
    print("\nwhat --fit chose:")
    print(f"  context:      {r.granted_ctx if r.granted_ctx is not None else 'unknown'}")
    if r.facts.fit_ctx_reduced:
        print(f"                (reduced from {r.facts.fit_ctx_reduced[0]})")
    if r.facts.offloaded:
        print(f"  GPU layers:   {r.facts.offloaded[0]}/{r.facts.offloaded[1]}")
    print(f"  weights CPU:  {r.facts.cpu_model_mib() / 1024:.2f} GiB")
    if r.facts.fit_failure:
        print(f"  WARNING: fit failed and llama.cpp continued anyway: {r.facts.fit_failure}")
        return
    print(f"to keep fit sizing, in configs/models/{model_id}.toml remove ctx_size / "
          "n_gpu_layers / n_cpu_moe and set:")
    print(f'  fit = "on"\n  fit_target = {fit_target}')
    if r.granted_ctx:
        print(f"or pin what it picked:  ctx_size = {r.granted_ctx}  (and measure with "
              "`llamactl sweep moe` for the MoE split)")


# ── Entry ─────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> int:
    repo_root: Path = args.repo_root
    try:
        global_cfg = load_global(repo_root / "configs" / "llamactl.toml")
        model_path = repo_root / "configs" / "models" / f"{args.model}.toml"
        if not model_path.exists():
            print(f"no model config {model_path}", file=sys.stderr)
            return 2
        model = load_model(model_path)
        backend = args.backend or global_cfg.default_backend
        mode = args.mode or global_cfg.default_mode
        base = sw.base_settings_for(model, args.preset, backend, _parse_set(args.set))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    budget = args.budget if args.budget is not None else global_cfg.vram_budget_gb
    opts = sw.SweepOptions(
        budget_gib=budget, min_free_gib=args.min_free, max_tokens=args.max_tokens,
        prompt_tokens=args.prompt_tokens, generate=not args.no_generate,
        load_timeout_s=args.load_timeout,
    )

    stop_when = lambda r: False  # noqa: E731
    if args.sweep_kind == "ctx":
        arms = sw.ctx_arms(args.values)
    elif args.sweep_kind == "moe":
        arms = sw.moe_arms(args.values, args.ctx_size, args.floor)
        if not args.keep_going:
            stop_when = sw.moe_should_stop
    else:
        arms = [sw.fit_arm(args.fit_target, args.fit_ctx)]

    try:
        env = sw.make_env(global_cfg=global_cfg, model=model, backend=backend, mode=mode,
                          state_dir=repo_root / "state", image=args.image, binary=args.binary)
    except sw.SweepError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    gpu = env.gpu_mem()
    idle = f"GPU VRAM used before: {gpu.vram_used_gib:.2f}/{gpu.vram_total_gib:.2f} GiB" if gpu \
        else "GPU VRAM: sysfs unavailable"
    print(f"{model.id} · {backend}/{mode} · budget {budget:.2f} GiB per server · {idle}")
    print("VRAM/GTT = this server's own allocation; free = whole GPU after load; "
          "est = llamactl estimate (ignores n_cpu_moe)\n")
    print(HEADER)

    try:
        results = sw.run_arms(env, base, arms, global_cfg.port, opts,
                              estimate=sw.estimator(model, global_cfg),
                              on_result=lambda r: print(_row(r), flush=True),
                              stop_when=stop_when)
    except sw.SweepError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted (the current arm's server was stopped)", file=sys.stderr)
        return 130

    if args.sweep_kind == "ctx":
        _print_ctx_summary(results, budget)
    elif args.sweep_kind == "moe":
        _print_moe_summary(results, model.id)
    else:
        _print_fit_summary(results, model.id, args.fit_target)

    if args.json:
        args.json.write_text(sw.results_to_json(results, {
            "model": model.id, "backend": backend, "mode": mode, "kind": args.sweep_kind,
            "budget_gib": budget,
        }))
        print(f"\nwrote {args.json}")
    return 0
