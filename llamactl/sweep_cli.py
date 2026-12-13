"""`llamactl sweep {ctx,moe,fit,slots}` — measured fit/speed sweeps from the command line.

Each arm launches llama-server with the model's resolved settings plus the
arm's override, waits for it to load, records VRAM/GTT, granted context and
one request's speed, then stops it. See llamactl/core/sweep.py for the method.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llamactl.cli_common import (
    CliError,
    add_budget_args,
    add_cold_arg,
    add_filler_arg,
    add_model_args,
    build_tools,
    live_budget,
    load_filler,
    load_model_context,
    local_model,
    model_files,
    make_projector,
    page_files,
    weight_files,
)
from llamactl.core import results as results_store
from llamactl.core import sweep as sw
from llamactl.core.filler import CodeFiller
from llamactl.core.hostmem import HostEvidence
from llamactl.core.project import Projector


def add_parser(sub: argparse._SubParsersAction, repo_root: Path) -> None:
    sp = sub.add_parser("sweep", help="Measure which settings fit and how fast they run")
    kinds = sp.add_subparsers(dest="sweep_kind", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        add_model_args(p)
        add_budget_args(p)
        p.add_argument("--mode", choices=["container", "native"],
                       help="default: llamactl.toml")
        p.add_argument("--image", help="container image override")
        p.add_argument("--binary", help="native llama-server path (default: PATH)")
        p.add_argument("--build", metavar="SPEC",
                       help="use a registered build (tag, sha prefix or ref; see `llamactl builds`)")
        p.add_argument("--max-tokens", type=int, default=160)
        p.add_argument("--prompt-tokens", type=int, default=2048,
                       help="approx. prompt length for the prefill sample (default: 2048)")
        p.add_argument("--no-generate", action="store_true",
                       help="measure memory only, skip the speed sample")
        p.add_argument("--load-timeout", type=float, default=900.0, metavar="S")
        p.add_argument("--fill", type=float, metavar="PCT",
                       help="after load, fill PCT%% of the granted context and re-measure "
                            "VRAM/GTT and speed at that depth (slow for big contexts)")
        p.add_argument("--fill-timeout", type=float, default=3600.0, metavar="S")
        add_filler_arg(p, "with --fill, what fills the context; code asks to return a "
                          "named function from it with one change (an agent-like edit)")
        p.add_argument("--thinking", choices=sw.THINKING_CHOICES,
                       help="send chat_template_kwargs.enable_thinking on the speed and fill "
                            "requests; both measures off, then on, without a relaunch "
                            "(default: send nothing, the server's own reasoning setting)")
        add_cold_arg(p)
        p.add_argument("--json", type=Path, metavar="PATH", help="also write results as JSON")
        p.add_argument("--no-save", action="store_true", help="don't write results/")
        p.set_defaults(repo_root=repo_root, func=run)

    def ram_cap(p: argparse.ArgumentParser) -> None:
        p.add_argument("--ram-cap", type=float, nargs="+", metavar="GIB",
                       help="run every arm once per cap with MemoryMax=GIB (no swap) on its "
                            "scope, labelled `cap<N>G`; needs a native launch and the memory "
                            "controller (stands in for other processes taking RAM)")

    ctx = kinds.add_parser("ctx", help="VRAM vs context size; largest context inside the budget")
    common(ctx)
    ram_cap(ctx)
    ctx.add_argument("--values", type=int, nargs="+",
                     default=[16384, 32768, 65536, 131072], help="context sizes to try")

    moe = kinds.add_parser("moe", help="smallest n_cpu_moe that fits the budget")
    common(moe)
    ram_cap(moe)
    moe.add_argument("--values", type=int, nargs="+", default=[36, 33, 30, 27, 24, 20],
                     help="n_cpu_moe values to try (run high to low)")
    moe.add_argument("--ctx-size", type=int, help="fixed context (default: model's)")
    moe.add_argument("--floor", action="store_true",
                     help="also measure --cpu-moe (all experts on CPU) first")
    moe.add_argument("--keep-going", action="store_true",
                     help="don't stop at the first arm that is over budget / spills")
    moe.add_argument("--slots", type=int, metavar="N",
                     help="measure every arm with N parallel slots; --ctx-size is then the "
                          "context per slot (ctx_size = N × it)")
    moe.add_argument("--layout", choices=sw.LAYOUTS, default="split",
                     help="KV layout with --slots (default: split)")

    slots = kinds.add_parser(
        "slots", help="N parallel slots × C context each: split vs unified KV, concurrent speed")
    common(slots)
    slots.add_argument("--slot-ctx", type=int, required=True, metavar="C",
                       help="context per slot; each arm sets ctx_size = slots × C")
    slots.add_argument("--slots", type=int, nargs="+", metavar="N",
                       help="slot counts to try (default: slots in llamactl.toml, built-in 4)")
    slots.add_argument("--layout", nargs="+", choices=sw.LAYOUTS, default=list(sw.LAYOUTS),
                       help="KV layouts: split (ctx_size / N per slot) and/or unified "
                            "(one shared pool); default both")

    fit = kinds.add_parser("fit", help="let upstream --fit size ctx/layers/MoE; report its choice")
    common(fit)
    ram_cap(fit)
    fit.add_argument("--fit-target", type=int, default=1024, metavar="MIB",
                     help="VRAM to leave free per device (default: 1024)")
    fit.add_argument("--fit-ctx", type=int, default=4096, metavar="N",
                     help="never reduce context below this (default: 4096)")


# ── Output ────────────────────────────────────────────────────────────────────

def _f(v: float | None, fmt: str, dash: str = "-") -> str:
    return dash if v is None else format(v, fmt)


HEADER = (f"{'arm':>12}{'slots':>6}{'ctx':>9}{'load s':>8}{'VRAM':>7}{'GTT':>6}{'proj':>7}"
          f"{'free':>6}{'pp t/s':>8}{'tg t/s':>8}{'draft':>9}{'RAM':>6}{'rd GB':>7}  verdict")


def _host_cells(r: sw.ArmResult) -> str:
    """Resident host memory (GiB, cgroup anon + shmem) and the largest storage read
    of one measured request (GB, 10^9 bytes; load excluded)."""
    h = r.host
    if h is None:
        return f"{'-':>6}{'-':>7}"
    reads = h.max_request_read_bytes()
    return f"{_f(h.resident_gib, '.1f'):>6}{_f(None if reads is None else reads / 1e9, '.2f'):>7}"


def host_note(r: sw.ArmResult) -> str | None:
    h = r.host
    if h is None:
        return f"host: {r.host_absent}" if r.host_absent else None
    parts = []
    if h.load is not None:
        parts.append(f"load read {h.load.read_bytes / 1e9:.1f} GB")
    if h.file_gib is not None:
        parts.append(f"page cache {h.file_gib:.1f} GiB")
    if h.memory_max is not None:
        parts.append(f"cap {h.memory_max / 1024 ** 3:.0f} GiB")
    w = weights_cache_note(h)
    if w:
        parts.append(w)
    return "host: " + ", ".join(parts) if parts else None


def weights_cache_note(h: HostEvidence) -> str | None:
    """Weight files cached around the request with the most reads (the streaming rule)."""
    reqs = [r for r in (h.speed, h.fill) if r is not None and r.weights_size is not None]
    if not reqs:
        return None
    r = max(reqs, key=lambda x: x.read_bytes)
    lo = min(r.weights_cached_before or 0, r.weights_cached_after or 0)
    return (f"weights cached {lo / 1e9:.1f} of {(r.weights_size or 0) / 1e9:.1f} GB "
            f"during the {r.read_bytes / 1e9:.1f} GB request")


def concurrent_note(c: sw.ConcurrentReport) -> str:
    """For N > 1 slots the row's tg is the decode rate (sum over requests); e2e is
    what the agents see: all tokens over wall time, prefill included."""
    return (f"{c.requests} req: e2e {_f(c.e2e_tps, '.1f')} tok/s; "
            f"tg min {_f(c.tg_min, '.1f')} mean {_f(c.tg_mean, '.1f')}; "
            f"pp mean {_f(c.pp_mean, '.0f')}")


def thinking_line(t: sw.ThinkingRun) -> str:
    """One thinking mode: speed sample, then fill, each with the reasoning length."""
    line = (f"{'':>12} thinking {t.mode}: pp {_f(t.prompt_tps, '.0f')} t/s · "
            f"tg {_f(t.gen_tps, '.1f')} t/s · draft {t.draft or '-'} · "
            f"reasoning {_f(t.reasoning_chars, 'd')} chars")
    if t.fill_error:
        line += f" | fill: {t.fill_error}"
    elif t.fill_tokens is not None:
        line += (f" | fill: pp {_f(t.fill_pp_tps, '.0f')} t/s · tg {_f(t.fill_tg_tps, '.1f')} "
                 f"t/s · draft {t.fill_draft or '-'} · reasoning "
                 f"{_f(t.fill_reasoning_chars, 'd')} chars")
    return line


def format_row(r: sw.ArmResult) -> str:
    ctx = r.granted_ctx if r.granted_ctx is not None else r.requested_ctx
    cells = (f"{r.label:>12}{r.slots or '-':>6}{_f(ctx, 'd') if ctx else '-':>9}{_f(r.load_s, '.0f'):>8}"
             f"{_f(r.vram_gib, '.2f'):>7}{_f(r.gtt_gib, '.2f'):>6}{_f(r.estimate_gib, '.2f'):>7}"
             f"{_f(r.gpu_free_gib, '.2f'):>6}{_f(r.prompt_tps, '.0f'):>8}"
             f"{_f(r.gen_tps, '.1f'):>8}{r.draft or '-':>9}{_host_cells(r)}  {r.verdict}")
    notes = []
    if r.concurrent is not None:
        notes.append(concurrent_note(r.concurrent))
    if r.clamped:
        per = " per slot" if (r.slots or 1) > 1 else ""
        notes.append(f"asked {r.target_ctx}{per}, got {r.granted_ctx}")
    if r.facts.server_projected_mib is not None:
        notes.append(f"server projected {r.facts.server_projected_mib / 1024:.2f} GiB")
    cpu = r.facts.cpu_model_mib()
    if cpu > 0:
        notes.append(f"{cpu / 1024:.2f} GiB weights on CPU")
    if r.facts.offloaded:
        n, total = r.facts.offloaded
        if n < total:
            notes.append(f"only {n}/{total} layers on GPU")
    if r.facts.fit_failure and not r.fit_skipped:
        notes.append(f"fit warning: {r.facts.fit_failure}")
    hn = host_note(r)
    if hn:
        notes.append(hn)
    cached = [v for v in r.page_cache_before.values() if v is not None]
    if r.page_cache_before:
        notes.append(f"{sum(cached) / 1e9:.1f} GB of the model files cached before launch"
                     if cached else "page cache of the model files unknown (fincore)")
    if notes:
        cells += "  (" + "; ".join(notes) + ")"
    if r.fill_tokens is not None or r.fill_error:
        if r.fill_error:
            cells += f"\n{'':>12} fill: {r.fill_error}"
        else:
            grow = ("" if r.fill_vram_gib is None or r.vram_gib is None
                    else f" ({r.fill_vram_gib - r.vram_gib:+.2f})")
            cells += (f"\n{'':>12} at {r.fill_tokens} tokens: VRAM "
                      f"{_f(r.fill_vram_gib, '.2f')}{grow} GTT {_f(r.fill_gtt_gib, '.2f')} · "
                      f"pp {_f(r.fill_pp_tps, '.0f')} t/s · tg {_f(r.fill_tg_tps, '.1f')} t/s"
                      + (f" · draft {r.fill_draft}" if r.fill_draft else "")
                      + (f" · read {r.host.fill.read_bytes / 1e9:.2f} GB"
                         if r.host is not None and r.host.fill is not None else ""))
            if r.fill_concurrent is not None:
                cells += f"  ({concurrent_note(r.fill_concurrent)})"
        if r.fill_edit_function:
            cells += (f"\n{'':>12} edit task: `{r.fill_edit_function}` ({r.fill_edit_source}), "
                      f"starts {_f(r.fill_edit_distance_tokens, 'd', '?')} tokens before the end")
    for t in r.thinking_runs:
        cells += "\n" + thinking_line(t)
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
    n = sw.explicit_parallel(best.settings) or 1
    if n > 1:
        print(f"persist it in configs/models/{model_id}.toml [presets.agents-{n}] "
              f"(start with run.py --preset agents-{n}):")
        print(f"  n_cpu_moe = {best.label}")
        for line in sw.slot_settings_lines(best.settings):
            print(f"  {line}")
        return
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

def moe_slot_keys(args: argparse.Namespace) -> dict[str, object] | None:
    """--slots on sweep moe: slot overrides for every arm, or None without --slots."""
    if args.slots is None:
        return None
    if args.slots < 1:
        raise CliError("--slots must be at least 1")
    if not args.ctx_size:
        raise CliError("--slots needs --ctx-size (the context per slot)")
    return sw.slot_overrides(args.slots, args.ctx_size, args.layout)


def slot_counts(args: argparse.Namespace, default: int) -> list[int]:
    """--slots, else the global config's slots; validated with --slot-ctx."""
    counts = args.slots or [default]
    if any(n < 1 for n in counts):
        raise CliError("--slots values must be at least 1")
    if args.slot_ctx < 1:
        raise CliError("--slot-ctx must be at least 1")
    return counts


def check_filler(args: argparse.Namespace) -> None:
    """--filler code changes only the fill; without --fill nothing would use it."""
    if args.filler != "books" and not args.fill:
        raise CliError("--filler code needs --fill (the speed sample has its own prompt)")


def run(args: argparse.Namespace) -> int:
    check_filler(args)  # before any config read or launch
    ctx = load_model_context(args, args.repo_root)
    model, backend, base, global_cfg = ctx.model, ctx.backend, ctx.settings, ctx.global_cfg
    mode = args.mode or global_cfg.default_mode
    image, binary, fit_bin = args.image, args.binary, None
    if args.build:
        bt = build_tools(args.repo_root, args.build)
        mode, image, binary, fit_bin = bt.mode, bt.image, bt.server, bt.fit_params
        print(f"using registered build {bt.label}")
    # Budget is fixed before the first launch (no server of ours running yet).
    budget = live_budget(args, global_cfg)
    opts = sw.SweepOptions(
        budget_gib=budget.gib, min_free_gib=budget.reserve_gib, max_tokens=args.max_tokens,
        prompt_tokens=args.prompt_tokens, generate=not args.no_generate,
        load_timeout_s=args.load_timeout, fill_pct=args.fill, fill_timeout_s=args.fill_timeout,
        thinking=args.thinking,
        host_budget_gib=budget.host_gib, stream_gib=global_cfg.stream_gb,
    )
    if args.fill is not None and not 0 < args.fill <= 98:
        raise CliError("--fill must be between 0 and 98 (percent of the granted context)")
    fill_sha = None
    fill_mismatches: list[int | str] = []
    if args.fill:
        text_filler = load_filler(args.repo_root, args.filler)
        opts.fill_text, fill_sha = text_filler.text, text_filler.sha256
        fill_mismatches = list(text_filler.mismatches)
        if isinstance(text_filler, CodeFiller):
            opts.fill_anchors = text_filler.anchors

    stop_when = lambda r: False  # noqa: E731
    if args.sweep_kind == "ctx":
        arms = sw.ctx_arms(args.values)
    elif args.sweep_kind == "moe":
        arms = sw.moe_arms(args.values, args.ctx_size, args.floor, moe_slot_keys(args))
        if not args.keep_going:
            stop_when = sw.moe_should_stop
    elif args.sweep_kind == "slots":
        arms = sw.slot_arms(slot_counts(args, global_cfg.slots), args.slot_ctx, args.layout)
    else:
        arms = [sw.fit_arm(args.fit_target, args.fit_ctx)]

    caps = getattr(args, "ram_cap", None)
    if caps:
        if any(c <= 0 for c in caps):
            raise CliError("--ram-cap values must be positive (GiB)")
        reason = "containers run in the runtime's cgroup" if mode == "container" \
            else sw.scope_unavailable()
        if reason:
            raise CliError(f"--ram-cap needs a native launch in a scope with the memory "
                           f"controller: {reason}")
        arms = sw.with_caps(arms, caps)

    projector: Projector | None
    main_gguf: Path | None = None
    try:
        facts = local_model(ctx)
        main_gguf = facts.path
        projector = make_projector(ctx, facts, binary=fit_bin)
    except CliError as exc:
        projector = None
        print(f"(no projection column: {exc})", file=sys.stderr)

    opts.cold = bool(getattr(args, "cold", False))
    opts.page_files = page_files(ctx, main_gguf)
    opts.weight_files = weight_files(ctx, main_gguf)

    try:
        env = sw.make_env(global_cfg=global_cfg, model=model, backend=backend, mode=mode,
                          state_dir=args.repo_root / "state", image=image,
                          binary=binary)
    except sw.SweepError as exc:
        raise CliError(str(exc)) from exc

    print(f"{model.id} · {backend}/{mode} · {budget.describe()}")
    print(budget.describe_host())
    print(f"page cache: {opts.page_cache}"
          + (" (model files dropped before every launch)" if opts.cold else ""))
    print("VRAM/GTT = this server's own allocation; proj = llama-fit-params projection "
          "(+ computed MTP draft context; excludes mmproj); free = whole GPU after load;\n"
          "RAM = resident host memory of the server's cgroup (anon + shmem, GiB); "
          "rd GB = most bytes one measured request read from storage (load excluded);\n"
          "slots = as the server reports them; ctx = context per slot (/props);\n"
          "with N > 1 slots, N requests run at once: tg = decode rate summed over them, "
          "pp = mean per request\n")
    print(HEADER)

    try:
        results = sw.run_arms(env, base, arms, global_cfg.port, opts,
                              estimate=sw.projection_estimator(projector),
                              on_result=lambda r: print(format_row(r), flush=True),
                              stop_when=stop_when)
    except sw.SweepError as exc:
        raise CliError(str(exc)) from exc
    except KeyboardInterrupt:
        print("\ninterrupted (the current arm's server was stopped)", file=sys.stderr)
        return 130

    if caps and args.sweep_kind in ("ctx", "moe"):
        print(f"\nRAM-cap sweep: compare the rows per cap; no {args.sweep_kind} suggestion")
    elif args.sweep_kind == "ctx":
        _print_ctx_summary(results, budget.gib)
    elif args.sweep_kind == "moe":
        _print_moe_summary(results, model.id)
    elif args.sweep_kind == "slots":
        pass  # the rows are the comparison: per layout VRAM, verdict and concurrent speed
    else:
        _print_fit_summary(results, model.id, args.fit_target)

    meta = {"model": model.id, "backend": backend, "mode": mode, "kind": args.sweep_kind,
            "budget_gib": budget.gib, "reserve_gib": budget.reserve_gib,
            "stream_gb": global_cfg.stream_gb,
            "fill_pct": args.fill, "filler_sha256": fill_sha,
            "filler_kind": args.filler if args.fill else None,
            "filler_mismatches": fill_mismatches, "thinking": args.thinking,
            "ram_caps_gib": caps or None, "page_cache": opts.page_cache}
    if args.sweep_kind == "slots":
        meta["slot_ctx"] = args.slot_ctx
    if args.json:
        args.json.write_text(sw.results_to_json(results, meta))
        print(f"\nwrote {args.json}")
    if not args.no_save and results:
        path = results_store.save(
            args.repo_root / "results", model.id, f"sweep-{args.sweep_kind}",
            {**meta, "settings": base, "arms": sw.arm_dicts(results)},
            model_files=model_files(ctx, main_gguf),
            evidence_fn=lambda: results_store.evidence(
                budget.gpu, global_cfg=global_cfg, meminfo=budget.meminfo,
                host_gib=budget.host_gib))
        print(f"\nsaved {path.relative_to(args.repo_root)}")
    return 0
