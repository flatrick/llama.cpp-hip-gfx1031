"""`llamactl find` — projection → real launches → speed, in one go.

1. plan: llama-fit-params picks a candidate (MoE: smallest n_cpu_moe for the
   target context; dense: largest context) against the live budget.
2. confirm: real launches step from the candidate until the best setting that
   measures `ok` (optionally after `--fill`).
3. bench: speed of the winner at context depths, with the engine its settings
   call for (`bench --engine auto`): llama-server when it uses speculative
   decoding (MTP acceptance included) or the model has a shard (engram), else
   llama-bench.
4. report the winning keys; `--write` stores them in the model's TOML.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from llamactl.bench_cli import default_depths, server_header, server_payload, server_summary, summary
from llamactl.cli_common import (
    CliError,
    ModelContext,
    add_budget_args,
    add_cold_arg,
    add_model_args,
    build_tools,
    live_budget,
    load_filler,
    load_model_context,
    local_model,
    model_files,
    page_files,
    weight_files,
    make_projector,
)
from llamactl.core import bench as bn
from llamactl.core import find as fd
from llamactl.core import results as results_store
from llamactl.core import serverbench as sb
from llamactl.core import sweep as sw
from llamactl.core.config_edit import load_doc, save_doc, set_value, value_to_literal
from llamactl.core.project import ProjectionError, max_ctx, min_n_cpu_moe
from llamactl.plan_cli import HostCheck, projection_margin, shard_bytes
from llamactl.sweep_cli import HEADER, format_row


def add_parser(sub: argparse._SubParsersAction, repo_root: Path) -> None:
    p = sub.add_parser("find", help="plan → confirm with real launches → bench; --write saves it")
    add_model_args(p)
    add_budget_args(p)
    p.add_argument("--ctx", type=int, metavar="N",
                   help="target context (default: the model's ctx_size, else trained ctx); "
                        "with --slots, the context per slot (required then)")
    p.add_argument("--slots", type=int, metavar="N",
                   help="find settings for N parallel slots; --write then stores them in "
                        "[presets.agents-N], not [settings]")
    p.add_argument("--layout", choices=sw.LAYOUTS, default="split",
                   help="KV layout with --slots (default: split)")
    p.add_argument("--cache", metavar="TYPE", help="KV cache type for K and V, e.g. q8_0")
    p.add_argument("--fill", type=float, metavar="PCT",
                   help="confirm each arm after filling PCT%% of the context (slow, safest)")
    p.add_argument("--extra", type=float, metavar="GIB",
                   help="projection margin override (see `plan`)")
    p.add_argument("--allow-streaming", action="store_true",
                   help="accept a `streaming` arm (weights read from storage per request) "
                        "as the winner; default: only `ok` wins and streaming stops the search")
    add_cold_arg(p)
    p.add_argument("--no-bench", action="store_true", help="skip the speed step")
    p.add_argument("--depths", type=int, nargs="+", metavar="N", help="bench depths")
    p.add_argument("--write", action="store_true",
                   help="write the winning settings into configs/models/<id>.toml")
    p.add_argument("--mode", choices=["container", "native"], help="default: llamactl.toml")
    p.add_argument("--image", help="container image override")
    p.add_argument("--binary", help="native llama-server path (default: PATH)")
    p.add_argument("--build", metavar="SPEC",
                   help="use a registered build (tag, sha prefix or ref; see `llamactl builds`)")
    p.add_argument("--load-timeout", type=float, default=900.0, metavar="S")
    p.add_argument("--no-save", action="store_true", help="don't write results/")
    p.set_defaults(repo_root=repo_root, func=run)


def tuned_keys(is_moe: bool, cache: bool, slots: bool) -> tuple[str, ...]:
    """The keys `find` varies and `--write` stores."""
    keys: tuple[str, ...] = ("ctx_size", "n_cpu_moe") if is_moe else ("ctx_size",)
    if cache:
        keys += ("cache_type_k", "cache_type_v")
    if slots:
        keys += ("parallel", "kv_unified", "no_kv_unified")
    return keys


def check_not_fixed(fixed: dict[str, Any], keys: tuple[str, ...], path: Path) -> None:
    """Top-level keys are fixed for the model id: `find` must not tune them, and
    `--write` would put a second copy in [settings], which fails to load."""
    clash = [k for k in keys if k in fixed]
    if clash:
        names = ", ".join(clash)
        raise CliError(f"{path}: {names} {'is' if len(clash) == 1 else 'are'} set at the top "
                       "level, which fixes it for this model id, so find cannot tune it; "
                       f"move {names} into [settings] to let find search it")


def write_settings(path: Path, backends: dict[str, dict[str, Any]], backend: str,
                   values: dict[str, Any]) -> list[str]:
    """Store values in the model TOML (comments preserved); returns 'section.key = v'."""
    doc = load_doc(path)
    written = []
    for key, value in values.items():
        section = fd.target_section(backends, backend, key)
        lit = value_to_literal(value)
        set_value(doc, section, key, lit)
        written.append(f"[{section}] {key} = {lit}")
    save_doc(path, doc)
    return written


def write_preset(path: Path, backends: dict[str, dict[str, Any]], backend: str, name: str,
                 values: dict[str, Any]) -> list[str]:
    """Store values in [presets.<name>] (comments preserved). Refuses, writing nothing,
    when [backends.<backend>] sets one of the keys to another value: it would override
    the preset at resolution."""
    conflicts = fd.preset_conflicts(backends, backend, values)
    if conflicts:
        raise CliError(f"[backends.{backend}] sets {', '.join(conflicts)}, which would override "
                       f"[presets.{name}]; move it to [settings] or remove it, then re-run")
    doc = load_doc(path)
    written = []
    for key, value in values.items():
        lit = value_to_literal(value)
        set_value(doc, f"presets.{name}", key, lit)
        written.append(f"[presets.{name}] {key} = {lit}")
    save_doc(path, doc)
    return written


def run(args: argparse.Namespace) -> int:
    ctx = load_model_context(args, args.repo_root)
    facts = local_model(ctx)
    budget = live_budget(args, ctx.global_cfg)
    mode = args.mode or ctx.global_cfg.default_mode
    image, binary, fit_bin, bench_bin = args.image, args.binary, None, shutil.which("llama-bench")
    build_label = None
    if args.build:
        bt = build_tools(args.repo_root, args.build)
        mode, image, binary, fit_bin, bench_bin = bt.mode, bt.image, bt.server, bt.fit_params, bt.bench
        build_label = bt.label
    proj = make_projector(ctx, facts, binary=fit_bin)
    base = dict(ctx.settings)
    if args.cache:
        base["cache_type_k"] = base["cache_type_v"] = args.cache
    n_slots = args.slots or 1
    if args.slots is not None:
        if args.slots < 1:
            raise CliError("--slots must be at least 1")
        if not args.ctx:
            raise CliError("--slots needs --ctx (the context per slot)")
        base.update({"parallel": args.slots, **sw.layout_keys(args.layout)})
    keys = tuned_keys(facts.is_moe, bool(args.cache), args.slots is not None)
    check_not_fixed(ctx.model.fixed, keys, ctx.model.path)
    extra, notes = ((args.extra, [f"+{args.extra:.2f} GiB (--extra)"])
                    if args.extra is not None else projection_margin(base, facts.path))
    usable_mib = (budget.gib - extra) * 1024
    target = args.ctx or base.get("ctx_size") or facts.ctx_train or 32768  # per slot

    print(f"{ctx.model.id} · {facts.name} · {'MoE' if facts.is_moe else 'dense'} · "
          f"{ctx.backend}/{mode}")
    print(budget.describe())
    print(budget.describe_host())
    host = HostCheck(base, shard_bytes(ctx), budget.host_gib)
    if build_label:
        print(f"using registered build {build_label}")
    if n_slots > 1:
        print(f"{n_slots} slots × {target} tokens ({args.layout} KV, ctx_size {n_slots * target})")
    for n in notes:
        print(f"  projection margin {n}")

    # 1. projection
    n0 = c0 = 0
    try:
        if facts.is_moe:
            r = min_n_cpu_moe(proj, {**base, "ctx_size": target * n_slots}, usable_mib,
                              facts.block_count)
            if r is None:
                raise CliError(f"ctx {target} does not fit even with all experts on CPU; "
                               "lower --ctx or --reserve")
            n0 = r[0]
            print(f"\n1. plan: ctx {target} → n_cpu_moe {n0} projected "
                  f"({r[1].gpu_self_gib + extra:.2f} GiB with margin)")
            _host_note(host, r[1], {**base, "n_cpu_moe": n0})
        else:
            fits_at = max_ctx(proj, base, usable_mib, ctx_cap=facts.ctx_train or target)
            if fits_at is None:
                raise CliError("does not fit even at 4096 context")
            fits = fits_at[0] // n_slots  # per slot
            c0 = min(target, fits) if args.ctx else fits
            if args.ctx and args.ctx > fits:
                print(f"\nrequested ctx {args.ctx} is projected not to fit; "
                      f"largest is {fits}{' per slot' if n_slots > 1 else ''}")
            print(f"\n1. plan: largest projected context {fits}"
                  f"{' per slot' if n_slots > 1 else ''} → start at {c0}")
            _host_note(host, fits_at[1], base)
    except ProjectionError as exc:
        raise CliError(f"llama-fit-params failed: {exc}") from exc

    # 2. confirm with real launches
    try:
        env = sw.make_env(global_cfg=ctx.global_cfg, model=ctx.model, backend=ctx.backend,
                          mode=mode, state_dir=args.repo_root / "state", image=image,
                          binary=binary)
    except sw.SweepError as exc:
        raise CliError(str(exc)) from exc
    opts = sw.SweepOptions(budget_gib=budget.gib, min_free_gib=budget.reserve_gib,
                           load_timeout_s=args.load_timeout, fill_pct=args.fill,
                           host_budget_gib=budget.host_gib,
                           stream_gib=ctx.global_cfg.stream_gb,
                           allow_streaming=args.allow_streaming, cold=args.cold,
                           page_files=page_files(ctx, facts.path),
                           weight_files=weight_files(ctx, facts.path))
    if args.fill:
        opts.fill_text = load_filler(args.repo_root).text
    measured: list[sw.ArmResult] = []
    estimate = sw.projection_estimator(proj)

    def verify(label: str, overrides: dict[str, Any]) -> sw.ArmResult:
        [r] = sw.run_arms(env, base, [sw.Arm(label, overrides)], ctx.global_cfg.port, opts,
                          estimate=estimate)
        measured.append(r)
        sw.classify_all(measured, opts)  # spill compares GTT across all arms so far
        print(format_row(r), flush=True)
        return r

    print(f"\n2. confirm with real launches{' (fill ' + str(args.fill) + '%)' if args.fill else ''}:")
    print(HEADER)
    try:
        stop = fd.host_stop(args.allow_streaming)
        if facts.is_moe:
            res = fd.search_moe(n0, facts.block_count, verify, ctx=target * n_slots,
                                stop=stop, allow_streaming=args.allow_streaming)
        else:
            res = fd.search_dense(c0, verify, slots=n_slots, stop=stop,
                                  allow_streaming=args.allow_streaming)
    except sw.SweepError as exc:
        raise CliError(str(exc)) from exc

    payload: dict[str, Any] = {"backend": ctx.backend, "mode": mode, "build": build_label,
                               "target_ctx": target, "slots": n_slots,
                               "layout": args.layout if args.slots is not None else None,
                               "budget_gib": budget.gib, "reserve_gib": budget.reserve_gib,
                               "margin_gib": extra, "fill_pct": args.fill, "settings": base,
                               "allow_streaming": args.allow_streaming,
                               "page_cache": opts.page_cache,
                               "arms": sw.arm_dicts(measured), "winner": None, "bench": [],
                               "stopped": ({"label": res.stopped.label,
                                            "verdict": res.stopped.verdict}
                                           if res.stopped is not None else None)}
    if res.winner is None and res.stopped is not None:
        print("\n" + host_stop_message(res.stopped, base))
        _save(args, ctx, payload, budget, model_files(ctx, facts.path))
        return 1
    if res.winner is None:
        print("\nno setting measured ok; try a smaller --ctx, a lower --reserve, or "
              "`llamactl sweep` by hand")
        _save(args, ctx, payload, budget, model_files(ctx, facts.path))
        return 1
    win = res.winner
    winner = fd.winner_settings(win, keys)
    payload["winner"] = winner

    # 3. speed
    rows: list[bn.BenchRow] = []
    exe = bench_bin
    wset = {**base, **winner}
    engine = bn.select_engine(wset, shards=bool(ctx.model.shards))
    payload["bench_engine"] = engine
    if not args.no_bench and engine == "server":
        _server_speed(args, env, wset, ctx.global_cfg.port, payload, ctx.global_cfg.stream_gb,
                      opts.page_files, opts.weight_files)
    elif not args.no_bench and exe and mode == "native":
        depths = args.depths or default_depths(wset, 512, 128, facts.ctx_train)
        argv = bn.bench_argv(wset, depths=depths, n_prompt=512, n_gen=128, reps=2,
                             n_layers=facts.block_count)
        print(f"\n3. speed (llama-bench, depths {', '.join(map(str, depths))}):")
        try:
            rows = list(bn.run_bench(exe, str(facts.path), argv, backend=ctx.backend))
            for line in summary(rows):
                print(line)
        except bn.BenchError as exc:
            print(f"bench failed: {exc}", file=sys.stderr)
        payload["bench"] = rows
    elif not args.no_bench:
        print("\n3. speed: skipped (needs native mode and a llama-bench from the same build)")

    # 4. report / write
    print(f"\nresult for {ctx.model.id}:")
    for k, v in winner.items():
        print(f"  {k} = {value_to_literal(v)}")
    print(f"  measured {win.vram_gib or 0:.2f} GiB VRAM, {win.gpu_free_gib or 0:.2f} GiB GPU free "
          f"after load, tg {win.gen_tps or 0:.1f} t/s"
          + (f", {win.fill_tg_tps or 0:.1f} t/s at {win.fill_tokens} tokens"
             if win.fill_tokens else ""))
    if win.verdict == "streaming":
        h = win.host
        reads = h.max_request_read_bytes() if h is not None else None
        print(f"  it streams: one measured request read "
              f"{(reads or 0) / 1e9:.1f} GB from storage (above stream_gb "
              f"{ctx.global_cfg.stream_gb:g} GiB); accepted with --allow-streaming")
    if not args.fill:
        print("  (confirmed after load only; add --fill 80 to confirm with a nearly full context)")
    if n_slots > 1:
        print(f"  tg above is the decode rate of {n_slots} simultaneous requests; step 3 "
              "times one request")
    if args.write and args.slots is not None:
        name = f"agents-{args.slots}"
        for line in write_preset(ctx.model.path, ctx.model.backends, ctx.backend, name, winner):
            print(f"  wrote {line}")
        print(f"  start it with: python run.py --model {ctx.model.id} --preset {name}")
    elif args.write:
        for line in write_settings(ctx.model.path, ctx.model.backends, ctx.backend, winner):
            print(f"  wrote {line}")
    else:
        print("  add --write to store this in the model config")
    _save(args, ctx, payload, budget, model_files(ctx, facts.path))
    return 0


def _server_speed(args: argparse.Namespace, env: sw.SweepEnv, wset: dict[str, Any], port: int,
                  payload: dict[str, Any], stream_gib: float = 3.0,
                  files: tuple[Path, ...] = (),
                  weights: tuple[Path, ...] = ()) -> None:
    """Step 3 for speculative-decoding winners: the bench server engine (greedy,
    one rep), so the speed includes MTP and its acceptance."""
    opts = sb.ServerBenchOptions(depths=args.depths, load_timeout_s=args.load_timeout,
                                 stream_gib=stream_gib, cold=bool(getattr(args, "cold", False)),
                                 page_files=files, weight_files=weights)
    print(f"\n3. speed (llama-server; {server_header(opts.samplers, opts.effective_reps)}):")
    try:
        book = load_filler(args.repo_root)
    except CliError as exc:
        print(f"skipped: {exc}", file=sys.stderr)
        return
    try:
        res = sb.run_server_bench(env, wset, sb.variants(), port, opts, book)
    except sw.SweepError as exc:
        print(f"bench failed: {exc}", file=sys.stderr)
        return
    for line in server_summary(res, opts.samplers, opts.effective_reps)[1:]:
        print(line)
    sp = server_payload(res, opts.samplers, opts.effective_reps)
    payload["bench"] = sp["rows"]
    payload["bench_server"] = {k: v for k, v in sp.items() if k not in ("rows", "engine")}


def _save(args: argparse.Namespace, ctx: ModelContext, payload: dict[str, Any], budget: Any,
          files: list[dict[str, Any]]) -> None:
    if args.no_save:
        return
    path = results_store.save(args.repo_root / "results", ctx.model.id, "find", payload,
                              model_files=files,
                              evidence_fn=lambda: results_store.evidence(
                                  budget.gpu, global_cfg=ctx.global_cfg,
                                  meminfo=budget.meminfo, host_gib=budget.host_gib))
    print(f"saved {path.relative_to(args.repo_root)}")


def _host_note(host: HostCheck, p: Any, settings: dict[str, Any]) -> None:
    """The candidate's projected host memory; a note only, the measured arm decides."""
    res, streamed = host.split(p, settings)
    over = " → ram-over (projected)" if host.ram_over(p, settings) else ""
    print(f"   host RAM projected: {res:.2f} GiB resident, {streamed:.2f} GiB streamed{over}")


def host_stop_message(r: sw.ArmResult, settings: dict[str, Any]) -> str:
    """Why find stopped stepping: the target does not fit host RAM."""
    h = r.host
    if r.verdict == "ram-over":
        detail = (f"{h.resident_gib:.1f} GiB resident" if h is not None and h.resident_gib
                  is not None else "resident memory above the host budget")
        msg = (f"stopped at {r.label}: ram-over ({detail}); the target does not fit host RAM, "
               "and more n_cpu_moe only moves more weights to the CPU")
    else:
        reads = h.max_request_read_bytes() if h is not None else None
        msg = (f"stopped at {r.label}: streaming (a measured request read "
               f"{(reads or 0) / 1e9:.1f} GB from storage); the target does not fit host RAM "
               "without reading weights from storage; --allow-streaming accepts it")
    mode = settings.get("load_mode")
    if mode not in (None, "auto", "mmap"):
        msg += (f'\n  load_mode = "{mode}" pins the CPU-side weights in RAM; try '
                'load_mode = "mmap" (they are then streamed, not resident)')
    return msg
