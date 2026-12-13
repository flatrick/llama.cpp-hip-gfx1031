"""`llamactl plan` — instant fit projection via llama-fit-params (no server launch).

Dense model: the largest context that fits the budget, per KV cache type.
MoE model:   for each context, the smallest n_cpu_moe that fits (= the most
             experts kept in VRAM), plus the largest context at the configured
             n_cpu_moe.

The budget is total VRAM - VRAM in use now - reserve. Memory llama-fit-params
cannot see (MTP/draft context, vision projector) is subtracted as an explicit,
printed margin; confirm the answer with `llamactl sweep`.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llamactl.cli_common import (
    CliError,
    add_budget_args,
    add_model_args,
    live_budget,
    load_model_context,
    local_model,
    model_files,
    make_projector,
)
from llamactl.core import results
from llamactl.core.project import (
    Projection,
    ProjectionError,
    Projector,
    fits,
    max_ctx,
    min_n_cpu_moe,
    unprojected,
)

DEFAULT_CTXS = (32768, 65536, 131072, 262144)
# Measured margins for memory llama-fit-params does not project (GiB).
MTP_MARGIN_GIB = 0.75     # server logged 661 MiB MTP context on Qwen3.6-35B-A3B-MTP
MMPROJ_MARGIN_GIB = 1.10  # a 9B model's projector measured 1.095 GiB (more than its file)


def add_parser(sub: argparse._SubParsersAction, repo_root: Path) -> None:
    p = sub.add_parser("plan", help="instant projection: largest ctx / smallest n_cpu_moe that fits")
    add_model_args(p)
    add_budget_args(p)
    p.add_argument("--ctx", type=int, nargs="+", metavar="N",
                   help="context sizes to plan for (default: 32k..262k up to the trained ctx)")
    p.add_argument("--cache", nargs="+", metavar="TYPE",
                   help="KV cache types to compare, e.g. --cache q8_0 f16 (default: configured)")
    p.add_argument("--extra", type=float, metavar="GIB",
                   help="margin for memory the projection can't see (default: auto from "
                        "spec_type / mmproj)")
    p.add_argument("--json", type=Path, metavar="PATH", help="also write the plan as JSON")
    p.add_argument("--no-save", action="store_true", help="don't write results/")
    p.set_defaults(repo_root=repo_root, func=run)


def _gib(mib: float) -> float:
    return mib / 1024


def projection_margin(settings: dict[str, Any], gguf: Path) -> tuple[float, list[str]]:
    notes: list[str] = []
    margin = 0.0
    if "spec_type" in unprojected(settings) or "model_draft" in unprojected(settings):
        margin += MTP_MARGIN_GIB
        notes.append(f"+{MTP_MARGIN_GIB:.2f} GiB for the speculative/MTP draft context")
    has_mmproj = any(p.name.lower().startswith("mmproj") for p in gguf.parent.glob("*.gguf"))
    if (has_mmproj or settings.get("mmproj")) and not settings.get("no_mmproj"):
        margin += MMPROJ_MARGIN_GIB
        notes.append(f"+{MMPROJ_MARGIN_GIB:.2f} GiB for the vision projector (set no_mmproj "
                     "= true if you don't need images)")
    return margin, notes


def _row(p: Projection, extra_gib: float) -> str:
    return (f"{_gib(p.gpu_self) + extra_gib:>8.2f}  "
            f"({_gib(p.gpu_model):.2f} + {_gib(p.gpu_context):.2f} + {_gib(p.gpu_compute):.2f})"
            f"{p.host_self_gib:>9.2f}")


def _cache_variants(settings: dict[str, Any], caches: list[str] | None) -> list[dict[str, Any]]:
    if not caches:
        return [settings]
    return [{**settings, "cache_type_k": c, "cache_type_v": c} for c in caches]


def _cache_label(s: dict[str, Any]) -> str:
    k, v = s.get("cache_type_k", "f16"), s.get("cache_type_v", "f16")
    return k if k == v else f"{k}/{v}"


def run(args: argparse.Namespace) -> int:
    ctx = load_model_context(args, args.repo_root)
    facts = local_model(ctx)
    budget = live_budget(args, ctx.global_cfg)
    proj = make_projector(ctx, facts)
    settings = ctx.settings

    if args.extra is not None:
        extra, notes = args.extra, [f"+{args.extra:.2f} GiB margin (--extra)"]
    else:
        extra, notes = projection_margin(settings, facts.path)
    usable_mib = (budget.gib - extra) * 1024

    kind = (f"MoE {facts.expert_count} experts ({facts.expert_used} active)"
            if facts.is_moe else "dense")
    mtp = f", {facts.nextn_layers} MTP layer(s)" if facts.nextn_layers else ""
    print(f"{ctx.model.id} · {facts.name} · {kind}, {facts.block_count} layers{mtp}, "
          f"trained ctx {facts.ctx_train}")
    print(budget.describe())
    print("projection: llama-fit-params, GPU = model + context + compute; host = system RAM")
    for n in notes:
        print(f"  margin {n}")
    if budget.gib - extra <= 0:
        raise CliError("no VRAM left after reserve and margins; lower --reserve or free VRAM")

    ctx_cap = facts.ctx_train or 262144
    if args.ctx:
        ctxs = sorted(set(args.ctx))
    else:
        ctxs = sorted({c for c in DEFAULT_CTXS if c <= ctx_cap}
                      | ({settings["ctx_size"]} if settings.get("ctx_size") else set()))
    plan: dict[str, Any] = {"model": ctx.model.id, "budget_gib": budget.gib, "margin_gib": extra,
                            "facts": {k: str(v) if isinstance(v, Path) else v
                                      for k, v in asdict(facts).items()},
                            "rows": []}
    try:
        if facts.is_moe:
            _plan_moe(args, ctx.model.id, proj, settings, facts.block_count, ctxs, usable_mib,
                      extra, ctx_cap, plan)
        else:
            _plan_dense(args, ctx.model.id, proj, settings, usable_mib, extra, ctx_cap, plan)
    except ProjectionError as exc:
        raise CliError(f"llama-fit-params failed: {exc}") from exc

    print(f"\n({proj.calls} llama-fit-params calls)")
    plan["settings"] = settings
    plan["fit_params_calls"] = proj.calls
    if args.json:
        args.json.write_text(json.dumps(plan, indent=2, default=str))
        print(f"wrote {args.json}")
    if not args.no_save:
        path = results.save(args.repo_root / "results", ctx.model.id, "plan", plan,
                            model_files=model_files(ctx, facts.path),
                            evidence_fn=lambda: results.evidence(
                                budget.gpu, global_cfg=ctx.global_cfg, meminfo=budget.meminfo,
                                host_gib=budget.host_gib))
        print(f"saved {path.relative_to(args.repo_root)}")
    return 0


def _plan_moe(args: argparse.Namespace, model_id: str, proj: Projector, settings: dict[str, Any],
              n_layers: int, ctxs: list[int], usable_mib: float, extra: float, ctx_cap: int,
              plan: dict[str, Any]) -> None:
    variants = _cache_variants(settings, args.cache)
    print(f"\nexperts in VRAM vs context — smallest n_cpu_moe that fits "
          f"(0 = all experts on GPU, {n_layers} = all on CPU):")
    print(f"{'KV':>6}{'ctx':>9}{'n_cpu_moe':>11}{'GPU GiB':>10}  (model + ctx + compute){'host GiB':>9}")
    best: dict[int, int] = {}
    for s in variants:
        lo_hint = 0  # ctxs ascend; a larger context never needs fewer CPU layers
        for c in ctxs:
            r = min_n_cpu_moe(proj, {**s, "ctx_size": c}, usable_mib, n_layers, lo_hint)
            if r is None:
                print(f"{_cache_label(s):>6}{c:>9}{'-':>11}  does not fit even with all experts on CPU")
                plan["rows"].append({"cache": _cache_label(s), "ctx": c, "n_cpu_moe": None})
                continue
            n, p = r
            lo_hint = n
            best.setdefault(c, n)
            print(f"{_cache_label(s):>6}{c:>9}{n:>11}{_row(p, extra)}")
            plan["rows"].append({"cache": _cache_label(s), "ctx": c, "n_cpu_moe": n,
                                 "gpu_gib": _gib(p.gpu_self) + extra, "host_gib": p.host_self_gib})

    conf_ctx, conf_n = settings.get("ctx_size"), settings.get("n_cpu_moe")
    if conf_ctx and conf_n is not None:
        p = proj.project(settings)
        verdict = "fits" if fits(p, usable_mib) else "DOES NOT FIT"
        print(f"\nconfigured (ctx {conf_ctx}, n_cpu_moe {conf_n}, KV {_cache_label(settings)}): "
              f"{_gib(p.gpu_self) + extra:.2f} GiB → {verdict}")
        mc = max_ctx(proj, settings, usable_mib, ctx_cap=ctx_cap)
        if mc:
            print(f"largest context at n_cpu_moe {conf_n}: {mc[0]}")

    target = (args.ctx[0] if args.ctx and len(args.ctx) == 1 else conf_ctx) or ctxs[-1]
    n = best.get(target)
    if n is not None:
        print(f"\nsuggested for configs/models/{model_id}.toml [settings]:")
        print(f"  ctx_size = {target}\n  n_cpu_moe = {n}")
        vals = " ".join(str(v) for v in sorted({min(n + 1, n_layers), n, max(n - 1, 0)},
                                               reverse=True))
        print(f"confirm with real launches (measured VRAM, spill and speed):\n"
              f"  python -m llamactl sweep moe {model_id} --ctx-size {target} --values {vals}")


def _plan_dense(args: argparse.Namespace, model_id: str, proj: Projector,
                settings: dict[str, Any], usable_mib: float, extra: float, ctx_cap: int,
                plan: dict[str, Any]) -> None:
    variants = _cache_variants(settings, args.cache)
    print(f"\nlargest context that fits (trained ctx {ctx_cap}):")
    print(f"{'KV':>6}{'max ctx':>10}{'GPU GiB':>10}  (model + ctx + compute){'host GiB':>9}")
    first: int | None = None
    for s in variants:
        r = max_ctx(proj, s, usable_mib, ctx_cap=ctx_cap)
        if r is None:
            print(f"{_cache_label(s):>6}{'-':>10}  does not fit at 4096 — try a smaller quant "
                  "or n_gpu_layers")
            plan["rows"].append({"cache": _cache_label(s), "max_ctx": None})
            continue
        c, p = r
        first = first if first is not None else c
        print(f"{_cache_label(s):>6}{c:>10}{_row(p, extra)}")
        plan["rows"].append({"cache": _cache_label(s), "max_ctx": c,
                             "gpu_gib": _gib(p.gpu_self) + extra})
    conf_ctx = settings.get("ctx_size")
    if conf_ctx:
        p = proj.project(settings)
        verdict = "fits" if fits(p, usable_mib) else "DOES NOT FIT"
        print(f"\nconfigured (ctx {conf_ctx}, KV {_cache_label(settings)}): "
              f"{_gib(p.gpu_self) + extra:.2f} GiB → {verdict}")
    if first:
        print(f"\nsuggested for configs/models/{model_id}.toml [settings]:\n  ctx_size = {first}")
        lo = max(4096, first // 2 // 4096 * 4096)
        print(f"confirm with real launches:\n"
              f"  python -m llamactl sweep ctx {model_id} --values {lo} {first}")
