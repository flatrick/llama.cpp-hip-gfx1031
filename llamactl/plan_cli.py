"""`llamactl plan` — instant fit projection via llama-fit-params (no server launch).

Dense model: the largest context that fits the budget, per KV cache type.
MoE model:   for each context, the smallest n_cpu_moe that fits (= the most
             experts kept in VRAM), plus the largest context at the configured
             n_cpu_moe.

The budget is total VRAM - VRAM in use now - reserve. Memory llama-fit-params
cannot see (MTP/draft context, vision projector, MoE expert cache) is subtracted as an explicit,
printed margin; confirm the answer with `llamactl sweep`.

Host memory is split into resident (host KV and compute buffers, plus the
weights kept on the CPU unless they are mmap'd) and streamed (mmap'd weights
and shards, which the kernel may drop and read back from storage). A row whose
resident memory exceeds the host RAM budget is `ram-over` and never suggested.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llamactl.cli_common import (
    CliError,
    ModelContext,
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
    host_split,
    is_mtp,
    min_n_cpu_moe,
    moe_cache_mib,
    unprojected,
)

DEFAULT_CTXS = (32768, 65536, 131072, 262144)
# Measured margins for memory llama-fit-params does not project (GiB).
MTP_MARGIN_GIB = 0.75     # separate draft model (model_draft) or a non-MTP spec_type
# VRAM grew 0.64-0.68 GiB during an 8.7k-token request on qwen4-35b-a3b-ple with
# MTP, in both load modes; source not identified (design D8).
REQUEST_GROWTH_GIB = 0.75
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
                   help="margin for memory the projection can't see, replacing the automatic "
                        "ones (spec_type, mmproj, moe_cache_mib)")
    p.add_argument("--json", type=Path, metavar="PATH", help="also write the plan as JSON")
    p.add_argument("--no-save", action="store_true", help="don't write results/")
    p.set_defaults(repo_root=repo_root, func=run)


def _gib(mib: float) -> float:
    return mib / 1024


def projection_margin(settings: dict[str, Any], gguf: Path) -> tuple[float, list[str]]:
    notes: list[str] = []
    margin = 0.0
    if is_mtp(settings):
        margin += REQUEST_GROWTH_GIB
        notes.append("MTP draft context (draft KV + compute + h_nextn) computed per row, "
                     "included in GPU GiB")
        notes.append(f"+{REQUEST_GROWTH_GIB:.2f} GiB for VRAM growth during requests "
                     "(measured with MTP)")
    elif "spec_type" in unprojected(settings) or "model_draft" in unprojected(settings):
        margin += MTP_MARGIN_GIB
        notes.append(f"+{MTP_MARGIN_GIB:.2f} GiB for the speculative draft context")
    cache_mib = moe_cache_mib(settings)
    if cache_mib:
        margin += cache_mib / 1024
        notes.append(f"+{cache_mib / 1024:.2f} GiB for the MoE expert cache (moe_cache_mib)")
    has_mmproj = any(p.name.lower().startswith("mmproj") for p in gguf.parent.glob("*.gguf"))
    if (has_mmproj or settings.get("mmproj")) and not settings.get("no_mmproj"):
        margin += MMPROJ_MARGIN_GIB
        notes.append(f"+{MMPROJ_MARGIN_GIB:.2f} GiB for the vision projector (set no_mmproj "
                     "= true if you don't need images)")
    return margin, notes


class HostCheck:
    """Splits a projection's Host row into resident and streamed memory and
    compares resident memory with the host RAM budget (None: unknown, no check)."""

    def __init__(self, settings: dict[str, Any], shard_bytes: int,
                 budget_gib: float | None) -> None:
        self.settings, self.shard_bytes, self.budget_gib = settings, shard_bytes, budget_gib

    def split(self, p: Projection, settings: dict[str, Any] | None = None) -> tuple[float, float]:
        """(resident, streamed) in GiB."""
        res, streamed = host_split(p, settings or self.settings, self.shard_bytes)
        return _gib(res), _gib(streamed)

    def ram_over(self, p: Projection, settings: dict[str, Any] | None = None) -> bool:
        return self.budget_gib is not None and self.split(p, settings)[0] > self.budget_gib

    def fields(self, p: Projection, settings: dict[str, Any] | None = None) -> dict[str, Any]:
        res, streamed = self.split(p, settings)
        return {"host_gib": p.host_self_gib, "host_resident_gib": res,
                "host_streamed_gib": streamed, "ram_over": self.ram_over(p, settings)}


HOST_HEADER = f"{'resident':>9}{'streamed':>9}"


def _row(p: Projection, extra_gib: float, host: HostCheck,
         settings: dict[str, Any] | None = None) -> str:
    res, streamed = host.split(p, settings)
    mark = "  ram-over" if host.ram_over(p, settings) else ""
    return (f"{_gib(p.gpu_self) + extra_gib:>8.2f}  "
            f"({_gib(p.gpu_model):.2f} + {_gib(p.gpu_context):.2f} + {_gib(p.gpu_compute):.2f}"
            + (f" + draft {_gib(p.gpu_draft):.2f}" if p.gpu_draft else "") + ")"
            f"{res:>9.2f}{streamed:>9.2f}{mark}")


def shard_bytes(ctx: ModelContext) -> int:
    """Summed size of the config's shards (missing files count 0)."""
    total = 0
    for p in ctx.model.shards:
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return total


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
    print(budget.describe_host())
    print("projection: llama-fit-params, GPU = model + context + compute; host GiB: resident "
          "(must fit RAM) and streamed (mmap'd weights and shards, read from storage on demand)")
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
    host = HostCheck(settings, shard_bytes(ctx), budget.host_gib)
    plan: dict[str, Any] = {"model": ctx.model.id, "budget_gib": budget.gib, "margin_gib": extra,
                            "host_budget_gib": budget.host_gib,
                            "facts": {k: str(v) if isinstance(v, Path) else v
                                      for k, v in asdict(facts).items()},
                            "rows": []}
    try:
        if facts.is_moe:
            _plan_moe(args, ctx.model.id, proj, settings, facts.block_count, ctxs, usable_mib,
                      extra, ctx_cap, plan, host)
        else:
            _plan_dense(args, ctx.model.id, proj, settings, usable_mib, extra, ctx_cap, plan,
                        host)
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
              plan: dict[str, Any], host: HostCheck) -> None:
    variants = _cache_variants(settings, args.cache)
    print(f"\nexperts in VRAM vs context — smallest n_cpu_moe that fits "
          f"(0 = all experts on GPU, {n_layers} = all on CPU):")
    print(f"{'KV':>6}{'ctx':>9}{'n_cpu_moe':>11}{'GPU GiB':>10}  (model + ctx + compute [+ draft])"
          f"{HOST_HEADER}")
    best: dict[int, int] = {}
    ram_over: dict[int, bool] = {}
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
            ram_over.setdefault(c, host.ram_over(p, s))
            print(f"{_cache_label(s):>6}{c:>9}{n:>11}{_row(p, extra, host, s)}")
            plan["rows"].append({"cache": _cache_label(s), "ctx": c, "n_cpu_moe": n,
                                 "gpu_gib": _gib(p.gpu_self) + extra, **host.fields(p, s)})

    conf_ctx, conf_n = settings.get("ctx_size"), settings.get("n_cpu_moe")
    if conf_ctx and conf_n is not None:
        p = proj.project(settings)
        verdict = "fits" if fits(p, usable_mib) else "DOES NOT FIT"
        verdict += ", ram-over" if host.ram_over(p) else ""
        print(f"\nconfigured (ctx {conf_ctx}, n_cpu_moe {conf_n}, KV {_cache_label(settings)}): "
              f"{_gib(p.gpu_self) + extra:.2f} GiB → {verdict}")
        mc = max_ctx(proj, settings, usable_mib, ctx_cap=ctx_cap)
        if mc:
            print(f"largest context at n_cpu_moe {conf_n}: {mc[0]}")

    target = (args.ctx[0] if args.ctx and len(args.ctx) == 1 else conf_ctx) or ctxs[-1]
    n = best.get(target)
    if n is not None and ram_over.get(target):
        # A larger n_cpu_moe only moves more experts to the CPU: no row for this
        # context fits RAM.
        print(f"\nno suggestion: ctx {target} at n_cpu_moe {n} is ram-over (host resident "
              f"memory above the {host.budget_gib:.2f} GiB RAM budget)"
              + _mmap_hint(host.settings))
    elif n is not None:
        print(f"\nsuggested for configs/models/{model_id}.toml [settings]:")
        print(f"  ctx_size = {target}\n  n_cpu_moe = {n}")
        vals = " ".join(str(v) for v in sorted({min(n + 1, n_layers), n, max(n - 1, 0)},
                                               reverse=True))
        print(f"confirm with real launches (measured VRAM, spill and speed):\n"
              f"  python -m llamactl sweep moe {model_id} --ctx-size {target} --values {vals}")


def _plan_dense(args: argparse.Namespace, model_id: str, proj: Projector,
                settings: dict[str, Any], usable_mib: float, extra: float, ctx_cap: int,
                plan: dict[str, Any], host: HostCheck) -> None:
    variants = _cache_variants(settings, args.cache)
    print(f"\nlargest context that fits (trained ctx {ctx_cap}):")
    print(f"{'KV':>6}{'max ctx':>10}{'GPU GiB':>10}  (model + ctx + compute){HOST_HEADER}")
    first: int | None = None
    for s in variants:
        r = max_ctx(proj, s, usable_mib, ctx_cap=ctx_cap)
        if r is None:
            print(f"{_cache_label(s):>6}{'-':>10}  does not fit at 4096 — try a smaller quant "
                  "or n_gpu_layers")
            plan["rows"].append({"cache": _cache_label(s), "max_ctx": None})
            continue
        c, p = r
        over = host.ram_over(p, s)
        if not over:
            first = first if first is not None else c
        print(f"{_cache_label(s):>6}{c:>10}{_row(p, extra, host, s)}")
        plan["rows"].append({"cache": _cache_label(s), "max_ctx": c,
                             "gpu_gib": _gib(p.gpu_self) + extra, **host.fields(p, s)})
    conf_ctx = settings.get("ctx_size")
    if conf_ctx:
        p = proj.project(settings)
        verdict = "fits" if fits(p, usable_mib) else "DOES NOT FIT"
        verdict += ", ram-over" if host.ram_over(p) else ""
        print(f"\nconfigured (ctx {conf_ctx}, KV {_cache_label(settings)}): "
              f"{_gib(p.gpu_self) + extra:.2f} GiB → {verdict}")
    if first is None and plan["rows"] and all(r.get("ram_over") for r in plan["rows"]
                                              if r.get("max_ctx")):
        print(f"\nno suggestion: every row is ram-over (host resident memory above the "
              f"{host.budget_gib:.2f} GiB RAM budget)" + _mmap_hint(host.settings))
    if first:
        print(f"\nsuggested for configs/models/{model_id}.toml [settings]:\n  ctx_size = {first}")
        lo = max(4096, first // 2 // 4096 * 4096)
        print(f"confirm with real launches:\n"
              f"  python -m llamactl sweep ctx {model_id} --values {lo} {first}")


def _mmap_hint(settings: dict[str, Any]) -> str:
    if settings.get("load_mode") in (None, "auto", "mmap"):
        return ""
    return (f"; load_mode = \"{settings['load_mode']}\" pins the CPU-side weights in RAM, "
            "load_mode = \"mmap\" streams them instead")
