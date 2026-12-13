"""`llamactl machine` — what this machine can give a model right now."""
from __future__ import annotations

import argparse
from pathlib import Path

from llamactl.cli_common import CliError, add_budget_args, live_budget
from llamactl.core.config import ConfigError, load_global
from llamactl.core.machine import TOOLS, gpu_processes, rocm_version, tool_info


def add_parser(sub: argparse._SubParsersAction, repo_root: Path) -> None:
    p = sub.add_parser("machine", help="GPU memory and RAM now, other VRAM users, budgets, llama.cpp tools")
    add_budget_args(p)
    p.set_defaults(repo_root=repo_root, func=run)


def run(args: argparse.Namespace) -> int:
    try:
        g = load_global(args.repo_root / "configs" / "llamactl.toml")
    except ConfigError as exc:
        raise CliError(str(exc)) from exc
    budget = live_budget(args, g)
    gpu = budget.gpu
    if gpu:
        print(f"GPU {gpu.card}: VRAM {gpu.vram_total_gib:.2f} GiB total · "
              f"{gpu.vram_used_gib:.2f} used · {gpu.vram_free_gib:.2f} free · "
              f"GTT {gpu.gtt_used_gib:.2f} GiB used")
    print(budget.describe())
    m = budget.meminfo
    if m:
        print(f"RAM: {m.total_gib:.2f} GiB total · MemAvailable {m.available_gib:.2f} GiB · "
              f"swap {m.swap_total_kib / 1024 / 1024:.2f} GiB")
    print(budget.describe_host())

    procs = gpu_processes()
    print("\nVRAM held by processes you can inspect:")
    if procs:
        print(f"  {'pid':>7}  {'process':<20}{'VRAM GiB':>9}")
        for pr in procs[:12]:
            print(f"  {pr.pid:>7}  {pr.name:<20}{pr.vram_gib:>9.2f}")
    else:
        print("  (none readable)")
    print("  root-owned processes (some compositors, containers) are not listed; "
          "the sysfs total above is authoritative.")

    print("\nllama.cpp tools:")
    for name in TOOLS:
        t = tool_info(name)
        if not t.path:
            print(f"  {name:<17} not found")
            continue
        build = f"build {t.build} ({t.commit})" if t.build else "version unknown"
        gfx = ",".join(t.gfx_targets) or "-"
        print(f"  {name:<17} {t.path:<28} {build:<26} gfx {gfx}")
    import os
    print(f"\nkernel {os.uname().release} · ROCm {rocm_version() or '?'} · "
          f"defaults: backend {g.default_backend}, mode {g.default_mode}, port {g.port}")
    return 0
