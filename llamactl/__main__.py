"""llamactl — find settings that fit this machine and measure how fast they run.

Subcommands:
  machine               GPU memory now, other VRAM users, budget, tools
  plan                  instant projection via llama-fit-params (no launch)
  bench                 prefill/generation speed at context depths (llama-bench)
  sweep {ctx,moe,fit}   measured fit/speed sweeps (real launches)
  find                  plan → confirm with real launches → bench; --write saves it
  build / builds        other llama.cpp revisions for A/B (--build on sweep/find/bench)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    from llamactl import bench_cli, builds_cli, find_cli, machine_cli, plan_cli, sweep_cli
    from llamactl.cli_common import CliError

    parser = argparse.ArgumentParser(
        prog="llamactl",
        description="Find llama.cpp settings that fit this machine and measure their speed.",
    )
    sub = parser.add_subparsers(dest="command")
    machine_cli.add_parser(sub, REPO_ROOT)
    plan_cli.add_parser(sub, REPO_ROOT)
    bench_cli.add_parser(sub, REPO_ROOT)
    sweep_cli.add_parser(sub, REPO_ROOT)
    find_cli.add_parser(sub, REPO_ROOT)
    builds_cli.add_parser(sub, REPO_ROOT)

    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 0
    try:
        return func(args)
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
