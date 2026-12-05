"""llamactl — find settings that fit this machine and measure how fast they run.

Subcommands:
  sweep {ctx,moe,fit}   measured fit/speed sweeps (llamactl/sweep_cli.py)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llamactl",
        description="Find llama.cpp settings that fit this machine and measure their speed.",
    )
    sub = parser.add_subparsers(dest="command")

    from llamactl import sweep_cli
    sweep_cli.add_parser(sub, REPO_ROOT)

    args = parser.parse_args(argv)

    if args.command == "sweep":
        return sweep_cli.run(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
