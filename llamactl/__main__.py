"""llamactl — find settings that fit this machine and measure how fast they run.

Subcommands:
  sweep {ctx,moe,fit}   measured fit/speed sweeps (real launches)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    from llamactl import sweep_cli
    from llamactl.cli_common import CliError

    parser = argparse.ArgumentParser(
        prog="llamactl",
        description="Find llama.cpp settings that fit this machine and measure their speed.",
    )
    sub = parser.add_subparsers(dest="command")
    sweep_cli.add_parser(sub, REPO_ROOT)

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
