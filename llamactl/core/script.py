"""Render a launch command as a standalone bash script.

The script is the same argv run.py would exec, one flag per line, so it can't
drift from what run.py starts. Extra arguments to the script are appended last
("$@"); llama-server takes the last value of a repeated flag, so
`./model.sh --temp 0.5` overrides the saved temperature.
"""
from __future__ import annotations

import shlex
from typing import Sequence


def render_script(groups: Sequence[Sequence[str]], env: dict[str, str],
                  header: Sequence[str] = ()) -> str:
    """groups[0] is the program (plus its leading words); each later group is one line."""
    if not groups:
        raise ValueError("empty command")
    lines = ["#!/usr/bin/env bash"]
    lines += [f"# {h}" if h else "#" for h in header]
    lines.append("set -euo pipefail")
    lines += [f"export {k}={shlex.quote(v)}" for k, v in env.items()]
    lines.append("")
    body = [shlex.join(groups[0])] + ["  " + shlex.join(g) for g in groups[1:]]
    body.append('  "$@"')
    body[0] = "exec " + body[0]
    lines.append(" \\\n".join(body))
    return "\n".join(lines) + "\n"
