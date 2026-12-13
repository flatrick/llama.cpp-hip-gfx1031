from __future__ import annotations

import subprocess
from pathlib import Path

from llamactl.core.mapper import server_argv_groups
from llamactl.core.script import render_script


def test_script_one_flag_per_line_with_env_and_passthrough() -> None:
    groups = [["/usr/bin/llama-server"],
              *server_argv_groups({"hf": "org/m:Q8_0"}, {"ctx_size": 130048, "jinja": True,
                                                 "reasoning_budget": -1}, "0.0.0.0", 8080)]
    text = render_script(groups, {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, ["model: m", ""])
    assert text == (
        "#!/usr/bin/env bash\n"
        "# model: m\n"
        "#\n"
        "set -euo pipefail\n"
        "export HSA_OVERRIDE_GFX_VERSION=10.3.0\n"
        "\n"
        "exec /usr/bin/llama-server \\\n"
        "  -hf org/m:Q8_0 \\\n"
        "  --ctx-size 130048 \\\n"
        "  --jinja \\\n"
        "  --reasoning-budget -1 \\\n"
        "  --host 0.0.0.0 \\\n"
        "  --port 8080 \\\n"
        '  "$@"\n'
    )


def test_script_quotes_and_reproduces_the_exact_argv(tmp_path: Path) -> None:
    # replace the program with printf, run the script, compare the argv bash passes on
    groups = [["printf", "%s\\n"], ["--chat-template", "a b'c"], ["--x", "$HOME"]]
    script = tmp_path / "s.sh"
    script.write_text(render_script(groups, {}))
    out = subprocess.run(["bash", str(script), "--port", "9"], capture_output=True,
                         text=True, check=True).stdout
    assert out.splitlines() == ["--chat-template", "a b'c", "--x", "$HOME", "--port", "9"]
