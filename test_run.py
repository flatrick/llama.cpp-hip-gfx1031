"""Tests for run.py — the TOML-config launcher (no server is started)."""
from __future__ import annotations

from pathlib import Path

import pytest

import run
from llamactl.core.config import GlobalConfig, ModelConfig, resolve_settings

MODEL_TOML = """\
name = "Test MoE"
hf = "org/test-GGUF:Q5"

[settings]
ctx_size = 65536
n_cpu_moe = 30
flash_attn = "on"
jinja = true
temp = 0.7
spec_type = "draft-mtp"

[backends.rocm]
cache_type_k = "q8_0"
cache_type_v = "q8_0"
load_mode = "none"

[backends.vulkan]
ctx_size = 131072

[presets.thinking]
reasoning = "on"
temp = 0.6
"""

DENSE_TOML = """\
name = "Dense"
hf = "org/dense-GGUF:Q4"

[settings]
ctx_size = 8192
"""


@pytest.fixture(autouse=True)
def models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "models"
    d.mkdir()
    (d / "test-moe.toml").write_text(MODEL_TOML)
    (d / "dense.toml").write_text(DENSE_TOML)
    monkeypatch.setattr(run, "MODELS_DIR", d)
    return d


def _args(*argv: str):
    return run.build_parser().parse_args(list(argv))


# ── config loading ────────────────────────────────────────────────────────────

def test_load_by_id_and_by_path(models_dir: Path) -> None:
    assert run.load_model_config("test-moe").hf == "org/test-GGUF:Q5"
    assert run.load_model_config(str(models_dir / "dense.toml")).name == "Dense"


def test_missing_model_lists_available(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        run.load_model_config("nope")
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "dense" in err and "test-moe" in err


# ── overrides ─────────────────────────────────────────────────────────────────

def test_named_overrides_map_to_toml_keys() -> None:
    o = run.cli_overrides(_args("--cache-k", "f16", "--ctx-size", "4096", "--n-cpu-moe", "20"))
    assert o["cache_type_k"] == "f16" and o["ctx_size"] == 4096 and o["n_cpu_moe"] == 20
    assert o["temp"] is None  # unset flags don't override


def test_prefill_assistant_tristate() -> None:
    on = run.cli_overrides(_args("--prefill-assistant"))
    off = run.cli_overrides(_args("--no-prefill-assistant"))
    unset = run.cli_overrides(_args())
    assert (on["prefill_assistant"], on["no_prefill_assistant"]) == (True, False)
    assert (off["prefill_assistant"], off["no_prefill_assistant"]) == (False, True)
    assert "prefill_assistant" not in unset


def test_set_values_are_typed() -> None:
    o = run.cli_overrides(_args("--set", "n_cpu_moe=28", "--set", "cache_type_k=q8_0",
                                "--set", "no_mmproj=true", "--set", "temp=0.5"))
    assert o["n_cpu_moe"] == 28 and o["cache_type_k"] == "q8_0"
    assert o["no_mmproj"] is True and o["temp"] == 0.5


def test_bad_set_exits() -> None:
    with pytest.raises(SystemExit):
        run.cli_overrides(_args("--set", "novalue"))


def test_resolution_order_settings_preset_backend_cli() -> None:
    model = run.load_model_config("test-moe")
    s = resolve_settings(model, "thinking", "vulkan", run.cli_overrides(_args("--temp", "0.9")))
    assert s["reasoning"] == "on"      # preset
    assert s["ctx_size"] == 131072     # backend over settings
    assert s["temp"] == 0.9            # CLI over preset


# ── argv ──────────────────────────────────────────────────────────────────────

def test_native_cmd_uses_mapper_flags() -> None:
    model = run.load_model_config("test-moe")
    s = resolve_settings(model, None, "rocm", {})
    cmd = run.native_cmd("/usr/bin/llama-server", model, s, "0.0.0.0", 8080)
    assert cmd[:3] == ["/usr/bin/llama-server", "-hf", "org/test-GGUF:Q5"]
    joined = " ".join(cmd)
    for frag in ("--ctx-size 65536", "--n-cpu-moe 30", "--load-mode none",
                 "--cache-type-k q8_0", "--spec-type draft-mtp", "--jinja",
                 "--host 0.0.0.0 --port 8080"):
        assert frag in joined
    assert "--no-mmap" not in joined and "--n-gpu-layers" not in joined


def test_container_cmd_rocm_devices_and_mounts() -> None:
    model = run.load_model_config("test-moe")
    s = resolve_settings(model, None, "rocm", {})
    g = GlobalConfig(hf_cache=Path("/hf"), llama_cache=Path("/lc"))
    cmd = run.container_cmd("podman", model, s, "rocm", "img:tag", g, "0.0.0.0", 9000)
    assert cmd[:3] == ["podman", "run", "--rm"]
    assert "/dev/kfd" in cmd and "-p" in cmd and "9000:9000" in cmd
    assert "/hf:/root/.cache/huggingface" in cmd
    assert cmd[cmd.index("img:tag") + 1] == "-hf"


def test_dry_run_prints_env_prefix(capsys: pytest.CaptureFixture[str]) -> None:
    run.exec_cmd(["llama-server", "-hf", "x"], {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, True)
    assert capsys.readouterr().out.strip() == "HSA_OVERRIDE_GFX_VERSION=10.3.0 llama-server -hf x"


def test_main_dry_run_native(capsys: pytest.CaptureFixture[str],
                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "native_rocm_env", lambda b: {})
    monkeypatch.setattr(run.Path, "exists", lambda self: True)  # /dev/kfd
    run.main(["--model", "test-moe", "--backend", "rocm", "--binary", "/bin/true",
              "--dry-run"])
    out = capsys.readouterr().out
    assert out.startswith("/bin/true -hf org/test-GGUF:Q5")


def test_main_script_writes_executable_bash(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    monkeypatch.setattr(run, "native_rocm_env", lambda b: {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
    out = tmp_path / "m.sh"
    argv = ["--model", "test-moe", "--backend", "rocm", "--binary", "/bin/true",
            "--script", str(out)]
    run.main(argv)
    text = out.read_text()
    assert out.stat().st_mode & 0o111
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "export HSA_OVERRIDE_GFX_VERSION=10.3.0\n" in text
    assert "exec /bin/true \\\n  -hf org/test-GGUF:Q5 \\\n" in text
    assert "#   python run.py " + " ".join(argv) + "\n" in text
    # the script runs the same argv as --dry-run (minus the env prefix)
    script_argv = subprocess.run(
        ["bash", "-c", f"sed 's|^exec /bin/true|exec printf \"%s\\\\n\"|' {out} | bash"],
        capture_output=True, text=True, check=True).stdout.splitlines()
    groups = run.native_groups("/bin/true", run.load_model_config("test-moe"),
                               resolve_settings(run.load_model_config("test-moe"), None,
                                                "rocm", {}), "0.0.0.0", 8080)
    assert script_argv == run.flatten(groups)[1:]


# ── listing ───────────────────────────────────────────────────────────────────

def test_list_all(capsys: pytest.CaptureFixture[str]) -> None:
    run.list_info(None, None, None)
    out = capsys.readouterr().out
    assert "test-moe" in out and "dense" in out and "thinking" in out


def test_list_model_presets(capsys: pytest.CaptureFixture[str]) -> None:
    run.list_info("test-moe", None, None)
    assert "reasoning=on" in capsys.readouterr().out


def test_list_resolved(capsys: pytest.CaptureFixture[str]) -> None:
    run.list_info("test-moe", "thinking", "rocm")
    out = capsys.readouterr().out
    assert "Resolved settings" in out and "load_mode = none" in out


def test_list_preset_filter(capsys: pytest.CaptureFixture[str]) -> None:
    run.list_info(None, "thinking", None)
    out = capsys.readouterr().out
    assert "test-moe" in out and "dense" not in out


PRESETS = ["thinking-unrestricted", "thinking-unrestricted-chat", "thinking-budgeted",
           "thinking-budgeted-chat", "thinking-disabled", "agents-4"]


def _cfg(mid: str, name: str, presets: list[str]) -> ModelConfig:
    return ModelConfig(id=mid, name=name, fixed={"hf": "org/m:q"}, settings={},
                       backends={}, presets={p: {} for p in presets}, images={},
                       path=Path(f"/fake/{mid}.toml"))


def _models() -> list[ModelConfig]:
    return [_cfg("short", "Short", []), _cfg("qwen-moe-mtp", "Qwen MoE MTP", PRESETS)]


def _presets_in(lines: list[str]) -> list[str]:
    return [p.strip() for line in lines[2:] for p in line.split("  ")[-1].split(",") if p.strip()]


def test_rows_size_id_and_name_columns_to_data() -> None:
    lines = run.format_rows(_models(), None)
    assert lines[0] == "ID            Name          Presets"
    assert lines[2] == "short         Short         (none)"


def test_rows_unwrapped_keep_one_line_per_model() -> None:
    for width in (None, 500):
        lines = run.format_rows(_models(), width)
        assert len(lines) == 4
        assert lines[3].endswith(", ".join(PRESETS))


def test_rows_wrap_between_names_under_the_presets_column() -> None:
    lines = run.format_rows(_models(), 80)
    indent = len("qwen-moe-mtp  Qwen MoE MTP  ")
    assert len(lines) > 4
    assert all(len(line) <= 80 for line in lines)
    assert all(line.startswith(" " * indent) and line[indent] != " " for line in lines[4:])
    assert _presets_in(lines)[1:] == PRESETS   # whole names, in order ([0] is "(none)")


def test_rows_name_longer_than_column_stays_whole() -> None:
    lines = run.format_rows(_models(), 35)   # Presets column is 7 wide
    assert _presets_in(lines)[1:] == PRESETS
    assert lines[3].endswith("thinking-unrestricted,")
