"""End-to-end `llamactl plan` with the machine and llama-fit-params faked."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from llamactl import plan_cli
from llamactl.cli_common import Budget, ModelContext
from llamactl.core.config import GlobalConfig, ModelConfig
from llamactl.core.gguf import ModelFacts
from llamactl.core.machine import GpuMem
from llamactl.core.project import Projector


def _runner(cmd: list[str], env: dict[str, str]) -> str:
    a = dict(zip(cmd, cmd[1:]))
    ctx = int(a.get("--ctx-size", 4096))
    n = int(a.get("--n-cpu-moe", 0))
    kv_bytes = 2 if a.get("--cache-type-k", "f16") == "f16" else 1
    gpu = 1500 + 560 * (41 - n) + ctx * kv_bytes // 128
    return (f"| - ROCm0 (X) | 12272 = 12000 + ( {gpu} = {gpu - 500} + 300 + 200) + 0 |\n"
            f"| - Host | {n * 560} = {n * 560} + 0 + 0 |\n")


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings: dict[str, Any],
           moe: bool, fixed: dict[str, Any] | None = None,
           host_gib: float | None = None) -> None:
    model = ModelConfig(id="m", name="M", fixed=fixed or {"hf": "o/r:Q"}, settings=settings,
                        backends={},
                        presets={}, images={}, path=tmp_path / "m.toml")
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    facts = ModelFacts(gguf, "x", "M", 41, 262144, 256 if moe else 0, 8 if moe else 0,
                       0, 0, 1)
    ctx = ModelContext(tmp_path, GlobalConfig(), model, "rocm", settings)
    monkeypatch.setattr(plan_cli, "load_model_context", lambda a, r: ctx)
    monkeypatch.setattr(plan_cli, "local_model", lambda c: facts)
    monkeypatch.setattr(plan_cli, "live_budget", lambda a, g: Budget(
        9000 / 1024, GpuMem(1.0, 12.0, 0.0), 1.5, fixed=False, host_gib=host_gib))
    monkeypatch.setattr(plan_cli, "make_projector", lambda c, f: Projector(
        "/x", gguf, backend="vulkan", runner=_runner))
    monkeypatch.setattr(plan_cli.results, "evidence", lambda gpu=None, **kw: {"environment": {}})


def _args(tmp_path: Path, **kw: Any) -> argparse.Namespace:
    base = dict(model="m", backend=None, preset=None, set=[], reserve=None, budget=None,
                ctx=None, cache=None, extra=None, json=None, no_save=False, repo_root=tmp_path)
    base.update(kw)
    return argparse.Namespace(**base)


def test_plan_moe_table_and_suggestion(monkeypatch, tmp_path, capsys) -> None:
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536, "n_cpu_moe": 33,
                                   "cache_type_k": "q8_0", "cache_type_v": "q8_0"}, moe=True)
    out_json = tmp_path / "plan.json"
    assert plan_cli.run(_args(tmp_path, json=out_json)) == 0
    out = capsys.readouterr().out
    assert "experts in VRAM vs context" in out
    assert "configured (ctx 65536, n_cpu_moe 33" in out and "fits" in out
    assert "n_cpu_moe = " in out and "sweep moe m --ctx-size 65536" in out
    rows = json.loads(out_json.read_text())["rows"]
    ns = [r["n_cpu_moe"] for r in rows if r["n_cpu_moe"] is not None]
    assert ns == sorted(ns)  # more context never needs fewer CPU layers


def test_plan_moe_mtp_margin_is_applied(monkeypatch, tmp_path, capsys) -> None:
    """Scenario: MTP margin changes the answer."""
    s = {"ctx_size": 65536, "spec_type": "draft-mtp"}
    _setup(monkeypatch, tmp_path, s, moe=True)
    plan_cli.run(_args(tmp_path, ctx=[65536]))
    with_mtp = capsys.readouterr().out
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536}, moe=True)
    plan_cli.run(_args(tmp_path, ctx=[65536]))
    without = capsys.readouterr().out
    assert "MTP draft context" in with_mtp and "MTP" not in without

    def n_of(text: str) -> int:
        return int(text.split("n_cpu_moe = ")[1].split()[0])
    assert n_of(with_mtp) > n_of(without)  # margin pushes more experts to CPU


def test_plan_dense_compares_cache_types(monkeypatch, tmp_path, capsys) -> None:
    # fake: 7660 MiB fixed + ctx*kv_bytes/128 → f16 tops out at 81920, q8_0 at 167936
    _setup(monkeypatch, tmp_path, {"ctx_size": 8192, "n_cpu_moe": 30}, moe=False)
    assert plan_cli.run(_args(tmp_path, cache=["f16", "q8_0"])) == 0
    out = capsys.readouterr().out
    assert "largest context that fits" in out
    f16 = int(out.split("   f16")[1].split()[0])
    q8 = int(out.split("  q8_0")[1].split()[0])
    assert (f16, q8) == (81920, 167936)
    assert "sweep ctx m --values" in out


def test_plan_saves_result_with_settings(monkeypatch, tmp_path, capsys) -> None:
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536, "n_cpu_moe": 33}, moe=True)
    plan_cli.run(_args(tmp_path, ctx=[65536]))
    [saved] = (tmp_path / "results" / "m").glob("*-plan.json")
    doc = json.loads(saved.read_text())
    assert doc["kind"] == "plan" and doc["settings"]["n_cpu_moe"] == 33
    assert doc["rows"][0]["ctx"] == 65536 and doc["fit_params_calls"] > 0
    assert "saved results/m/" in capsys.readouterr().out


def test_plan_no_save(monkeypatch, tmp_path) -> None:
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536}, moe=True)
    plan_cli.run(_args(tmp_path, ctx=[65536], no_save=True))
    assert not (tmp_path / "results").exists()


def test_plan_records_model_files(monkeypatch, tmp_path) -> None:
    shard = tmp_path / "ple.gguf_file"
    shard.write_bytes(b"PLE")
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536, "n_cpu_moe": 33}, moe=True,
           fixed={"model": str(tmp_path / "m.gguf"), "shard": str(shard)})
    plan_cli.run(_args(tmp_path, ctx=[65536]))
    [saved] = (tmp_path / "results" / "m").glob("*-plan.json")
    assert json.loads(saved.read_text())["model_files"] == [
        {"path": str(tmp_path / "m.gguf"), "bytes": 4}, {"path": str(shard), "bytes": 3}]


def test_plan_host_columns_split_resident_and_streamed(monkeypatch, tmp_path, capsys) -> None:
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536}, moe=True, host_gib=12.0)
    plan_cli.run(_args(tmp_path, ctx=[65536]))
    out = capsys.readouterr().out
    assert "resident streamed" in out and "ram-over" not in out
    [saved] = (tmp_path / "results" / "m").glob("*-plan.json")
    row = json.loads(saved.read_text())["rows"][0]
    # mmap (load_mode unset): the 30 CPU layers' 16800 MiB are streamed, none resident
    assert row["n_cpu_moe"] == 30 and row["host_resident_gib"] == 0
    assert row["host_streamed_gib"] == pytest.approx(16800 / 1024) and not row["ram_over"]
    assert "n_cpu_moe = 30" in out


def test_pinned_weights_do_not_fit_ram(monkeypatch, tmp_path, capsys) -> None:
    """Scenario: Pinned weights do not fit RAM."""
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536, "load_mode": "none"}, moe=True,
           host_gib=12.0)
    plan_cli.run(_args(tmp_path, ctx=[65536]))
    out = capsys.readouterr().out
    [saved] = (tmp_path / "results" / "m").glob("*-plan.json")
    row = json.loads(saved.read_text())["rows"][0]
    assert row["host_resident_gib"] == pytest.approx(16800 / 1024) and row["ram_over"]
    assert row["gpu_gib"] <= 9000 / 1024  # fits VRAM
    assert "ram-over" in out and "no suggestion" in out and 'load_mode = "mmap"' in out
    assert "n_cpu_moe = " not in out


def test_dense_ram_over_row_is_not_suggested(monkeypatch, tmp_path, capsys) -> None:
    _setup(monkeypatch, tmp_path, {"ctx_size": 8192, "n_cpu_moe": 30, "load_mode": "none"},
           moe=False, host_gib=12.0)
    plan_cli.run(_args(tmp_path))
    out = capsys.readouterr().out
    assert "ram-over" in out and "no suggestion" in out and "ctx_size = " not in out


def test_moe_cache_margin(monkeypatch, tmp_path, capsys) -> None:
    """Scenario: MoE cache margin."""
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536, "moe_cache_mib": 1024}, moe=True)
    plan_cli.run(_args(tmp_path, ctx=[65536]))
    out = capsys.readouterr().out
    assert "margin +1.00 GiB for the MoE expert cache" in out
    [saved] = (tmp_path / "results" / "m").glob("*-plan.json")
    doc = json.loads(saved.read_text())
    assert doc["margin_gib"] == 1.0
    # fake GPU self at n=33, ctx 65536 f16: 1500 + 560*8 + 1024 = 7004 MiB, plus the margin
    row = doc["rows"][0]
    gpu_self = 1500 + 560 * (41 - row["n_cpu_moe"]) + 1024
    assert row["gpu_gib"] == pytest.approx(gpu_self / 1024 + 1.0)


@pytest.mark.parametrize("settings", [{"ctx_size": 65536}, {"ctx_size": 65536, "moe_cache_mib": 0}])
def test_no_moe_cache(monkeypatch, tmp_path, capsys, settings) -> None:
    """Scenario: No MoE cache."""
    _setup(monkeypatch, tmp_path, settings, moe=True)
    plan_cli.run(_args(tmp_path, ctx=[65536], no_save=True))
    assert "MoE expert cache" not in capsys.readouterr().out


def test_extra_replaces_moe_cache_margin(monkeypatch, tmp_path, capsys) -> None:
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536, "moe_cache_mib": 1024}, moe=True)
    plan_cli.run(_args(tmp_path, ctx=[65536], extra=0.5, no_save=True))
    out = capsys.readouterr().out
    assert "+0.50 GiB margin (--extra)" in out and "MoE expert cache" not in out


def test_plan_row_shows_the_mtp_draft() -> None:
    """Scenario: Draft shown per row."""
    from llamactl.core.project import Projection
    from llamactl.plan_cli import HostCheck, _row
    p = Projection("ROCm0", 12272, 8985 + 1549, 5700, 1760, 1524, 0, gpu_draft=1549)
    row = _row(p, 0.75, HostCheck({}, 0, None))
    assert "(5.57 + 1.72 + 1.49 + draft 1.51)" in row and row.split()[0] == "11.04"
