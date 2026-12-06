"""End-to-end `llamactl bench` with llama-bench and the machine faked."""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from llamactl import bench_cli
from llamactl.cli_common import ModelContext
from llamactl.core import bench as bn
from llamactl.core.config import GlobalConfig, ModelConfig
from llamactl.core.gguf import ModelFacts
from llamactl.core.lifecycle import ServerState


def _row(test: str, depth: int, ncmoe: int, tps: float) -> bn.BenchRow:
    return bn.BenchRow(test, 512 if test == "pp" else 0, 128 if test == "tg" else 0, depth,
                       tps, 1.0, ncmoe, "q8_0", "q8_0", "13022 (986cb96a8d)")


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings: dict[str, Any],
           captured: dict[str, Any]) -> None:
    model = ModelConfig(id="m", name="M", hf="o/r:Q", settings=settings, backends={},
                        presets={}, images={}, path=tmp_path / "m.toml")
    facts = ModelFacts(tmp_path / "m.gguf", "x", "M", 41, 262144, 256, 8, 1, 4, 1)
    monkeypatch.setattr(bench_cli, "load_model_context",
                        lambda a, r: ModelContext(tmp_path, GlobalConfig(), model, "rocm",
                                                  settings))
    monkeypatch.setattr(bench_cli, "local_model", lambda c: facts)
    monkeypatch.setattr(bench_cli, "read_gpu_mem", lambda: None)
    monkeypatch.setattr(bench_cli, "check_health", lambda port: ServerState.STARTING)
    monkeypatch.setattr(bench_cli.shutil, "which", lambda name: "/usr/bin/llama-bench")
    monkeypatch.setattr(bench_cli.results, "evidence", lambda gpu=None: {"environment": {}})

    def fake_run(binary: str, gguf: str, argv: list[str], *, backend: str) -> Iterator[bn.BenchRow]:
        captured["argv"] = argv
        yield _row("pp", 0, 30, 900.0)
        yield _row("pp", 32768, 30, 600.0)
        yield _row("tg", 0, 30, 40.0)
        yield _row("tg", 32768, 30, 30.0)
    monkeypatch.setattr(bench_cli.bn, "run_bench", fake_run)


def _args(tmp_path: Path, **kw: Any) -> argparse.Namespace:
    base = dict(model="m", backend=None, preset=None, set=[], depths=None, prompt_tokens=512,
                gen_tokens=128, reps=2, n_cpu_moe=None, cache=None, binary=None, build=None,
                no_save=False, repo_root=tmp_path)
    base.update(kw)
    return argparse.Namespace(**base)


def test_bench_runs_summarises_and_saves(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, Any] = {}
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536, "n_cpu_moe": 33,
                                   "spec_type": "draft-mtp"}, captured)
    assert bench_cli.run(_args(tmp_path, n_cpu_moe=[30, 33])) == 0
    out = capsys.readouterr().out
    assert "-ncmoe" in captured["argv"] and "30,33" in captured["argv"]
    assert captured["argv"][captured["argv"].index("-d") + 1] == "0,32768"
    assert "spec_type is not supported by llama-bench" in out
    assert "900.0±1.0" in out and "30.0±1.0" in out  # pivoted summary
    saved = list((tmp_path / "results" / "m").glob("*-bench.json"))
    assert len(saved) == 1
    doc = json.loads(saved[0].read_text())
    assert len(doc["rows"]) == 4 and doc["rows"][0]["test"] == "pp"


def test_default_depths_cap_below_ctx() -> None:
    assert bench_cli.default_depths({"ctx_size": 16384}, 512, 128, 262144) == [0, 15744]
    assert bench_cli.default_depths({"ctx_size": 262144}, 512, 128, 262144) == [0, 32768]


def test_bench_no_save(monkeypatch, tmp_path, capsys) -> None:
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536}, {})
    bench_cli.run(_args(tmp_path, no_save=True, depths=[0]))
    assert not (tmp_path / "results").exists()


def test_summary_sorts_and_pairs() -> None:
    rows = [_row("tg", 0, 33, 35.0), _row("pp", 0, 30, 950.0), _row("pp", 0, 33, 900.0),
            _row("tg", 0, 30, 41.0)]
    lines = bench_cli.summary(rows)
    assert lines[1].split()[:2] == ["30", "q8_0"] and "41.0" in lines[1]
    assert lines[2].split()[:2] == ["33", "q8_0"] and "35.0" in lines[2]

