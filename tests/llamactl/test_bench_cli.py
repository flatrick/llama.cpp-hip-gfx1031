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
from llamactl.core import sweep as sw
from llamactl.core.config import GlobalConfig, ModelConfig
from llamactl.core.gguf import ModelFacts
from llamactl.core.lifecycle import ServerState
from tests.llamactl.test_serverbench import CODE_FILLER, FILLER, FakeServer


def _row(test: str, depth: int, ncmoe: int, tps: float) -> bn.BenchRow:
    return bn.BenchRow(test, 512 if test == "pp" else 0, 128 if test == "tg" else 0, depth,
                       tps, 1.0, ncmoe, "q8_0", "q8_0", "13022 (986cb96a8d)")


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings: dict[str, Any],
           captured: dict[str, Any], fixed: dict[str, Any] | None = None) -> None:
    model = ModelConfig(id="m", name="M", fixed=fixed or {"hf": "o/r:Q"}, settings=settings,
                        backends={},
                        presets={}, images={}, path=tmp_path / "m.toml")
    facts = ModelFacts(tmp_path / "m.gguf", "x", "M", 41, 262144, 256, 8, 1, 4, 1)
    monkeypatch.setattr(bench_cli, "load_model_context",
                        lambda a, r: ModelContext(tmp_path, GlobalConfig(), model, "rocm",
                                                  settings))
    monkeypatch.setattr(bench_cli, "local_model", lambda c: facts)
    monkeypatch.setattr(bench_cli, "read_gpu_mem", lambda: None)
    monkeypatch.setattr(bench_cli, "check_health", lambda port: ServerState.STARTING)
    monkeypatch.setattr(bench_cli.shutil, "which", lambda name: "/usr/bin/llama-bench")
    monkeypatch.setattr(bench_cli.results, "evidence", lambda gpu=None, **kw: {"environment": {}})

    def fake_run(binary: str, gguf: str, argv: list[str], *, backend: str) -> Iterator[bn.BenchRow]:
        captured["argv"] = argv
        yield _row("pp", 0, 30, 900.0)
        yield _row("pp", 32768, 30, 600.0)
        yield _row("tg", 0, 30, 40.0)
        yield _row("tg", 32768, 30, 30.0)
    monkeypatch.setattr(bench_cli.bn, "run_bench", fake_run)


def _args(tmp_path: Path, **kw: Any) -> argparse.Namespace:
    base = dict(model="m", backend=None, preset=None, set=[], depths=None, prompt_tokens=512,
                gen_tokens=128, reps=None, n_cpu_moe=None, cache=None, binary=None, build=None,
                no_save=False, repo_root=tmp_path, engine="auto", samplers="greedy",
                load_timeout=30.0, filler="books", draft=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_bench_runs_summarises_and_saves(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, Any] = {}
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536, "n_cpu_moe": 33,
                                   "spec_type": "draft-mtp"}, captured)
    assert bench_cli.run(_args(tmp_path, n_cpu_moe=[30, 33], engine="llama-bench")) == 0
    out = capsys.readouterr().out
    assert "engine: llama-bench" in out
    assert "-ncmoe" in captured["argv"] and "30,33" in captured["argv"]
    assert captured["argv"][captured["argv"].index("-r") + 1] == "2"   # llama-bench default
    assert captured["argv"][captured["argv"].index("-d") + 1] == "0,32768"
    assert "spec_type is not supported by llama-bench" in out
    assert "900.0±1.0" in out and "30.0±1.0" in out  # pivoted summary
    saved = list((tmp_path / "results" / "m").glob("*-bench.json"))
    assert len(saved) == 1
    doc = json.loads(saved[0].read_text())
    assert len(doc["rows"]) == 4 and doc["rows"][0]["test"] == "pp"
    assert doc["engine"] == "llama-bench"
    # the file local_model found (not on disk in this test, so no size)
    assert doc["model_files"] == [{"path": str(tmp_path / "m.gguf"), "bytes": None}]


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



# ── engine selection and the server engine ────────────────────────────────────

def _server_setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings: dict[str, Any],
                  fake: FakeServer) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    _setup(monkeypatch, tmp_path, settings, captured)
    fillers = {"books": FILLER, "code": CODE_FILLER}
    monkeypatch.setattr(bench_cli, "load_filler", lambda root, kind="books": fillers[kind])

    def make_env(**kw: Any) -> sw.SweepEnv:
        captured["env_kw"] = kw      # what bench_cli asked for (mode, binary, ...)
        return fake.env()
    monkeypatch.setattr(bench_cli.sw, "make_env", make_env)
    return captured


def test_select_engine() -> None:
    assert bn.select_engine({"spec_type": "draft-mtp"}) == "server"
    assert bn.select_engine({"model_draft": "d.gguf"}) == "server"
    assert bn.select_engine({"spec_type": "none"}) == "llama-bench"
    assert bn.select_engine({}) == "llama-bench"
    assert bn.select_engine({"spec_type": "draft-mtp"}, "llama-bench") == "llama-bench"
    assert bn.select_engine({}, "server") == "server"
    assert bn.select_engine({}, shards=True) == "server"


def test_mtp_model_defaults_to_server_engine(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeServer(granted=32768)
    captured = _server_setup(monkeypatch, tmp_path, {"ctx_size": 32768, "n_cpu_moe": 36,
                                                     "spec_type": "draft-mtp",
                                                     "cache_type_k": "q8_0",
                                                     "cache_type_v": "q8_0"}, fake)
    assert bench_cli.run(_args(tmp_path, depths=[0, 16384])) == 0
    out = capsys.readouterr().out
    assert "argv" not in captured                       # llama-bench never ran
    assert fake.launched[0]["parallel"] == 1 and fake.launched[0]["spec_type"] == "draft-mtp"
    assert "engine: server · samplers: greedy · 1 rep" in out
    assert "73/107 68%" in out                          # acceptance column
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-bench.json")).read_text())
    assert doc["engine"] == "server" and doc["samplers"] == "greedy" and doc["reps"] == 1
    assert doc["model_files"] == [{"path": str(tmp_path / "m.gguf"), "bytes": None}]
    assert [r["depth"] for r in doc["rows"]] == [0, 16384]
    assert doc["rows"][1]["prompt_n"] == 512 and doc["rows"][1]["cache_n"] == 16384
    assert doc["rows"][1]["acceptance"] == pytest.approx(73 / 107)
    assert doc["filler"]["sha256"] == FILLER.sha256
    assert doc["filler"]["tokens"] == len(FILLER.text)   # recorded by every server run


def test_plain_model_keeps_llama_bench(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, Any] = {}
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536}, captured)
    assert bench_cli.run(_args(tmp_path)) == 0
    assert "argv" in captured and "engine: llama-bench" in capsys.readouterr().out


def test_explicit_server_engine_on_plain_model(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeServer(draft=None)
    captured = _server_setup(monkeypatch, tmp_path, {"ctx_size": 32768}, fake)
    assert bench_cli.run(_args(tmp_path, engine="server", depths=[0], samplers="config",
                               n_cpu_moe=[34, 36])) == 0
    out = capsys.readouterr().out
    assert "argv" not in captured and "engine: server · samplers: config · 3 reps" in out
    assert [s["n_cpu_moe"] for s in fake.launched] == [34, 36]
    assert captured["env_kw"]["mode"] == "native"


def test_server_engine_interrupt_saves_partial_rows(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeServer(interrupt_at=16384)              # Ctrl-C during the 16384 measure
    _server_setup(monkeypatch, tmp_path, {"ctx_size": 32768, "spec_type": "draft-mtp"}, fake)
    assert bench_cli.run(_args(tmp_path, depths=[0, 16384])) == 130
    captured = capsys.readouterr()
    assert "interrupted" in captured.err and fake.stopped == 1
    assert "summary:" in captured.out                  # rows so far are still printed
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-bench.json")).read_text())
    assert doc["interrupted"] is True and doc["engine"] == "server"
    assert [r["depth"] for r in doc["rows"]] == [0]


def test_server_engine_binary_needs_sibling_server(monkeypatch, tmp_path) -> None:
    _server_setup(monkeypatch, tmp_path, {"spec_type": "draft-mtp"}, FakeServer())
    with pytest.raises(bench_cli.CliError, match="no llama-server next to"):
        bench_cli.run(_args(tmp_path, binary=str(tmp_path / "llama-bench")))


def test_server_summary_marks_cache_miss() -> None:
    from llamactl.core import serverbench as sb
    ok = sb.DepthRow("settings", 0, 512, 128, 36, "q8_0", "q8_0", reps=1, prompt_n=512,
                     cache_n=0, pp_tps=190.0, pp_stddev=0.0, tg_tps=36.0, tg_stddev=0.0,
                     draft_n=107, draft_n_accepted=73, vram_gib=9.3, gtt_gib=0.05)
    miss = sb.DepthRow("settings", 16384, 512, 128, 36, "q8_0", "q8_0", reps=1,
                       prompt_n=16896, cache_n=0, tg_tps=35.0, tg_stddev=0.0, cache_miss=True)
    res = sb.ServerBenchResult(variants=[sb.VariantResult("settings", {}, rows=[ok, miss])])
    lines = bench_cli.server_summary(res, "greedy", 1)
    assert lines[0] == "engine: server · samplers: greedy · 1 rep"
    assert lines[1].split() == ["n_cpu_moe", "KV", "depth", "pp", "t/s", "tg", "t/s", "accept",
                                "VRAM", "GTT", "RAM", "rd", "GB", "flags"]
    assert lines[2].split() == ["36", "q8_0", "0", "190.0", "36.0", "73/107", "68%", "9.30",
                                "0.05", "-", "-"]
    assert lines[3].split()[:5] == ["36", "q8_0", "16384", "-", "35.0"]
    assert lines[3].endswith("cache miss")


# ── code filler ───────────────────────────────────────────────────────────────

def test_code_filler_kind_is_recorded(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeServer(granted=32768)
    _server_setup(monkeypatch, tmp_path, {"ctx_size": 32768, "spec_type": "draft-mtp"}, fake)
    assert bench_cli.run(_args(tmp_path, depths=[0, 1500], filler="code")) == 0
    out = capsys.readouterr().out
    assert "code filler sha256" in out and "python: one.py" in out and "c: two.c" in out
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-bench.json")).read_text())
    assert doc["filler"]["kind"] == "code"
    assert doc["filler"]["sha256"] == CODE_FILLER.sha256
    assert doc["filler"]["tokens"] == len(CODE_FILLER.text)    # fake: one token per char
    assert [(r["source"], r["language"]) for r in doc["rows"]] == [("one.py", "python"),
                                                                  ("two.c", "c")]


def test_book_filler_kind_is_recorded_rows_without_source(monkeypatch, tmp_path) -> None:
    _server_setup(monkeypatch, tmp_path, {"ctx_size": 32768, "spec_type": "draft-mtp"},
                  FakeServer())
    assert bench_cli.run(_args(tmp_path, depths=[0])) == 0
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-bench.json")).read_text())
    assert doc["filler"]["kind"] == "books" and doc["rows"][0]["source"] is None


def test_code_filler_needs_server_engine(monkeypatch, tmp_path) -> None:
    captured: dict[str, Any] = {}
    _setup(monkeypatch, tmp_path, {"ctx_size": 32768}, captured)   # auto → llama-bench
    with pytest.raises(bench_cli.CliError, match=r"--filler code needs the server engine.*--engine server"):
        bench_cli.run(_args(tmp_path, filler="code"))
    assert "argv" not in captured                                   # llama-bench never ran


# ── draft-length variants ─────────────────────────────────────────────────────

def test_draft_baseline_and_two_lengths(monkeypatch, tmp_path, capsys) -> None:
    fake = FakeServer()
    _server_setup(monkeypatch, tmp_path, {"ctx_size": 32768, "spec_type": "draft-mtp",
                                          "spec_draft_n_max": 2}, fake)
    assert bench_cli.run(_args(tmp_path, depths=[0], draft=[0, 2, 3])) == 0
    assert len(fake.launched) == 3
    assert fake.launched[0]["spec_type"] == "none" and "spec_draft_n_max" not in fake.launched[0]
    assert [s.get("spec_draft_n_max") for s in fake.launched[1:]] == [2, 3]
    assert all(s["spec_type"] == "draft-mtp" for s in fake.launched[1:])
    out = capsys.readouterr().out
    assert "draft=0" in out and "draft=2" in out and "draft=3" in out
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-bench.json")).read_text())
    assert [v["label"] for v in doc["variants"]] == ["draft=0", "draft=2", "draft=3"]
    assert [r["draft_max"] for r in doc["rows"]] == [0, 2, 3]


def test_draft_on_model_without_speculation_fails_before_launch(monkeypatch, tmp_path) -> None:
    fake = FakeServer()
    _server_setup(monkeypatch, tmp_path, {"ctx_size": 32768}, fake)
    with pytest.raises(bench_cli.CliError, match=r"--draft.*spec_type"):
        bench_cli.run(_args(tmp_path, engine="server", draft=[2]))
    assert fake.launched == []


ENGRAM = {"model": "/m/a.gguf", "shard": "/e/ple.gguf_file"}


def test_engram_model_defaults_to_server_engine(monkeypatch, tmp_path, capsys) -> None:
    captured: dict[str, Any] = {}
    _setup(monkeypatch, tmp_path, {"ctx_size": 32768}, captured, fixed=ENGRAM)
    chosen: list[str] = []
    monkeypatch.setattr(bench_cli, "_run_server", lambda a, c, f: chosen.append("server") or 0)
    assert bench_cli.run(_args(tmp_path)) == 0
    assert chosen == ["server"] and "argv" not in captured


def test_llama_bench_refused_for_an_engram_model(monkeypatch, tmp_path) -> None:
    captured: dict[str, Any] = {}
    _setup(monkeypatch, tmp_path, {"ctx_size": 32768}, captured, fixed=ENGRAM)
    monkeypatch.setattr(bench_cli, "local_model", lambda c: pytest.fail("got past the check"))
    with pytest.raises(bench_cli.CliError, match="--shard"):
        bench_cli.run(_args(tmp_path, engine="llama-bench"))
    assert "argv" not in captured


# ── page cache (--cold) ───────────────────────────────────────────────────────

class PageServer(FakeServer):
    """Fake drop and fincore runners: 1 GB cached per file, 0 after a drop."""

    def __init__(self) -> None:
        super().__init__(granted=32768)
        self.events: list[str] = []
        self.dropped: set[str] = set()

    def env(self) -> sw.SweepEnv:
        e = super().env()
        e.drop_cache = lambda paths: (self.events.append("drop"),
                                      self.dropped.update(str(p) for p in paths))
        e.cached = lambda paths: {str(p): 0 if str(p) in self.dropped else 10 ** 9
                                  for p in paths}
        return e

    def launch(self, s: dict[str, Any]) -> Any:
        self.events.append("launch")
        return super().launch(s)


@pytest.mark.parametrize("cold", [True, False])
def test_server_bench_cold_and_warm(monkeypatch, tmp_path, cold) -> None:
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    fake = PageServer()
    _server_setup(monkeypatch, tmp_path, {"spec_type": "draft-mtp"}, fake)
    assert bench_cli.run(_args(tmp_path, depths=[0], cold=cold)) == 0
    assert fake.events == (["drop", "launch"] if cold else ["launch"])
    [saved] = (tmp_path / "results" / "m").glob("*-bench.json")
    doc = json.loads(saved.read_text())
    assert doc["page_cache"] == ("cold" if cold else "warm")
    assert doc["variants"][0]["page_cache_before"] == {
        str(tmp_path / "m.gguf"): 0 if cold else 10 ** 9}


def test_llama_bench_cold_drops_before_the_run(monkeypatch, tmp_path) -> None:
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    _setup(monkeypatch, tmp_path, {"ctx_size": 65536}, {})
    events: list[str] = []
    monkeypatch.setattr(bench_cli, "drop_page_cache", lambda paths: events.append("drop"))
    monkeypatch.setattr(bench_cli, "cached_bytes",
                        lambda paths: {str(p): 0 for p in paths})
    assert bench_cli.run(_args(tmp_path, engine="llama-bench", cold=True)) == 0
    [saved] = (tmp_path / "results" / "m").glob("*-bench.json")
    doc = json.loads(saved.read_text())
    assert events == ["drop"] and doc["page_cache"] == "cold"
    assert doc["page_cache_before"] == {str(tmp_path / "m.gguf"): 0}
