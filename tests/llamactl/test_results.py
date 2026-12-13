"""Tests for llamactl.core.results — the results store."""
from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path

from llamactl.core import results as rs
from llamactl.core.machine import GpuMem

T0 = datetime.datetime(2026, 12, 6, 12, 0, 0, tzinfo=datetime.timezone.utc)


def _ev() -> dict:
    return {"environment": {"llama_build": "13022"}, "gpu_before": {"vram_used_gib": 0.8}}


@dataclass
class Row:
    ctx: int
    path: Path


def test_save_writes_evidence_and_payload(tmp_path: Path) -> None:
    p = rs.save(tmp_path, "qwen/x:Q5", "sweep-ctx", {"rows": [Row(4096, Path("/a"))]},
                model_files=[], now=T0, evidence_fn=_ev)
    assert p.parent.name == "qwen_x_Q5"  # unsafe chars replaced
    assert p.name == "20261206T120000Z-sweep-ctx.json"
    doc = json.loads(p.read_text())
    assert doc["model"] == "qwen/x:Q5" and doc["kind"] == "sweep-ctx"
    assert doc["environment"]["llama_build"] == "13022"
    assert doc["rows"] == [{"ctx": 4096, "path": "/a"}]


def test_same_second_does_not_overwrite(tmp_path: Path) -> None:
    a = rs.save(tmp_path, "m", "plan", {"n": 1}, model_files=[], now=T0, evidence_fn=_ev)
    b = rs.save(tmp_path, "m", "plan", {"n": 2}, model_files=[], now=T0, evidence_fn=_ev)
    assert a != b and json.loads(a.read_text())["n"] == 1


def test_load_all_sorted_and_filtered(tmp_path: Path) -> None:
    rs.save(tmp_path, "m", "plan", {}, model_files=[], now=T0 + datetime.timedelta(hours=1), evidence_fn=_ev)
    rs.save(tmp_path, "m", "bench", {}, model_files=[], now=T0, evidence_fn=_ev)
    rs.save(tmp_path, "other", "plan", {}, model_files=[], now=T0, evidence_fn=_ev)
    (tmp_path / "m" / "broken.json").write_text("{nope")
    docs = rs.load_all(tmp_path, "m")
    assert [d["kind"] for d in docs] == ["bench", "plan"]
    assert len(rs.load_all(tmp_path)) == 3


def test_bench_engine_defaults_to_llama_bench_for_old_files(tmp_path: Path) -> None:
    old = rs.save(tmp_path, "m", "bench", {"rows": []}, model_files=[], now=T0, evidence_fn=_ev)
    new = rs.save(tmp_path, "m", "bench", {"engine": "server", "rows": []}, model_files=[], now=T0,
                  evidence_fn=_ev)
    assert rs.bench_engine(json.loads(old.read_text())) == "llama-bench"
    assert rs.bench_engine(json.loads(new.read_text())) == "server"


def test_evidence_uses_given_gpu() -> None:
    ev = rs.evidence(GpuMem(1.0, 12.0, 0.1, "card1"), env_fn=lambda: {"kernel": "k"})
    assert ev["environment"] == {"kernel": "k"}
    assert ev["gpu_before"]["vram_used_gib"] == 1.0 and ev["gpu_before"]["card"] == "card1"


def test_evidence_records_host_state() -> None:
    from llamactl.core.config import GlobalConfig
    from llamactl.core.hostmem import MemInfo
    mi = MemInfo(32 * 1024 * 1024, 25 * 1024 * 1024, 0)
    ev = rs.evidence(GpuMem(1.0, 12.0, 0.1), env_fn=lambda: {}, meminfo=mi,
                     global_cfg=GlobalConfig(ram_reserve_gb=5.0, stream_gb=2.0))
    assert ev["host_before"] == {"MemTotal": 32 * 1024 * 1024, "MemAvailable": 25 * 1024 * 1024,
                                 "SwapTotal": 0}
    assert ev["host_budget_gib"] == 20.0
    assert (ev["ram_reserve_gb"], ev["stream_gb"]) == (5.0, 2.0)
    fixed = rs.evidence(GpuMem(1.0, 12.0, 0.1), env_fn=lambda: {}, meminfo=mi, host_gib=12.0)
    assert fixed["host_budget_gib"] == 12.0


def test_old_results_without_host_evidence(tmp_path: Path) -> None:
    """Scenario: Old results without host evidence."""
    p = rs.save(tmp_path, "m", "sweep-moe", {"arms": [{"label": "35"}]}, model_files=[],
                now=T0, evidence_fn=_ev)
    doc = rs.load_all(tmp_path, "m")[0]
    assert doc["_path"] == str(p)
    assert rs.host_absent(doc) == "not recorded"
    assert rs.host_absent(doc["arms"][0]) == "not recorded"
    assert rs.host_absent({"host_absent": "container"}) == "container"
    assert rs.host_absent({"host": {"resident_gib": 1.6}}) is None
    assert rs.host_absent({"host_before": {"MemTotal": 1}}) is None


def test_model_files_recorded(tmp_path: Path) -> None:
    files = [{"path": "/m/a.gguf", "bytes": 10}, {"path": "/e/ple.gguf_file", "bytes": 3}]
    p = rs.save(tmp_path, "m", "plan", {"rows": []}, model_files=files, now=T0, evidence_fn=_ev)
    assert json.loads(p.read_text())["model_files"] == files
