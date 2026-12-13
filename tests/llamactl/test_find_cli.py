"""End-to-end `llamactl find` with llama-fit-params, the server and llama-bench faked."""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from llamactl import find_cli
from llamactl.cli_common import Budget, ModelContext
from llamactl.core import bench as bn
from llamactl.core import sweep as sw
from llamactl.core.config import GlobalConfig, load_model
from llamactl.core.gguf import ModelFacts
from llamactl.core.lifecycle import ServerInfo, ServerState
from llamactl.core.machine import GpuMem
from llamactl.core.monitor import VramSnapshot
from llamactl.core.project import Projector
from tests.llamactl.test_serverbench import FILLER

GIB = 1024 * 1024
MODEL_TOML = """\
name = "M"
hf = "o/r:Q"

[settings]
ctx_size = 65536   # keep this comment
n_cpu_moe = 30
flash_attn = "on"

[backends.rocm]
cache_type_k = "q8_0"
"""


def _fit_runner(cmd: list[str], env: dict[str, str]) -> str:
    """Projection: 1500 + 560 MiB per expert layer on GPU + ctx/64."""
    a = dict(zip(cmd, cmd[1:]))
    gpu = 1500 + 560 * (41 - int(a.get("--n-cpu-moe", 0))) + int(a.get("--ctx-size", 4096)) // 64
    return f"| - ROCm0 (X) | 12272 = 12000 + ( {gpu} = {gpu - 500} + 300 + 200) + 0 |\n"


class Server:
    """Fake env: real VRAM = projection + 0.4 GiB (the part fit-params can't see)."""

    def __init__(self) -> None:
        self.cur: dict[str, Any] = {}
        self.launched: list[dict[str, Any]] = []
        self.probes = 0
        self.completions: list[dict[str, Any]] = []

    def env(self) -> sw.SweepEnv:
        return sw.SweepEnv(
            launch=self.launch, stop=lambda i: None, alive=lambda i: True, health=self.health,
            logs=lambda i: "", vram=self.vram, gpu_mem=lambda: GpuMem(1.0, 12.0, 0.1),
            http=self.http, sleep=lambda s: None, clock=lambda: 0.0)

    def launch(self, s: dict[str, Any]) -> ServerInfo:
        self.launched.append(s)
        self.cur = s
        return ServerInfo("m", "rocm", "sweep", "native", "0.0.0.0", 8080, "", pid=1)

    def health(self, port: int) -> ServerState:
        self.probes += 1
        # every run_arms call starts with a preflight probe, then one probe per launch
        return ServerState.STARTING if self.probes % 2 else ServerState.READY

    def vram(self, info: ServerInfo) -> VramSnapshot:
        proj = 1500 + 560 * (41 - self.cur["n_cpu_moe"]) + self.cur["ctx_size"] // 64
        v = int((proj / 1024 + 0.4) * GIB)
        return VramSnapshot(v, {"drm-memory-vram": v, "drm-memory-gtt": int(0.05 * GIB)}, {})

    def http(self, url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("/props"):
            return {"default_generation_settings": {"n_ctx": self.cur["ctx_size"]}}
        if url.endswith("/tokenize"):  # bench server engine: one token per character
            return {"tokens": [ord(c) for c in payload["content"]]}
        if url.endswith("/completion"):  # bench server engine: perfect prefix reuse
            self.completions.append(payload)
            n = len(payload["prompt"])
            depth = n - 512 if payload["n_predict"] > 1 else n
            return {"timings": {"prompt_n": n - depth, "cache_n": depth,
                                "prompt_per_second": 190.0, "predicted_per_second": 40.9,
                                "draft_n": 107, "draft_n_accepted": 73}}
        return {"timings": {"prompt_n": 2100, "prompt_per_second": 500.0,
                            "predicted_per_second": 30.0}}


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, budget_gib: float,
           extra: dict[str, Any] | None = None, toml: str = MODEL_TOML,
           server: Server | None = None, host_gib: float | None = None) -> tuple[Path, Server]:
    cfg_path = tmp_path / "m.toml"
    cfg_path.write_text(toml)
    model = load_model(cfg_path)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    facts = ModelFacts(gguf, "x", "M", 41, 262144, 256, 8, 0, 4, 1)
    settings = {**model.settings, **model.backends["rocm"], **(extra or {})}
    server = server or Server()
    monkeypatch.setattr(find_cli, "load_model_context",
                        lambda a, r: ModelContext(tmp_path, GlobalConfig(), model, "rocm", settings))
    monkeypatch.setattr(find_cli, "local_model", lambda c: facts)
    monkeypatch.setattr(find_cli, "live_budget", lambda a, g: Budget(
        budget_gib, GpuMem(1.0, 12.0, 0.1), 1.5, fixed=False, host_gib=host_gib))
    monkeypatch.setattr(find_cli, "make_projector",
                        lambda c, f, binary=None: Projector("/x", gguf, backend="vulkan",
                                                               runner=_fit_runner))
    monkeypatch.setattr(find_cli.sw, "make_env", lambda **kw: server.env())
    monkeypatch.setattr(find_cli.results_store, "evidence", lambda gpu=None, **kw: {"environment": {}})
    monkeypatch.setattr(find_cli.shutil, "which", lambda n: "/usr/bin/llama-bench")
    monkeypatch.setattr(find_cli, "load_filler", lambda root: FILLER)

    def fake_bench(binary: str, g: str, argv: list[str], *, backend: str) -> Iterator[bn.BenchRow]:
        yield bn.BenchRow("tg", 0, 128, 0, 31.0, 0.5, 33, "q8_0", "q8_0", "13022 (x)")
    monkeypatch.setattr(find_cli.bn, "run_bench", fake_bench)
    return cfg_path, server


def _args(tmp_path: Path, **kw: Any) -> argparse.Namespace:
    base = dict(model="m", backend=None, preset=None, set=[], reserve=None, budget=None,
                ctx=None, cache=None, fill=None, extra=None, no_bench=False, depths=None,
                write=False, mode="native", image=None, binary=None, build=None, load_timeout=30.0,
                no_save=False, repo_root=tmp_path, slots=None, layout="split",
                ram_budget=None, allow_streaming=False, cold=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_find_moe_steps_up_past_optimistic_projection_and_writes(monkeypatch, tmp_path,
                                                                  capsys) -> None:
    # budget 8.7 GiB (8909 MiB): projection says n=30 fits (8684 MiB), but real VRAM is
    # +0.4 GiB (9094 MiB) → over; n=31 is 8534 MiB real → ok
    cfg_path, server = _setup(monkeypatch, tmp_path, 8.7)
    assert find_cli.run(_args(tmp_path, write=True)) == 0
    out = capsys.readouterr().out
    tried = [s["n_cpu_moe"] for s in server.launched]
    assert tried[0] == 30 and tried[-1] == 31          # stepped up until real VRAM fit
    assert "n_cpu_moe = 31" in out and "31.0" in out   # result + bench summary
    text = cfg_path.read_text()
    assert "n_cpu_moe = 31" in text and "# keep this comment" in text
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-find.json")).read_text())
    assert doc["winner"] == {"ctx_size": 65536, "n_cpu_moe": 31}
    assert len(doc["arms"]) == len(server.launched) and doc["bench"][0]["tps"] == 31.0


def test_find_mtp_winner_is_timed_through_the_server(monkeypatch, tmp_path, capsys) -> None:
    _, server = _setup(monkeypatch, tmp_path, 8.7, {"spec_type": "draft-mtp"})
    called: list[str] = []
    monkeypatch.setattr(find_cli.bn, "run_bench", lambda *a, **k: called.append("llama-bench"))
    assert find_cli.run(_args(tmp_path, depths=[0, 16384])) == 0
    out = capsys.readouterr().out
    assert called == []                                       # llama-bench not used
    assert "engine: server · samplers: greedy" in out and "73/107 68%" in out
    bench = server.launched[-1]                               # the speed launch
    assert bench["n_cpu_moe"] == 31 and bench["parallel"] == 1
    assert bench["spec_type"] == "draft-mtp"
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-find.json")).read_text())
    assert doc["bench_engine"] == "server"
    assert [r["depth"] for r in doc["bench"]] == [0, 16384]
    assert doc["bench"][1]["prompt_n"] == 512 and doc["bench"][1]["tg_tps"] == 40.9
    assert doc["bench_server"]["samplers"] == "greedy"


def test_find_plain_winner_records_llama_bench_engine(monkeypatch, tmp_path) -> None:
    _setup(monkeypatch, tmp_path, 8.7)
    find_cli.run(_args(tmp_path))
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-find.json")).read_text())
    assert doc["bench_engine"] == "llama-bench"


def test_find_mtp_no_bench_skips_server_engine(monkeypatch, tmp_path) -> None:
    _, server = _setup(monkeypatch, tmp_path, 8.7, {"spec_type": "draft-mtp"})
    find_cli.run(_args(tmp_path, no_bench=True))
    assert server.completions == []


def test_find_without_write_leaves_config(monkeypatch, tmp_path, capsys) -> None:
    cfg_path, _ = _setup(monkeypatch, tmp_path, 9.0)
    find_cli.run(_args(tmp_path, no_bench=True))
    assert cfg_path.read_text() == MODEL_TOML
    assert "add --write" in capsys.readouterr().out


def test_find_unfittable_context_errors(monkeypatch, tmp_path) -> None:
    _setup(monkeypatch, tmp_path, 1.0)
    with pytest.raises(find_cli.CliError, match="does not fit even with all experts on CPU"):
        find_cli.run(_args(tmp_path))


def test_write_settings_respects_backend_override(tmp_path) -> None:
    p = tmp_path / "m.toml"
    p.write_text(MODEL_TOML)
    model = load_model(p)
    lines = find_cli.write_settings(p, model.backends, "rocm",
                                    {"ctx_size": 131072, "cache_type_k": "f16"})
    assert lines == ["[settings] ctx_size = 131072", '[backends.rocm] cache_type_k = "f16"']
    m2 = load_model(p)
    assert m2.settings["ctx_size"] == 131072 and m2.backends["rocm"]["cache_type_k"] == "f16"


def test_find_for_four_agents_writes_a_preset(monkeypatch, tmp_path, capsys) -> None:
    # 4 slots × 16384 = ctx_size 65536, the same total as the single-slot case above:
    # projection picks n=30, real VRAM says 31
    cfg_path, server = _setup(monkeypatch, tmp_path, 8.7)
    assert find_cli.run(_args(tmp_path, slots=4, ctx=16384, write=True, no_bench=True)) == 0
    out = capsys.readouterr().out
    for s in server.launched:
        assert (s["parallel"], s["ctx_size"], s["no_kv_unified"]) == (4, 65536, True)
        assert s["kv_unified"] is False
    m2 = load_model(cfg_path)
    preset = m2.presets["agents-4"]
    assert preset["parallel"] == 4 and preset["no_kv_unified"] is True
    assert preset["ctx_size"] == 65536 and preset["n_cpu_moe"] == 31
    assert m2.settings["ctx_size"] == 65536 and m2.settings["n_cpu_moe"] == 30  # unchanged
    assert "parallel" not in m2.settings
    assert "--preset agents-4" in out
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-find.json")).read_text())
    assert doc["slots"] == 4 and doc["layout"] == "split" and doc["target_ctx"] == 16384
    assert all(a["slots"] == 4 and a["target_ctx"] == 16384 and a["clamped"] is False
               for a in doc["arms"])


def test_find_slots_refuses_when_backend_overrides_the_preset(monkeypatch, tmp_path) -> None:
    # the appended line lands under [backends.rocm]
    cfg_path, _ = _setup(monkeypatch, tmp_path, 8.7, toml=MODEL_TOML + "n_cpu_moe = 36\n")
    before = cfg_path.read_text()
    with pytest.raises(find_cli.CliError, match=r"\[backends.rocm\] sets n_cpu_moe"):
        find_cli.run(_args(tmp_path, slots=4, ctx=16384, write=True, no_bench=True))
    assert cfg_path.read_text() == before  # nothing written


def test_find_slots_needs_ctx(monkeypatch, tmp_path) -> None:
    _setup(monkeypatch, tmp_path, 8.7)
    with pytest.raises(find_cli.CliError, match="--ctx"):
        find_cli.run(_args(tmp_path, slots=4))


def test_write_preset_equal_backend_value_is_no_conflict(tmp_path) -> None:
    p = tmp_path / "m.toml"
    p.write_text(MODEL_TOML)
    model = load_model(p)
    lines = find_cli.write_preset(p, model.backends, "rocm", "agents-4",
                                  {"parallel": 4, "cache_type_k": "q8_0"})
    assert lines == ["[presets.agents-4] parallel = 4", '[presets.agents-4] cache_type_k = "q8_0"']
    assert "# keep this comment" in p.read_text()


def test_find_engram_winner_is_timed_through_the_server(monkeypatch, tmp_path) -> None:
    (tmp_path / "a.gguf").write_bytes(b"GGUF")
    (tmp_path / "ple.gguf_file").write_bytes(b"GGUF")
    toml = MODEL_TOML.replace('hf = "o/r:Q"',
                              f'model = "{tmp_path}/a.gguf"\nshard = "{tmp_path}/ple.gguf_file"')
    assert toml != MODEL_TOML
    _setup(monkeypatch, tmp_path, 8.7, toml=toml)
    called: list[str] = []
    monkeypatch.setattr(find_cli.bn, "run_bench", lambda *a, **k: called.append("llama-bench"))
    find_cli.run(_args(tmp_path, depths=[0]))
    doc = json.loads(next((tmp_path / "results" / "m").glob("*-find.json")).read_text())
    assert doc["bench_engine"] == "server" and called == []
    assert doc["model_files"] == [{"path": str(tmp_path / "m.gguf"), "bytes": 4},
                                  {"path": str(tmp_path / "ple.gguf_file"), "bytes": 4}]


# A tuned key fixed at the top level: refuse before any launch, write nothing.
@pytest.mark.parametrize("fixed_line, kw, named", [
    ("n_cpu_moe = 30", {}, "n_cpu_moe"),
    ("ctx_size = 65536", {}, "ctx_size"),
    ("cache_type_v = \"q8_0\"", {"cache": "q8_0"}, "cache_type_v"),
    ("parallel = 4", {"slots": 4, "ctx": 16384}, "parallel"),
])
def test_find_refuses_to_tune_a_fixed_top_level_key(monkeypatch, tmp_path, fixed_line, kw,
                                                    named) -> None:
    key = fixed_line.split(" ")[0]
    body = "\n".join(line for line in MODEL_TOML.splitlines() if not line.startswith(key + " "))
    toml = body.replace('hf = "o/r:Q"', f'hf = "o/r:Q"\n{fixed_line}') + "\n"
    cfg_path, server = _setup(monkeypatch, tmp_path, 8.7, toml=toml)
    with pytest.raises(find_cli.CliError, match=f"{named}.*top level.*find cannot tune it"):
        find_cli.run(_args(tmp_path, write=True, **kw))
    assert server.launched == [] and cfg_path.read_text() == toml


def test_find_write_with_an_untuned_fixed_key_still_loads(monkeypatch, tmp_path) -> None:
    toml = MODEL_TOML.replace('hf = "o/r:Q"', 'hf = "o/r:Q"\njinja = true')
    cfg_path, _ = _setup(monkeypatch, tmp_path, 8.7, toml=toml)
    assert find_cli.run(_args(tmp_path, write=True, no_bench=True)) == 0
    model = load_model(cfg_path)
    assert model.fixed["jinja"] is True and model.settings["n_cpu_moe"] == 31



# ── host RAM ──────────────────────────────────────────────────────────────────

from llamactl.core import hostmem as hm  # noqa: E402
from tests.llamactl.test_sweep import HGIB, HostReader  # noqa: E402


class HostServer(Server):
    """Scoped launches: resident memory and per-request reads from a fake cgroup."""

    def __init__(self, resident_gib: float, speed_reads: int = 0,
                 weights_cached: bool = False) -> None:
        super().__init__()
        self.reader = HostReader(resident=int(resident_gib * HGIB))
        self.speed_reads = speed_reads
        self.weights_cached = weights_cached

    def env(self) -> sw.SweepEnv:
        e = super().env()
        e.host = lambda info: hm.HostMonitor(self.reader, start_thread=False)
        # the weight file (made 2 GiB sparse by _big_weights): fully cached or not at all
        e.cached = lambda paths: {str(f): (f.stat().st_size if self.weights_cached else 0)
                                  for f in paths}
        return e

    def http(self, url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("/chat/completions"):
            self.reader.add(self.speed_reads)
        return super().http(url, payload, timeout)


def _big_weights(tmp_path: Path) -> None:
    """The fake GGUF as a 2 GiB sparse file, so a missing cache is above the tolerance."""
    os.truncate(tmp_path / "m.gguf", 2 * HGIB)


def test_find_pinned_weights_do_not_fit(monkeypatch, tmp_path, capsys) -> None:
    """Scenario: Pinned weights do not fit."""
    server = HostServer(resident_gib=19.0)
    _setup(monkeypatch, tmp_path, 9.5, extra={"load_mode": "none"}, server=server,
           host_gib=12.0)
    assert find_cli.run(_args(tmp_path)) == 1
    out = capsys.readouterr().out
    assert len(server.launched) == 1                    # no further arm
    assert "ram-over" in out and "does not fit host RAM" in out
    assert 'load_mode = "mmap"' in out
    [saved] = (tmp_path / "results" / "m").glob("*-find.json")
    doc = json.loads(saved.read_text())
    assert doc["stopped"]["verdict"] == "ram-over" and doc["winner"] is None


def test_find_streaming_stops_without_the_flag(monkeypatch, tmp_path, capsys) -> None:
    server = HostServer(resident_gib=1.6, speed_reads=7 * HGIB)
    _setup(monkeypatch, tmp_path, 8.7, server=server, host_gib=20.0)
    _big_weights(tmp_path)
    assert find_cli.run(_args(tmp_path, no_bench=True)) == 1
    out = capsys.readouterr().out
    assert "stopped at 31: streaming" in out and "--allow-streaming" in out
    assert 'load_mode = "mmap"' not in out             # load_mode unset is mmap already


def test_find_streaming_allowed(monkeypatch, tmp_path, capsys) -> None:
    """Scenario: Streaming allowed (n=30 is over VRAM; n=31, the only fit, streams)."""
    server = HostServer(resident_gib=1.6, speed_reads=7 * HGIB)
    _setup(monkeypatch, tmp_path, 8.7, server=server, host_gib=20.0)
    _big_weights(tmp_path)
    assert find_cli.run(_args(tmp_path, no_bench=True, allow_streaming=True)) == 0
    out = capsys.readouterr().out
    assert "n_cpu_moe = 31" in out and "it streams" in out
    [saved] = (tmp_path / "results" / "m").glob("*-find.json")
    doc = json.loads(saved.read_text())
    assert doc["winner"]["n_cpu_moe"] == 31 and doc["allow_streaming"] is True


def test_find_shard_reads_with_cached_weights_are_ok(monkeypatch, tmp_path, capsys) -> None:
    """7 GB read per request, but the weight file stays fully cached (the reads are
    shard rows, as in the task 10.2 run): not `streaming`, the arm wins."""
    server = HostServer(resident_gib=1.6, speed_reads=7 * HGIB, weights_cached=True)
    _setup(monkeypatch, tmp_path, 8.7, server=server, host_gib=20.0)
    _big_weights(tmp_path)
    assert find_cli.run(_args(tmp_path, no_bench=True)) == 0
    out = capsys.readouterr().out
    assert "n_cpu_moe = 31" in out and "streams" not in out
