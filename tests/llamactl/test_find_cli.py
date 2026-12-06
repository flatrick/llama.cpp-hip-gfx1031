"""End-to-end `llamactl find` with llama-fit-params, the server and llama-bench faked."""
from __future__ import annotations

import argparse
import json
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
           extra: dict[str, Any] | None = None) -> tuple[Path, Server]:
    cfg_path = tmp_path / "m.toml"
    cfg_path.write_text(MODEL_TOML)
    model = load_model(cfg_path)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    facts = ModelFacts(gguf, "x", "M", 41, 262144, 256, 8, 0, 4, 1)
    settings = {**model.settings, **model.backends["rocm"], **(extra or {})}
    server = Server()
    monkeypatch.setattr(find_cli, "load_model_context",
                        lambda a, r: ModelContext(tmp_path, GlobalConfig(), model, "rocm", settings))
    monkeypatch.setattr(find_cli, "local_model", lambda c: facts)
    monkeypatch.setattr(find_cli, "live_budget", lambda a, g: Budget(
        budget_gib, GpuMem(1.0, 12.0, 0.1), 1.5, fixed=False))
    monkeypatch.setattr(find_cli, "make_projector",
                        lambda c, f, binary=None: Projector("/x", gguf, backend="vulkan",
                                                               runner=_fit_runner))
    monkeypatch.setattr(find_cli.sw, "make_env", lambda **kw: server.env())
    monkeypatch.setattr(find_cli.results_store, "evidence", lambda gpu=None: {"environment": {}})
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
                no_save=False, repo_root=tmp_path)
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
