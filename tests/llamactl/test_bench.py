"""Tests for llamactl.core.bench — llama-bench argv and jsonl parsing."""
from __future__ import annotations

import json
from collections.abc import Iterable

import pytest

from llamactl.core import bench as bn


def _line(**kw) -> str:
    base = {"build_commit": "986cb96a8d", "build_number": 13022, "n_cpu_moe": 33,
            "type_k": "q8_0", "type_v": "q8_0", "n_prompt": 512, "n_gen": 0, "n_depth": 0,
            "avg_ts": 812.5, "stddev_ts": 4.25, "samples_ts": [810.0, 815.0]}
    base.update(kw)
    return json.dumps(base) + "\n"


def test_bench_argv_maps_settings_and_ignores_server_keys() -> None:
    s = {"ctx_size": 262144, "n_cpu_moe": 33, "cache_type_k": "q8_0", "cache_type_v": "q8_0",
         "flash_attn": "on", "batch_size": 1024, "ubatch_size": 256, "load_mode": "none",
         "jinja": True, "temp": 0.7, "cram": 2048, "spec_type": "draft-mtp"}
    argv = bn.bench_argv(s, depths=[0, 32768], n_prompt=512, n_gen=128, reps=2)
    assert argv == ["-ncmoe", "33", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
                    "-b", "1024", "-ub", "256", "-lm", "none",
                    "-p", "512", "-n", "128", "-d", "0,32768", "-r", "2", "-o", "jsonl"]


def test_bench_argv_vary_and_cpu_moe() -> None:
    argv = bn.bench_argv({"n_cpu_moe": 33, "cpu_moe": True}, depths=[0], n_prompt=64,
                         n_gen=16, reps=1, n_layers=41,
                         vary={"cache_type_k": ["f16", "q8_0"]})
    assert argv[:4] == ["-ncmoe", "41", "-ctk", "f16,q8_0"]
    argv = bn.bench_argv({"n_cpu_moe": 33}, depths=[0], n_prompt=64, n_gen=16, reps=1,
                         vary={"n_cpu_moe": [30, 33, 36]})
    assert argv[:2] == ["-ncmoe", "30,33,36"]


def test_parse_row_pp_and_tg() -> None:
    pp = bn.parse_row(_line())
    tg = bn.parse_row(_line(n_prompt=0, n_gen=128, n_depth=32768, avg_ts=31.5))
    assert pp is not None and tg is not None
    assert (pp.test, pp.depth, pp.tps, pp.n_cpu_moe) == ("pp", 0, 812.5, 33)
    assert (tg.test, tg.depth, tg.tps) == ("tg", 32768, 31.5)
    assert pp.build == "13022 (986cb96a8d)" and pp.type_k == "q8_0"


def test_parse_row_ignores_noise() -> None:
    assert bn.parse_row("ggml_cuda_init: found 1 ROCm devices\n") is None
    assert bn.parse_row("{not json\n") is None


def test_not_benched() -> None:
    assert bn.not_benched({"spec_type": "draft-mtp"}) == ["spec_type"]
    assert bn.not_benched({"spec_type": "none"}) == []


class FakeProc:
    def __init__(self, out: list[str], code: int = 0, err: str = "") -> None:
        self.out, self.code, self.err, self.killed = out, code, err, False

    def lines(self) -> Iterable[str]:
        return iter(self.out)

    def finish(self) -> tuple[int, str]:
        return self.code, self.err

    def kill(self) -> None:
        self.killed = True


def test_run_bench_streams_rows_and_builds_command() -> None:
    seen: list[list[str]] = []
    proc = FakeProc(["noise\n", _line(), _line(n_prompt=0, n_gen=128)])

    def spawn(cmd: list[str], env: dict[str, str]) -> FakeProc:
        seen.append(cmd)
        return proc
    rows = list(bn.run_bench("/usr/bin/llama-bench", "/m.gguf", ["-p", "512"],
                             backend="vulkan", spawner=spawn))
    assert [r.test for r in rows] == ["pp", "tg"]
    assert seen[0] == ["/usr/bin/llama-bench", "-m", "/m.gguf", "-p", "512"]


def test_run_bench_failure_reports_stderr_tail() -> None:
    proc = FakeProc([_line()], code=1, err="load_tensors: ...\nROCm error: out of memory\n")
    gen = bn.run_bench("/b", "/m", [], backend="vulkan", spawner=lambda c, e: proc)
    with pytest.raises(bn.BenchError, match="out of memory") as exc:
        list(gen)
    assert "after 1 test" in str(exc.value)
