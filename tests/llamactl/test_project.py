"""Tests for llamactl.core.project — llama-fit-params parsing and searches."""
from __future__ import annotations

from pathlib import Path

import pytest

from llamactl.core import project as pj

# Verbatim from llama-fit-params (build 13022) on Qwen3.6-35B-A3B-MTP, -ncmoe 30.
REAL = """\
0.00.250.368 I common_memory_breakdown_print: | memory breakdown [MiB] | total    free     self   model   context   compute    unaccounted |
0.00.250.370 I common_memory_breakdown_print: |   - ROCm0 (RX 6700 XT) | 12272 = 12064 + ( 9166 =  7912 +     745 +     508) +       -8958 |
0.00.250.370 I common_memory_breakdown_print: |   - Host               |                  17455 = 17375 +       0 +      80                |
0.00.273.153 I common_params_fit_impl: projected to use 9166 MiB of device memory vs. 12064 MiB of free device memory
"""


def test_parse_real_breakdown() -> None:
    p = pj.parse_breakdown(REAL)
    assert p.gpu_device == "ROCm0" and p.gpu_total == 12272
    assert (p.gpu_self, p.gpu_model, p.gpu_context, p.gpu_compute) == (9166, 7912, 745, 508)
    assert p.host_self == 17455
    assert p.gpu_self_gib == pytest.approx(9166 / 1024)


def test_parse_host_columns() -> None:
    p = pj.parse_breakdown(REAL)
    assert (p.host_model, p.host_context, p.host_compute) == (17375, 0, 80)


def _host(model: int, ctx: int, comp: int) -> pj.Projection:
    return pj.Projection("ROCm0", 12272, 9000, 8000, 500, 500, model + ctx + comp,
                         model, ctx, comp)


@pytest.mark.parametrize("mode", [None, "auto", "mmap"])
def test_mmap_weights_are_streamed(mode) -> None:
    """Scenario: mmap weights are streamed."""
    settings = {} if mode is None else {"load_mode": mode}
    assert pj.host_split(_host(18000, 200, 300), settings) == (500, 18000)


def test_pinned_weights_are_resident() -> None:
    """Scenario: Pinned weights are resident."""
    assert pj.host_split(_host(18000, 200, 300), {"load_mode": "none"}) == (18500, 0)


# b13111, llama-fit-params on qwen4-35b-a3b-ple with the engram (design.md):
# `Host | 38824 = 38615 + 0 + 209`; the engram file is 21760487616 B.
B13111_HOST = "| - ROCm0 (RX 6700 XT) | 12272 = 11000 + ( 8970 = 5134 + 1754 + 2080) + 0 |\n" \
              "| - Host | 38824 = 38615 + 0 + 209 |\n"
ENGRAM_BYTES = 21760487616


def test_engram_is_streamed() -> None:
    """Scenario: Engram is streamed (in every load mode; the Host model column
    already includes it)."""
    p = pj.parse_breakdown(B13111_HOST)
    shard_mib = ENGRAM_BYTES / 1024 ** 2
    resident, streamed = pj.host_split(p, {"load_mode": "none"}, ENGRAM_BYTES)
    assert streamed == pytest.approx(shard_mib)
    assert resident == pytest.approx(209 + 38615 - shard_mib)
    resident, streamed = pj.host_split(p, {"load_mode": "mmap"}, ENGRAM_BYTES)
    assert (resident, streamed) == (209, 38615)


def test_parse_vulkan_device_without_description() -> None:
    text = ("| - Vulkan0 | 12272 = 11000 + ( 5000 = 4000 + 600 + 400) + 0 |\n"
            "| - Host | 100 = 90 + 0 + 10 |\n")
    p = pj.parse_breakdown(text)
    assert p.gpu_device == "Vulkan0" and p.gpu_self == 5000 and p.host_self == 100


def test_parse_failure_surfaces_error_line() -> None:
    with pytest.raises(pj.ProjectionError, match="unknown model architecture"):
        pj.parse_breakdown("0.00.1 E llama_model_load: error loading model: "
                           "unknown model architecture: 'foo'\n")


def test_projection_argv_keeps_only_memory_keys() -> None:
    s = {"ctx_size": 65536, "n_cpu_moe": 30, "cache_type_k": "q8_0", "flash_attn": "on",
         "temp": 0.7, "jinja": True, "cram": 2048, "spec_type": "draft-mtp",
         "reasoning": "auto", "cpu_moe": False}
    argv = pj.projection_argv(s)
    assert argv == ["--ctx-size", "65536", "--n-cpu-moe", "30", "--cache-type-k", "q8_0",
                    "--flash-attn", "on"]


def test_unprojected_detects_moe_cache() -> None:
    assert pj.unprojected({"moe_cache_mib": 1024}) == ["moe_cache_mib"]
    assert pj.unprojected({"moe_cache_mib": 0}) == []


def test_unprojected_detects_spec_and_draft() -> None:
    assert pj.unprojected({"spec_type": "draft-mtp"}) == ["spec_type"]
    assert pj.unprojected({"spec_type": "none", "model_draft": None}) == []


# ── searches against a synthetic, monotonic model ─────────────────────────────

def _fake_runner(calls: list[list[str]]):
    """GPU MiB = 1500 weights-on-gpu-floor + 560 per expert layer on GPU + ctx/64."""
    def run(cmd: list[str], env: dict[str, str]) -> str:
        calls.append(cmd)
        a = dict(zip(cmd[::1], cmd[1::1]))
        ctx = int(a.get("--ctx-size", 4096))
        n = int(a.get("--n-cpu-moe", 0))
        gpu = 1500 + 560 * (41 - n) + ctx // 64
        return (f"| - ROCm0 (X) | 12272 = 12000 + ( {gpu} = {gpu - 500} + 300 + 200) + 0 |\n"
                f"| - Host | {n * 560} = {n * 560} + 0 + 0 |\n")
    return run


def _proj(calls: list[list[str]]) -> pj.Projector:
    return pj.Projector("/bin/llama-fit-params", Path("/m.gguf"), backend="vulkan",
                        runner=_fake_runner(calls))


def test_min_n_cpu_moe_bisects_to_smallest_fitting() -> None:
    calls: list[list[str]] = []
    proj = _proj(calls)
    budget = 9000.0
    n, p = pj.min_n_cpu_moe(proj, {"ctx_size": 65536}, budget, 41) or (None, None)
    # 1500 + 560*(41-n) + 1024 <= 9000  →  n >= 41 - 11.88  →  n = 30
    assert n == 30 and p is not None and p.gpu_self <= budget
    assert proj.project({"ctx_size": 65536, "n_cpu_moe": 29}).gpu_self > budget
    assert len(calls) <= 9  # bisect, not a linear walk over 42 values
    assert all("-fit" in c and "off" in c for c in calls)


def test_min_n_cpu_moe_lo_hint_same_answer_fewer_calls() -> None:
    cold: list[list[str]] = []
    warm: list[list[str]] = []
    a = pj.min_n_cpu_moe(_proj(cold), {"ctx_size": 65536}, 9000.0, 41)
    b = pj.min_n_cpu_moe(_proj(warm), {"ctx_size": 65536}, 9000.0, 41, lo_hint=28)
    assert a is not None and b is not None and a[0] == b[0] == 30
    assert len(warm) < len(cold)


def test_min_n_cpu_moe_none_when_even_all_on_cpu_fails() -> None:
    assert pj.min_n_cpu_moe(_proj([]), {"ctx_size": 65536}, 1000.0, 41) is None


def test_min_n_cpu_moe_zero_when_everything_fits() -> None:
    r = pj.min_n_cpu_moe(_proj([]), {"ctx_size": 4096}, 1e9, 41)
    assert r is not None and r[0] == 0


def test_max_ctx_bisects_on_4k_steps() -> None:
    proj = _proj([])
    base = {"n_cpu_moe": 30}
    r = pj.max_ctx(proj, base, 9000.0, ctx_cap=262144)
    assert r is not None
    c, p = r
    assert c % 4096 == 0 and p.gpu_self <= 9000
    assert proj.project({**base, "ctx_size": c + 4096}).gpu_self > 9000


def test_max_ctx_capped_and_none() -> None:
    proj = _proj([])
    assert pj.max_ctx(proj, {"n_cpu_moe": 41}, 1e9, ctx_cap=131072) == (
        131072, proj.project({"n_cpu_moe": 41, "ctx_size": 131072}))
    assert pj.max_ctx(proj, {"n_cpu_moe": 0}, 100.0, ctx_cap=131072) is None


def test_projector_memoises_identical_settings() -> None:
    calls: list[list[str]] = []
    proj = _proj(calls)
    proj.project({"ctx_size": 4096, "temp": 0.1})
    proj.project({"ctx_size": 4096, "temp": 0.9})  # temp is not a memory key
    assert len(calls) == 1 and proj.calls == 1


def test_engram_reaches_the_projection() -> None:
    calls: list[list[str]] = []
    proj = pj.Projector("/bin/llama-fit-params", Path("/m/a.gguf"),
                        shards=[Path("/e/ple.gguf_file")], backend="vulkan",
                        runner=_fake_runner(calls))
    proj.project({"ctx_size": 4096})
    assert calls[0][1:5] == ["-m", "/m/a.gguf", "--shard", "/e/ple.gguf_file"]


def test_several_shards_comma_joined_and_none_omitted() -> None:
    calls: list[list[str]] = []
    pj.Projector("/x", Path("/m/a.gguf"), shards=[Path("/e/a"), Path("/e/b")],
                 backend="vulkan", runner=_fake_runner(calls)).project({})
    pj.Projector("/x", Path("/m/a.gguf"), backend="vulkan",
                 runner=_fake_runner(calls)).project({})
    assert calls[0][3:5] == ["--shard", "/e/a,/e/b"]
    assert "--shard" not in calls[1]
