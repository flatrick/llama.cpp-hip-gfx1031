"""Tests for llamactl.core.find — candidate search against a fake verifier."""
from __future__ import annotations

from typing import Any

from llamactl.core import find as fd
from llamactl.core.sweep import ArmResult


def _verifier(ok_when: Any, log: list[str]) -> fd.Verify:
    def verify(label: str, overrides: dict[str, Any]) -> ArmResult:
        log.append(label)
        verdict = "ok" if ok_when(overrides) else "over"
        return ArmResult(label, dict(overrides), ok=True, verdict=verdict)
    return verify


def test_moe_starts_at_projection_and_tries_one_less() -> None:
    log: list[str] = []
    res = fd.search_moe(33, 41, _verifier(lambda o: o["n_cpu_moe"] >= 32, log), ctx=65536)
    assert log == ["33", "32", "31"] and res.winner is not None and res.winner.label == "32"
    assert res.winner.settings == {"ctx_size": 65536, "n_cpu_moe": 32, "cpu_moe": False}


def test_moe_steps_up_when_projection_was_optimistic() -> None:
    log: list[str] = []
    res = fd.search_moe(33, 41, _verifier(lambda o: o["n_cpu_moe"] >= 35, log), ctx=262144)
    assert log == ["33", "34", "35"] and res.winner is not None and res.winner.label == "35"


def test_moe_gives_up_after_up_steps_and_respects_bounds() -> None:
    log: list[str] = []
    res = fd.search_moe(40, 41, _verifier(lambda o: False, log), ctx=262144)
    assert res.winner is None and log == ["40", "41"]
    log2: list[str] = []
    res2 = fd.search_moe(0, 41, _verifier(lambda o: True, log2), ctx=4096)
    assert log2 == ["0"] and res2.winner is not None


def test_moe_tight_is_not_good() -> None:
    def verify(label: str, o: dict[str, Any]) -> ArmResult:
        return ArmResult(label, o, ok=True, verdict="tight" if o["n_cpu_moe"] < 34 else "ok")
    res = fd.search_moe(33, 41, verify, ctx=65536)
    assert res.winner is not None and res.winner.label == "34"


def test_dense_steps_down_on_4k_grid() -> None:
    log: list[str] = []
    res = fd.search_dense(131072, _verifier(lambda o: o["ctx_size"] <= 115000, log))
    assert log == ["131072", "122880", "114688"]
    assert res.winner is not None and res.winner.settings["ctx_size"] == 114688


def test_dense_none_below_floor() -> None:
    res = fd.search_dense(12288, _verifier(lambda o: False, []), floor=4096)
    assert res.winner is None and [r.label for r in res.tried] == ["12288", "4096"]


def test_dense_with_slots_steps_per_slot_and_launches_the_total() -> None:
    log: list[str] = []
    res = fd.search_dense(32768, _verifier(lambda o: o["ctx_size"] <= 100000, log), slots=4)
    assert log == ["32768", "24576"]  # labels are per slot
    assert res.winner is not None and res.winner.settings["ctx_size"] == 4 * 24576


def test_preset_conflicts_only_for_different_backend_values() -> None:
    backends = {"rocm": {"n_cpu_moe": 36, "cache_type_k": "q8_0"}}
    vals = {"n_cpu_moe": 34, "cache_type_k": "q8_0", "parallel": 4}
    assert fd.preset_conflicts(backends, "rocm", vals) == ["n_cpu_moe"]
    assert fd.preset_conflicts(backends, "vulkan", vals) == []


def test_target_section_follows_backend_override() -> None:
    backends = {"rocm": {"ctx_size": 131072, "cache_type_k": "q8_0"}}
    assert fd.target_section(backends, "rocm", "ctx_size") == "backends.rocm"
    assert fd.target_section(backends, "rocm", "n_cpu_moe") == "settings"
    assert fd.target_section(backends, "vulkan", "ctx_size") == "settings"


def test_winner_settings_picks_tuned_keys() -> None:
    r = ArmResult("32", {"ctx_size": 65536, "n_cpu_moe": 32, "cpu_moe": False, "temp": 0.7},
                  ok=True, verdict="ok")
    assert fd.winner_settings(r, ("ctx_size", "n_cpu_moe")) == {"ctx_size": 65536,
                                                                 "n_cpu_moe": 32}



def _host_verifier(verdicts: dict[int, str], log: list[str]) -> fd.Verify:
    def verify(label: str, o: dict[str, Any]) -> ArmResult:
        log.append(label)
        return ArmResult(label, dict(o), ok=True, verdict=verdicts.get(o["n_cpu_moe"], "over"))
    return verify


def test_ram_over_up_step_ends_the_moe_search() -> None:
    log: list[str] = []
    res = fd.search_moe(33, 41, _host_verifier({34: "ram-over", 35: "ok"}, log), ctx=65536,
                        stop=fd.host_stop())
    assert res.winner is None and log == ["33", "34"]
    assert res.stopped is not None and res.stopped.verdict == "ram-over"


def test_ram_over_candidate_launches_nothing_more() -> None:
    log: list[str] = []
    res = fd.search_moe(33, 41, _host_verifier({33: "ram-over"}, log), ctx=65536,
                        stop=fd.host_stop())
    assert log == ["33"] and res.winner is None and res.stopped is not None


def test_streaming_wins_only_when_allowed() -> None:
    log: list[str] = []
    res = fd.search_moe(33, 41, _host_verifier({33: "streaming"}, log), ctx=65536,
                        stop=fd.host_stop())
    assert res.winner is None and res.stopped is not None and log == ["33"]
    log2: list[str] = []
    res2 = fd.search_moe(33, 41, _host_verifier({33: "streaming", 32: "over"}, log2),
                         ctx=65536, stop=fd.host_stop(True), allow_streaming=True)
    assert res2.winner is not None and res2.winner.verdict == "streaming"
    assert fd.good(res2.winner, allow_streaming=True) and not fd.good(res2.winner)


def test_dense_stops_on_ram_over() -> None:
    def verify(label: str, o: dict[str, Any]) -> ArmResult:
        return ArmResult(label, o, ok=True, verdict="ram-over")
    res = fd.search_dense(131072, verify, stop=fd.host_stop())
    assert res.winner is None and [r.label for r in res.tried] == ["131072"]
