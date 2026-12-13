"""Tests for llamactl.core.sweep — no GPU, no server: a scripted fake SweepEnv."""
from __future__ import annotations

import argparse
import json
import threading
import os
from pathlib import Path
from typing import Any

import pytest

from llamactl.core import sweep as sw
from llamactl.core.lifecycle import ServerInfo, ServerState
from llamactl.core.monitor import VramSnapshot
from llamactl.core.serverapi import Timings
from llamactl.cli_common import parse_set as _parse_set
from llamactl import sweep_cli
from llamactl.cli_common import CliError
from llamactl.core.mapper import to_argv
from llamactl.sweep_cli import format_row
from llamactl.core.filler import EditAnchor

GIB = sw.GIB_KIB

LOAD_LOG = """\
load_tensors: offloading 40 repeating layers to GPU
load_tensors: offloaded 41/41 layers to GPU
load_tensors:   CPU_Mapped model buffer size =  1500.25 MiB
load_tensors:        ROCm0 model buffer size =  6000.50 MiB
llama_kv_cache:      ROCm0 KV buffer size =  1024.00 MiB
sched_reserve:      ROCm0 compute buffer size =   300.00 MiB
sched_reserve:  ROCm_Host compute buffer size =    20.00 MiB
"""


# ── parse_load_log ────────────────────────────────────────────────────────────

def test_parse_load_log_buffers_and_layers() -> None:
    f = sw.parse_load_log(LOAD_LOG)
    assert f.offloaded == (41, 41)
    assert f.model_mib == {"CPU_Mapped": 1500.25, "ROCm0": 6000.5}
    assert f.kv_mib == {"ROCm0": 1024.0}
    assert f.compute_mib == {"ROCm0": 300.0, "ROCm_Host": 20.0}
    assert f.cpu_model_mib() == pytest.approx(1500.25)
    assert f.fit_failure is None


def test_parse_load_log_real_rocm_host_buffers() -> None:
    # verbatim from a native b13022 sweep of Qwen3.6-35B-A3B-MTP with n_cpu_moe = 34
    text = """\
0.00.882.251 I common_params_fit_impl: projected to use 7029 MiB of device memory vs. 12066 MiB of free device memory
0.08.918.299 I load_tensors: offloaded 42/42 layers to GPU
0.08.918.302 I load_tensors:        ROCm0 model buffer size =  6267.16 MiB
0.08.918.303 I load_tensors:    ROCm_Host model buffer size = 19623.31 MiB
0.31.341.939 I llama_kv_cache:      ROCm0 KV buffer size =   170.00 MiB
0.31.358.928 I sched_reserve:      ROCm0 compute buffer size =   440.00 MiB
"""
    f = sw.parse_load_log(text)
    assert f.cpu_model_mib() == pytest.approx(19623.31)
    assert f.server_projected_mib == 7029 and f.offloaded == (42, 42)


def test_parse_load_log_tolerates_prefixes_and_fit_warning() -> None:
    text = ("0.01.234.567 I load_tensors:        ROCm0 model buffer size =  10.00 MiB\n"
            "W common_fit_params: failed to fit params to free device memory: "
            "n_gpu_layers already set by user to 999, abort\n")
    f = sw.parse_load_log(text)
    assert f.model_mib == {"ROCm0": 10.0}
    assert f.fit_failure == "n_gpu_layers already set by user to 999, abort"


def test_parse_load_log_real_fit_warning_line() -> None:
    # verbatim from state/logs (qwen3.6-35b-a3b-mtp, n_gpu_layers = 999)
    line = ("4.09.155.238 W common_fit_params: failed to fit params to free device memory: "
            "n_gpu_layers already set by user to 999, abort\n")
    assert sw.parse_load_log(line).fit_failure == "n_gpu_layers already set by user to 999, abort"


def test_parse_load_log_recurrent_state_buffer() -> None:
    # verbatim from a native b13022 load of qwen4-35b-a3b-mtp with parallel = 4
    text = ("0.16.451.616 I llama_memory_recurrent:      ROCm0 RS buffer size =   272.53 MiB\n"
            "0.16.451.622 I llama_memory_recurrent: size =  272.53 MiB (     4 cells,  40 layers,"
            "  4 seqs  2 rs_seq replay), R (f32):   22.50 MiB, S (f32):  248.53 MiB\n")
    f = sw.parse_load_log(text)
    assert f.rs_mib == {"ROCm0": 272.53}
    assert f.kv_mib == {} and f.compute_mib == {}
    r = sw.ArmResult("4", {}, ok=True, facts=f)
    data = json.loads(sw.results_to_json([r], {}))
    assert data["arms"][0]["facts"]["rs_mib"] == {"ROCm0": 272.53}


def test_parse_load_log_fit_ctx_reduction() -> None:
    text = ("I common_fit_params_impl: context size reduced from 262144 to 98304 -> need "
            "3000 MiB less memory in total\n")
    assert sw.parse_load_log(text).fit_ctx_reduced == (262144, 98304)


def test_run_arm_enables_load_log_verbosity_unless_set() -> None:
    fake = FakeEnv(lambda s: {"vram": 6.0, "granted": 4096})
    sw.run_arms(fake.env(), {"ctx_size": 4096}, [sw.Arm("a")], 8080, _opts())
    assert fake.launched[0]["verbosity"] == sw.LOAD_LOG_VERBOSITY
    fake2 = FakeEnv(lambda s: {"vram": 6.0, "granted": 4096})
    sw.run_arms(fake2.env(), {"ctx_size": 4096, "verbosity": 2}, [sw.Arm("a")], 8080, _opts())
    assert fake2.launched[0]["verbosity"] == 2


def test_parse_load_log_partial_offload() -> None:
    f = sw.parse_load_log("load_tensors: offloaded 20/41 layers to GPU\n")
    assert f.offloaded == (20, 41)


# ── line fit ──────────────────────────────────────────────────────────────────

def test_fit_line_uses_two_smallest_points() -> None:
    # 16k/32k track the line; 128k plateaued (spill) and must not bend it
    line = sw.fit_line([(131072, 7.0), (16384, 6.5), (32768, 7.0)])
    assert line is not None
    assert line.rate_gib_per_64k == pytest.approx(2.0)
    assert line.base_gib == pytest.approx(6.0)
    assert line.predict(131072) == pytest.approx(10.0)


def test_fit_line_needs_two_distinct_contexts() -> None:
    assert sw.fit_line([(16384, 6.0)]) is None
    assert sw.fit_line([(16384, 6.0), (16384, 6.1)]) is None


def test_max_ctx_rounds_down_and_handles_flat_rate() -> None:
    line = sw.LineFit(base_gib=6.0, rate_gib_per_64k=2.0)
    assert line.max_ctx(10.0) == 131072
    assert sw.LineFit(6.0, 0.0).max_ctx(10.0) is None


def test_max_ctx_exact_value() -> None:
    line = sw.LineFit(base_gib=6.0, rate_gib_per_64k=2.0)
    # (9.9 - 6.0) / 2.0 * 65536 = 127795 → rounded down to 4k = 126976
    assert line.max_ctx(9.9) == 126976


# ── arms ──────────────────────────────────────────────────────────────────────

def test_moe_arms_high_to_low_with_floor() -> None:
    arms = sw.moe_arms([24, 33, 30], ctx_size=65536, floor=True)
    assert [a.label for a in arms] == ["cpu-moe", "33", "30", "24"]
    assert arms[0].overrides == {"ctx_size": 65536, "cpu_moe": True}
    assert "n_cpu_moe" in arms[0].drop
    assert arms[1].overrides == {"ctx_size": 65536, "n_cpu_moe": 33}


def test_fit_arm_drops_everything_that_disables_fit() -> None:
    base = {"ctx_size": 262144, "n_gpu_layers": 999, "n_cpu_moe": 33, "temp": 0.7}
    settings = sw.apply_arm(base, sw.fit_arm(2048, 65536))
    assert settings == {"temp": 0.7, "fit": "on", "fit_target": 2048, "fit_ctx": 65536}


# ── fake environment ──────────────────────────────────────────────────────────

class FakeEnv:
    """Per-launch behaviour keyed by the settings each arm produces."""

    def __init__(self, behave: Any, port_busy: bool = False) -> None:
        self.behave = behave        # settings -> dict(...)
        self.port_busy = port_busy
        self.now = 0.0
        self.launched: list[dict[str, Any]] = []
        self.stopped = 0
        self.current: dict[str, Any] = {}
        self.preflight_done = False
        self.fill_prompts: list[str] = []
        self.chat_payloads: list[dict[str, Any]] = []
        self.lock = threading.Lock()  # concurrent requests record from worker threads

    def env(self) -> sw.SweepEnv:
        return sw.SweepEnv(
            launch=self.launch, stop=self.stop, alive=self.alive, health=self.health,
            logs=lambda info: self.current.get("log", LOAD_LOG),
            vram=self.vram, gpu_mem=lambda: sw.GpuMem(9.0, 12.0, 0.1),
            http=self.http, sleep=self.sleep, clock=lambda: self.now,
        )

    def launch(self, settings: dict[str, Any]) -> ServerInfo:
        self.launched.append(settings)
        self.current = self.behave(settings)
        self.current.setdefault("ready_after", 2)
        return ServerInfo("m", "rocm", "sweep", "native", "0.0.0.0", 8080, "", pid=1)

    def stop(self, info: ServerInfo) -> None:
        self.stopped += 1

    def alive(self, info: ServerInfo) -> bool:
        return not self.current.get("dies", False)

    def health(self, port: int) -> ServerState:
        if not self.preflight_done:  # first call is the pre-flight probe
            self.preflight_done = True
            return ServerState.READY if self.port_busy else ServerState.STARTING
        if self.current.get("never_ready") or self.current.get("dies"):
            return ServerState.STARTING
        self.current["ready_after"] -= 1
        return ServerState.READY if self.current["ready_after"] <= 0 else ServerState.LOADING

    def sleep(self, s: float) -> None:
        self.now += s

    def vram(self, info: ServerInfo) -> VramSnapshot:
        filled = self.current.get("filled", False)
        v = int(self.current.get("fill_vram" if filled else "vram",
                                 self.current["vram"]) * GIB)
        g = int(self.current.get("fill_gtt" if filled else "gtt",
                                 self.current.get("gtt", 0.1)) * GIB)
        return VramSnapshot(v + g, {"drm-memory-vram": v, "drm-memory-gtt": g}, {})

    def n_slots(self) -> int:
        """`slots` from behave, else the launched `parallel`, else 1."""
        if "slots" in self.current:
            return self.current["slots"]
        n = self.launched[-1].get("parallel") if self.launched else None
        return n if isinstance(n, int) and n > 0 else 1

    def http(self, url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("/props"):
            props: dict[str, Any] = {"default_generation_settings": {"n_ctx": self.current["granted"]}}
            if not self.current.get("no_total_slots"):
                props["total_slots"] = self.n_slots()
            return props
        if url.endswith("/slots"):
            busy = self.current.get("busy", 0)
            return [{"id": i, "is_processing": i < busy} for i in range(self.n_slots())]
        if url.endswith("/tokenize"):  # 2 tokens per word in this fake tokenizer
            return {"tokens": [0] * (2 * len(payload["content"].split()))}
        content = payload["messages"][0]["content"]
        with self.lock:
            self.chat_payloads.append(payload)
        fail = self.current.get("fail_agent")
        if fail is not None and content.startswith(sw.agent_line(fail, self.n_slots())):
            raise OSError("connection reset")
        barrier = self.current.get("barrier")
        if barrier is not None:  # releases only when N requests are in flight together
            barrier.wait(timeout=5)
        thinks = payload.get("chat_template_kwargs", {}).get("enable_thinking")
        message = {"content": "x"}
        if thinks and self.current.get("reasoning"):  # reasoning only when thinking is on
            message["reasoning_content"] = "r" * self.current["reasoning"]
        choices = [{"message": message}]
        if sw.FILL_QUESTION in content or EDIT_MARK in content:  # the --fill request
            with self.lock:
                self.current["filled"] = True
                self.fill_prompts.append(content)
            ft: dict[str, Any] = {"prompt_n": 2 * len(content.split()),
                                  "prompt_per_second": 400.0, "predicted_per_second": 20.0}
            if "fill_draft" in self.current:  # (accepted, drafted)
                ft["draft_n_accepted"], ft["draft_n"] = self.current["fill_draft"]
            return {"choices": choices, "timings": ft}
        return {"choices": choices,
                "timings": {"prompt_n": 2100, "prompt_per_second": 900.0,
                            "predicted_per_second": self.current.get("tps", 40.0),
                            "draft_n": 10, "draft_n_accepted": 9}}


EDIT_MARK = sw.EDIT_QUESTION.split("{line}")[1]


def _opts(**kw: Any) -> sw.SweepOptions:
    return sw.SweepOptions(budget_gib=10.0, min_free_gib=1.0, load_timeout_s=30, **kw)


def test_ctx_sweep_measures_and_flags_clamp_and_spill() -> None:
    def behave(s: dict[str, Any]) -> dict[str, Any]:
        ctx = s["ctx_size"]
        if ctx == 131072:  # VRAM plateaued, spilled to GTT
            return {"vram": 7.6, "gtt": 1.5, "granted": ctx, "tps": 18.0}
        if ctx == 262144:  # server gave less than asked
            return {"vram": 7.6, "granted": 131072}
        return {"vram": 6.0 + 2.0 * ctx / 65536, "granted": ctx}

    fake = FakeEnv(behave)
    results = sw.run_arms(fake.env(), {"temp": 0.7}, sw.ctx_arms([65536, 16384, 131072, 262144]),
                          8080, _opts())
    assert [r.label for r in results] == ["16384", "65536", "131072", "262144"]
    assert [r.verdict for r in results] == ["ok", "ok", "spill?", "clamped"]
    assert fake.stopped == 4  # every arm stopped
    r0 = results[0]
    assert r0.vram_gib == pytest.approx(6.5)
    assert r0.gen_tps == 40.0 and r0.prompt_tps == 900.0 and r0.draft == "9/10"
    assert r0.load_s is not None and r0.gpu_free_gib == pytest.approx(3.0)
    # the clamped arm is excluded from the line; the spilled one is kept to show the shortfall
    pts = sw.line_points(results)
    assert [c for c, _ in pts] == [16384, 65536, 131072]
    line = sw.fit_line(pts)
    assert line is not None and line.predict(131072) - 7.6 > sw.LINE_TOLERANCE_GIB


def test_round_up_of_ctx_is_not_clamped() -> None:
    # verbatim numbers from a native sweep: asked 130000, the server granted 130048 (508 x 256)
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 130048})
    [r] = sw.run_arms(fake.env(), {}, sw.ctx_arms([130000]), 8080, _opts())
    assert not r.clamped and r.verdict == "ok"
    assert sw.line_points([r]) == [(130048, pytest.approx(8.0))]


def test_auto_parallel_takes_the_servers_slot_count() -> None:
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 65536, "slots": 4})
    [r] = sw.run_arms(fake.env(), {}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.slots == 4 and r.ok
    assert r.target_ctx == 65536 // 4 and not r.clamped


def test_slot_count_falls_back_to_slots_endpoint() -> None:
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 16384, "slots": 4, "no_total_slots": True})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.slots == 4 and r.verdict == "ok"


def test_server_running_fewer_slots_than_asked_fails() -> None:
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 32768, "slots": 2})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.verdict == "fail" and r.error is not None
    assert "2 slots" in r.error and "parallel = 4" in r.error
    assert fake.stopped == 1


@pytest.mark.parametrize(("granted", "clamped"), [(16384, False), (8192, True)])
def test_split_layout_target_is_ctx_per_slot(granted: int, clamped: bool) -> None:
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": granted})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.slots == 4 and r.target_ctx == 16384
    assert r.clamped is clamped
    assert r.verdict == ("clamped" if clamped else "ok")


def test_unified_layout_target_uses_per_slot_cap_or_pool() -> None:
    capped = sw.ArmResult("u", {"parallel": 4, "kv_unified": True, "kv_unified_per_slot": 16384},
                          ok=True, requested_ctx=65536, granted_ctx=16384, slots=4)
    pool = sw.ArmResult("u", {"parallel": 4, "kv_unified": True},
                        ok=True, requested_ctx=65536, granted_ctx=65536, slots=4)
    short = sw.ArmResult("u", {"parallel": 4, "kv_unified": True},
                         ok=True, requested_ctx=65536, granted_ctx=16384, slots=4)
    assert capped.target_ctx == 16384 and not capped.clamped
    assert pool.target_ctx == 65536 and not pool.clamped
    assert short.clamped


def test_format_row_shows_slots_and_ctx_per_slot() -> None:
    r = sw.ArmResult("4 split", {"parallel": 4}, ok=True, requested_ctx=65536,
                     granted_ctx=16384, slots=4, verdict="ok")
    head = format_row(r).split("  (")[0].split()
    assert head[:4] == ["4", "split", "4", "16384"]
    short = sw.ArmResult("4 split", {"parallel": 4}, ok=True, requested_ctx=65536,
                         granted_ctx=8192, slots=4, verdict="clamped")
    assert "asked 16384 per slot, got 8192" in format_row(short)


def test_format_row_concurrent_note() -> None:
    rep = sw.ConcurrentReport(requests=4, tokens=640, wall_s=8.0, e2e_tps=80.0,
                              decode_tps=132.0, tg_min=30.0, tg_mean=33.0, pp_mean=830.0,
                              draft="360/520")
    r = sw.ArmResult("4 split", {"parallel": 4}, ok=True, requested_ctx=65536,
                     granted_ctx=16384, slots=4, gen_tps=132.0, prompt_tps=830.0,
                     draft="360/520", concurrent=rep, verdict="ok")
    row = format_row(r)
    assert "132.0" in row.split("  (")[0]  # tg column = decode rate
    assert "4 req: e2e 80.0 tok/s; tg min 30.0 mean 33.0; pp mean 830" in row


def test_results_json_carries_slots_and_target() -> None:
    r = sw.ArmResult("4", {"parallel": 4}, ok=True, requested_ctx=65536, granted_ctx=16384,
                     slots=4)
    arm = json.loads(sw.results_to_json([r]))["arms"][0]
    assert arm["slots"] == 4 and arm["target_ctx"] == 16384 and arm["clamped"] is False


def test_four_slots_send_four_requests_at_once() -> None:
    barrier = threading.Barrier(4)
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 16384, "barrier": barrier})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([65536]), 8080,
                      _opts(max_tokens=160))
    assert r.verdict == "ok", r.error
    assert len(fake.chat_payloads) == 4
    firsts = {p["messages"][0]["content"].split("\n")[0] for p in fake.chat_payloads}
    assert firsts == {f"Agent {i} of 4." for i in (1, 2, 3, 4)}
    assert all(p["ignore_eos"] is True and p["max_tokens"] == 160 for p in fake.chat_payloads)
    assert r.concurrent is not None and r.concurrent.requests == 4
    assert r.gen_tps == pytest.approx(4 * 40.0)  # the row's tg is the decode rate
    assert r.draft == "36/40"


def test_one_slot_keeps_a_single_request_without_ignore_eos() -> None:
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 65536})
    [r] = sw.run_arms(fake.env(), {"parallel": 1}, sw.ctx_arms([65536]), 8080, _opts())
    assert len(fake.chat_payloads) == 1 and "ignore_eos" not in fake.chat_payloads[0]
    assert r.concurrent is None


def test_concurrent_report_numbers() -> None:
    timings = [Timings(prompt_n=2100, prompt_per_second=pp, predicted_n=160,
                       predicted_per_second=tg, draft_n=130, draft_n_accepted=90)
               for tg, pp in ((30, 800), (32, 820), (34, 840), (36, 860))]
    rep = sw.concurrent_report(timings, wall_s=8.0)
    assert rep.tokens == 640 and rep.e2e_tps == pytest.approx(80.0)
    assert rep.decode_tps == pytest.approx(132.0)
    assert rep.tg_min == 30 and rep.tg_mean == pytest.approx(33.0)
    assert rep.pp_mean == pytest.approx(830.0)
    assert rep.draft == "360/520"


def test_one_failing_concurrent_request_fails_the_arm() -> None:
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 16384, "fail_agent": 2})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.verdict == "fail" and r.error is not None
    assert "request 3 of 4 failed" in r.error and "connection reset" in r.error
    assert fake.stopped == 1


def test_too_few_idle_slots_fails_before_sending() -> None:
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 16384, "busy": 1})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.verdict == "fail" and r.error is not None
    assert "only 3" in r.error and "need 4" in r.error
    assert fake.chat_payloads == []


def test_four_slots_are_filled_at_once() -> None:
    barrier = threading.Barrier(4)
    fake = FakeEnv(lambda s: {"vram": 7.0, "fill_vram": 7.1, "granted": 16384})
    env = fake.env()
    real_http = fake.http

    def http(url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("chat/completions") and sw.FILL_QUESTION in payload["messages"][0]["content"]:
            barrier.wait(timeout=5)  # only the fill requests must overlap
        return real_http(url, payload, timeout)

    env.http = http
    [r] = sw.run_arms(env, {"parallel": 4}, sw.ctx_arms([65536]), 8080,
                      _opts(fill_pct=50, max_tokens=160, fill_text=BOOK))
    assert r.fill_error is None and r.verdict == "ok", (r.fill_error, r.error)
    assert len(fake.fill_prompts) == 4
    firsts = {p.split("\n")[0] for p in fake.fill_prompts}
    assert firsts == {f"Agent {i} of 4." for i in (1, 2, 3, 4)}
    target = int(16384 * 0.5) - 160 - sw.FILL_SAFETY_TOKENS
    for prompt in fake.fill_prompts:  # 2 tokens per word in the fake tokenizer
        assert target - 64 <= 2 * len(prompt.split()) <= target + 64
    assert r.fill_concurrent is not None and r.fill_concurrent.requests == 4
    assert r.fill_vram_gib == pytest.approx(7.1)  # read after the last fill returned


def test_slot_arms_two_counts_both_layouts() -> None:
    arms = sw.slot_arms([4, 1], 16384, ["unified", "split"])
    assert [a.label for a in arms] == ["1 split", "1 unified", "4 split", "4 unified"]
    for a in arms:
        n = int(a.label.split()[0])
        assert a.overrides["parallel"] == n and a.overrides["ctx_size"] == n * 16384
    split, unified = arms[2].overrides, arms[3].overrides
    assert "--no-kv-unified" in to_argv(split) and "--kv-unified" not in to_argv(split)
    assert "--kv-unified" in to_argv(unified) and "--no-kv-unified" not in to_argv(unified)


def test_split_arm_overrides_a_unified_base_config() -> None:
    [arm] = sw.slot_arms([4], 16384, ["split"])
    settings = sw.apply_arm({"kv_unified": True, "parallel": 1}, arm)
    argv = to_argv(settings)
    assert "--kv-unified" not in argv and "--no-kv-unified" in argv


def _sweep_args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sweep_cli.add_parser(parser.add_subparsers(), Path("."))
    return parser.parse_args(["sweep", "slots", "m", *argv])


def test_sweep_slots_defaults_to_the_configured_slot_count() -> None:
    args = _sweep_args("--slot-ctx", "32768")
    assert args.layout == ["split", "unified"]
    counts = sweep_cli.slot_counts(args, default=4)
    assert [a.label for a in sw.slot_arms(counts, args.slot_ctx, args.layout)] == \
        ["4 split", "4 unified"]
    assert sweep_cli.slot_counts(args, default=2) == [2]
    assert sweep_cli.slot_counts(_sweep_args("--slot-ctx", "1", "--slots", "1", "4"), 4) == [1, 4]


def test_sweep_slots_rejects_bad_values() -> None:
    with pytest.raises(CliError, match="--slots"):
        sweep_cli.slot_counts(_sweep_args("--slot-ctx", "1024", "--slots", "0"), 4)
    with pytest.raises(CliError, match="--slot-ctx"):
        sweep_cli.slot_counts(_sweep_args("--slot-ctx", "0"), 4)
    with pytest.raises(SystemExit):
        _sweep_args("--slots", "4")  # --slot-ctx is required


def _moe_args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sweep_cli.add_parser(parser.add_subparsers(), Path("."))
    return parser.parse_args(["sweep", "moe", "m", *argv])


def test_moe_sweep_for_four_agents(capsys: pytest.CaptureFixture[str]) -> None:
    args = _moe_args("--slots", "4", "--ctx-size", "32768", "--values", "34")
    [arm] = sw.moe_arms(args.values, args.ctx_size, args.floor, sweep_cli.moe_slot_keys(args))
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"parallel": 1, "ctx_size": 130048}, [arm], 8080, _opts())
    launched = fake.launched[0]
    assert (launched["parallel"], launched["ctx_size"], launched["n_cpu_moe"]) == (4, 131072, 34)
    assert launched["no_kv_unified"] is True and "--no-kv-unified" in to_argv(launched)
    assert r.verdict == "ok" and r.target_ctx == 32768
    sweep_cli._print_moe_summary([r], "m")
    out = capsys.readouterr().out
    assert "[presets.agents-4]" in out
    for line in ("n_cpu_moe = 34", "parallel = 4", "no_kv_unified = true", "ctx_size = 131072"):
        assert f"  {line}\n" in out
    assert "kv_unified = false" not in out


def test_moe_slots_needs_ctx_size() -> None:
    with pytest.raises(CliError, match="--ctx-size"):
        sweep_cli.moe_slot_keys(_moe_args("--slots", "4"))
    assert sweep_cli.moe_slot_keys(_moe_args("--ctx-size", "65536")) is None


def test_server_dying_during_load_is_a_fail_with_log_tail() -> None:
    """Scenario: Server dies during load."""
    fake = FakeEnv(lambda s: {"dies": True, "log": LOAD_LOG + "ggml_cuda: out of memory\n"})
    [r] = sw.run_arms(fake.env(), {}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.verdict == "fail" and not r.ok
    assert r.error is not None and "out of memory" in r.error
    assert fake.stopped == 1


def test_load_timeout_is_a_fail_and_still_stops() -> None:
    fake = FakeEnv(lambda s: {"never_ready": True})
    [r] = sw.run_arms(fake.env(), {}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.verdict == "fail" and r.error is not None and "not ready" in r.error
    assert fake.stopped == 1


def test_launch_exception_is_a_fail_without_stop() -> None:
    def boom(settings: dict[str, Any]) -> ServerInfo:
        raise RuntimeError("Container launch failed (exit 125)")
    fake = FakeEnv(lambda s: {})
    env = fake.env()
    env.launch = boom
    [r] = sw.run_arms(env, {}, sw.ctx_arms([65536]), 8080, _opts())
    assert r.verdict == "fail" and r.error is not None and "exit 125" in r.error
    assert fake.stopped == 0


def test_preflight_refuses_busy_port() -> None:
    fake = FakeEnv(lambda s: {}, port_busy=True)
    with pytest.raises(sw.SweepError, match="already answers"):
        sw.run_arms(fake.env(), {}, sw.ctx_arms([65536]), 8080, _opts())
    assert fake.launched == []


def test_over_budget_and_tight_verdicts() -> None:
    opts = _opts()
    over = sw.ArmResult("x", {}, ok=True, vram_gib=10.5, gtt_gib=0.1, gpu_free_gib=1.5)
    tight = sw.ArmResult("y", {}, ok=True, vram_gib=9.0, gtt_gib=0.1, gpu_free_gib=0.5)
    assert sw.classify(over, opts, 0.1) == "over"
    assert sw.classify(tight, opts, 0.1) == "tight"


def test_moe_sweep_stops_at_first_over_budget_and_picks_smallest_ok() -> None:
    vram = {33: 8.0, 30: 9.0, 27: 9.8, 24: 10.6, 20: 11.5}
    fake = FakeEnv(lambda s: {"vram": vram[s["n_cpu_moe"]], "granted": s["ctx_size"]})
    results = sw.run_arms(fake.env(), {"ctx_size": 65536, "n_cpu_moe": 33},
                          sw.moe_arms(list(vram), 65536, floor=False), 8080, _opts(),
                          stop_when=sw.moe_should_stop)
    assert [r.label for r in results] == ["33", "30", "27", "24"]  # 20 never launched
    assert results[-1].verdict == "over"
    best = sw.best_moe(results)
    assert best is not None and best.label == "27"


def test_fit_probe_reports_fit_failure_verdict() -> None:
    log = LOAD_LOG + "failed to fit params to free device memory: was unable to fit, abort\n"
    fake = FakeEnv(lambda s: {"vram": 9.0, "granted": 32768, "log": log})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 262144, "n_gpu_layers": 999},
                      [sw.fit_arm(1024, 4096)], 8080, _opts())
    assert "ctx_size" not in fake.launched[0] and "n_gpu_layers" not in fake.launched[0]
    assert r.requested_ctx is None and r.granted_ctx == 32768
    assert r.verdict == "fit-failed"


def test_fit_switched_off_by_the_arms_own_n_cpu_moe_is_not_fit_failed() -> None:
    # verbatim warning from a native sweep moe of qwen4-35b-a3b-mtp
    log = (LOAD_LOG + "W common_fit_params: failed to fit params to free device memory: "
           "model_params::tensor_buft_overrides already set by user, abort\n")
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": s["ctx_size"], "log": log})
    [r] = sw.run_arms(fake.env(), {}, sw.moe_arms([34], 131072, floor=False), 8080, _opts())
    assert r.fit_skipped and r.verdict == "ok"
    assert "fit warning" not in format_row(r)


def test_already_set_without_a_blocking_key_is_still_fit_failed() -> None:
    log = LOAD_LOG + ("failed to fit params to free device memory: "
                      "n_gpu_layers already set by user to 999, abort\n")
    fake = FakeEnv(lambda s: {"vram": 8.0, "granted": 32768, "log": log})
    [r] = sw.run_arms(fake.env(), {"n_gpu_layers": 999}, [sw.fit_arm(1024, 4096)], 8080,
                      _opts())
    assert not r.fit_skipped and r.verdict == "fit-failed"


def test_results_to_json_roundtrips() -> None:
    r = sw.ArmResult("16384", {"ctx_size": 16384}, ok=True, requested_ctx=16384,
                     granted_ctx=8192, verdict="clamped")
    data = json.loads(sw.results_to_json([r], {"model": "m"}))
    assert data["model"] == "m"
    assert data["arms"][0]["clamped"] is True
    assert data["arms"][0]["facts"]["model_mib"] == {}


# ── sysfs + CLI helpers ───────────────────────────────────────────────────────

def test_read_gpu_mem_picks_largest_card(tmp_path: Path) -> None:
    for name, total, used in (("card0", 512 * 2**20, 100 * 2**20), ("card1", 12 * 2**30, 3 * 2**30)):
        d = tmp_path / name / "device"
        d.mkdir(parents=True)
        (d / "mem_info_vram_total").write_text(str(total))
        (d / "mem_info_vram_used").write_text(str(used))
        (d / "mem_info_gtt_used").write_text(str(2**29))
    mem = sw.read_gpu_mem(str(tmp_path))
    assert mem is not None
    assert mem.vram_total_gib == pytest.approx(12.0)
    assert mem.vram_free_gib == pytest.approx(9.0)
    assert mem.gtt_used_gib == pytest.approx(0.5)


def test_read_gpu_mem_none_without_amdgpu(tmp_path: Path) -> None:
    assert sw.read_gpu_mem(str(tmp_path)) is None


def test_parse_set_types() -> None:
    assert _parse_set(["cache_type_k=q8_0", "ubatch_size=128", "jinja=true", "temp=0.6"]) == {
        "cache_type_k": "q8_0", "ubatch_size": 128, "jinja": True, "temp": 0.6,
    }


def test_filler_prompt_length_scales() -> None:
    assert sw.filler_prompt(0) == ""
    short, long = sw.filler_prompt(500), sw.filler_prompt(4000)
    assert 300 < len(short.split()) * 1.3 < 700
    assert len(long) > 6 * len(short)


# ── --fill ────────────────────────────────────────────────────────────────────

# Stand-in for the book filler (core/filler.py): narrative prose, not the sentence.
BOOK = ("Call me Ishmael. Some years ago, never mind how long precisely, having little "
        "or no money in my purse, and nothing particular to interest me on shore, I "
        "thought I would sail about a little and see the watery part of the world.\n\n") * 50


def test_fill_sizes_prompt_with_tokenizer_and_remeasures() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "fill_vram": 7.05, "granted": 65536})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 65536}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=90, max_tokens=160, fill_text=BOOK))
    target = int(65536 * 0.9) - 160 - sw.FILL_SAFETY_TOKENS
    assert r.fill_tokens is not None and target - 0.04 * target < r.fill_tokens <= 65536 - 160
    assert r.fill_vram_gib == pytest.approx(7.05) and r.fill_tg_tps == 20.0
    assert r.verdict == "ok"
    # the prompt is the book text (repeated from the start when shorter), then the question
    [prompt] = fake.fill_prompts
    assert prompt.startswith("Call me Ishmael.") and prompt.endswith(sw.FILL_QUESTION)
    assert "archive" not in prompt


def test_fill_without_text_is_a_fill_error() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080, _opts(fill_pct=80))
    assert r.fill_error is not None and "filler" in r.fill_error and fake.fill_prompts == []


def test_fill_gtt_growth_is_spill() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "gtt": 0.1, "fill_gtt": 1.2, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=80, fill_text=BOOK))
    assert r.verdict == "spill?"


def test_fill_vram_over_budget_is_over() -> None:
    fake = FakeEnv(lambda s: {"vram": 9.5, "fill_vram": 10.4, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=80, fill_text=BOOK))
    assert r.verdict == "over"


def test_no_fill_by_default() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080, _opts())
    assert fake.fill_prompts == [] and r.fill_tokens is None


# ── --filler code: edit task ──────────────────────────────────────────────────

# 5 characters and 2 fake tokens per word; anchors are offsets into this text.
CODE = "word " * 20000
ANCHORS = (EditAnchor("one.py", "python", "def one(x):", 5000),
           EditAnchor("two.c", "c", "static int two(void){", 30000),
           EditAnchor("three.ts", "typescript", "function three() {", 36000))


def test_default_fill_uses_book_question_and_no_edit() -> None:
    args = _sweep_args("--slot-ctx", "1024")
    assert args.filler == "books"
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=50, fill_text=BOOK))
    [prompt] = fake.fill_prompts
    assert prompt.endswith(sw.FILL_QUESTION) and EDIT_MARK not in prompt
    assert r.fill_edit_function is None


def test_code_fill_names_last_qualifying_anchor() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=50, max_tokens=160, fill_text=CODE, fill_anchors=ANCHORS))
    assert r.fill_error is None, r.fill_error
    [prompt] = fake.fill_prompts
    # prefix ≈ 16064 tokens ≈ 40k chars: two.c starts ~10k chars back, three.ts < 6000
    assert prompt.endswith(sw.EDIT_QUESTION.format(line="static int two(void){"))
    assert sw.FILL_QUESTION not in prompt
    assert (r.fill_edit_source, r.fill_edit_function) == ("two.c", "static int two(void){")
    assert r.fill_edit_distance_tokens == 2 * len(prompt[30000:].split())
    assert r.fill_draft is None                     # the fake fill reply drafts nothing


def test_pick_anchor_needs_6000_chars_before_end() -> None:
    assert sw.pick_anchor(ANCHORS, 39000) == ANCHORS[1]    # 36000 + 6000 > 39000
    assert sw.pick_anchor(ANCHORS, 42000) == ANCHORS[2]
    assert sw.pick_anchor(ANCHORS, 10999) is None          # 5000 + 6000


def test_code_fill_too_small_sends_nothing_and_names_pct() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=10, max_tokens=160, fill_text=CODE, fill_anchors=ANCHORS))
    assert fake.fill_prompts == []
    # 11000 chars = 2200 words = 4400 tokens; + 320 reserve, / 0.97 → 14.85% of 32768
    assert r.fill_error is not None and "--fill 15" in r.fill_error and "one.py" in r.fill_error
    assert r.fill_edit_function is None


def test_code_fill_on_four_slots_same_request_after_agent_line() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "fill_vram": 7.1, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([131072]), 8080,
                      _opts(fill_pct=50, max_tokens=160, fill_text=CODE, fill_anchors=ANCHORS))
    assert r.fill_error is None and r.fill_concurrent is not None, (r.fill_error, r.error)
    assert len(fake.fill_prompts) == 4
    assert {p.split("\n")[0] for p in fake.fill_prompts} == {f"Agent {i} of 4." for i in (1, 2, 3, 4)}
    assert len({p.split("\n", 2)[2] for p in fake.fill_prompts}) == 1   # same text after it
    assert all(p.endswith(sw.EDIT_QUESTION.format(line="static int two(void){"))
               for p in fake.fill_prompts)
    assert r.fill_edit_source == "two.c"


def test_format_row_shows_edit_task() -> None:
    r = sw.ArmResult("a", {}, ok=True, fill_tokens=16000, fill_tg_tps=40.0, fill_draft="90/100",
                     fill_edit_source="two.c", fill_edit_function="static int two(void){",
                     fill_edit_distance_tokens=4000)
    out = format_row(r)
    assert "draft 90/100" in out and "`static int two(void){` (two.c)" in out and "4000 tokens" in out


# ── --thinking ────────────────────────────────────────────────────────────────

def _kwargs(payloads: list[dict[str, Any]]) -> list[Any]:
    return [p.get("chat_template_kwargs") for p in payloads]


def test_thinking_both_modes_on_one_launch() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768, "reasoning": 895})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(thinking="both"))
    assert len(fake.launched) == 1
    assert _kwargs(fake.chat_payloads) == [{"enable_thinking": False}, {"enable_thinking": True}]
    assert [(t.mode, t.reasoning_chars) for t in r.thinking_runs] == [("off", 0), ("on", 895)]
    assert r.thinking == "both" and r.reasoning_chars == 0      # the row shows thinking off
    assert r.ok


def test_thinking_default_sends_nothing() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=50, fill_text=BOOK))
    assert len(fake.chat_payloads) == 2                       # speed + fill
    assert all("chat_template_kwargs" not in p for p in fake.chat_payloads)
    assert r.thinking is None and r.thinking_runs == []


def test_thinking_on_records_reasoning_length() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768, "reasoning": 895})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(thinking="on"))
    assert _kwargs(fake.chat_payloads) == [{"enable_thinking": True}]
    [t] = r.thinking_runs
    assert (t.mode, t.reasoning_chars) == ("on", 895) and r.reasoning_chars == 895


def test_thinking_both_with_fill_order_and_peak_memory() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "fill_vram": 7.3, "granted": 32768, "reasoning": 40})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=50, fill_text=CODE, fill_anchors=ANCHORS, thinking="both"))
    assert len(fake.launched) == 1
    kinds = ["fill" if EDIT_MARK in p["messages"][0]["content"] else "speed"
             for p in fake.chat_payloads]
    assert kinds == ["speed", "speed", "fill", "fill"]
    assert _kwargs(fake.chat_payloads) == [{"enable_thinking": v} for v in (False, True) * 2]
    assert len(set(fake.fill_prompts)) == 1                   # one fill prompt, sent per mode
    off, on = r.thinking_runs
    assert off.fill_reasoning_chars == 0 and on.fill_reasoning_chars == 40
    assert off.fill_tokens and on.fill_tokens and r.fill_vram_gib == pytest.approx(7.3)


def test_thinking_concurrent_reasoning_is_summed() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768, "reasoning": 100})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([131072]), 8080,
                      _opts(thinking="on"))
    assert len(fake.chat_payloads) == 4
    assert r.thinking_runs[0].reasoning_chars == 400


def test_thinking_fill_error_is_kept_per_mode() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=10, fill_text=CODE, fill_anchors=ANCHORS, thinking="both"))
    assert fake.fill_prompts == []
    assert all(t.fill_error and "--fill 15" in t.fill_error for t in r.thinking_runs)


def test_format_row_one_line_per_thinking_mode() -> None:
    runs = [sw.ThinkingRun("off", gen_tps=40.0, draft="9/10", reasoning_chars=0),
            sw.ThinkingRun("on", gen_tps=35.0, draft="8/10", reasoning_chars=895,
                           fill_tokens=16000, fill_tg_tps=30.0, fill_reasoning_chars=1200)]
    r = sw.ArmResult("a", {}, ok=True, gen_tps=40.0, thinking="both", thinking_runs=runs)
    lines = format_row(r).splitlines()
    assert sum("thinking off:" in ln for ln in lines) == 1
    on = next(ln for ln in lines if "thinking on:" in ln)
    assert "reasoning 895 chars" in on and "fill:" in on and "reasoning 1200 chars" in on


def test_thinking_option_parses() -> None:
    assert _sweep_args("--slot-ctx", "1024").thinking is None
    assert _sweep_args("--slot-ctx", "1024", "--thinking", "both").thinking == "both"


# ── fill draft acceptance and --filler misuse ─────────────────────────────────

def test_fill_records_draft_acceptance() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768, "fill_draft": (90, 100)})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768}, [sw.Arm("a")], 8080,
                      _opts(fill_pct=50, fill_text=BOOK))
    assert r.fill_draft == "90/100"
    assert "draft 90/100" in format_row(r).splitlines()[1]     # the fill line


def test_concurrent_fill_sums_draft_acceptance() -> None:
    fake = FakeEnv(lambda s: {"vram": 7.0, "granted": 32768, "fill_draft": (90, 100)})
    [r] = sw.run_arms(fake.env(), {"parallel": 4}, sw.ctx_arms([131072]), 8080,
                      _opts(fill_pct=50, fill_text=CODE, fill_anchors=ANCHORS))
    assert r.fill_draft == "360/400"


def test_sweep_filler_code_without_fill_fails_before_anything() -> None:
    args = _sweep_args("--slot-ctx", "1024", "--filler", "code")
    with pytest.raises(sweep_cli.CliError, match="--filler code needs --fill"):
        sweep_cli.run(args)            # repo_root "." has no model config: the check came first


# ── host evidence ─────────────────────────────────────────────────────────────

from llamactl.core import hostmem as hm  # noqa: E402

HGIB = 1024 ** 3


class HostReader:
    """A fake cgroup whose read_bytes grow as the fake server loads and answers."""

    def __init__(self, resident: int = int(1.6 * HGIB), file: int = 20 * HGIB) -> None:
        self.io = hm.Counters()
        self.stat = {"anon": resident - int(0.4 * HGIB), "shmem": int(0.4 * HGIB), "file": file}
        self.events: dict[str, int] = {}
        self.max: int | None = None

    def add(self, n: int) -> None:
        self.io = hm.Counters(self.io.read_bytes + n, self.io.majflt + 1,
                              self.io.refault_file_pages)

    def memory_stat(self) -> dict[str, int]:
        return self.stat

    def memory_events(self) -> dict[str, int]:
        return self.events

    def parent_oom_kills(self) -> int:
        return 0

    def memory_peak(self) -> int | None:
        return 22 * HGIB

    def memory_max(self) -> int | None:
        return self.max

    def counters(self) -> hm.Counters:
        return self.io


class HostEnv(FakeEnv):
    """FakeEnv whose launches run in a fake scope: load reads `load`, each speed
    request `speed`, each fill request `fill` bytes."""

    def __init__(self, behave: Any, *, load: int = 25 * HGIB, speed: int = 400_000_000,
                 fill: int = 6_900_000_000, reader: HostReader | None = None) -> None:
        super().__init__(behave)
        self.reads = {"load": load, "speed": speed, "fill": fill}
        self.reader = reader or HostReader()

    def env(self) -> sw.SweepEnv:
        e = super().env()
        e.host = lambda info: hm.HostMonitor(self.reader, start_thread=False)
        return e

    def health(self, port: int) -> ServerState:
        state = super().health(port)
        if state == ServerState.READY and self.preflight_done and not self.current.get("loaded"):
            self.current["loaded"] = True
            self.reader.add(self.reads["load"])
        return state

    def http(self, url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("/chat/completions"):
            content = payload["messages"][0]["content"]
            fill = sw.FILL_QUESTION in content or EDIT_MARK in content
            with self.lock:
                self.reader.add(self.reads["fill" if fill else "speed"])
        return super().http(url, payload, timeout)


def _host_arm(fake: FakeEnv, **opts: Any) -> sw.ArmResult:
    [r] = sw.run_arms(fake.env(), {"ctx_size": 8192}, [sw.Arm("35")], 8080, _opts(**opts))
    return r


def test_reads_per_measured_request() -> None:
    """Scenario: Reads per measured request."""
    fake = HostEnv(lambda s: {"vram": 6.0, "granted": 8192})
    r = _host_arm(fake, fill_pct=50, fill_text="word " * 20000)
    assert r.ok and r.host_absent is None and r.host is not None
    assert r.host.load is not None and r.host.load.read_bytes == 25 * HGIB
    assert r.host.speed is not None and r.host.speed.read_bytes == 400_000_000
    assert r.host.fill is not None and r.host.fill.read_bytes == 6_900_000_000
    assert r.host.read_bytes == 25 * HGIB + 400_000_000 + 6_900_000_000
    assert r.host.resident_gib == pytest.approx(1.6) and r.host.memory_peak == 22 * HGIB


def test_concurrent_batch_reads_are_divided_by_n() -> None:
    fake = HostEnv(lambda s: {"vram": 6.0, "granted": 8192, "slots": 4})
    [r] = sw.run_arms(fake.env(), {"ctx_size": 32768, "parallel": 4}, [sw.Arm("4")], 8080,
                      _opts())
    assert r.host is not None and r.host.speed is not None
    assert r.host.speed.requests == 4 and r.host.speed.read_bytes == 400_000_000
    assert r.host.speed.total_read_bytes == 1_600_000_000


def test_thinking_both_keeps_the_largest_reads() -> None:
    fake = HostEnv(lambda s: {"vram": 6.0, "granted": 8192})
    orig = fake.http
    calls = iter([100, 900_000_000])

    def http(url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("/chat/completions"):
            fake.reads["speed"] = next(calls)
        return orig(url, payload, timeout)
    fake.http = http  # type: ignore[method-assign]
    r = _host_arm(fake, thinking="both")
    assert r.host is not None and r.host.speed is not None
    assert r.host.speed.read_bytes == 900_000_000


def test_no_memory_controller_arm_runs_without_host_evidence() -> None:
    """Scenario: No memory controller (the sweep arm)."""
    fake = FakeEnv(lambda s: {"vram": 6.0, "granted": 8192})
    env = fake.env()
    reason = "memory controller not delegated to the user manager (…: cpu pids)"

    def no_host(info: ServerInfo) -> hm.HostMonitor:
        raise hm.HostAbsent(reason)
    env.host = no_host
    [r] = sw.run_arms(env, {"ctx_size": 8192}, [sw.Arm("35")], 8080, _opts())
    assert r.ok and r.verdict == "ok"
    assert r.host is None and r.host_absent == reason


def test_make_env_native_without_controller_launches_unscoped(monkeypatch, tmp_path) -> None:
    from llamactl.core.config import GlobalConfig, ModelConfig
    reason = "memory controller not delegated to the user manager (x: cpu pids)"
    monkeypatch.setattr(sw, "scope_unavailable", lambda: reason)
    scopes: list[Any] = []

    def launch_native(*a: Any, scope: Any = None, **k: Any) -> ServerInfo:
        scopes.append(scope)
        return ServerInfo("m", "rocm", "sweep", "native", "0.0.0.0", 8080, "", pid=7, scope=scope)
    monkeypatch.setattr(sw, "launch_native", launch_native)
    model = ModelConfig("m", "M", {"hf": "o/r:Q"}, {}, {}, {}, {}, tmp_path / "m.toml")
    env = sw.make_env(global_cfg=GlobalConfig(), model=model, backend="rocm", mode="native",
                      state_dir=tmp_path, binary="/x/llama-server")
    info = env.launch({})
    assert scopes == [None]
    with pytest.raises(hm.HostAbsent, match="memory controller not delegated"):
        env.host(info)


def test_make_env_native_scopes_each_launch(monkeypatch, tmp_path) -> None:
    from llamactl.core.config import GlobalConfig, ModelConfig
    monkeypatch.setattr(sw, "scope_unavailable", lambda: None)
    scopes: list[Any] = []

    def launch_native(*a: Any, scope: Any = None, **k: Any) -> ServerInfo:
        scopes.append(scope)
        return ServerInfo("m", "rocm", "sweep", "native", "0.0.0.0", 8080, "", pid=7, scope=scope)
    monkeypatch.setattr(sw, "launch_native", launch_native)
    model = ModelConfig("m", "M", {"hf": "o/r:Q"}, {}, {}, {}, {}, tmp_path / "m.toml")
    env = sw.make_env(global_cfg=GlobalConfig(), model=model, backend="rocm", mode="native",
                      state_dir=tmp_path, binary="/x/llama-server")
    env.launch({})
    env.launch({})
    assert [s.unit.rsplit("-", 1)[1] for s in scopes] == ["1", "2"]
    assert scopes[0].unit != scopes[1].unit and scopes[0].memory_max_gib is None


def test_container_launch_has_no_host_evidence(monkeypatch, tmp_path) -> None:
    """Scenario: Container launch."""
    from llamactl.core.config import GlobalConfig, ModelConfig
    monkeypatch.setattr(sw, "find_runtime", lambda: "podman")
    model = ModelConfig("m", "M", {"hf": "o/r:Q"}, {}, {}, {}, {}, tmp_path / "m.toml")
    env = sw.make_env(global_cfg=GlobalConfig(), model=model, backend="rocm",
                      mode="container", state_dir=tmp_path, image="img:latest")
    info = ServerInfo("m", "rocm", "sweep", "container", "0.0.0.0", 8080, "",
                      container_name="c")
    with pytest.raises(hm.HostAbsent, match="^container$"):
        env.host(info)
    fake = FakeEnv(lambda s: {"vram": 6.0, "granted": 8192})
    e = fake.env()
    e.host = env.host
    [r] = sw.run_arms(e, {"ctx_size": 8192}, [sw.Arm("35")], 8080, _opts())
    assert r.host is None and r.host_absent == "container"


def _classified(host: hm.HostEvidence | None, vram: float = 6.0, **opts: Any) -> str:
    r = sw.ArmResult("35", {}, ok=True, vram_gib=vram, gtt_gib=0.1, gpu_free_gib=5.0,
                     host=host)
    return sw.classify(r, _opts(**opts), gtt_floor=0.1)


def _reads(n: int) -> hm.RequestReads:
    return hm.RequestReads(n, 0, 0)


def test_verdict_order_with_host_verdicts() -> None:
    """Scenario: Verdict order with host verdicts."""
    pinned = hm.HostEvidence(resident_gib=19.0)
    assert _classified(pinned, host_budget_gib=12.0) == "ram-over"
    assert _classified(pinned, vram=11.0, host_budget_gib=12.0) == "over"
    # ram-over before streaming; tight only after both
    both = hm.HostEvidence(resident_gib=19.0, fill=_reads(7 * HGIB))
    assert _classified(both, host_budget_gib=12.0) == "ram-over"
    assert _classified(hm.HostEvidence(resident_gib=1.6), host_budget_gib=12.0) == "ok"


def test_capped_arm_streams() -> None:
    """Scenario: Capped arm streams (an 8k-token fill read 6.9 GB)."""
    h = hm.HostEvidence(resident_gib=1.6, speed=_reads(400_000_000),
                        fill=_reads(6_900_000_000))
    assert _classified(h, host_budget_gib=20.0, stream_gib=3.0) == "streaming"


def test_engram_reads_with_free_ram() -> None:
    """Scenario: Engram reads with free RAM (load 25 GB, requests ≤ 1.14 GB)."""
    h = hm.HostEvidence(resident_gib=1.6, load=_reads(25_000_000_000),
                        speed=_reads(1_140_000_000), fill=_reads(620_000_000))
    assert _classified(h, host_budget_gib=20.0, stream_gib=3.0) == "ok"


def test_no_host_evidence_skips_host_verdicts() -> None:
    assert _classified(None, host_budget_gib=0.5, stream_gib=0.001) == "ok"


def test_host_verdict_from_a_measured_sweep() -> None:
    fake = HostEnv(lambda s: {"vram": 6.0, "granted": 8192})
    r = _host_arm(fake, fill_pct=50, fill_text="word " * 20000, host_budget_gib=20.0)
    assert r.verdict == "streaming"   # the fake fill reads 6.9 GB


def test_sweep_result_carries_host_evidence(monkeypatch, tmp_path, capsys) -> None:
    """Scenario: Sweep result carries host evidence (page_cache: task 6.2)."""
    from llamactl.cli_common import Budget
    from llamactl.core.config import GlobalConfig, ModelConfig
    from llamactl.core.hostmem import MemInfo
    from llamactl.core.machine import GpuMem
    model = ModelConfig("m", "M", {"hf": "o/r:Q"}, {"ctx_size": 8192}, {}, {}, {},
                        tmp_path / "m.toml")
    from llamactl.cli_common import ModelContext
    ctx = ModelContext(tmp_path, GlobalConfig(), model, "rocm", {"ctx_size": 8192})
    fake = HostEnv(lambda s: {"vram": 6.0, "granted": 8192})
    monkeypatch.setattr(sweep_cli, "load_model_context", lambda a, r: ctx)
    monkeypatch.setattr(sweep_cli, "local_model", lambda c: (_ for _ in ()).throw(CliError("x")))
    mi = MemInfo(32 * 1024 * 1024, 25 * 1024 * 1024, 0)
    monkeypatch.setattr(sweep_cli, "live_budget", lambda a, g: Budget(
        10.0, GpuMem(1.0, 12.0, 0.1), 1.5, False, host_gib=21.0, meminfo=mi))
    monkeypatch.setattr(sweep_cli.sw, "make_env", lambda **kw: fake.env())
    real_evidence = sweep_cli.results_store.evidence
    monkeypatch.setattr(sweep_cli.results_store, "evidence",
                        lambda gpu=None, **kw: real_evidence(gpu, env_fn=lambda: {}, **kw))
    args = _moe_args("--values", "35")
    args.repo_root = tmp_path
    assert sweep_cli.run(args) == 0
    out = capsys.readouterr().out
    assert "rd GB" in out and "host: load read 26.8 GB" in out
    [saved] = (tmp_path / "results" / "m").glob("*-sweep-moe.json")
    doc = json.loads(saved.read_text())
    assert doc["host_before"]["MemAvailable"] == 25 * 1024 * 1024
    assert doc["host_budget_gib"] == 21.0 and doc["stream_gb"] == 3.0
    host = doc["arms"][0]["host"]
    for key in ("memory_peak", "resident_gib", "file_gib", "majflt", "read_bytes",
                "refault_file_pages"):
        assert host[key] is not None, key
    assert host["speed"]["read_bytes"] == 400_000_000
    assert doc["page_cache"] == "warm"


def test_format_row_shows_host_reason_when_absent() -> None:
    r = sw.ArmResult("35", {}, ok=True, verdict="ok", host_absent="container")
    assert "host: container" in format_row(r)



# ── RAM cap axis ──────────────────────────────────────────────────────────────

class CapEnv(HostEnv):
    def launch(self, settings: dict[str, Any], ram_cap_gib: float | None = None) -> ServerInfo:
        self.caps = getattr(self, "caps", []) + [ram_cap_gib]
        return super().launch(settings)


def _run_sweep_cli(monkeypatch, tmp_path, fake: FakeEnv, *argv: str) -> int:
    from llamactl.cli_common import Budget, ModelContext
    from llamactl.core.config import GlobalConfig, ModelConfig
    from llamactl.core.machine import GpuMem
    model = ModelConfig("m", "M", {"hf": "o/r:Q"}, {"ctx_size": 8192}, {}, {}, {},
                        tmp_path / "m.toml")
    ctx = ModelContext(tmp_path, GlobalConfig(), model, "rocm", {"ctx_size": 8192})
    monkeypatch.setattr(sweep_cli, "load_model_context", lambda a, r: ctx)
    monkeypatch.setattr(sweep_cli, "local_model", lambda c: (_ for _ in ()).throw(CliError("x")))
    monkeypatch.setattr(sweep_cli, "live_budget", lambda a, g: Budget(
        10.0, GpuMem(1.0, 12.0, 0.1), 1.5, False, host_gib=21.0))
    monkeypatch.setattr(sweep_cli.sw, "make_env", lambda **kw: fake.env())
    args = _moe_args(*argv, "--no-save")
    args.repo_root = tmp_path
    return sweep_cli.run(args)


def test_two_caps(monkeypatch, tmp_path, capsys) -> None:
    """Scenario: Two caps."""
    monkeypatch.setattr(sweep_cli.sw, "scope_unavailable", lambda: None)
    fake = CapEnv(lambda s: {"vram": 6.0, "granted": 8192})
    assert _run_sweep_cli(monkeypatch, tmp_path, fake, "--values", "35",
                          "--ram-cap", "16", "8") == 0
    out = capsys.readouterr().out
    assert "35 cap16G" in out and "35 cap8G" in out and "compare the rows per cap" in out
    assert fake.caps == [16.0, 8.0]


def test_cap_reaches_the_scope_memory_max(monkeypatch, tmp_path) -> None:
    from llamactl.core.config import GlobalConfig, ModelConfig
    monkeypatch.setattr(sw, "scope_unavailable", lambda: None)
    scopes: list[Any] = []

    def launch_native(*a: Any, scope: Any = None, **k: Any) -> ServerInfo:
        scopes.append(scope)
        return ServerInfo("m", "rocm", "sweep", "native", "0.0.0.0", 8080, "", pid=7, scope=scope)
    monkeypatch.setattr(sw, "launch_native", launch_native)
    model = ModelConfig("m", "M", {"hf": "o/r:Q"}, {}, {}, {}, {}, tmp_path / "m.toml")
    env = sw.make_env(global_cfg=GlobalConfig(), model=model, backend="rocm", mode="native",
                      state_dir=tmp_path, binary="/x/llama-server")
    for arm in sw.with_caps([sw.Arm("35", {"n_cpu_moe": 35})], [16, 8]):
        env.launch({}, ram_cap_gib=arm.ram_cap_gib)
    assert [s.memory_max_gib for s in scopes] == [16, 8]
    assert f"MemoryMax={16 * HGIB}" in scopes[0].command()


def test_killed_by_the_cap() -> None:
    """Scenario: Killed by the cap."""
    reader = HostReader()
    reader.events = {"oom_kill": 1}
    fake = CapEnv(lambda s: {"vram": 6.0, "granted": 8192, "dies": True}, reader=reader)
    [r] = sw.run_arms(fake.env(), {"ctx_size": 8192, "load_mode": "none"},
                      sw.with_caps([sw.Arm("35")], [8]), 8080, _opts())
    assert r.label == "35 cap8G" and r.verdict == "fail" and not r.ok
    assert r.error is not None and r.error.startswith("killed by the 8 GiB RAM cap")
    assert fake.stopped == 1


def test_cap_without_a_memory_controller(monkeypatch, tmp_path) -> None:
    """Scenario: Cap without a memory controller."""
    monkeypatch.setattr(sweep_cli.sw, "scope_unavailable",
                        lambda: "memory controller not delegated to the user manager (x)")
    fake = CapEnv(lambda s: {"vram": 6.0, "granted": 8192})
    with pytest.raises(CliError, match="memory controller"):
        _run_sweep_cli(monkeypatch, tmp_path, fake, "--values", "35", "--ram-cap", "8")
    assert fake.launched == []


def test_make_env_refuses_a_cap_without_scope(monkeypatch, tmp_path) -> None:
    from llamactl.core.config import GlobalConfig, ModelConfig
    monkeypatch.setattr(sw, "scope_unavailable", lambda: "systemd-run not found")
    model = ModelConfig("m", "M", {"hf": "o/r:Q"}, {}, {}, {}, {}, tmp_path / "m.toml")
    env = sw.make_env(global_cfg=GlobalConfig(), model=model, backend="rocm", mode="native",
                      state_dir=tmp_path, binary="/x/llama-server")
    with pytest.raises(sw.SweepError, match="systemd-run not found"):
        env.launch({}, ram_cap_gib=8)



# ── page cache ────────────────────────────────────────────────────────────────

class PageEnv(HostEnv):
    """Records drops and launches in order; fincore reports 1 GB per file, 0 after a drop."""

    def __init__(self, behave: Any) -> None:
        super().__init__(behave)
        self.events: list[str] = []
        self.dropped: set[str] = set()

    def env(self) -> sw.SweepEnv:
        e = super().env()
        e.drop_cache = self.drop
        e.cached = lambda paths: {str(p): 0 if str(p) in self.dropped else 10 ** 9
                                  for p in paths}
        return e

    def drop(self, paths: Any) -> None:
        self.events.append("drop")
        self.dropped |= {str(p) for p in paths}

    def launch(self, settings: dict[str, Any]) -> ServerInfo:
        self.events.append("launch")
        return super().launch(settings)


def _page_sweep(monkeypatch, tmp_path, *argv: str) -> tuple[PageEnv, dict[str, Any]]:
    files = (tmp_path / "m.gguf", tmp_path / "engram.gguf_file")
    monkeypatch.setattr(sweep_cli, "page_files", lambda ctx, main=None: files)
    real_evidence = sweep_cli.results_store.evidence
    monkeypatch.setattr(sweep_cli.results_store, "evidence",
                        lambda gpu=None, **kw: real_evidence(gpu, env_fn=lambda: {}, **kw))
    fake = PageEnv(lambda s: {"vram": 6.0, "granted": 8192})
    from llamactl.cli_common import Budget, ModelContext
    from llamactl.core.config import GlobalConfig, ModelConfig
    from llamactl.core.machine import GpuMem
    model = ModelConfig("m", "M", {"hf": "o/r:Q"}, {"ctx_size": 8192}, {}, {}, {},
                        tmp_path / "m.toml")
    ctx = ModelContext(tmp_path, GlobalConfig(), model, "rocm", {"ctx_size": 8192})
    monkeypatch.setattr(sweep_cli, "load_model_context", lambda a, r: ctx)
    monkeypatch.setattr(sweep_cli, "local_model", lambda c: (_ for _ in ()).throw(CliError("x")))
    monkeypatch.setattr(sweep_cli, "live_budget", lambda a, g: Budget(
        10.0, GpuMem(1.0, 12.0, 0.1), 1.5, False, host_gib=21.0))
    monkeypatch.setattr(sweep_cli.sw, "make_env", lambda **kw: fake.env())
    args = _moe_args("--values", "35", *argv)
    args.repo_root = tmp_path
    assert sweep_cli.run(args) == 0
    [saved] = (tmp_path / "results" / "m").glob("*-sweep-moe.json")
    return fake, json.loads(saved.read_text())


def test_cold_launch(monkeypatch, tmp_path) -> None:
    """Scenario: Cold launch."""
    fake, doc = _page_sweep(monkeypatch, tmp_path, "--cold")
    assert fake.events == ["drop", "launch"]
    assert doc["page_cache"] == "cold"
    assert doc["arms"][0]["page_cache_before"] == {str(tmp_path / "m.gguf"): 0,
                                                   str(tmp_path / "engram.gguf_file"): 0}


def test_warm_by_default(monkeypatch, tmp_path) -> None:
    """Scenario: Warm by default."""
    fake, doc = _page_sweep(monkeypatch, tmp_path)
    assert fake.events == ["launch"] and doc["page_cache"] == "warm"
    assert set(doc["arms"][0]["page_cache_before"].values()) == {10 ** 9}


def test_cached_bytes_parses_fincore_and_tolerates_failures() -> None:
    import subprocess
    outs = {"/a": (0, "4001792\n"), "/b": (1, "")}

    def runner(cmd: list[str]) -> Any:
        code, out = outs[cmd[-1]]
        return subprocess.CompletedProcess(cmd, code, stdout=out, stderr="")
    assert hm.cached_bytes([Path("/a"), Path("/b")], runner) == {"/a": 4001792, "/b": None}
    assert hm.cached_bytes([Path("/a")], lambda cmd: None) == {"/a": None}  # no fincore


def test_page_files_lists_model_shards_and_draft(tmp_path) -> None:
    from llamactl.cli_common import ModelContext, page_files
    from llamactl.core.config import GlobalConfig, ModelConfig
    main, shard, draft = (tmp_path / n for n in ("m.gguf", "e.gguf_file", "d.gguf"))
    for f in (main, shard, draft):
        f.write_bytes(b"x")
    model = ModelConfig("m", "M", {"model": str(main), "shard": str(shard)}, {}, {}, {}, {},
                        tmp_path / "m.toml")
    ctx = ModelContext(tmp_path, GlobalConfig(), model, "rocm", {"model_draft": str(draft)})
    assert page_files(ctx) == (main, shard, draft)



# ── streaming rule: reads and the weight files' page cache ────────────────────

def _weights(read: int, size: int, before: int, after: int) -> hm.RequestReads:
    return hm.RequestReads(read, 0, 0, weights_size=size, weights_cached_before=before,
                           weights_cached_after=after)


MAIN = 24_719_106_144   # qwen4-35b-a3b-ple main GGUF


def test_shard_reads_with_cached_weights() -> None:
    """Scenario: Shard reads with cached weights (task 10.2: 5.92 GB read, main GGUF
    cached at 24.63-24.66 GB of 24.72)."""
    h = hm.HostEvidence(resident_gib=1.6, fill=_weights(5_920_000_000, MAIN,
                                                        24_630_000_000, 24_660_000_000))
    assert _classified(h, host_budget_gib=20.0, stream_gib=3.0) == "ok"


def test_capped_weights_not_fully_cached_stream() -> None:
    """The 16 GiB cap: the cache can't hold the 24.7 GB file; 15 GB read."""
    h = hm.HostEvidence(resident_gib=1.5, speed=_weights(15_010_000_000, MAIN,
                                                         16_000_000_000, 16_100_000_000))
    assert _classified(h, host_budget_gib=20.0, stream_gib=3.0) == "streaming"


def test_weights_lost_during_the_request_stream() -> None:
    """Fully cached at the start, 2 GB short at the end: the request evicted weights."""
    h = hm.HostEvidence(fill=_weights(4 * 10 ** 9, MAIN, MAIN, MAIN - 2 * 10 ** 9))
    assert _classified(h, host_budget_gib=20.0, stream_gib=3.0) == "streaming"


def test_few_reads_never_stream_even_with_weights_short() -> None:
    h = hm.HostEvidence(speed=_weights(10 ** 9, MAIN, 0, 0))
    assert _classified(h, host_budget_gib=20.0, stream_gib=3.0) == "ok"


def test_monitor_records_the_weights_cache_around_a_request() -> None:
    reader = HostReader(resident=HGIB)
    mon = hm.HostMonitor(reader, start_thread=False)
    states = iter([(MAIN, MAIN), (MAIN - 3 * 10 ** 9, MAIN)])
    mon.weights = lambda: next(states)
    mon.mark()
    reader.add(4 * HGIB)
    r = mon.since_mark()
    assert (r.weights_cached_before, r.weights_cached_after, r.weights_size) == \
        (MAIN, MAIN - 3 * 10 ** 9, MAIN)
    assert r.weights_short and r.streams(3 * HGIB)


def test_weights_probe_sums_files_and_falls_back_when_unreadable(tmp_path) -> None:
    a, b = tmp_path / "a.gguf", tmp_path / "d.gguf"
    a.write_bytes(b"x" * 100)
    b.write_bytes(b"y" * 50)
    probe = hm.weights_probe([a, b], lambda ps: {str(p): 10 for p in ps})
    assert probe is not None and probe() == (20, 150)
    unreadable = hm.weights_probe([a], lambda ps: {str(p): None for p in ps})
    assert unreadable is not None and unreadable() is None
    assert hm.weights_probe([tmp_path / "missing.gguf"], lambda ps: {}) is None
    # unknown cache state: reads alone decide
    assert hm.RequestReads(4 * HGIB, 0, 0).streams(3 * HGIB)


def test_gpu_side_pages_may_leave_the_cache() -> None:
    """6 GB read; 5.5 GB of the file (GPU-side weights) left the cache, but the
    CPU-side weights (17863 MiB on qwen4-35b-a3b-ple) stayed: not streaming."""
    need = 17863 * 1024 * 1024
    ok = hm.RequestReads(6 * 10 ** 9, 0, 0, weights_size=MAIN, weights_cached_before=MAIN - 5_500_000_000,
                         weights_cached_after=MAIN - 5_500_000_000, weights_needed=need)
    assert ok.weights_short is False and not ok.streams(3 * HGIB)
    short = hm.RequestReads(6 * 10 ** 9, 0, 0, weights_size=MAIN, weights_cached_before=need - HGIB,
                            weights_cached_after=need, weights_needed=need)
    assert short.streams(3 * HGIB)


def test_weights_needed_from_the_load_log(tmp_path) -> None:
    # committed in bb522c0 (b13111, n_cpu_moe 35, ctx 130048)
    log = (Path(__file__).resolve().parents[2] / "results" / "qwen4-35b-a3b-ple"
           / "20261213-vram-gap-server-load.log").read_text()
    facts = sw.parse_load_log(log)
    assert facts.mapped_model_mib() == pytest.approx(10784.00 + 6806.00 + 272.81 + 20752.42)
    main, engram = tmp_path / "m.gguf", tmp_path / "e.gguf_file"
    main.write_bytes(b"x")
    engram.write_bytes(b"y")
    os.truncate(engram, 21760487616)                     # the engram's size (sparse)
    need = sw.weights_needed_bytes(facts, (main, engram), (main,))
    assert need is not None and abs(need / 2 ** 20 - 17862.8) < 1
    assert sw.weights_needed_bytes(sw.LoadFacts(), (main,), (main,)) is None


def test_gpu_side_pages_evicted() -> None:
    """Scenario: GPU-side pages evicted (pressure run 20261213T213002Z)."""
    h = hm.HostEvidence(fill=hm.RequestReads(
        6_150_000_000, 0, 0, weights_size=24_720_000_000, weights_cached_before=24_430_000_000,
        weights_cached_after=24_120_000_000, weights_needed=19_320_000_000))
    assert _classified(h, host_budget_gib=20.0, stream_gib=3.0) == "ok"


def test_unknown_cache_state() -> None:
    """Scenario: Unknown cache state (reads alone decide)."""
    h = hm.HostEvidence(fill=hm.RequestReads(4 * HGIB, 0, 0))
    assert _classified(h, host_budget_gib=20.0, stream_gib=3.0) == "streaming"
