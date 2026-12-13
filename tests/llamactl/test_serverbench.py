"""Tests for llamactl.core.serverbench — a fake llama-server with a prefix cache."""
from __future__ import annotations

from typing import Any

import pytest

from llamactl.core import serverbench as sb
from llamactl.core import sweep as sw
from llamactl.core.filler import CodeFiller, CodePart, Filler
from llamactl.core.lifecycle import ServerInfo, ServerState
from llamactl.core.machine import GpuMem
from llamactl.core.monitor import VramSnapshot

GIB = sw.GIB_KIB
PARA = "It was a dark and stormy night; the rain fell in torrents.\n\n"
FILLER = Filler(text=PARA * 2000, sha256="f" * 64, books=(1,))  # ~120k chars = tokens


def _code_filler(*parts: tuple[str, str, int]) -> CodeFiller:
    """Parts of the given lengths in characters (= fake tokens)."""
    out, pos = [], 0
    for name, lang, n in parts:
        out.append(CodePart(name, lang, "x" * n, pos, "x", pos))
        pos += n
    return CodeFiller(text="".join(p.text for p in out), sha256="c" * 64, parts=tuple(out))


CODE_FILLER = _code_filler(("one.py", "python", 1000), ("two.c", "c", 2000),
                           ("three.ts", "typescript", 1000))


class FakeServer:
    """One token per character. The prompt cache keeps the last prompt plus its
    generated tokens; a request reuses the longest common prefix (at least one
    token is always evaluated, as in llama-server)."""

    def __init__(self, granted: int = 32768, *, miss_at: int | None = None,
                 draft: tuple[int, int] | None = (107, 73), dies_at: int | None = None,
                 interrupt_at: int | None = None) -> None:
        self.granted = granted
        self.miss_at = miss_at
        self.draft = draft
        self.dies_at = dies_at
        self.interrupt_at = interrupt_at
        self.launched: list[dict[str, Any]] = []
        self.stopped = 0
        self.probes = 0
        self.cache: list[int] = []
        self.requests: list[dict[str, Any]] = []
        self.tokenized: list[int] = []
        self.logs: list[str] = []

    def env(self) -> sw.SweepEnv:
        return sw.SweepEnv(
            launch=self.launch, stop=self.stop, alive=lambda i: True, health=self.health,
            logs=lambda i: "", vram=self.vram, gpu_mem=lambda: GpuMem(5.0, 12.0, 0.1),
            http=self.http, sleep=lambda s: None, clock=lambda: 0.0)

    def launch(self, s: dict[str, Any]) -> ServerInfo:
        self.launched.append(s)
        self.cache = []
        return ServerInfo("m", "rocm", "bench", "native", "0.0.0.0", 8080, "", pid=1)

    def stop(self, info: ServerInfo) -> None:
        self.stopped += 1

    def health(self, port: int) -> ServerState:
        self.probes += 1
        return ServerState.STARTING if self.probes == 1 else ServerState.READY  # 1st: preflight

    def vram(self, info: ServerInfo) -> VramSnapshot:
        v, g = int((7.0 + len(self.cache) / 1e6) * GIB), int(0.05 * GIB)
        return VramSnapshot(v + g, {"drm-memory-vram": v, "drm-memory-gtt": g}, {})

    def http(self, url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("/props"):
            return {"default_generation_settings": {"n_ctx": self.granted}}
        if url.endswith("/tokenize"):
            self.tokenized.append(len(payload["content"]))
            return {"tokens": [ord(c) for c in payload["content"]]}
        assert url.endswith("/completion")
        self.requests.append(payload)
        prompt: list[int] = payload["prompt"]
        n_pred = payload["n_predict"]
        if n_pred > 1 and self.dies_at is not None and len(prompt) - 512 == self.dies_at:
            raise ConnectionRefusedError("server died")
        if n_pred > 1 and self.interrupt_at is not None and len(prompt) - 512 == self.interrupt_at:
            raise KeyboardInterrupt
        common = 0
        if payload.get("cache_prompt", True):
            for a, b in zip(self.cache, prompt):
                if a != b:
                    break
                common += 1
            common = min(common, len(prompt) - 1)
        if n_pred > 1 and self.miss_at is not None and len(prompt) - 512 == self.miss_at:
            common = 0
        self.cache = prompt + [0] * n_pred
        t: dict[str, Any] = {"cache_n": common, "prompt_n": len(prompt) - common,
                             "prompt_per_second": 900.0 - len(prompt) / 100,
                             "predicted_n": n_pred,
                             "predicted_per_second": 40.0 - len(prompt) / 4096}
        if self.draft and n_pred > 1:
            t["draft_n"], t["draft_n_accepted"] = self.draft
        return {"content": "x", "timings": t}

    def measures(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["n_predict"] > 1]


def _run(fake: FakeServer, opts: sb.ServerBenchOptions,
         variant_list: list[sb.Variant] | None = None,
         base: dict[str, Any] | None = None) -> sb.ServerBenchResult:
    return sb.run_server_bench(fake.env(), base or {"ctx_size": 32768, "spec_type": "draft-mtp"},
                               variant_list or sb.variants(), 8080, opts, FILLER,
                               log=fake.logs.append)


# ── 3.1 default depths ────────────────────────────────────────────────────────

def test_default_depths_262k() -> None:
    assert sb.default_depths(262144, 512, 128) == [0, 16384, 32768, 65536, 131072, 209075]


def test_default_depths_capped_by_small_granted_ctx() -> None:
    assert sb.default_depths(16384, 512, 128) == [0, 12467]


def test_default_depths_tiny_context_is_depth_zero_only() -> None:
    assert sb.default_depths(512, 512, 128) == [0]


def test_depth_plan_names_depths_and_prefill() -> None:
    plan = sb.depth_plan([0, 16384], 512, 128, 1)
    assert "depths 0, 16384" in plan and "17408 prompt tokens" in plan


def test_default_depths_from_granted_ctx_are_printed() -> None:
    fake = FakeServer(granted=65536)
    res = _run(fake, sb.ServerBenchOptions())
    assert res.variants[0].depths == [0, 16384, 32768, 51788]
    assert any("granted ctx 65536" in s and "depths 0, 16384, 32768, 51788" in s
               for s in fake.logs)


# ── 3.2 loop ──────────────────────────────────────────────────────────────────

def test_depths_reuse_the_cached_prefix() -> None:
    fake = FakeServer()
    res = _run(fake, sb.ServerBenchOptions(depths=[16384, 0]))
    assert fake.launched[0]["parallel"] == 1 and fake.launched[0]["spec_type"] == "draft-mtp"
    rows = res.rows
    assert [r.depth for r in rows] == [0, 16384]                      # ascending
    assert [r.prompt_n for r in rows] == [512, 512]
    assert rows[1].cache_n == 16384
    assert all(r.pp_tps is not None and r.tg_tps is not None for r in rows)
    # warm T[0:d] (n_predict 1), then measure T[0:d+N] as a token array
    warm = [r for r in fake.requests if r["n_predict"] == 1]
    assert len(warm) == 1 and len(warm[0]["prompt"]) == 16384
    m = fake.measures()
    assert [len(r["prompt"]) for r in m] == [512, 16896]
    assert m[1]["prompt"][:512] == m[0]["prompt"]                      # append-only
    assert m[1]["ignore_eos"] is True and m[1]["cache_prompt"] is True
    assert m[1]["n_predict"] == 128
    assert fake.stopped == 1


def test_whole_filler_tokenized_once_and_counted() -> None:
    fake = FakeServer()
    res = _run(fake, sb.ServerBenchOptions(depths=[0, 16384]))
    assert fake.tokenized == [len(FILLER.text)]          # one /tokenize of the whole filler
    assert res.filler_tokens == len(FILLER.text) and res.filler_sha256 == "f" * 64
    assert any(f"filler: {len(FILLER.text)} tokens" in s for s in fake.logs)


def test_filler_tokenized_once_across_variants() -> None:
    fake = FakeServer()
    res = _run(fake, sb.ServerBenchOptions(depths=[0]), sb.variants(n_cpu_moe=[34, 36]))
    assert len(fake.launched) == 2 and fake.tokenized == [len(FILLER.text)]
    assert res.filler_tokens == len(FILLER.text)


def test_tokenize_failure_stops_before_measuring() -> None:
    fake = FakeServer()
    env = fake.env()
    real_http = env.http

    def http(url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("/tokenize"):
            raise OSError("tokenizer down")
        return real_http(url, payload, timeout)
    env.http = http
    res = sb.run_server_bench(env, {}, sb.variants(), 8080, sb.ServerBenchOptions(depths=[0]),
                              FILLER, log=lambda s: None)
    assert res.variants[0].error is not None and "tokenize" in res.variants[0].error
    assert res.filler_tokens is None and fake.measures() == [] and fake.stopped == 1


def test_same_filler_same_tokens_across_runs() -> None:
    a, b = FakeServer(), FakeServer()
    _run(a, sb.ServerBenchOptions(depths=[0, 16384]))
    _run(b, sb.ServerBenchOptions(depths=[0, 16384]))
    assert [r["prompt"] for r in a.measures()] == [r["prompt"] for r in b.measures()]


def test_server_stopped_on_request_error_with_partial_rows() -> None:
    fake = FakeServer(dies_at=16384)
    res = _run(fake, sb.ServerBenchOptions(depths=[0, 16384, 24000]))
    assert fake.stopped == 1
    assert [r.depth for r in res.rows] == [0, 16384]
    assert res.rows[1].error is not None and "request failed" in res.rows[1].error
    assert res.variants[0].error is not None                 # deeper depths skipped


def test_server_stopped_on_interrupt_with_partial_rows() -> None:
    fake = FakeServer(interrupt_at=16384)
    res = _run(fake, sb.ServerBenchOptions(depths=[0, 16384, 24000]))
    assert res.interrupted and fake.stopped == 1
    assert [r.depth for r in res.rows] == [0]


def test_launch_failure_is_recorded() -> None:
    fake = FakeServer()
    env = fake.env()

    def boom(s: dict[str, Any]) -> ServerInfo:
        raise RuntimeError("exec failed")
    env.launch = boom
    res = sb.run_server_bench(env, {}, sb.variants(), 8080, sb.ServerBenchOptions(depths=[0]),
                              FILLER, log=lambda s: None)
    assert res.variants[0].error == "launch failed: exec failed" and fake.stopped == 0


def test_preflight_refuses_busy_port() -> None:
    fake = FakeServer()
    fake.probes = 1  # the first probe already answers READY
    with pytest.raises(sw.SweepError, match="already answers"):
        _run(fake, sb.ServerBenchOptions(depths=[0]))
    assert fake.launched == []


def test_depth_beyond_granted_context_is_skipped() -> None:
    fake = FakeServer(granted=16384)
    res = _run(fake, sb.ServerBenchOptions(depths=[0, 16000]))
    assert res.rows[1].error is not None and "exceeds the granted context" in res.rows[1].error
    assert len(fake.measures()) == 1


# ── 3.3 evidence ──────────────────────────────────────────────────────────────

def test_acceptance_and_memory_are_reported() -> None:
    fake = FakeServer()
    [row] = _run(fake, sb.ServerBenchOptions(depths=[16384])).rows
    assert row.draft == "73/107" and row.acceptance == pytest.approx(73 / 107)
    assert row.vram_gib is not None and row.vram_gib > 7.0 and row.gtt_gib == pytest.approx(0.05, abs=1e-3)
    assert row.flags == []


def test_no_draft_counts_without_speculation() -> None:
    [row] = _run(FakeServer(draft=None), sb.ServerBenchOptions(depths=[0])).rows
    assert row.draft is None and row.acceptance is None


def test_cache_miss_is_flagged_without_pp() -> None:
    fake = FakeServer(miss_at=16384)
    rows = _run(fake, sb.ServerBenchOptions(depths=[0, 16384])).rows
    miss = rows[1]
    assert miss.prompt_n == 16896 and miss.cache_n == 0
    assert miss.cache_miss and "cache miss" in miss.flags
    assert miss.pp_tps is None and miss.tg_tps is not None
    assert not rows[0].cache_miss and rows[0].pp_tps is not None


def test_filler_wrap_is_flagged() -> None:
    short = Filler(text=PARA * 100, sha256="s" * 64, books=(1,))   # 6000 tokens
    fake = FakeServer()
    res = sb.run_server_bench(fake.env(), {}, sb.variants(), 8080,
                              sb.ServerBenchOptions(depths=[0, 8000]), short, log=lambda s: None)
    assert [r.filler_wrapped for r in res.rows] == [False, True]
    assert res.filler_tokens == 6000
    assert not res.rows[1].cache_miss                      # wrapped prompts stay append-only


# ── 3.4 sampling ──────────────────────────────────────────────────────────────

def test_greedy_default_one_rep_temperature_zero() -> None:
    fake = FakeServer()
    opts = sb.ServerBenchOptions(depths=[0, 16384])
    rows = _run(fake, opts).rows
    assert opts.effective_reps == 1
    assert all(r["temperature"] == 0 for r in fake.requests)
    assert len(fake.measures()) == 2 and all(r.reps == 1 for r in rows)
    assert rows[0].tg_stddev == 0.0


def test_config_samplers_three_reps_mean_and_stddev() -> None:
    fake = FakeServer()
    opts = sb.ServerBenchOptions(depths=[0, 16384], samplers="config")
    rows = _run(fake, opts).rows
    assert opts.effective_reps == 3
    assert all("temperature" not in r for r in fake.requests)
    assert len(fake.measures()) == 6 and all(r.reps == 3 for r in rows)
    # every repetition re-processes N new tokens: warm before each at depth > 0,
    # no prompt cache for depth-0 repeats
    assert len([r for r in fake.requests if r["n_predict"] == 1]) == 3
    assert [r["cache_prompt"] for r in fake.measures()[:3]] == [True, False, False]
    deep = rows[1]
    assert not deep.cache_miss and deep.pp_tps is not None and deep.pp_stddev == 0.0
    assert deep.rep_prompt_n == [512, 512, 512] and deep.rep_cache_n == [16384] * 3
    assert rows[0].rep_prompt_n == [512, 512, 512]
    assert deep.draft == f"{73 * 3}/{107 * 3}"


def test_reps_override() -> None:
    fake = FakeServer()
    rows = _run(fake, sb.ServerBenchOptions(depths=[0], samplers="config", reps=2)).rows
    assert rows[0].reps == 2 and len(fake.measures()) == 2


def test_unknown_sampler_mode_rejected() -> None:
    with pytest.raises(ValueError):
        _run(FakeServer(), sb.ServerBenchOptions(depths=[0], samplers="hot"))


# ── 3.5 several values ────────────────────────────────────────────────────────

def test_two_offload_values_two_launches_tagged_rows() -> None:
    fake = FakeServer()
    res = _run(fake, sb.ServerBenchOptions(depths=[0]), sb.variants(n_cpu_moe=[34, 36]),
               base={"ctx_size": 32768, "cpu_moe": True, "cache_type_k": "q8_0",
                     "cache_type_v": "q8_0"})
    assert [s["n_cpu_moe"] for s in fake.launched] == [34, 36]
    assert all("cpu_moe" not in s for s in fake.launched)
    assert fake.stopped == 2
    assert [(r.variant, r.n_cpu_moe, r.type_k) for r in res.rows] == [
        ("n_cpu_moe=34", 34, "q8_0"), ("n_cpu_moe=36", 36, "q8_0")]


def test_offload_and_kv_values_combine() -> None:
    vs = sb.variants(n_cpu_moe=[34, 36], caches=["f16", "q8_0"])
    assert [v.label for v in vs] == ["n_cpu_moe=34 kv=f16", "n_cpu_moe=34 kv=q8_0",
                                     "n_cpu_moe=36 kv=f16", "n_cpu_moe=36 kv=q8_0"]
    assert vs[1].overrides == {"n_cpu_moe": 34, "cache_type_k": "q8_0", "cache_type_v": "q8_0"}
    assert sb.variants() == [sb.Variant("settings")]


# ── code filler ───────────────────────────────────────────────────────────────

def test_row_names_its_language() -> None:
    fake = FakeServer()
    res = sb.run_server_bench(fake.env(), {"ctx_size": 32768}, sb.variants(), 8080,
                              sb.ServerBenchOptions(depths=[1500], n_prompt=512),
                              CODE_FILLER, log=fake.logs.append)
    assert fake.tokenized == [1000, 2000, 1000]          # one /tokenize per source
    row = res.rows[0]
    assert (row.source, row.language) == ("two.c", "c")  # token 1500 + 512 - 1 = 2011
    assert res.filler_kind == "code" and res.filler_tokens == 4000


def test_part_at_boundaries_and_wrap() -> None:
    ends = [1000, 3000, 4000]
    assert [sb.part_at(ends, p) for p in (0, 999, 1000, 2999, 3000, 3999)] == [0, 0, 1, 1, 2, 2]
    assert sb.part_at(ends, 4000 + 1500) == 1            # wrapped filler repeats from the start


def test_book_rows_have_no_source() -> None:
    res = _run(FakeServer(), sb.ServerBenchOptions(depths=[0]))
    assert res.rows[0].source is None and res.filler_kind == "books"


def test_draft_variants_combine_with_offload() -> None:
    vs = sb.variants([34, 36], None, [0, 2])
    assert [v.label for v in vs] == ["n_cpu_moe=34 draft=0", "n_cpu_moe=34 draft=2",
                                     "n_cpu_moe=36 draft=0", "n_cpu_moe=36 draft=2"]
    base = {"cpu_moe": True, "spec_type": "draft-mtp", "spec_draft_n_max": 3}
    off = sb.variant_settings(base, vs[0])
    assert off["spec_type"] == "none" and "spec_draft_n_max" not in off and "cpu_moe" not in off
    on = sb.variant_settings(base, vs[1])
    assert on["spec_type"] == "draft-mtp" and on["spec_draft_n_max"] == 2



# ── host evidence ─────────────────────────────────────────────────────────────

from llamactl.core import hostmem as hm  # noqa: E402

HGIB = 1024 ** 3


class Reader:
    def __init__(self) -> None:
        self.io = hm.Counters()

    def memory_stat(self) -> dict[str, int]:
        return {"anon": int(1.2 * HGIB), "shmem": int(0.4 * HGIB), "file": 7 * HGIB}

    def memory_events(self) -> dict[str, int]:
        return {}

    def parent_oom_kills(self) -> int:
        return 0

    def memory_peak(self) -> int | None:
        return 8 * HGIB

    def memory_max(self) -> int | None:
        return 8 * HGIB

    def counters(self) -> hm.Counters:
        return self.io


class CappedServer(FakeServer):
    """Under a cap: a measure request at `depth` reads `reads[depth]` bytes; warm-ups
    (n_predict 1) read 5 GB that must not count."""

    def __init__(self, reads: dict[int, int]) -> None:
        super().__init__(granted=65536)
        self.reader, self.reads = Reader(), reads

    def env(self) -> sw.SweepEnv:
        e = super().env()
        e.host = lambda info: hm.HostMonitor(self.reader, start_thread=False)
        return e

    def http(self, url: str, payload: Any, timeout: float) -> Any:
        if url.endswith("/completion"):
            n = 5 * 10 ** 9 if payload["n_predict"] == 1 else \
                self.reads.get(len(payload["prompt"]) - 512, 0)
            self.reader.io = hm.Counters(self.reader.io.read_bytes + n, 0, 0)
        return super().http(url, payload, timeout)


def test_streaming_depth() -> None:
    """Scenario: Streaming depth (7.9 GB read at depth 32768, stream_gb 3.0)."""
    srv = CappedServer({0: 300_000_000, 32768: 7_900_000_000})
    res = sb.run_server_bench(srv.env(), {"n_cpu_moe": 35}, sb.variants(), 8080,
                              sb.ServerBenchOptions(depths=[0, 32768], stream_gib=3.0),
                              FILLER, log=lambda m: None)
    shallow, deep = res.rows
    assert shallow.read_bytes == 300_000_000 and not shallow.streaming
    assert deep.read_bytes == 7_900_000_000 and deep.streaming and "streaming" in deep.flags
    assert deep.resident_gib == pytest.approx(1.6)
    v = res.variants[0]
    assert v.host is not None and v.host.memory_max == 8 * HGIB and v.host_absent is None


def test_bench_without_host_evidence_records_why() -> None:
    res = sb.run_server_bench(FakeServer().env(), {}, sb.variants(), 8080,
                              sb.ServerBenchOptions(depths=[0]), FILLER, log=lambda m: None)
    assert res.variants[0].host is None and res.variants[0].host_absent == "no host monitor"
    assert res.rows[0].read_bytes is None and not res.rows[0].streaming



def test_deep_shard_reads_with_cached_weights_are_not_streaming(tmp_path) -> None:
    """7.9 GB read at depth 32768, but the weight file stays fully cached."""
    import os
    w = tmp_path / "m.gguf"
    w.write_bytes(b"GGUF")
    os.truncate(w, 2 * HGIB)
    srv = CappedServer({0: 300_000_000, 32768: 7_900_000_000})
    env = srv.env()
    env.cached = lambda paths: {str(p): p.stat().st_size for p in paths}
    res = sb.run_server_bench(env, {"n_cpu_moe": 35}, sb.variants(), 8080,
                              sb.ServerBenchOptions(depths=[0, 32768], stream_gib=3.0,
                                                    weight_files=(w,)),
                              FILLER, log=lambda m: None)
    deep = res.rows[1]
    assert deep.read_bytes == 7_900_000_000 and not deep.streaming
