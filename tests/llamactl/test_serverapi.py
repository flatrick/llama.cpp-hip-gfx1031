"""Tests for llamactl.core.serverapi — shared llama-server request helpers."""
from __future__ import annotations

from typing import Any

from llamactl.core import serverapi as sa


def test_parse_timings_reads_cache_and_draft_counts() -> None:
    # shape of a b13022 /completion response on the MTP model (spike, 2026-12-06)
    resp = {"content": "...", "timings": {
        "cache_n": 16000, "prompt_n": 512, "prompt_ms": 2723.4, "prompt_per_second": 188.0,
        "predicted_n": 128, "predicted_per_second": 35.7, "draft_n": 107,
        "draft_n_accepted": 73}}
    t = sa.parse_timings(resp)
    assert t is not None
    assert t.cache_n == 16000 and t.prompt_n == 512 and t.predicted_n == 128
    assert t.prompt_per_second == 188.0 and t.predicted_per_second == 35.7
    assert t.draft == "73/107"


def test_parse_timings_missing_fields_are_none() -> None:
    t = sa.parse_timings({"timings": {"prompt_n": 4, "predicted_per_second": 36}})
    assert t is not None
    assert t.cache_n is None and t.draft is None and t.predicted_per_second == 36.0
    assert sa.parse_timings({"content": "x"}) is None
    assert sa.parse_timings(None) is None


def test_parse_timings_zero_cache_is_kept() -> None:
    t = sa.parse_timings({"timings": {"cache_n": 0, "prompt_n": 16512}})
    assert t is not None and t.cache_n == 0


def test_tokenize_ids_and_pieces() -> None:
    def http(url: str, payload: Any, timeout: float) -> Any:
        assert url.endswith("/tokenize") and payload == {"content": "ab"}
        return {"tokens": [5, {"id": 7, "piece": "b"}]}
    assert sa.tokenize(http, 8080, "ab") == [5, 7]
    assert sa.count_tokens(http, 8080, "ab") == 2


def test_tokenize_failure_is_none() -> None:
    def http(url: str, payload: Any, timeout: float) -> Any:
        raise OSError("connection refused")
    assert sa.tokenize(http, 8080, "x") is None
    assert sa.count_tokens(lambda u, p, t: {"error": 1}, 8080, "x") is None


def _word_tokenizer(calls: list[str]) -> sa.HttpFn:
    def http(url: str, payload: Any, timeout: float) -> Any:
        calls.append(payload["content"])
        return {"tokens": [0] * len(payload["content"].split())}  # 1 token per word
    return http


def test_text_prefix_hits_target_from_start_of_text() -> None:
    text = " ".join(f"w{i}" for i in range(10000))
    out = sa.text_prefix(_word_tokenizer([]), 8080, text, 3000)
    assert text.startswith(out)
    assert 0.97 * 3000 <= len(out.split()) <= 3000


def test_text_prefix_repeats_short_text() -> None:
    out = sa.text_prefix(_word_tokenizer([]), 8080, "a b c d e ", 500)
    assert 485 <= len(out.split()) <= 500 and out.startswith("a b c")


def test_text_prefix_without_tokenizer_undershoots() -> None:
    def down(url: str, payload: Any, timeout: float) -> Any:
        raise OSError("down")
    text = "word " * 5000
    out = sa.text_prefix(down, 8080, text, 1000)
    assert len(out) == int(1000 * sa.PESSIMISTIC_CHARS_PER_TOKEN)
    assert sa.text_prefix(down, 8080, text, 0) == ""
