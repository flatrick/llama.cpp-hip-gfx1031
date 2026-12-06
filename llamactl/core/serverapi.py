"""Shared llama-server request helpers for `sweep` and the bench server engine.

- `http_json`: one JSON request.
- `tokenize` / `count_tokens`: the server's own tokenizer (`/tokenize`), so a
  prompt is sized in the model's tokens, not estimated.
- `parse_timings`: the `timings` object llama-server returns with every
  completion (`prompt_n` = prompt tokens actually processed, `cache_n` = prompt
  tokens reused from the prompt cache, draft counts for speculative decoding).
- `fill_prompt`: text of about N tokens for filling the context.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

HttpFn = Callable[[str, dict[str, Any] | None, float], Any]

FILLER_SENTENCE = (
    "The archive lists each shipment by date, origin, carrier and weight, "
    "and notes any delay together with its stated cause. "
)
# What a failed request to the local server can raise.
REQUEST_ERRORS = (urllib.error.URLError, OSError, ValueError)


def http_json(url: str, payload: dict[str, Any] | None, timeout: float) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def tokenize(http: HttpFn, port: int, text: str, timeout: float = 60) -> list[int] | None:
    """Token ids of `text` (no BOS), or None when the server can't be asked."""
    try:
        r = http(f"http://127.0.0.1:{port}/tokenize", {"content": text}, timeout)
    except REQUEST_ERRORS:
        return None
    toks = r.get("tokens") if isinstance(r, dict) else None
    if not isinstance(toks, list):
        return None
    return [t if isinstance(t, int) else int(t["id"]) for t in toks]


def count_tokens(http: HttpFn, port: int, text: str) -> int | None:
    toks = tokenize(http, port, text)
    return None if toks is None else len(toks)


@dataclass(frozen=True)
class Timings:
    prompt_n: int | None = None
    prompt_per_second: float | None = None
    predicted_n: int | None = None
    predicted_per_second: float | None = None
    draft_n: int | None = None
    draft_n_accepted: int | None = None
    cache_n: int | None = None

    @property
    def draft(self) -> str | None:
        """'accepted/drafted', or None when nothing was drafted."""
        return f"{self.draft_n_accepted}/{self.draft_n}" if self.draft_n else None


def _int(v: Any) -> int | None:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _float(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def parse_timings(resp: Any) -> Timings | None:
    """The response's `timings`, or None when it has none."""
    t = resp.get("timings") if isinstance(resp, dict) else None
    if not isinstance(t, dict):
        return None
    return Timings(
        prompt_n=_int(t.get("prompt_n")),
        prompt_per_second=_float(t.get("prompt_per_second")),
        predicted_n=_int(t.get("predicted_n")),
        predicted_per_second=_float(t.get("predicted_per_second")),
        draft_n=_int(t.get("draft_n")),
        draft_n_accepted=_int(t.get("draft_n_accepted")),
        cache_n=_int(t.get("cache_n")),
    )


def filler_prompt(approx_tokens: int) -> str:
    """Neutral text of roughly `approx_tokens` tokens (~1.3 tokens per word)."""
    if approx_tokens <= 0:
        return ""
    words_per_sentence = len(FILLER_SENTENCE.split())
    reps = max(1, round(approx_tokens / (words_per_sentence * 1.3)))
    return FILLER_SENTENCE * reps


def fill_prompt(http: HttpFn, port: int, target_tokens: int) -> str:
    """Filler of about `target_tokens` tokens, measured with the server's tokenizer
    so the prompt can't overshoot the context (which would be an HTTP 400)."""
    sample = FILLER_SENTENCE * 20
    n = count_tokens(http, port, sample)
    per_sentence = (n / 20) if n else len(FILLER_SENTENCE.split()) * 1.6  # pessimistic
    reps = max(1, int(target_tokens / per_sentence))
    return FILLER_SENTENCE * reps

