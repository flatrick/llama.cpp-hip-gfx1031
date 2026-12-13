"""The one-shot workflow: projection picks a candidate, real launches confirm it.

`plan` is fast but blind to some memory (MTP context, runtime overhead) and to
spill; `sweep` is the truth but costs a model load per setting. `find` uses the
projection to start next to the answer, then walks one step at a time with real
launches until it has the best setting that measured `ok`:

- MoE: start at the smallest projected n_cpu_moe for the target context. If it
  measures ok, try one less (projection margins can be conservative); if not,
  add one at a time.
- Dense: start at the largest projected context (or the requested one). If it
  isn't ok, step down.

Host verdicts end a search: each MoE up-step moves expert layers to the CPU
(more resident memory with `load_mode = "none"`, more streamed pages with
mmap), so after a `ram-over` or `streaming` arm no further step helps. The
search returns what it tried; the caller reports why.

Search functions take a `verify(settings) -> ArmResult` callable so they can be
tested without a GPU.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from llamactl.core.sweep import ArmResult

Verify = Callable[[str, dict[str, Any]], ArmResult]  # (label, overrides) -> measured arm
Check = Callable[[ArmResult], bool]


def good(r: ArmResult, allow_streaming: bool = False) -> bool:
    """Only `ok` counts (and `streaming` with allow_streaming): tight / over /
    spill? / clamped / ram-over / fail are all not safe."""
    return r.verdict == "ok" or (allow_streaming and r.verdict == "streaming")


def host_stop(allow_streaming: bool = False) -> Check:
    """Stop on `ram-over`, and on `streaming` unless it is allowed (then it wins)."""
    return lambda r: r.verdict == "ram-over" or (r.verdict == "streaming" and not allow_streaming)


def _never(r: ArmResult) -> bool:
    return False


@dataclass
class SearchResult:
    winner: ArmResult | None
    tried: list[ArmResult] = field(default_factory=list)
    stopped: ArmResult | None = None   # the arm whose verdict ended the search early


def search_moe(n0: int, max_n: int, verify: Verify, *, ctx: int,
               down_steps: int = 2, up_steps: int = 3, stop: Check = _never,
               allow_streaming: bool = False) -> SearchResult:
    """Smallest n_cpu_moe that measures ok, starting from the projection `n0`.
    An arm that is not good and makes `stop(r)` true ends the search."""
    tried: list[ArmResult] = []

    def at(n: int) -> ArmResult:
        r = verify(str(n), {"ctx_size": ctx, "n_cpu_moe": n, "cpu_moe": False})
        tried.append(r)
        return r

    first = at(n0)
    if good(first, allow_streaming):
        winner = first
        n = n0
        for _ in range(down_steps):
            if n - 1 < 0:
                break
            r = at(n - 1)
            if not good(r, allow_streaming):
                break
            winner, n = r, n - 1
        return SearchResult(winner, tried)
    if stop(first):
        return SearchResult(None, tried, first)
    n = n0
    for _ in range(up_steps):
        if n + 1 > max_n:
            break
        n += 1
        r = at(n)
        if good(r, allow_streaming):
            return SearchResult(r, tried)
        if stop(r):
            return SearchResult(None, tried, r)
    return SearchResult(None, tried)


def search_dense(c0: int, verify: Verify, *, step: int = 8192, floor: int = 4096,
                 tries: int = 3, slots: int = 1, stop: Check = _never,
                 allow_streaming: bool = False) -> SearchResult:
    """Largest context ≤ c0 that measures ok, stepping down from the projection.
    With `slots` > 1, c is the context per slot and each launch gets slots × c.
    An arm that is not good and makes `stop(r)` true ends the search."""
    tried: list[ArmResult] = []
    c = c0
    for _ in range(tries + 1):
        if c < floor:
            break
        r = verify(str(c), {"ctx_size": c * slots})
        tried.append(r)
        if good(r, allow_streaming):
            return SearchResult(r, tried)
        if stop(r):
            return SearchResult(None, tried, r)
        c = (c - step) // 4096 * 4096
    return SearchResult(None, tried)


def winner_settings(r: ArmResult, keys: tuple[str, ...]) -> dict[str, Any]:
    """The tuned keys of the winning arm (what --write stores)."""
    return {k: r.settings[k] for k in keys if k in r.settings}


def preset_conflicts(model_backends: dict[str, dict[str, Any]], backend: str,
                     values: dict[str, Any]) -> list[str]:
    """Keys the backend section sets to a different value: settings resolve as
    [settings] → preset → [backends.<b>], so those would override the preset."""
    section = model_backends.get(backend, {})
    return [k for k, v in values.items() if k in section and section[k] != v]


def target_section(model_backends: dict[str, dict[str, Any]], backend: str, key: str) -> str:
    """Write a key where it takes effect: the backend section if it already sets
    the key (it would override [settings]), else [settings]."""
    if key in model_backends.get(backend, {}):
        return f"backends.{backend}"
    return "settings"
