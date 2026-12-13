"""Speed via llama.cpp's `llama-bench`: prefill and generation tok/s at context depths.

llama-bench loads the model with the given placement (n_gpu_layers, n_cpu_moe,
KV types, flash attention, batch sizes) and times, per depth `d`:

  pp  — processing `n_prompt` prompt tokens after `d` tokens are already in context
  tg  — generating `n_gen` tokens after `d` tokens are already in context

so "how fast at 32k into a conversation" is measured directly. It runs several
values of a parameter in one process (comma lists), which makes comparing
n_cpu_moe or KV types cheap.

Limits: llama-bench sizes its context to n_prompt + n_gen + depth (not the
configured ctx_size), so it measures speed, not fit — use `sweep` for fit.
It has no speculative decoding, so MTP's decode speed-up is not included.
"""
from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from llamactl.core.lifecycle import native_rocm_env

# settings key → llama-bench flag. llama-bench has its own, shorter flag set.
BENCH_FLAGS: dict[str, str] = {
    "n_gpu_layers": "-ngl",
    "n_cpu_moe": "-ncmoe",
    "cache_type_k": "-ctk",
    "cache_type_v": "-ctv",
    "flash_attn": "-fa",
    "batch_size": "-b",
    "ubatch_size": "-ub",
    "load_mode": "-lm",
    "override_tensor": "-ot",
    "tensor_split": "-ts",
}
# Settings llama-bench can't express; reported so the numbers aren't misread.
NOT_BENCHED: tuple[str, ...] = ("spec_type", "model_draft")


@dataclass(frozen=True)
class BenchRow:
    test: str            # "pp" or "tg"
    n_prompt: int
    n_gen: int
    depth: int
    tps: float
    tps_stddev: float
    n_cpu_moe: int | None
    type_k: str
    type_v: str
    build: str


def bench_argv(settings: dict[str, Any], *, depths: Sequence[int], n_prompt: int, n_gen: int,
               reps: int, n_layers: int | None = None,
               vary: Mapping[str, Sequence[Any]] | None = None) -> list[str]:
    """llama-bench arguments (without binary and -m). `vary` maps a settings key
    to several values that llama-bench runs as separate configurations."""
    s = dict(settings)
    if s.get("cpu_moe") and n_layers:     # llama-bench has no --cpu-moe
        s["n_cpu_moe"] = n_layers
    vary = vary or {}
    argv: list[str] = []
    for key, flag in BENCH_FLAGS.items():
        if key in vary:
            argv += [flag, ",".join(str(v) for v in vary[key])]
        elif s.get(key) not in (None, False):
            argv += [flag, str(s[key])]
    argv += ["-p", str(n_prompt), "-n", str(n_gen),
             "-d", ",".join(str(d) for d in depths), "-r", str(reps), "-o", "jsonl"]
    return argv


def parse_row(line: str) -> BenchRow | None:
    """One llama-bench jsonl line → BenchRow, or None for non-JSON output."""
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        d = json.loads(line)
    except ValueError:
        return None
    n_prompt, n_gen = int(d.get("n_prompt", 0)), int(d.get("n_gen", 0))
    ncmoe = d.get("n_cpu_moe")
    return BenchRow(
        test="tg" if n_gen > 0 else "pp",
        n_prompt=n_prompt,
        n_gen=n_gen,
        depth=int(d.get("n_depth", 0)),
        tps=float(d.get("avg_ts", 0.0)),
        tps_stddev=float(d.get("stddev_ts", 0.0)),
        n_cpu_moe=int(ncmoe) if isinstance(ncmoe, (int, float)) else None,
        type_k=str(d.get("type_k", "")),
        type_v=str(d.get("type_v", "")),
        build=f"{d.get('build_number', '')} ({d.get('build_commit', '')})",
    )


def not_benched(settings: dict[str, Any]) -> list[str]:
    return [k for k in NOT_BENCHED if settings.get(k) not in (None, False, "none")]


ENGINES = ("auto", "server", "llama-bench")


def select_engine(settings: dict[str, Any], requested: str = "auto", *,
                  shards: bool = False) -> str:
    """`server` when the settings use speculative decoding (`spec_type` other
    than none, or `model_draft`) or the model has extra shards (an engram), which
    llama-bench can't run (it has no `--shard` flag); else `llama-bench`.
    An explicit `server` / `llama-bench` wins (callers refuse llama-bench with shards)."""
    if requested not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if requested != "auto":
        return requested
    return "server" if shards or not_benched(settings) else "llama-bench"


class BenchError(RuntimeError):
    pass


Spawner = Callable[[list[str], dict[str, str]], "BenchProcess"]


class BenchProcess:
    """Thin Popen wrapper so tests can substitute scripted output."""

    def __init__(self, cmd: list[str], env_extra: dict[str, str]) -> None:
        self._p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env={**os.environ, **env_extra})

    def lines(self) -> Iterable[str]:
        assert self._p.stdout is not None
        yield from self._p.stdout

    def finish(self) -> tuple[int, str]:
        assert self._p.stderr is not None
        err = self._p.stderr.read()
        return self._p.wait(), err

    def kill(self) -> None:
        self._p.kill()


def run_bench(binary: str, gguf: str, argv: list[str], *, backend: str = "rocm",
              spawner: Spawner = BenchProcess) -> Iterator[BenchRow]:
    """Yield rows as llama-bench finishes each test; raise BenchError on failure."""
    env = native_rocm_env(binary) if backend == "rocm" else {}
    proc = spawner([binary, "-m", gguf, *argv], env)
    got = 0
    try:
        for line in proc.lines():
            row = parse_row(line)
            if row is not None:
                got += 1
                yield row
    except BaseException:
        proc.kill()
        raise
    code, err = proc.finish()
    if code != 0:
        tail = "\n".join(ln for ln in err.splitlines() if ln.strip())[-1500:]
        raise BenchError(f"llama-bench exited {code} after {got} test(s):\n{tail}")
