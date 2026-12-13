"""Results store: every measuring command saves what it found, with evidence.

    results/<model-id>/<UTC timestamp>-<kind>.json

Each file carries what the numbers were measured on (llama.cpp build and gfx
targets, kernel, ROCm, GPU memory in use before the run, host RAM before the
run, model files and their sizes) next to the settings
and the results, so a number can be traced and compared after a rebuild.
"""
from __future__ import annotations

import datetime
import json
import re
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from llamactl.core.config import GlobalConfig
from llamactl.core.hostmem import MemInfo, host_budget_gib, read_meminfo
from llamactl.core.machine import GpuMem, environment, read_gpu_mem

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _default(o: Any) -> Any:
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def evidence(gpu: GpuMem | None = None,
             env_fn: Callable[[], dict[str, str | None]] = environment, *,
             global_cfg: GlobalConfig | None = None,
             meminfo: MemInfo | None = None,
             host_gib: float | None = None) -> dict[str, Any]:
    """What the run was measured on: build, GPU memory and host RAM before it.

    `host_gib` is the host budget the command used (a fixed --ram-budget, or the
    live one); without it the live budget is derived from `meminfo`."""
    gpu = gpu if gpu is not None else read_gpu_mem()
    meminfo = meminfo if meminfo is not None else read_meminfo()
    g = global_cfg or GlobalConfig()
    if host_gib is None and meminfo is not None:
        host_gib = host_budget_gib(meminfo, g.ram_reserve_gb)
    return {
        "environment": env_fn(),
        "gpu_before": asdict(gpu) if gpu else None,
        "host_before": meminfo.as_dict() if meminfo else None,
        "host_budget_gib": host_gib,
        "ram_reserve_gb": g.ram_reserve_gb,
        "stream_gb": g.stream_gb,
    }


def save(results_dir: Path, model_id: str, kind: str, payload: dict[str, Any], *,
         model_files: list[dict[str, Any]],
         now: datetime.datetime | None = None,
         evidence_fn: Callable[[], dict[str, Any]] | None = None) -> Path:
    """Write payload plus evidence; returns the file path. `model_files` (path and
    byte size of the model file and each shard) ties the numbers to the weights."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    folder = results_dir / _SAFE.sub("_", model_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stamp}-{_SAFE.sub('_', kind)}.json"
    n = 2
    while path.exists():  # two runs in the same second
        path = folder / f"{stamp}-{_SAFE.sub('_', kind)}-{n}.json"
        n += 1
    doc = {
        "model": model_id,
        "kind": kind,
        "time_utc": now.isoformat(),
        **(evidence_fn() if evidence_fn else evidence()),
        "model_files": model_files,
        **payload,
    }
    path.write_text(json.dumps(doc, indent=2, default=_default))
    return path


def bench_engine(doc: dict[str, Any]) -> str:
    """The engine a saved bench result was measured with; files written before
    the server engine existed have no `engine` field and were llama-bench."""
    engine = doc.get("engine")
    return engine if isinstance(engine, str) and engine else "llama-bench"


HOST_NOT_RECORDED = "not recorded"


def host_absent(item: dict[str, Any]) -> str | None:
    """Why a saved result, arm or bench row has no host evidence, or None when it has.

    Files written before host evidence existed have neither `host` (arm, row) nor
    `host_before` (file) nor a `host_absent` reason; they read as `not recorded`."""
    if isinstance(item.get("host"), dict) or isinstance(item.get("host_before"), dict):
        return None
    reason = item.get("host_absent")
    return reason if isinstance(reason, str) and reason else HOST_NOT_RECORDED


def load_all(results_dir: Path, model_id: str | None = None) -> list[dict[str, Any]]:
    """Saved results, oldest first; unreadable files are skipped."""
    root = results_dir / _SAFE.sub("_", model_id) if model_id else results_dir
    out: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.json")):
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            doc["_path"] = str(p)
            out.append(doc)
    return sorted(out, key=lambda d: str(d.get("time_utc", "")))
