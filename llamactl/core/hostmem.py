"""Host memory: what RAM a model may use, and what a server really holds in it.

The host budget mirrors the VRAM budget (`core/machine.py`):

    host budget = MemAvailable now - ram_reserve_gb

Every reader takes a root path (`/proc`, `/sys/fs/cgroup`), so tests run on a
fake tree, like `machine.read_gpu_mem`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

KIB = 1024
GIB = 1024 ** 3


def _kv_kib(path: Path) -> dict[str, int]:
    """`Key: 123 kB` lines → {Key: 123}; unreadable file → {}."""
    out: dict[str, int] = {}
    try:
        text = path.read_text()
    except OSError:
        return out
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            out[key.strip()] = int(parts[0])
    return out


# ── /proc/meminfo ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MemInfo:
    """System RAM in KiB, as /proc/meminfo reports it."""
    mem_total_kib: int
    mem_available_kib: int
    swap_total_kib: int

    @property
    def total_gib(self) -> float:
        return self.mem_total_kib * KIB / GIB

    @property
    def available_gib(self) -> float:
        return self.mem_available_kib * KIB / GIB

    def as_dict(self) -> dict[str, int]:
        """The result-file form: the /proc/meminfo key names, in KiB."""
        return {"MemTotal": self.mem_total_kib, "MemAvailable": self.mem_available_kib,
                "SwapTotal": self.swap_total_kib}


def read_meminfo(proc_root: str = "/proc") -> MemInfo | None:
    """MemTotal, MemAvailable and SwapTotal, or None when /proc/meminfo lacks them."""
    m = _kv_kib(Path(proc_root) / "meminfo")
    if "MemTotal" not in m or "MemAvailable" not in m:
        return None
    return MemInfo(m["MemTotal"], m["MemAvailable"], m.get("SwapTotal", 0))


def host_budget_gib(meminfo: MemInfo, reserve_gib: float) -> float:
    """RAM a model may hold resident now while leaving `reserve_gib` for everything else."""
    return meminfo.available_gib - reserve_gib

