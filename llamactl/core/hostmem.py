"""Host memory: what RAM a model may use, and what a server really holds in it.

The host budget mirrors the VRAM budget (`core/machine.py`):

    host budget = MemAvailable now - ram_reserve_gb

Every reader takes a root path (`/proc`, `/sys/fs/cgroup`), so tests run on a
fake tree, like `machine.read_gpu_mem`.
"""
from __future__ import annotations

import datetime
import os
import re
import shutil
import time
from collections.abc import Callable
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


# ── cgroup scope for a launch ─────────────────────────────────────────────────

class HostAbsent(Exception):
    """Host evidence cannot be read; the message is the reason the result records."""


@dataclass(frozen=True)
class ScopeSpec:
    """A transient user scope (`systemd-run --user --scope`) for one server.

    `memory_max_gib` sets `MemoryMax` (and `MemorySwapMax=0`): a RAM cap that
    stands in for other processes taking RAM.
    """
    unit: str
    memory_max_gib: float | None = None

    def command(self) -> list[str]:
        """The prefix that runs a command in this scope. systemd-run execs the
        command in place, so the PID stays the server's."""
        cmd = ["systemd-run", "--user", "--scope", "-q", "--collect", "--unit", self.unit]
        if self.memory_max_gib is not None:
            cmd += ["-p", f"MemoryMax={int(self.memory_max_gib * GIB)}",
                    "-p", "MemorySwapMax=0"]
        return [*cmd, "--"]


_UNIT_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def scope_unit(model_id: str, n: int, now: datetime.datetime | None = None) -> str:
    """`llamactl-<model id>-<UTC compact>-<n>`; n counts launches within a command."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return f"llamactl-{_UNIT_SAFE.sub('_', model_id)}-{now.strftime('%Y%m%dT%H%M%SZ')}-{n}"


def scope_unavailable(cgroup_root: str = "/sys/fs/cgroup", uid: int | None = None,
                      which: Callable[[str], str | None] = shutil.which) -> str | None:
    """Why launches cannot run in a scope with memory accounting, or None when they can.

    Needs `systemd-run` on PATH and `memory` among the controllers the user
    manager (`user@<uid>.service`) delegates."""
    if which("systemd-run") is None:
        return "systemd-run not found"
    uid = os.getuid() if uid is None else uid
    path = (Path(cgroup_root) / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service"
            / "cgroup.controllers")
    try:
        controllers = path.read_text().split()
    except OSError:
        return f"no user manager cgroup ({path})"
    if "memory" not in controllers:
        return f"memory controller not delegated to the user manager ({path}: " \
               f"{' '.join(controllers) or 'none'})"
    return None


SCOPE_NOT_JOINED = "scope not joined"


def cgroup_of(pid: int, unit: str, *, proc_root: str = "/proc",
              cgroup_root: str = "/sys/fs/cgroup", timeout_s: float = 5.0,
              clock: Callable[[], float] = time.monotonic,
              sleep: Callable[[float], None] = time.sleep) -> Path:
    """The cgroup directory of `pid` once it is in `<unit>.scope`.

    systemd-run moves itself into the scope before it execs the server, so the
    PID may still be in the caller's cgroup for a moment. Polls until the
    cgroup names the unit; raises HostAbsent(`scope not joined`) after
    `timeout_s`."""
    want = f"{unit}.scope"
    deadline = clock() + timeout_s
    while True:
        try:
            line = (Path(proc_root) / str(pid) / "cgroup").read_text().strip()
            rel = line.split("::", 1)[1] if "::" in line else ""
        except (OSError, IndexError):
            rel = ""
        if rel and Path(rel).name == want:
            return Path(cgroup_root + rel)
        if clock() >= deadline:
            raise HostAbsent(SCOPE_NOT_JOINED)
        sleep(0.05)

