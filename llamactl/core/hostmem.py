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
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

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


# ── what a server holds and reads (cgroup + /proc/<pid>) ─────────────────────

@dataclass(frozen=True)
class Counters:
    """Cumulative I/O of the server: bytes read from storage (/proc/<pid>/io
    `read_bytes`), major faults (/proc/<pid>/stat), and file pages its cgroup
    read again after eviction (memory.stat `workingset_refault_file`)."""
    read_bytes: int = 0
    majflt: int = 0
    refault_file_pages: int = 0

    def __sub__(self, other: Counters) -> Counters:
        return Counters(self.read_bytes - other.read_bytes, self.majflt - other.majflt,
                        self.refault_file_pages - other.refault_file_pages)


@dataclass(frozen=True)
class RequestReads:
    """Storage reads during one measured request, or a concurrent batch of
    `requests` (then `read_bytes` is the batch total divided by N).

    `weights_*`: page-cache bytes of the weight files (main GGUF, model_draft;
    not shards) at the start and end of the request, their size, and
    `weights_needed`: the part requests read (the mmap'd CPU-side weights from
    the load log; the GPU-side part is read once at load and may leave the
    cache at no cost). None when unknown.
    """
    read_bytes: int
    majflt: int
    refault_file_pages: int
    requests: int = 1
    total_read_bytes: int | None = None  # the batch's summed delta (N > 1)
    weights_size: int | None = None
    weights_cached_before: int | None = None
    weights_cached_after: int | None = None
    weights_needed: int | None = None

    @property
    def read_gib(self) -> float:
        return self.read_bytes / GIB

    @property
    def weights_short(self) -> bool | None:
        """Fewer weight bytes cached than requests read (weights_needed, else the
        file size), by more than WEIGHTS_SHORT_TOLERANCE, at the start or end of
        the request; None: unknown."""
        need = self.weights_needed if self.weights_needed is not None else self.weights_size
        if need is None or self.weights_cached_before is None or self.weights_cached_after is None:
            return None
        least = min(self.weights_cached_before, self.weights_cached_after)
        return need - least > WEIGHTS_SHORT_TOLERANCE

    def streams(self, stream_bytes: float) -> bool:
        """More than stream_bytes read and the weights not fully cached. Reads
        alone don't decide: lazy shard (engram) rows are read on every request
        by design (design D8/D11). Unknown cache state falls back to reads only."""
        return self.read_bytes > stream_bytes and self.weights_short is not False


# Weight files this much below their size count as not fully cached. With free
# RAM the main GGUF of qwen4-35b-a3b-ple stayed within 0.06 GB of its size
# during a 103k-token fill (results/qwen4-35b-a3b-ple/20261213-task10.2-attribution-samples.txt).
WEIGHTS_SHORT_TOLERANCE = GIB // 2

WeightsProbe = Callable[[], "tuple[int, int] | None"]   # (cached, size) of the weight files


def weights_probe(paths: Sequence[Path],
                  cached: Callable[[Sequence[Path]], dict[str, int | None]]) -> WeightsProbe | None:
    """A probe of the weight files' cached bytes and size; None without files."""
    files = [p for p in paths if p.is_file()]
    if not files:
        return None
    size = sum(p.stat().st_size for p in files)

    def probe() -> tuple[int, int] | None:
        got = cached(files)
        vals = [got.get(str(p)) for p in files]
        return None if any(v is None for v in vals) else (sum(v or 0 for v in vals), size)
    return probe


def request_reads(delta: Counters, n: int = 1) -> RequestReads:
    n = max(1, n)
    return RequestReads(delta.read_bytes // n, delta.majflt // n, delta.refault_file_pages // n,
                        n, delta.read_bytes if n > 1 else None)


@dataclass
class HostEvidence:
    """Host memory of one launch, from its own cgroup. Bytes unless named GiB.

    `resident_gib` (largest sampled anon + shmem) is what must fit in RAM;
    `file_gib` (largest sampled page-cache share) may exceed it. `memory_peak`
    includes the page cache, so it is an upper bound, not the resident peak.
    """
    memory_peak: int | None = None
    resident_gib: float | None = None
    file_gib: float | None = None
    majflt: int | None = None            # over the run
    read_bytes: int | None = None        # over the run
    refault_file_pages: int | None = None
    oom_kill: int = 0
    memory_max: int | None = None        # the cap, None = unlimited
    load: RequestReads | None = None     # launch to /health ready; never counts as streaming
    speed: RequestReads | None = None    # the speed request (largest over thinking modes)
    fill: RequestReads | None = None     # the fill request (largest over thinking modes)

    def max_request_read_bytes(self) -> int | None:
        reads = [r.read_bytes for r in (self.speed, self.fill) if r is not None]
        return max(reads) if reads else None

    def streaming_request(self, stream_bytes: float) -> RequestReads | None:
        """The measured request (speed or fill) that streams weights, if any."""
        return next((r for r in (self.speed, self.fill)
                     if r is not None and r.streams(stream_bytes)), None)


def _read_int(path: Path) -> int | None:
    try:
        v = path.read_text().strip()
    except OSError:
        return None
    return int(v) if v.isdigit() else None


def _kv_space(path: Path) -> dict[str, int]:
    """`key 123` lines (memory.stat, memory.events) → dict; unreadable → {}."""
    out: dict[str, int] = {}
    try:
        text = path.read_text()
    except OSError:
        return out
    for line in text.splitlines():
        k, _, v = line.partition(" ")
        if v.strip().isdigit():
            out[k] = int(v)
    return out


class CgroupReader:
    """The real readers for one scoped server."""

    def __init__(self, pid: int, cgroup: Path, proc_root: str = "/proc") -> None:
        self.pid, self.cgroup, self.proc = pid, cgroup, Path(proc_root) / str(pid)

    def memory_stat(self) -> dict[str, int]:
        return _kv_space(self.cgroup / "memory.stat")

    def memory_events(self) -> dict[str, int]:
        return _kv_space(self.cgroup / "memory.events")

    def parent_oom_kills(self) -> int:
        """oom_kill of the parent cgroup: hierarchical, and still there after
        systemd removes the scope of a killed server."""
        return _kv_space(self.cgroup.parent / "memory.events").get("oom_kill", 0)

    def memory_peak(self) -> int | None:
        return _read_int(self.cgroup / "memory.peak")

    def memory_max(self) -> int | None:
        return _read_int(self.cgroup / "memory.max")  # "max" → None

    def counters(self) -> Counters:
        read = 0
        for line in _safe_lines(self.proc / "io"):
            k, _, v = line.partition(":")
            if k == "read_bytes" and v.strip().isdigit():
                read = int(v)
        majflt = 0
        stat = "".join(_safe_lines(self.proc / "stat"))
        rest = stat.rsplit(")", 1)[1].split() if ")" in stat else []
        if len(rest) > 9 and rest[9].isdigit():
            majflt = int(rest[9])  # field 12 of /proc/<pid>/stat
        refault = self.memory_stat().get("workingset_refault_file", 0)
        return Counters(read, majflt, refault)


def _safe_lines(path: Path) -> list[str]:
    try:
        return path.read_text().splitlines()
    except OSError:
        return []


class HostMonitor:
    """Samples a scoped server's cgroup every `interval_s` on a daemon thread
    (resident = anon + shmem and the file share, largest seen; memory.events),
    and gives request deltas with mark() / since_mark().

    A sample after a request would miss compute buffers that grow and shrink
    during it; the thread catches them (a 0.5 s sample can still miss a short
    spike, so memory.peak is recorded too). Tests pass a fake `reader` and
    `start_thread=False`, and call sample() themselves.
    """

    def __init__(self, reader: Any, *, interval_s: float = 0.5,
                 start_thread: bool = True) -> None:
        self.reader = reader
        self.interval_s = interval_s
        self.resident_max: int | None = None
        self.file_max: int | None = None
        self.events: dict[str, int] = {}
        self.memory_max: int | None = reader.memory_max()
        self._parent_oom0 = reader.parent_oom_kills()
        self._mark = reader.counters()
        self._last = self._mark
        self.weights: WeightsProbe | None = None   # set by the caller (weight files)
        self.weights_needed: int | None = None     # set after load (mmap'd CPU-side weights)
        self._weights_mark: tuple[int, int] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start_thread:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)

    def sample(self) -> None:
        st = self.reader.memory_stat()
        events = self.reader.memory_events()
        with self._lock:
            if st:
                res = st.get("anon", 0) + st.get("shmem", 0)
                self.resident_max = max(res, self.resident_max or 0)
                self.file_max = max(st.get("file", 0), self.file_max or 0)
            if events:
                self.events = events

    def resident_gib_now(self) -> float | None:
        """The cgroup's anon + shmem right now (GiB), also counted as a sample."""
        st = self.reader.memory_stat()
        if not st:
            return None
        res = st.get("anon", 0) + st.get("shmem", 0)
        with self._lock:
            self.resident_max = max(res, self.resident_max or 0)
            self.file_max = max(st.get("file", 0), self.file_max or 0)
        return res / GIB

    def counters(self) -> Counters:
        """Totals since the server started (a fresh process and a fresh cgroup)."""
        c = self.reader.counters()
        if c.read_bytes or c.majflt or c.refault_file_pages:
            self._last = c
        return self._last

    def mark(self) -> None:
        self._weights_mark = self.weights() if self.weights else None
        self._mark = self.counters()

    def since_mark(self, n: int = 1) -> RequestReads:
        r = request_reads(self.counters() - self._mark, n)
        after = self.weights() if self.weights else None
        if self._weights_mark is not None and after is not None:
            r = replace(r, weights_size=after[1], weights_cached_before=self._weights_mark[0],
                        weights_cached_after=after[0], weights_needed=self.weights_needed)
        return r

    def final(self) -> HostEvidence:
        """Stop sampling and read the run's totals. Call before the server stops:
        systemd removes the scope when it exits (oom_kill then comes from the
        last sample or the parent cgroup)."""
        self.sample()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval_s + 1)
        totals = self.counters()
        oom = max(self.events.get("oom_kill", 0),
                  self.reader.parent_oom_kills() - self._parent_oom0)
        return HostEvidence(
            memory_peak=self.reader.memory_peak(),
            resident_gib=self.resident_max / GIB if self.resident_max is not None else None,
            file_gib=self.file_max / GIB if self.file_max is not None else None,
            majflt=totals.majflt, read_bytes=totals.read_bytes,
            refault_file_pages=totals.refault_file_pages,
            oom_kill=oom, memory_max=self.memory_max)


# ── page cache of the model files ────────────────────────────────────────────

def drop_page_cache(paths: Sequence[Path]) -> None:
    """Drop the files' clean pages from the page cache (posix_fadvise DONTNEED;
    no root needed). Dirty pages and tmpfs files stay."""
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


FincoreRunner = Callable[[list[str]], "subprocess.CompletedProcess[str] | None"]


def _run_fincore(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
    if shutil.which("fincore") is None:
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None


def cached_bytes(paths: Sequence[Path],
                 runner: FincoreRunner = _run_fincore) -> dict[str, int | None]:
    """Bytes of each file in the page cache (`fincore --bytes --noheadings --output
    RES`); None when fincore is missing or cannot read the file (cachestat needs
    an owned or writable file)."""
    out: dict[str, int | None] = {}
    for p in paths:
        r = runner(["fincore", "--bytes", "--noheadings", "--output", "RES", str(p)])
        text = r.stdout.strip() if r is not None and r.returncode == 0 else ""
        out[str(p)] = int(text) if text.isdigit() else None
    return out
