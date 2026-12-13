from __future__ import annotations

from pathlib import Path

import pytest

from llamactl.core import hostmem as hm


def _proc(tmp_path: Path, meminfo: str) -> str:
    root = tmp_path / "proc"
    root.mkdir(exist_ok=True)
    (root / "meminfo").write_text(meminfo)
    return str(root)


MEMINFO = """MemTotal:       32768000 kB
MemFree:         1000000 kB
MemAvailable:   26214400 kB
SwapTotal:       8388608 kB
"""


def test_read_meminfo(tmp_path: Path) -> None:
    m = hm.read_meminfo(_proc(tmp_path, MEMINFO))
    assert m == hm.MemInfo(32768000, 26214400, 8388608)
    assert m.as_dict() == {"MemTotal": 32768000, "MemAvailable": 26214400,
                           "SwapTotal": 8388608}


def test_read_meminfo_missing(tmp_path: Path) -> None:
    assert hm.read_meminfo(str(tmp_path / "nope")) is None
    assert hm.read_meminfo(_proc(tmp_path, "MemFree: 1 kB\n")) is None


def test_budget_follows_available_ram(tmp_path: Path) -> None:
    """Scenario: Budget follows available RAM."""
    m = hm.read_meminfo(_proc(tmp_path, MEMINFO))
    assert m is not None
    assert hm.host_budget_gib(m, 4.0) == pytest.approx(21.0)


# ── scope ─────────────────────────────────────────────────────────────────────

def _user_cgroup(tmp_path: Path, controllers: str, uid: int = 1000) -> str:
    d = tmp_path / "cg" / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service"
    d.mkdir(parents=True)
    (d / "cgroup.controllers").write_text(controllers + "\n")
    return str(tmp_path / "cg")


def _which(name: str) -> str | None:
    return f"/usr/bin/{name}"


def test_scope_available(tmp_path: Path) -> None:
    root = _user_cgroup(tmp_path, "cpu memory pids")
    assert hm.scope_unavailable(root, uid=1000, which=_which) is None


def test_no_memory_controller(tmp_path: Path) -> None:
    """Scenario: No memory controller (the availability check)."""
    root = _user_cgroup(tmp_path, "cpu pids")
    reason = hm.scope_unavailable(root, uid=1000, which=_which)
    assert reason is not None and "memory controller not delegated" in reason


def test_no_systemd_run_or_user_manager(tmp_path: Path) -> None:
    assert hm.scope_unavailable(str(tmp_path), uid=1000,
                                which=lambda n: None) == "systemd-run not found"
    assert "no user manager cgroup" in (hm.scope_unavailable(str(tmp_path), uid=1000,
                                                             which=_which) or "")


def test_scope_command() -> None:
    assert hm.ScopeSpec("u1").command() == [
        "systemd-run", "--user", "--scope", "-q", "--collect", "--unit", "u1", "--"]
    assert hm.ScopeSpec("u1", 8.0).command()[-5:] == [
        "-p", f"MemoryMax={8 * 1024 ** 3}", "-p", "MemorySwapMax=0", "--"]


def test_scope_unit_names() -> None:
    import datetime
    t = datetime.datetime(2026, 12, 13, 9, 30, tzinfo=datetime.timezone.utc)
    assert hm.scope_unit("qwen4-35b-a3b-ple", 1, t) == "llamactl-qwen4-35b-a3b-ple-20261213T093000Z-1"
    assert hm.scope_unit("a/b c", 2, t).startswith("llamactl-a_b_c-")


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


def test_cgroup_of_waits_until_the_scope_is_joined(tmp_path: Path) -> None:
    cg = tmp_path / "proc" / "77" / "cgroup"
    cg.parent.mkdir(parents=True)
    cg.write_text("0::/user.slice/user-1000.slice/user@1000.service/app.slice/tmux.scope\n")
    clock = FakeClock()

    def sleep(dt: float) -> None:  # the move happens after the first poll
        clock.sleep(dt)
        cg.write_text("0::/user.slice/user-1000.slice/user@1000.service/app.slice/u1.scope\n")

    path = hm.cgroup_of(77, "u1", proc_root=str(tmp_path / "proc"), cgroup_root="/cg",
                        clock=clock, sleep=sleep)
    assert path == Path("/cg/user.slice/user-1000.slice/user@1000.service/app.slice/u1.scope")


def test_cgroup_of_gives_up_after_5_s(tmp_path: Path) -> None:
    clock = FakeClock()
    with pytest.raises(hm.HostAbsent, match="scope not joined"):
        hm.cgroup_of(77, "u1", proc_root=str(tmp_path), clock=clock, sleep=clock.sleep)
    assert 5.0 <= clock.t < 5.1


# ── HostMonitor ───────────────────────────────────────────────────────────────

GIB = 1024 ** 3


class FakeReader:
    """Scripted cgroup: each sample() pops the next memory.stat."""

    def __init__(self, stats: list[dict[str, int]], events: dict[str, int] | None = None,
                 peak: int | None = None, memory_max: int | None = None) -> None:
        self.stats, self.events, self.peak, self.max = list(stats), events or {}, peak, memory_max
        self.io = hm.Counters()
        self.parent_ooms = 0

    def memory_stat(self) -> dict[str, int]:
        return self.stats.pop(0) if self.stats else {}

    def memory_events(self) -> dict[str, int]:
        return self.events

    def parent_oom_kills(self) -> int:
        return self.parent_ooms

    def memory_peak(self) -> int | None:
        return self.peak

    def memory_max(self) -> int | None:
        return self.max

    def counters(self) -> hm.Counters:
        return self.io


def test_resident_memory_from_the_cgroup() -> None:
    """Scenario: Resident memory from the cgroup."""
    r = FakeReader([{"anon": int(0.8 * GIB), "shmem": int(0.4 * GIB), "file": 5 * GIB},
                    {"anon": int(1.2 * GIB), "shmem": int(0.4 * GIB), "file": 20 * GIB},
                    {"anon": int(0.9 * GIB), "shmem": int(0.4 * GIB), "file": 12 * GIB}],
                   peak=22 * GIB)
    mon = hm.HostMonitor(r, start_thread=False)
    mon.sample()
    mon.sample()
    ev = mon.final()  # takes the third sample
    assert ev.resident_gib == pytest.approx(1.6)
    assert ev.file_gib == pytest.approx(20.0)
    assert ev.memory_peak == 22 * GIB and ev.memory_max is None


def test_request_deltas_and_batches() -> None:
    r = FakeReader([])
    mon = hm.HostMonitor(r, start_thread=False)
    r.io = hm.Counters(25 * GIB, 900, 10)     # load
    mon.mark()
    r.io = hm.Counters(25 * GIB + 400_000_000, 950, 12)
    one = mon.since_mark()
    assert (one.read_bytes, one.majflt, one.refault_file_pages) == (400_000_000, 50, 2)
    mon.mark()
    r.io = hm.Counters(25 * GIB + 400_000_000 + 4_000_000_000, 1050, 12)
    batch = mon.since_mark(4)
    assert batch.read_bytes == 1_000_000_000 and batch.requests == 4
    assert batch.total_read_bytes == 4_000_000_000


def test_final_reads_oom_kill_after_the_scope_is_gone() -> None:
    r = FakeReader([{"anon": GIB}], memory_max=8 * GIB)
    mon = hm.HostMonitor(r, start_thread=False)
    mon.sample()
    r.parent_ooms = 1   # the scope's own memory.events vanished with the scope
    ev = mon.final()
    assert ev.oom_kill == 1 and ev.memory_max == 8 * GIB


def test_cgroup_reader_on_a_fake_tree(tmp_path: Path) -> None:
    cg = tmp_path / "app.slice" / "u1.scope"
    cg.mkdir(parents=True)
    (cg / "memory.stat").write_text("anon 100\nfile 200\nshmem 5\nworkingset_refault_file 7\n")
    (cg / "memory.events").write_text("oom 0\noom_kill 0\n")
    (cg / "memory.peak").write_text("4096\n")
    (cg / "memory.max").write_text("max\n")
    (tmp_path / "app.slice" / "memory.events").write_text("oom_kill 3\n")
    proc = tmp_path / "proc" / "42"
    proc.mkdir(parents=True)
    (proc / "io").write_text("rchar: 1\nread_bytes: 8192\nwrite_bytes: 0\n")
    fields = ["S"] + ["0"] * 8 + ["77"] + ["0"] * 40   # majflt is field 12
    (proc / "stat").write_text("42 (llama server) " + " ".join(fields) + "\n")
    rd = hm.CgroupReader(42, cg, str(tmp_path / "proc"))
    assert rd.counters() == hm.Counters(8192, 77, 7)
    assert rd.memory_peak() == 4096 and rd.memory_max() is None
    assert rd.parent_oom_kills() == 3 and rd.memory_events()["oom_kill"] == 0



def test_server_runs_in_its_own_scope(tmp_path: Path) -> None:
    """Scenario: Server runs in its own scope (unit part; the live check, incl. the
    scope being gone after stop, is results/qwen4-35b-a3b-ple/20261213-task10.1-scope-check.log)."""
    import datetime
    now = datetime.datetime(2026, 12, 13, 20, 58, 6, tzinfo=datetime.timezone.utc)
    unit = hm.scope_unit("qwen4-35b-a3b-ple", 1, now)
    assert unit == "llamactl-qwen4-35b-a3b-ple-20261213T205806Z-1"
    argv = hm.ScopeSpec(unit, 16).command()
    assert argv[argv.index("--unit") + 1] == unit
    assert "MemoryMax=17179869184" in argv
    cg = tmp_path / "proc" / "346604" / "cgroup"
    cg.parent.mkdir(parents=True)
    cg.write_text(f"0::/user.slice/user-1000.slice/user@1000.service/app.slice/{unit}.scope\n")
    path = hm.cgroup_of(346604, unit, proc_root=str(tmp_path / "proc"), cgroup_root="/cg")
    assert path.name == f"{unit}.scope"
    other = hm.scope_unit("qwen4-35b-a3b-ple", 2, now)
    assert other != unit                                 # one scope per arm
