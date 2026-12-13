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

