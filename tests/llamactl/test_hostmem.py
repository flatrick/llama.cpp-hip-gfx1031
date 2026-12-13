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

