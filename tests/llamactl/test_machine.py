"""Tests for llamactl.core.machine — sysfs memory, budget, tool parsing."""
from __future__ import annotations

from pathlib import Path

import pytest

from llamactl.core import machine as mc


def _card(root: Path, name: str, total: int, used: int, gtt: int) -> None:
    d = root / name / "device"
    d.mkdir(parents=True)
    (d / "mem_info_vram_total").write_text(str(total))
    (d / "mem_info_vram_used").write_text(str(used))
    (d / "mem_info_gtt_used").write_text(str(gtt))


def test_read_gpu_mem_picks_largest_card(tmp_path: Path) -> None:
    _card(tmp_path, "card0", 512 * mc.MIB, 100 * mc.MIB, 0)
    _card(tmp_path, "card1", 12 * mc.GIB, 3 * mc.GIB, mc.GIB // 2)
    mem = mc.read_gpu_mem(str(tmp_path))
    assert mem is not None and mem.card == "card1"
    assert mem.vram_total_gib == pytest.approx(12.0)
    assert mem.vram_free_gib == pytest.approx(9.0)
    assert mem.gtt_used_gib == pytest.approx(0.5)


def test_read_gpu_mem_none_without_amdgpu(tmp_path: Path) -> None:
    assert mc.read_gpu_mem(str(tmp_path)) is None


def test_budget_is_total_minus_used_minus_reserve() -> None:
    gpu = mc.GpuMem(vram_used_gib=1.0, vram_total_gib=12.0, gtt_used_gib=0.0)
    assert mc.budget_gib(gpu, 1.5) == pytest.approx(9.5)


def test_gfx_targets_scans_binary(tmp_path: Path) -> None:
    b = tmp_path / "llama-server"
    b.write_bytes(b"x amdgcn-amd-amdhsa--gfx1031 y amdgcn-amd-amdhsa--gfx1100 z")
    assert mc.gfx_targets(str(b)) == ("gfx1031", "gfx1100")


def test_tool_info_parses_version(tmp_path: Path) -> None:
    exe = tmp_path / "llama-fake"
    exe.write_text("#!/bin/sh\necho 'version: 1.1.1-dev (build 13022, commit 986cb96a8d)' >&2\n")
    exe.chmod(0o755)
    t = mc.tool_info("llama-fake", str(exe))
    assert (t.version, t.build, t.commit) == ("1.1.1-dev", 13022, "986cb96a8d")


def test_tool_info_missing() -> None:
    assert mc.tool_info("definitely-not-a-tool-xyz").path is None
