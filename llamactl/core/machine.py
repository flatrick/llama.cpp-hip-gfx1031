"""This machine's constraints: GPU memory now, who else holds VRAM, which tools.

The budget for a model is what the GPU has free *right now* minus the reserve
you want left for everything else (desktop, browser, a second model):

    budget = total - used_now - reserve

Measured live rather than assumed, because the desktop alone moves usable
context by tens of thousands of tokens (docs/findings-2026-09-11.md §5).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from llamactl.core.monitor import read_vram_snapshot

MIB = 1024 * 1024
GIB = 1024 * MIB


# ── GPU-wide memory (sysfs) ───────────────────────────────────────────────────

@dataclass(frozen=True)
class GpuMem:
    vram_used_gib: float
    vram_total_gib: float
    gtt_used_gib: float
    card: str = ""

    @property
    def vram_free_gib(self) -> float:
        return self.vram_total_gib - self.vram_used_gib


def read_gpu_mem(drm_root: str = "/sys/class/drm") -> GpuMem | None:
    """Whole-GPU VRAM/GTT from amdgpu sysfs (no root needed), or None.

    Picks the card with the largest VRAM, i.e. the discrete GPU.
    """
    best: GpuMem | None = None
    for card in sorted(Path(drm_root).glob("card*/device")):
        try:
            total = int((card / "mem_info_vram_total").read_text())
            used = int((card / "mem_info_vram_used").read_text())
            gtt = int((card / "mem_info_gtt_used").read_text())
        except (OSError, ValueError):
            continue
        mem = GpuMem(used / GIB, total / GIB, gtt / GIB, card.parent.name)
        if best is None or mem.vram_total_gib > best.vram_total_gib:
            best = mem
    return best


def budget_gib(gpu: GpuMem, reserve_gib: float) -> float:
    """VRAM a model may use now while leaving `reserve_gib` for everything else."""
    return gpu.vram_total_gib - gpu.vram_used_gib - reserve_gib


# ── other VRAM users (best effort: only processes we may read) ────────────────

@dataclass(frozen=True)
class GpuProcess:
    pid: int
    name: str
    vram_gib: float


def gpu_processes(proc_root: str = "/proc", min_gib: float = 0.01) -> list[GpuProcess]:
    """Processes holding VRAM, largest first. Root-owned ones (compositor on
    some setups, containers) are invisible here, so the list can be incomplete;
    the sysfs total is authoritative."""
    out: list[GpuProcess] = []
    for entry in Path(proc_root).iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fds = list((entry / "fd").iterdir())
        except OSError:
            continue
        if not any(_is_dri(fd) for fd in fds):
            continue
        snap = read_vram_snapshot(entry.name, proc_root)
        if snap is None:
            continue
        vram = snap.by_field.get("drm-memory-vram", 0) / MIB  # KiB → GiB
        if vram < min_gib:
            continue
        try:
            name = (entry / "comm").read_text().strip()
        except OSError:
            name = "?"
        out.append(GpuProcess(int(entry.name), name, vram))
    return sorted(out, key=lambda p: p.vram_gib, reverse=True)


def _is_dri(fd: Path) -> bool:
    try:
        return os.readlink(fd).startswith("/dev/dri/")
    except OSError:
        return False


# ── tools ─────────────────────────────────────────────────────────────────────

_VERSION_RE = re.compile(r"version: (\S+) \(build (\d+), commit (\w+)\)")
_GFX_RE = re.compile(rb"amdgcn-amd-amdhsa--(gfx[0-9a-f]+)")
TOOLS = ("llama-server", "llama-bench", "llama-fit-params")


@dataclass(frozen=True)
class ToolInfo:
    name: str
    path: str | None
    version: str | None = None
    build: int | None = None
    commit: str | None = None
    gfx_targets: tuple[str, ...] = field(default_factory=tuple)


def _linked_libs(binary: str, needle: str) -> list[str]:
    try:
        out = subprocess.run(["ldd", binary], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [ln.split("=>")[1].split("(")[0].strip()
            for ln in out.splitlines() if needle in ln and "=>" in ln]


def gfx_targets(binary: str) -> tuple[str, ...]:
    """AMD GPU targets compiled into the binary or its linked libggml-hip."""
    found: set[str] = set()
    for path in [binary, *_linked_libs(binary, "ggml-hip")]:
        try:
            found.update(m.decode() for m in _GFX_RE.findall(Path(path).read_bytes()))
        except OSError:
            continue
    return tuple(sorted(found))


def tool_info(name: str, path: str | None = None) -> ToolInfo:
    exe = path or shutil.which(name)
    if not exe:
        return ToolInfo(name, None)
    version = build = commit = None
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30)
        m = _VERSION_RE.search(r.stdout + r.stderr)
        if m:
            version, build, commit = m.group(1), int(m.group(2)), m.group(3)
    except (OSError, subprocess.SubprocessError):
        pass
    return ToolInfo(name, exe, version, build, commit, gfx_targets(exe))


def rocm_version(root: str = "/opt/rocm") -> str | None:
    try:
        return Path(root, ".info", "version").read_text().strip()
    except OSError:
        return None


def environment() -> dict[str, str | None]:
    """Evidence for result files: what the numbers were measured on."""
    server = tool_info("llama-server")
    return {
        "kernel": os.uname().release,
        "rocm": rocm_version(),
        "llama_server": server.path,
        "llama_build": str(server.build) if server.build else None,
        "llama_commit": server.commit,
        "gfx_targets": ",".join(server.gfx_targets) or None,
    }
