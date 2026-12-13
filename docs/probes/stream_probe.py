"""Probe: how much of a model llama-server keeps in RAM and how much it streams
from storage, per load mode.

One launch of a model config (with --set overrides), then:
  load   → until /props answers
  short  → short prompt, generate --gen tokens (greedy)
  long   → --prompt-tokens of book filler, generate 64 tokens
  short2 → the short request again (warm)

llama-server runs in its own cgroup (`systemd-run --user --scope`, unit
`stream-probe-<label>-<pid>`), with `MemoryMax=--mem-cap` (default: no cap) and no
swap. The cgroup charges the page cache the server faults in, so its accounting
is the model's real memory use: per sample (0.5 s) memory.current, anon, file,
shmem, file_mapped (memory.stat); per run memory.peak and memory.events (max/oom
hits). Process RSS is recorded as well but is not the measure: RssFile counts
every mapped page, including pages charged to other cgroups.

Per phase it records deltas of the server's major page faults and bytes read
from storage (/proc/<pid>/stat, /proc/<pid>/io), the cgroup's
workingset_refault_file (file pages read again after eviction), system-wide
disk reads (/proc/diskstats) and PSI memory/io stall time. The page cache share
of each model file is read with fincore before and after.

--cold drops the model files from the page cache first (posix_fadvise
DONTNEED; clean pages only, no root needed). A watchdog stops the server when
MemAvailable falls below --min-avail-gib.

Usage (repo root):
  python docs/probes/stream_probe.py qwen4-35b-a3b-dld --label mmap-cap8g-cold --cold \\
      --mem-cap 8G --set load_mode=mmap --set n_cpu_moe=35
Saves results/<model>/<UTC>-probe-stream-<label>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from llamactl.cli_common import (  # noqa: E402
    load_filler, load_model_context, model_files,
)
from llamactl.core import results  # noqa: E402
from llamactl.core.lifecycle import native_rocm_env  # noqa: E402
from llamactl.core.mapper import build_server_argv  # noqa: E402
from llamactl.core.monitor import read_vram_snapshot  # noqa: E402
from llamactl.core.serverapi import http_json, parse_timings, text_prefix  # noqa: E402

GIB = 1024 ** 3


# ── readers ───────────────────────────────────────────────────────────────────

def _kv_file(path: str) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path(path).read_text().splitlines():
            k, _, v = line.partition(":")
            parts = v.split()
            if parts and parts[0].isdigit():
                out[k.strip()] = int(parts[0])
    except OSError:
        pass
    return out


def proc_counters(pid: int) -> dict[str, int]:
    """Major faults and storage bytes of the whole process (all threads)."""
    out: dict[str, int] = {}
    try:
        rest = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        out["majflt"] = int(rest[9])
        out["minflt"] = int(rest[7])
    except (OSError, IndexError, ValueError):
        pass
    io = _kv_file(f"/proc/{pid}/io")
    out["read_bytes"] = io.get("read_bytes", 0)
    out["rchar"] = io.get("rchar", 0)
    return out


def proc_mem(pid: int) -> dict[str, int]:
    """KiB: VmRSS, RssAnon, RssFile, RssShmem, VmSwap."""
    st = _kv_file(f"/proc/{pid}/status")
    return {k: st.get(k, 0) for k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap")}


def meminfo() -> dict[str, int]:
    m = _kv_file("/proc/meminfo")
    return {k: m.get(k, 0) for k in ("MemTotal", "MemAvailable", "Cached", "SwapTotal",
                                     "SwapFree")}


def disk_read_bytes(dev: str) -> int:
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if len(f) > 5 and f[2] == dev:
            return int(f[5]) * 512
    return 0


def psi_total_us(kind: str) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path(f"/proc/pressure/{kind}").read_text().splitlines():
            parts = line.split()
            out[parts[0]] = int(parts[-1].split("=")[1])
    except (OSError, IndexError, ValueError):
        pass
    return out


STAT_KEYS = ("anon", "file", "shmem", "file_mapped", "active_file", "inactive_file",
             "workingset_refault_file", "pgmajfault")


def cgroup_dir(pid: int) -> Path | None:
    try:
        rel = Path(f"/proc/{pid}/cgroup").read_text().strip().split("::", 1)[1]
    except (OSError, IndexError):
        return None
    return Path("/sys/fs/cgroup" + rel)


def _read_int(path: Path) -> int | None:
    try:
        v = path.read_text().strip()
    except OSError:
        return None
    return int(v) if v.isdigit() else None


def cgroup_mem(cg: Path | None) -> dict[str, int | None]:
    """Bytes: memory.current plus the memory.stat keys in STAT_KEYS."""
    if cg is None:
        return {}
    stat: dict[str, int] = {}
    try:
        for line in (cg / "memory.stat").read_text().splitlines():
            k, _, v = line.partition(" ")
            if k in STAT_KEYS:
                stat[k] = int(v)
    except OSError:
        pass
    return {"cg_current": _read_int(cg / "memory.current"),
            **{f"cg_{k}": stat.get(k) for k in STAT_KEYS}}


def cgroup_events(cg: Path | None) -> dict[str, int]:
    if cg is None:
        return {}
    try:
        return {k: int(v) for k, v in (line.split() for line in
                                       (cg / "memory.events").read_text().splitlines())}
    except (OSError, ValueError):
        return {}


def fincore(paths: list[str]) -> dict[str, dict[str, int]]:
    if not shutil.which("fincore"):
        return {}
    r = subprocess.run(["fincore", "--bytes", "--json", *paths], capture_output=True, text=True)
    try:
        return {e["file"]: {"cached": int(e["res"]), "size": int(e["size"])}
                for e in json.loads(r.stdout)["fincore"]}
    except (ValueError, KeyError):
        return {}


def drop_cache(paths: list[str]) -> None:
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def block_device(path: str) -> str:
    """Kernel name of the whole disk holding path (e.g. nvme0n1)."""
    st = os.stat(path)
    sys_dev = Path(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}").resolve()
    # partition → parent disk; device-mapper → its slave disk
    if (sys_dev / "partition").exists():
        return sys_dev.parent.name
    slaves = list((sys_dev / "slaves").glob("*")) if (sys_dev / "slaves").exists() else []
    if slaves:
        s = slaves[0].resolve()
        return s.parent.name if (s / "partition").exists() else s.name
    return sys_dev.name


# ── sampler ───────────────────────────────────────────────────────────────────

class Sampler(threading.Thread):
    def __init__(self, pid: int, cg: Path | None, min_avail_kib: int,
                 interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.pid, self.cg, self.min_avail_kib, self.interval = pid, cg, min_avail_kib, interval
        self.samples: list[dict[str, Any]] = []
        self.stop_evt = threading.Event()
        self.watchdog_fired = False
        self.phase = "load"
        self.t0 = time.monotonic()

    def run(self) -> None:
        while not self.stop_evt.is_set():
            mi = meminfo()
            vram = read_vram_snapshot(str(self.pid))
            s = {"t": round(time.monotonic() - self.t0, 2), "phase": self.phase,
                 **proc_mem(self.pid), **proc_counters(self.pid), **cgroup_mem(self.cg),
                 "MemAvailable": mi["MemAvailable"], "SwapFree": mi["SwapFree"],
                 "vram_kib": vram.by_field.get("drm-memory-vram") if vram else None,
                 "gtt_kib": vram.by_field.get("drm-memory-gtt") if vram else None}
            self.samples.append(s)
            if mi["MemAvailable"] < self.min_avail_kib and not self.watchdog_fired:
                self.watchdog_fired = True
                os.kill(self.pid, signal.SIGTERM)
            self.stop_evt.wait(self.interval)


# ── phases ────────────────────────────────────────────────────────────────────

class Phases:
    def __init__(self, pid: int, cg: Path | None, dev: str) -> None:
        self.pid, self.cg, self.dev = pid, cg, dev
        self.rows: list[dict[str, Any]] = []
        self._mark()

    def _snap(self) -> dict[str, Any]:
        return {"proc": proc_counters(self.pid), "disk": disk_read_bytes(self.dev),
                "cg": cgroup_mem(self.cg),
                "psi_mem": psi_total_us("memory"), "psi_io": psi_total_us("io"),
                "t": time.monotonic()}

    def _mark(self) -> None:
        self.start = self._snap()

    def end(self, name: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        a, b = self.start, self._snap()
        row = {
            "phase": name,
            "seconds": round(b["t"] - a["t"], 2),
            "majflt": b["proc"].get("majflt", 0) - a["proc"].get("majflt", 0),
            "proc_read_bytes": b["proc"].get("read_bytes", 0) - a["proc"].get("read_bytes", 0),
            "disk_read_bytes": b["disk"] - a["disk"],
            "cg_refault_file_pages": (b["cg"].get("cg_workingset_refault_file") or 0)
            - (a["cg"].get("cg_workingset_refault_file") or 0),
            "psi_mem_some_us": b["psi_mem"].get("some", 0) - a["psi_mem"].get("some", 0),
            "psi_io_some_us": b["psi_io"].get("some", 0) - a["psi_io"].get("some", 0),
            **(extra or {}),
        }
        self.rows.append(row)
        self._mark()
        return row


def complete(port: int, prompt: str, n_predict: int) -> dict[str, Any]:
    resp = http_json(f"http://127.0.0.1:{port}/completion",
                     {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
                      "cache_prompt": False}, timeout=1800)
    t = parse_timings(resp)
    return {"prompt_n": t.prompt_n if t else None,
            "pp_tps": t.prompt_per_second if t else None,
            "predicted_n": t.predicted_n if t else None,
            "tg_tps": t.predicted_per_second if t else None,
            "draft": t.draft if t else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--label", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--preset")
    ap.add_argument("--cold", action="store_true", help="drop model files from page cache first")
    ap.add_argument("--mem-cap", default="infinity", metavar="SIZE",
                    help="MemoryMax of the server's cgroup, e.g. 8G (default: infinity)")
    ap.add_argument("--prompt-tokens", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--min-avail-gib", type=float, default=1.5)
    ap.add_argument("--load-timeout", type=float, default=900)
    ap.add_argument("--binary", default=shutil.which("llama-server") or "llama-server")
    args = ap.parse_args()

    ns = argparse.Namespace(model=args.model, backend=None, preset=args.preset, set=args.set)
    ctx = load_model_context(ns, REPO)
    files = model_files(ctx)
    paths = [f["path"] for f in files if f["path"]]
    dev = block_device(paths[0])

    if args.cold:
        drop_cache(paths)
    cache_before = fincore(paths)
    mem_before = meminfo()

    argv = [args.binary, *build_server_argv(ctx.model.fixed, ctx.settings, "127.0.0.1",
                                            args.port)]
    unit = f"stream-probe-{args.label}-{os.getpid()}"
    scope = ["systemd-run", "--user", "--scope", "-q", "--unit", unit,
             "-p", f"MemoryMax={args.mem_cap}", "-p", "MemorySwapMax=0"]
    log = Path("/tmp") / f"stream-probe-{args.model}-{args.label}.log"
    env = {**os.environ, **native_rocm_env(args.binary)}
    print("launch:", " ".join(argv), f"\nlog: {log}", flush=True)
    with log.open("w") as lf:
        proc = subprocess.Popen([*scope, *argv], stdout=lf, stderr=subprocess.STDOUT, env=env)
    # systemd-run --scope execs the command in place: same pid, moved into the unit
    cg: Path | None = None
    for _ in range(100):
        cg = cgroup_dir(proc.pid)
        if cg is not None and cg.name == f"{unit}.scope":
            break
        time.sleep(0.05)
    if cg is None or cg.name != f"{unit}.scope":
        proc.kill()
        raise SystemExit(f"server pid {proc.pid} is not in {unit}.scope (cgroup {cg})")
    cap = (cg / "memory.max").read_text().strip()
    print(f"cgroup: {cg} (memory.max {cap})", flush=True)
    sampler = Sampler(proc.pid, cg, int(args.min_avail_gib * 1024 * 1024))
    phases = Phases(proc.pid, cg, dev)
    sampler.start()
    outcome = "ok"
    try:
        deadline = time.monotonic() + args.load_timeout
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode} during load")
            try:
                http_json(f"http://127.0.0.1:{args.port}/props", None, timeout=2)
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise RuntimeError("load timeout")
                time.sleep(0.5)
        print(json.dumps(phases.end("load")), flush=True)

        filler = load_filler(REPO, "books")
        http = lambda url, payload, timeout: http_json(url, payload, timeout)  # noqa: E731
        long_prompt = text_prefix(http, args.port, filler.text, args.prompt_tokens)
        short_prompt = "Write a short story about a lighthouse keeper who finds a map."
        phases._mark()
        for name, prompt, n in (("short", short_prompt, args.gen),
                                ("long", long_prompt, 64),
                                ("short2", short_prompt, args.gen)):
            sampler.phase = name
            r = complete(args.port, prompt, n)
            print(json.dumps(phases.end(name, r)), flush=True)
    except Exception as exc:  # record what happened, keep the samples
        outcome = f"error: {exc}"
        print(outcome, file=sys.stderr)
    finally:
        sampler.phase = "stop"
        # read before stopping: systemd removes the scope when the server exits
        cg_peak = _read_int(cg / "memory.peak")
        cg_events = cgroup_events(cg)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
        sampler.stop_evt.set()
        sampler.join()
    if sampler.watchdog_fired:
        outcome = f"watchdog: MemAvailable < {args.min_avail_gib} GiB, server stopped"

    def peak(key: str) -> int | None:
        vals = [s[key] for s in sampler.samples if s.get(key) is not None]
        return max(vals) if vals else None

    def low(key: str) -> int | None:
        vals = [s[key] for s in sampler.samples if s.get(key) is not None]
        return min(vals) if vals else None

    summary = {k: peak(k) for k in ("VmRSS", "RssAnon", "RssFile", "VmSwap", "vram_kib",
                                    "gtt_kib")}
    summary["MemAvailable_min"] = low("MemAvailable")
    cg_summary = {"memory_max": cap, "memory_peak": cg_peak, "events": cg_events,
                  **{f"{k}_max": peak(k) for k in ("cg_current", "cg_anon", "cg_file",
                                                   "cg_shmem", "cg_file_mapped")}}
    payload = {
        "label": args.label, "cold": args.cold, "mem_cap": args.mem_cap, "outcome": outcome,
        "argv": argv, "scope": scope, "cgroup": cg_summary,
        "settings": ctx.settings, "device": dev, "log": str(log),
        "prompt_tokens": args.prompt_tokens, "gen": args.gen,
        "meminfo_before": mem_before, "page_cache_before": cache_before,
        "page_cache_after": fincore(paths), "peaks_kib": summary,
        "phases": phases.rows, "samples": sampler.samples,
    }
    path = results.save(REPO / "results", ctx.model.id, f"probe-stream-{args.label}", payload,
                        model_files=files)
    print(json.dumps({"outcome": outcome, "peaks_kib": summary, "cgroup": cg_summary}, indent=1))
    print(f"saved {path.relative_to(REPO)}")
    return 0 if outcome == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
