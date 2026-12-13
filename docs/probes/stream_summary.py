"""Summarise stream_probe.py results: median [min–max] per condition.

Reads results/<model>/*-probe-stream-<label>-r<N>.json, keeps the newest file
per label (a re-run replaces an earlier one), groups the repeats r1, r2, ... of
each condition and prints a Markdown table.

Usage (repo root):
  python docs/probes/stream_summary.py qwen4-35b-a3b-dld
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[2]
GIB = 1024 ** 3
_LABEL = re.compile(r"^(?P<cond>.+)-r(?P<rep>\d+)$")


def _phase(doc: dict[str, Any], name: str) -> dict[str, Any]:
    return next((p for p in doc.get("phases", []) if p["phase"] == name), {})


def _gib(v: Any) -> float | None:
    return v / GIB if isinstance(v, (int, float)) else None


METRICS: list[tuple[str, Callable[[dict[str, Any]], float | None], str]] = [
    ("load s", lambda d: _phase(d, "load").get("seconds"), "{:.1f}"),
    ("load read GB", lambda d: (_phase(d, "load").get("proc_read_bytes") or 0) / 1e9, "{:.1f}"),
    ("tg short t/s", lambda d: _phase(d, "short").get("tg_tps"), "{:.1f}"),
    ("tg short2 t/s", lambda d: _phase(d, "short2").get("tg_tps"), "{:.1f}"),
    ("pp 8k t/s", lambda d: _phase(d, "long").get("pp_tps"), "{:.0f}"),
    ("tg long t/s", lambda d: _phase(d, "long").get("tg_tps"), "{:.1f}"),
    ("read short GB", lambda d: (_phase(d, "short").get("proc_read_bytes") or 0) / 1e9, "{:.1f}"),
    ("read long GB", lambda d: (_phase(d, "long").get("proc_read_bytes") or 0) / 1e9, "{:.1f}"),
    ("cgroup peak GiB", lambda d: _gib(d.get("cgroup", {}).get("memory_peak")), "{:.1f}"),
    ("cg anon+shmem GiB", lambda d: _gib((d.get("cgroup", {}).get("cg_anon_max") or 0)
                                         + (d.get("cgroup", {}).get("cg_shmem_max") or 0)),
     "{:.1f}"),
    ("cg file GiB", lambda d: _gib(d.get("cgroup", {}).get("cg_file_max")), "{:.1f}"),
    ("MemAvail min GiB", lambda d: (d.get("peaks_kib", {}).get("MemAvailable_min") or 0)
     / 1024 ** 2, "{:.1f}"),
    ("VRAM GiB", lambda d: (d.get("peaks_kib", {}).get("vram_kib") or 0) / 1024 ** 2, "{:.2f}"),
]


def load(model: str) -> dict[str, list[dict[str, Any]]]:
    newest: dict[str, tuple[Path, dict[str, Any]]] = {}
    for p in sorted((REPO / "results" / model).glob("*-probe-stream-*.json")):
        doc = json.loads(p.read_text())
        label = doc.get("label", "")
        if _LABEL.match(label):
            newest[label] = (p, doc)  # sorted by UTC name: later wins
    groups: dict[str, list[dict[str, Any]]] = {}
    for label, (p, doc) in sorted(newest.items()):
        m = _LABEL.match(label)
        assert m
        doc["_path"] = str(p.relative_to(REPO))
        groups.setdefault(m["cond"], []).append(doc)
    return groups


def cell(vals: list[float], fmt: str) -> str:
    if not vals:
        return "–"
    med = fmt.format(statistics.median(vals))
    return med if len(vals) == 1 else f"{med} [{fmt.format(min(vals))}–{fmt.format(max(vals))}]"


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen4-35b-a3b-dld"
    groups = load(model)
    conds = list(groups)
    print("| metric | " + " | ".join(f"{c} (n={len(groups[c])})" for c in conds) + " |")
    print("|---|" + "---|" * len(conds))
    for name, fn, fmt in METRICS:
        row = []
        for c in conds:
            vals = [v for v in (fn(d) for d in groups[c] if d.get("outcome") == "ok")
                    if isinstance(v, (int, float))]
            row.append(cell(vals, fmt))
        print(f"| {name} | " + " | ".join(row) + " |")
    bad = [(d["label"], d["outcome"]) for c in conds for d in groups[c] if d.get("outcome") != "ok"]
    for label, outcome in bad:
        print(f"\n{label}: {outcome} (left out of the table)")
    print("\nfiles:")
    for c in conds:
        for d in groups[c]:
            print(f"  {d['_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
