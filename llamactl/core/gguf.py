"""GGUF helpers: find a model's local file and read the facts the finder needs.

Memory *projection* is not done here any more: llama.cpp's own
`llama-fit-params` does it (llamactl/core/project.py). This module only

- resolves an `org/repo:QUANT` spec to the local .gguf llama.cpp would load
  (local-only, never guesses across models), and
- reads header metadata: architecture, layer count, trained context, MoE
  expert counts, MTP (nextn) layers, hybrid attention interval.
"""
from __future__ import annotations

import glob
import logging
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llamactl.core.config import GlobalConfig

_log = logging.getLogger(__name__)
_SAFE_SPEC_PART = re.compile(r"^[A-Za-z0-9._-]+$")
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

# ── header reader ─────────────────────────────────────────────────────────────

GGUF_MAGIC = b"GGUF"
_UINT8, _INT8, _UINT16, _INT16 = 0, 1, 2, 3
_UINT32, _INT32, _FLOAT32, _BOOL = 4, 5, 6, 7
_STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = 8, 9, 10, 11, 12
_SCALAR = {
    _UINT8: "<B", _INT8: "<b", _UINT16: "<H", _INT16: "<h", _UINT32: "<I",
    _INT32: "<i", _FLOAT32: "<f", _UINT64: "<Q", _INT64: "<q", _FLOAT64: "<d",
}


def _read_string(f: Any) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8", errors="replace")


def _read_value(f: Any, vtype: int) -> Any:
    if vtype in _SCALAR:
        fmt = _SCALAR[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == _BOOL:
        return struct.unpack("<B", f.read(1))[0] != 0
    if vtype == _STRING:
        return _read_string(f)
    if vtype == _ARRAY:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        return [_read_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """All metadata key → value from a GGUF header."""
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        struct.unpack("<I", f.read(4))            # version
        struct.unpack("<Q", f.read(8))            # tensor count
        kv_count = struct.unpack("<Q", f.read(8))[0]
        meta: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            meta[key] = _read_value(f, vtype)
    return meta


# ── model facts ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelFacts:
    path: Path
    arch: str
    name: str
    block_count: int          # includes nextn (MTP) layers
    ctx_train: int
    expert_count: int         # 0 for dense models
    expert_used: int
    nextn_layers: int         # MTP heads
    full_attention_interval: int  # >0 for hybrid (SSM + attention) models
    size_bytes: int           # sum over all shards

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0


def _int(meta: dict[str, Any], key: str) -> int:
    v = meta.get(key)
    return v if isinstance(v, int) and not isinstance(v, bool) else 0


def shard_paths(path: Path) -> list[Path]:
    """All shards of a split GGUF (or just `path`)."""
    m = _SHARD_RE.search(path.name)
    if not m:
        return [path]
    total = int(m.group(2))
    stem = path.name[: m.start()]
    return [path.with_name(f"{stem}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]


def model_facts(path: Path) -> ModelFacts:
    meta = read_gguf_metadata(path)
    arch = str(meta.get("general.architecture", "llm"))
    size = sum(p.stat().st_size for p in shard_paths(path) if p.exists())
    return ModelFacts(
        path=path,
        arch=arch,
        name=str(meta.get("general.name", path.stem)),
        block_count=_int(meta, f"{arch}.block_count"),
        ctx_train=_int(meta, f"{arch}.context_length"),
        expert_count=_int(meta, f"{arch}.expert_count"),
        expert_used=_int(meta, f"{arch}.expert_used_count"),
        nextn_layers=_int(meta, f"{arch}.nextn_predict_layers"),
        full_attention_interval=_int(meta, f"{arch}.full_attention_interval"),
        size_bytes=size,
    )


# ── local path resolution ─────────────────────────────────────────────────────

def _pick(matches: list[str]) -> str | None:
    """Drop projector files; for split models return the first shard.

    llama.cpp must be pointed at shard 00001; the last shard (what a plain
    lexicographic pick returns) fails to load.
    """
    files = [m for m in matches if not Path(m).name.lower().startswith("mmproj")]
    if not files:
        return None
    firsts = [m for m in files if "-00001-of-" in Path(m).name]
    pool = firsts or files
    return sorted(pool)[-1]


def resolve_gguf_path(hf_spec: str, global_cfg: GlobalConfig) -> Path | None:
    """Resolve an `org/repo:QUANT` -hf spec to a local .gguf path, or None.

    Order: llama.cpp -hf cache (flattened names, repo + quant) → HF hub
    snapshot layout (repo-specific) → repo-less quant match only if unique.
    Local-only; never raises. In a shared cache several models share a quant
    (e.g. UD-Q5_K_XL), so a greedy repo-less match could pick a different,
    much larger model — hence the uniqueness rule.
    """
    repo_part, _, quant = hf_spec.partition(":")
    if not quant or "/" not in repo_part:
        return None
    org, repo = repo_part.split("/", 1)
    # Reject path traversal and glob metacharacters before building patterns.
    if not all(_SAFE_SPEC_PART.match(part) for part in (org, repo, quant)):
        _log.warning("gguf: rejecting unsafe hf spec %r", hf_spec)
        return None

    llama_cache = global_cfg.llama_cache
    hit = _pick(glob.glob(str(llama_cache / f"*{repo}*{quant}*.gguf")))
    if hit:
        return Path(hit)

    hf_cache = global_cfg.hf_cache
    hub = hf_cache / "hub" if (hf_cache / "hub").is_dir() else hf_cache
    snap = hub / f"models--{org}--{repo}" / "snapshots" / "*"
    hit = _pick(glob.glob(str(snap / f"*{quant}*.gguf"))
                + glob.glob(str(snap / quant / "*.gguf")))  # repos with a per-quant subdir
    if hit:
        return Path(hit)

    loose = [m for m in glob.glob(str(llama_cache / f"*{quant}*.gguf"))
             if not Path(m).name.lower().startswith("mmproj")]
    firsts = [m for m in loose if not _SHARD_RE.search(m) or "-00001-of-" in m]
    if len(firsts) == 1:
        return Path(firsts[0])
    if len(firsts) > 1:
        _log.warning("gguf: %r matches %d models sharing quant %r; refusing to guess",
                     hf_spec, len(firsts), quant)
    return None
