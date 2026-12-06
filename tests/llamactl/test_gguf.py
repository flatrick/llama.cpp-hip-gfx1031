"""Tests for llamactl.core.gguf — local model resolution and header facts."""
from __future__ import annotations

import struct
from pathlib import Path

import pytest

from llamactl.core.config import GlobalConfig
from llamactl.core.gguf import model_facts, read_gguf_metadata, resolve_gguf_path, shard_paths


def _cfg(tmp_path: Path) -> GlobalConfig:
    return GlobalConfig(llama_cache=tmp_path / "llama", hf_cache=tmp_path / "hf")


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"GGUF")
    return p


# ── safety: never interpolate untrusted spec parts into globs ─────────────────

@pytest.mark.parametrize("spec", [
    "../../etc/passwd:Q5_K_M", "org/repo:../../../q", "org/re*po:Q5_K_M",
])
def test_rejects_unsafe_spec(spec: str, tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.llama_cache.mkdir(parents=True)
    assert resolve_gguf_path(spec, cfg) is None


def test_glob_metachar_does_not_match_planted_file(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.llama_cache / "xx_reXXpo_Q5_K_M.gguf")
    assert resolve_gguf_path("org/re*po:Q5_K_M", cfg) is None


@pytest.mark.parametrize("spec", ["no-colon-here", "unsloth/Qwen3.5-9B-GGUF:"])
def test_malformed_or_empty_quant(spec: str, tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.llama_cache / "some_other_model-Q4_K_M.gguf")
    assert resolve_gguf_path(spec, cfg) is None


# ── resolution order ──────────────────────────────────────────────────────────

def test_llama_cache_flattened_name(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    t = _touch(cfg.llama_cache / "unsloth_Qwen3.5-9B-GGUF_Qwen3.5-9B-UD-Q5_K_XL.gguf")
    assert resolve_gguf_path("unsloth/Qwen3.5-9B-GGUF:UD-Q5_K_XL", cfg) == t


@pytest.mark.parametrize("hub", [False, True])
def test_hf_hub_layout_with_and_without_hub_dir(tmp_path: Path, hub: bool) -> None:
    cfg = _cfg(tmp_path)
    root = cfg.hf_cache / "hub" if hub else cfg.hf_cache
    t = _touch(root / "models--unsloth--Qwen3.5-9B-GGUF" / "snapshots" / "abc"
               / "Qwen3.5-9B-UD-Q5_K_XL.gguf")
    assert resolve_gguf_path("unsloth/Qwen3.5-9B-GGUF:UD-Q5_K_XL", cfg) == t


def test_absent_returns_none(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.llama_cache.mkdir(parents=True)
    assert resolve_gguf_path("unsloth/Qwen3.5-9B-GGUF:UD-Q5_K_XL", cfg) is None


def test_unique_repo_less_quant_fallback(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    t = _touch(cfg.llama_cache / "UD-Q5_K_XL.gguf")
    assert resolve_gguf_path("unsloth/Qwen3.5-9B-GGUF:UD-Q5_K_XL", cfg) == t


def test_ambiguous_repo_less_quant_returns_none(tmp_path: Path) -> None:
    # The bug behind a 12x-wrong estimate: a shared quant matched another model.
    cfg = _cfg(tmp_path)
    _touch(cfg.llama_cache / "unsloth_Qwen3.5-4B-GGUF_Qwen3.5-4B-UD-Q5_K_XL.gguf")
    _touch(cfg.llama_cache / "unsloth_Qwen3.6-35B-A3B-GGUF_Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf")
    assert resolve_gguf_path("unsloth/Qwen3.5-0.8B-GGUF:UD-Q5_K_XL", cfg) is None


def test_hub_repo_match_beats_repo_less_quant(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.llama_cache / "unsloth_Qwen3.6-35B-A3B-GGUF_Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf")
    t = _touch(cfg.hf_cache / "models--unsloth--Qwen3.5-0.8B-GGUF" / "snapshots" / "abc"
               / "Qwen3.5-0.8B-UD-Q5_K_XL.gguf")
    assert resolve_gguf_path("unsloth/Qwen3.5-0.8B-GGUF:UD-Q5_K_XL", cfg) == t


# ── shards and projector files ────────────────────────────────────────────────

def test_split_model_resolves_to_first_shard(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    snap = cfg.hf_cache / "models--unsloth--Big-GGUF" / "snapshots" / "abc" / "UD-Q5_K_XL"
    first = _touch(snap / "Big-UD-Q5_K_XL-00001-of-00003.gguf")
    _touch(snap / "Big-UD-Q5_K_XL-00002-of-00003.gguf")
    _touch(snap / "Big-UD-Q5_K_XL-00003-of-00003.gguf")
    assert resolve_gguf_path("unsloth/Big-GGUF:UD-Q5_K_XL", cfg) == first


def test_mmproj_is_never_picked(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    snap = cfg.hf_cache / "models--org--Vis-GGUF" / "snapshots" / "abc"
    _touch(snap / "mmproj-Vis-Q8_0.gguf")
    t = _touch(snap / "Vis-Q8_0.gguf")
    assert resolve_gguf_path("org/Vis-GGUF:Q8_0", cfg) == t


def test_shard_paths() -> None:
    p = Path("/m/Big-Q4-00002-of-00003.gguf")
    assert [x.name for x in shard_paths(p)] == [
        "Big-Q4-00001-of-00003.gguf", "Big-Q4-00002-of-00003.gguf", "Big-Q4-00003-of-00003.gguf"]
    assert shard_paths(Path("/m/one.gguf")) == [Path("/m/one.gguf")]


# ── header facts ──────────────────────────────────────────────────────────────

def _kv_str(key: str, val: str) -> bytes:
    k, v = key.encode(), val.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v


def _kv_u32(key: str, val: int) -> bytes:
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", 4) + struct.pack("<I", val)


def _write_gguf(path: Path, kvs: list[bytes]) -> Path:
    path.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
                     + struct.pack("<Q", len(kvs)) + b"".join(kvs))
    return path


def test_model_facts_moe(tmp_path: Path) -> None:
    p = _write_gguf(tmp_path / "m.gguf", [
        _kv_str("general.architecture", "qwen35moe"),
        _kv_str("general.name", "Qwen3.6-35B-A3B"),
        _kv_u32("qwen35moe.block_count", 41),
        _kv_u32("qwen35moe.context_length", 262144),
        _kv_u32("qwen35moe.expert_count", 256),
        _kv_u32("qwen35moe.expert_used_count", 8),
        _kv_u32("qwen35moe.nextn_predict_layers", 1),
        _kv_u32("qwen35moe.full_attention_interval", 4),
    ])
    f = model_facts(p)
    assert f.is_moe and f.block_count == 41 and f.ctx_train == 262144
    assert (f.expert_count, f.expert_used, f.nextn_layers) == (256, 8, 1)
    assert f.full_attention_interval == 4 and f.name == "Qwen3.6-35B-A3B"
    assert f.size_bytes == p.stat().st_size


def test_model_facts_dense_defaults(tmp_path: Path) -> None:
    p = _write_gguf(tmp_path / "d.gguf", [_kv_str("general.architecture", "llama"),
                                          _kv_u32("llama.block_count", 32)])
    f = model_facts(p)
    assert not f.is_moe and f.expert_count == 0 and f.ctx_train == 0


def test_read_rejects_non_gguf(tmp_path: Path) -> None:
    (tmp_path / "x.gguf").write_bytes(b"NOPE")
    with pytest.raises(ValueError):
        read_gguf_metadata(tmp_path / "x.gguf")
