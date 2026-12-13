from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from llamactl import cli_common
from llamactl.cli_common import CliError, ModelContext, local_model, model_files
from llamactl.core.config import GlobalConfig, ModelConfig
from llamactl.core.machine import GpuMem


def _ctx(fixed: dict) -> ModelContext:
    model = ModelConfig(id="m", name="M", fixed=fixed, settings={}, backends={}, presets={},
                        images={}, path=Path("/cfg/m.toml"))
    return ModelContext(Path("/repo"), GlobalConfig(), model, "rocm", {})


def _no_cache_lookup(*_a, **_k):
    raise AssertionError("resolve_gguf_path must not be called for a model path")


def test_local_path_model_skips_the_cache_lookup(monkeypatch) -> None:
    monkeypatch.setattr(cli_common, "resolve_gguf_path", _no_cache_lookup)
    read: list[Path] = []
    monkeypatch.setattr(cli_common, "model_facts", lambda p: read.append(p) or "facts")
    assert local_model(_ctx({"model": "/m/a.gguf"})) == "facts"
    assert read == [Path("/m/a.gguf")]


def test_hf_model_resolved_in_the_caches(monkeypatch) -> None:
    monkeypatch.setattr(cli_common, "resolve_gguf_path", lambda spec, g: Path(f"/c/{spec}.gguf"))
    monkeypatch.setattr(cli_common, "model_facts", lambda p: p)
    assert local_model(_ctx({"hf": "o/r:Q"})) == Path("/c/o/r:Q.gguf")


def test_hf_model_not_downloaded(monkeypatch) -> None:
    monkeypatch.setattr(cli_common, "resolve_gguf_path", lambda spec, g: None)
    with pytest.raises(CliError, match="o/r:Q is not downloaded"):
        local_model(_ctx({"hf": "o/r:Q"}))


def test_model_files_lists_main_file_and_shards_with_sizes(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli_common, "resolve_gguf_path", _no_cache_lookup)
    main, a, b = tmp_path / "a.gguf", tmp_path / "e1.gguf_file", tmp_path / "e2.gguf_file"
    for p, n in ((main, 10), (a, 3), (b, 5)):
        p.write_bytes(b"x" * n)
    files = model_files(_ctx({"model": str(main), "shard": f"{a},{b}"}))
    assert files == [{"path": str(main), "bytes": 10}, {"path": str(a), "bytes": 3},
                     {"path": str(b), "bytes": 5}]


def test_make_projector_passes_the_config_shards(monkeypatch) -> None:
    from types import SimpleNamespace
    proj = cli_common.make_projector(
        _ctx({"model": "/m/a.gguf", "shard": "/e/ple.gguf_file"}),
        SimpleNamespace(path=Path("/m/a.gguf")), binary="/x/llama-fit-params")  # type: ignore[arg-type]
    assert proj.model_args == ["-m", "/m/a.gguf", "--shard", "/e/ple.gguf_file"]


def _meminfo_root(tmp_path: Path) -> str:
    (tmp_path / "meminfo").write_text("MemTotal: 32768000 kB\nMemAvailable: 26214400 kB\n"
                                      "SwapTotal: 0 kB\n")
    return str(tmp_path)


def _budget_args(**kw) -> argparse.Namespace:
    return argparse.Namespace(**{"reserve": None, "budget": None, "ram_budget": None, **kw})


def test_live_host_budget_from_meminfo(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli_common, "read_gpu_mem", lambda: GpuMem(1.0, 12.0, 0.0))
    b = cli_common.live_budget(_budget_args(), GlobalConfig(), proc_root=_meminfo_root(tmp_path))
    assert b.host_gib == pytest.approx(21.0) and not b.host_fixed
    assert "budget 21.00 GiB resident" in b.describe_host()


def test_fixed_host_budget(monkeypatch, tmp_path) -> None:
    """Scenario: Fixed host budget."""
    monkeypatch.setattr(cli_common, "read_gpu_mem", lambda: GpuMem(1.0, 12.0, 0.0))
    b = cli_common.live_budget(_budget_args(ram_budget=12), GlobalConfig(),
                               proc_root=_meminfo_root(tmp_path))
    assert b.host_gib == 12.0 and b.host_fixed
    assert b.describe_host() == "RAM budget 12.00 GiB (fixed)"


def test_host_budget_unknown_without_meminfo(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cli_common, "read_gpu_mem", lambda: GpuMem(1.0, 12.0, 0.0))
    b = cli_common.live_budget(_budget_args(), GlobalConfig(), proc_root=str(tmp_path / "x"))
    assert b.host_gib is None and "unknown" in b.describe_host()
