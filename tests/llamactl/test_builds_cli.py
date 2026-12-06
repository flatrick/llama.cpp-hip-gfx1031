"""Tests for `llamactl build/builds` and registered-build resolution."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from llamactl import builds_cli
from llamactl.cli_common import CliError, build_tools, find_artifact, registry_path
from llamactl.core.registry import Artifact, load_registry, save_registry

NATIVE = Artifact("rocm-native", "tag:b13100", "a" * 40, "b13100", "2026-12-06T10:00:00",
                  binary_path="")
IMAGE = Artifact("vulkan-image", "latest-tag", "b" * 40, "b13019", "2026-12-05T10:00:00",
                 image_tag="llama-cpp-vulkan:latest-tag")


def _registry(tmp_path: Path, with_tools: bool = True) -> list[Artifact]:
    out = tmp_path / "state" / "builds" / NATIVE.sha / "rocm-native"
    out.mkdir(parents=True)
    tools = ("llama-server", "llama-bench", "llama-fit-params") if with_tools else ("llama-server",)
    for t in tools:
        (out / t).write_text("")
    native = Artifact(**{**NATIVE.__dict__, "binary_path": str(out / "llama-server")})
    arts = [native, IMAGE]
    save_registry(registry_path(tmp_path), arts)
    return arts


@pytest.mark.parametrize("spec", ["b13100", "tag:b13100", "aaaaaaa"])
def test_find_artifact_by_tag_ref_or_sha(tmp_path: Path, spec: str) -> None:
    arts = _registry(tmp_path)
    assert find_artifact(arts, spec).target == "rocm-native"


def test_find_artifact_errors(tmp_path: Path) -> None:
    arts = _registry(tmp_path)
    with pytest.raises(CliError, match="no registered build"):
        find_artifact(arts, "b1")
    twin = Artifact(**{**IMAGE.__dict__, "target": "rocm-image",
                       "image_tag": "llama-cpp-gfx1031:latest-tag"})
    with pytest.raises(CliError, match="several builds"):
        find_artifact([IMAGE, twin], "b13019")


def test_build_tools_native_has_siblings(tmp_path: Path) -> None:
    _registry(tmp_path)
    bt = build_tools(tmp_path, "b13100")
    assert bt.mode == "native" and bt.server and bt.server.endswith("llama-server")
    assert bt.bench and bt.bench.endswith("llama-bench")
    assert bt.fit_params and bt.fit_params.endswith("llama-fit-params")


def test_build_tools_old_native_without_siblings(tmp_path: Path) -> None:
    _registry(tmp_path, with_tools=False)
    bt = build_tools(tmp_path, "b13100")
    assert bt.bench is None and bt.fit_params is None


def test_build_tools_image(tmp_path: Path) -> None:
    _registry(tmp_path)
    bt = build_tools(tmp_path, "latest-tag")
    assert bt.mode == "container" and bt.image == "llama-cpp-vulkan:latest-tag"
    assert bt.server is None and bt.bench is None


def test_normalize_ref() -> None:
    assert builds_cli.normalize_ref("b13100") == "tag:b13100"
    assert builds_cli.normalize_ref("branch:master") == "branch:master"
    assert builds_cli.normalize_ref("latest-tag") == "latest-tag"
    sha = "1579b02545274244eb159d204218d8dfab37baf0"
    assert builds_cli.normalize_ref(sha) == f"commit:{sha}"
    assert builds_cli.normalize_ref(sha.upper()) == f"commit:{sha}"
    assert builds_cli.normalize_ref(f"commit:{sha}") == f"commit:{sha}"


@pytest.mark.parametrize("ref", ["1579b02", "commit:1579b025452742"])
def test_normalize_ref_rejects_short_sha(ref: str) -> None:
    with pytest.raises(CliError, match="full 40-character SHA"):
        builds_cli.normalize_ref(ref)


def _ns(tmp_path: Path, **kw) -> argparse.Namespace:
    return argparse.Namespace(repo_root=tmp_path, **kw)


def test_builds_list(tmp_path: Path, capsys) -> None:
    _registry(tmp_path)
    assert builds_cli.run_builds_cmd(_ns(tmp_path, action="list", spec=None, yes=False)) == 0
    out = capsys.readouterr().out
    assert "rocm-native" in out and "b13100" in out and "llama-cpp-vulkan:latest-tag" in out


def test_builds_rm_needs_yes(tmp_path: Path, monkeypatch) -> None:
    _registry(tmp_path)
    removed: list[str] = []
    monkeypatch.setattr(builds_cli, "delete_artifact",
                        lambda a, state, reg: removed.append(a.sha))
    assert builds_cli.run_builds_cmd(_ns(tmp_path, action="rm", spec="b13100", yes=False)) == 1
    assert removed == []
    assert builds_cli.run_builds_cmd(_ns(tmp_path, action="rm", spec="b13100", yes=True)) == 0
    assert removed == [NATIVE.sha]


def test_build_cmd_streams_and_defaults_to_native(tmp_path: Path, monkeypatch, capsys) -> None:
    seen = {}

    def fake_run_build(req, root, state, sub, reg):
        seen["req"] = req
        yield "Resolving…"
        yield "✓ Registered"
    monkeypatch.setattr(builds_cli, "run_build", fake_run_build)
    assert builds_cli.run_build_cmd(_ns(tmp_path, ref="b13100", target=None,
                                        no_cache=False)) == 0
    assert seen["req"].ref == "tag:b13100" and seen["req"].target == "rocm-native"
    assert "--build b13100" in capsys.readouterr().out


def test_registry_roundtrip_untouched(tmp_path: Path) -> None:
    arts = _registry(tmp_path)
    assert load_registry(registry_path(tmp_path)) == arts
