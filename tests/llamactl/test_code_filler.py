"""Tests for the code filler in llamactl.core.filler — fake files and fetcher, no network."""
from __future__ import annotations

from pathlib import Path

import pytest

from llamactl.core import filler as fl

FILES = {
    "a.py": "import os\n\ndef first(x):\n    y = x + 1\n    return y\n",
    "b.c": "#include <stdio.h>\r\nstatic int second(int v){\r\n  int w = v;\r\n  return w;\r\n}\r\n",
}


def _src(name: str, language: str, edit: str, content: str | None = None) -> fl.CodeSource:
    body = fl.normalize_code(FILES[name] if content is None else content)
    return fl.CodeSource(name=name, language=language, licence="MIT", repo=f"org/{name}",
                         ref="v1", path=f"src/{name}", url=f"https://example.invalid/{name}",
                         sha256=fl.sha256_text(body), edit=edit)


def _sources() -> list[fl.CodeSource]:
    return [_src("a.py", "python", "def first(x):"),
            _src("b.c", "c", "static int second(int v){")]


class Fetcher:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if self.fail:
            raise OSError("network is unreachable")
        return FILES[url.rsplit("/", 1)[1]].encode()


# ── manifest ──────────────────────────────────────────────────────────────────

def test_manifest_lists_eight_pinned_sources_interleaved() -> None:
    srcs = fl.load_code_manifest()
    assert [s.language for s in srcs] == ["python", "c", "typescript", "cpp",
                                          "python", "c", "cpp", "python"]
    for s in srcs:
        assert s.url == f"https://raw.githubusercontent.com/{s.repo}/{s.ref}/{s.path}"
        assert len(s.sha256) == 64 and s.edit and s.licence
        assert s.language in fl.COMMENT_PREFIX


# ── building ──────────────────────────────────────────────────────────────────

def test_missing_source_is_downloaded_saved_and_logged(tmp_path: Path) -> None:
    cache = tmp_path / "code-filler"
    (cache).mkdir()
    (cache / "a.py").write_text(FILES["a.py"])
    fetch, logs = Fetcher(), []
    f = fl.load_code_filler(cache, _sources(), fetcher=fetch, log=logs.append)
    assert fetch.urls == ["https://example.invalid/b.c"]
    assert (cache / "b.c").read_bytes() == FILES["b.c"].encode()
    assert f.fetched == ("b.c",) and f.mismatches == ()
    assert any("fetching code source b.c" in s and "example.invalid/b.c" in s for s in logs)


def test_filler_joins_parts_with_headers_and_lf(tmp_path: Path) -> None:
    f = fl.load_code_filler(tmp_path, _sources(), fetcher=Fetcher(), log=lambda s: None)
    assert f.text.startswith("# org/a.py@v1: src/a.py\nimport os\n")
    assert "\n\n// org/b.c@v1: src/b.c\n#include <stdio.h>\n" in f.text
    assert "\r" not in f.text and f.kind == "code"
    assert f.text == "".join(p.text for p in f.parts)
    assert f.sha256 == fl.sha256_text(f.text)
    for p in f.parts:
        assert f.text[p.start:p.start + len(p.text)] == p.text
        assert f.text[p.edit_offset:].startswith(p.edit)
    assert [(a.source, a.language) for a in f.anchors] == [("a.py", "python"), ("b.c", "c")]


def test_offline_without_cache_names_missing_url(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text(FILES["a.py"])
    with pytest.raises(fl.FillerError) as exc:
        fl.load_code_filler(tmp_path, _sources(), fetcher=Fetcher(fail=True), log=lambda s: None)
    msg = str(exc.value)
    assert "https://example.invalid/b.c" in msg and "example.invalid/a.py" not in msg
    assert not (tmp_path / "b.c").exists()


# ── integrity ─────────────────────────────────────────────────────────────────

def test_changed_source_warns_and_records_mismatch(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text(FILES["a.py"] + "# local edit\n")
    (tmp_path / "b.c").write_text(FILES["b.c"])
    logs: list[str] = []
    f = fl.load_code_filler(tmp_path, _sources(), fetcher=Fetcher(fail=True), log=logs.append)
    assert f.mismatches == ("a.py",)
    assert "# local edit" in f.text
    assert any(s.startswith("warning:") and "a.py" in s for s in logs)


def test_crlf_file_matches_lf_hash(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text(FILES["a.py"])
    (tmp_path / "b.c").write_bytes(FILES["b.c"].encode())   # CRLF on disk
    f = fl.load_code_filler(tmp_path, _sources(), fetcher=Fetcher(fail=True), log=lambda s: None)
    assert f.mismatches == ()


def test_edit_anchor_must_be_unique(tmp_path: Path) -> None:
    twice = FILES["a.py"] + "\ndef first(x):\n    return x\n"
    srcs = [_src("a.py", "python", "def first(x):", twice), _sources()[1]]
    (tmp_path / "a.py").write_text(twice)
    (tmp_path / "b.c").write_text(FILES["b.c"])
    with pytest.raises(fl.FillerError, match=r"a\.py.*def first\(x\):.*2 times"):
        fl.load_code_filler(tmp_path, srcs, fetcher=Fetcher(fail=True), log=lambda s: None)
