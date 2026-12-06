"""Tests for llamactl.core.filler — fake book files and a fake fetcher, no network."""
from __future__ import annotations

from pathlib import Path

import pytest

from llamactl.core import filler as fl


def _gutenberg(ebook: int, body: str, *, crlf: bool = False, header: str = "") -> str:
    text = (f"The Project Gutenberg eBook of Book {ebook}\n{header}\n"
            f"Release date: June 27, 2008 [eBook #{ebook}]\n\n"
            f"*** START OF THE PROJECT GUTENBERG EBOOK BOOK {ebook} ***\n\n"
            f"{body}\n\n"
            f"*** END OF THE PROJECT GUTENBERG EBOOK BOOK {ebook} ***\n\nLicense text.\n")
    return text.replace("\n", "\r\n") if crlf else text


BODIES = {1: "Call me Ishmael.\nSome years ago.", 2: "Jonathan Harker's Journal.", 3: "Not filler."}


def _books() -> list[fl.Book]:
    return [fl.Book(1, "One", "https://example.invalid/pg1.txt", 1,
                    fl.sha256_text(BODIES[1] + "\n")),
            fl.Book(3, "Three", "https://example.invalid/pg3.txt", None,
                    fl.sha256_text(BODIES[3] + "\n")),
            fl.Book(2, "Two", "https://example.invalid/pg2.txt", 2,
                    fl.sha256_text(BODIES[2] + "\n"))]


class Fetcher:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if self.fail:
            raise OSError("network is unreachable")
        ebook = int(url.rsplit("pg", 1)[1].split(".")[0])
        return _gutenberg(ebook, BODIES[ebook]).encode()


# ── manifest ──────────────────────────────────────────────────────────────────

def test_manifest_lists_seven_books_and_filler_order() -> None:
    books = fl.load_manifest()
    assert len(books) == 7
    assert {b.ebook for b in books} == {2701, 345, 84, 43, 1727, 132, 100}
    order = [b.title.split(" (")[0] for b in fl.filler_books(books)]
    assert order == ["Moby Dick; Or, The Whale", "Dracula",
                     "Frankenstein; or, The Modern Prometheus",
                     "The Strange Case of Dr. Jekyll and Mr. Hyde"]
    for b in books:
        assert b.url == f"https://www.gutenberg.org/cache/epub/{b.ebook}/pg{b.ebook}.txt"
        assert len(b.sha256) == 64


# ── normalization ─────────────────────────────────────────────────────────────

def test_normalize_body_strips_header_license_and_crlf() -> None:
    raw = _gutenberg(1, BODIES[1], crlf=True)
    assert fl.normalize_body(raw) == "Call me Ishmael.\nSome years ago.\n"


def test_normalize_body_ignores_header_changes() -> None:
    a = fl.normalize_body(_gutenberg(1, BODIES[1]))
    b = fl.normalize_body(_gutenberg(1, BODIES[1], header="Most recently updated: May 12, 2026"))
    assert a == b


def test_normalize_body_needs_markers() -> None:
    with pytest.raises(ValueError, match="START"):
        fl.normalize_body("no markers here")


# ── building the filler ───────────────────────────────────────────────────────

def test_cached_books_build_filler_in_order(tmp_path: Path) -> None:
    (tmp_path / "pg2.txt").write_text(_gutenberg(2, BODIES[2], crlf=True))
    (tmp_path / "Book_One_by_title.txt").write_text(_gutenberg(1, BODIES[1]))  # found by header
    fetch = Fetcher(fail=True)
    f = fl.load_filler(tmp_path, _books(), fetcher=fetch, log=lambda s: None)
    assert fetch.urls == []
    assert f.text == "Call me Ishmael.\nSome years ago.\n\nJonathan Harker's Journal.\n"
    assert f.books == (1, 2) and f.mismatches == () and f.fetched == ()
    assert f.sha256 == fl.sha256_text(f.text)


def test_missing_book_is_downloaded_saved_and_logged(tmp_path: Path) -> None:
    (tmp_path / "pg1.txt").write_text(_gutenberg(1, BODIES[1]))
    fetch, logs = Fetcher(), []
    f = fl.load_filler(tmp_path / "", _books(), fetcher=fetch, log=logs.append)
    assert fetch.urls == ["https://example.invalid/pg2.txt"]   # not the unlisted book 3
    assert (tmp_path / "pg2.txt").read_text().count("Jonathan Harker") == 1
    assert f.fetched == (2,)
    assert any("fetching filler book 2" in s and "pg2.txt" in s for s in logs)


def test_download_creates_cache_dir(tmp_path: Path) -> None:
    cache = tmp_path / "public-domain"
    fl.load_filler(cache, _books(), fetcher=Fetcher(), log=lambda s: None)
    assert (cache / "pg1.txt").is_file() and (cache / "pg2.txt").is_file()


def test_changed_book_warns_and_records_mismatch(tmp_path: Path) -> None:
    (tmp_path / "pg1.txt").write_text(_gutenberg(1, BODIES[1] + "\nAn edit."))
    (tmp_path / "pg2.txt").write_text(_gutenberg(2, BODIES[2]))
    logs: list[str] = []
    f = fl.load_filler(tmp_path, _books(), fetcher=Fetcher(fail=True), log=logs.append)
    assert f.mismatches == (1,)
    assert "An edit." in f.text
    assert any(s.startswith("warning:") and "book 1" in s for s in logs)


def test_offline_without_cache_names_missing_urls(tmp_path: Path) -> None:
    (tmp_path / "pg1.txt").write_text(_gutenberg(1, BODIES[1]))
    with pytest.raises(fl.FillerError) as exc:
        fl.load_filler(tmp_path, _books(), fetcher=Fetcher(fail=True), log=lambda s: None)
    msg = str(exc.value)
    assert "https://example.invalid/pg2.txt" in msg and "example.invalid/pg1.txt" not in msg
    assert not (tmp_path / "pg2.txt").exists()


# ── slicing ───────────────────────────────────────────────────────────────────

def test_take_prefix_without_wrap() -> None:
    assert fl.take([1, 2, 3, 4], 3) == ([1, 2, 3], False)
    assert fl.take([1, 2, 3], 3) == ([1, 2, 3], False)
    assert fl.take([1, 2, 3], 0) == ([], False)


def test_take_wraps_and_stays_a_prefix() -> None:
    short, wrapped = fl.take([1, 2, 3], 8)
    assert short == [1, 2, 3, 1, 2, 3, 1, 2] and wrapped
    longer, _ = fl.take([1, 2, 3], 10)
    assert longer[:8] == short
    with pytest.raises(ValueError):
        fl.take([], 1)
