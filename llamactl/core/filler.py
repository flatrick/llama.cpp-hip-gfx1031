"""Filler text for deep-context measurements: pinned public-domain books.

The books are not committed. `llamactl/data/filler-sources.toml` lists each one
(Project Gutenberg eBook id, title, URL, position in the filler or none, and the
sha256 of its normalized body). At first use the books are looked up in
`public-domain/` (git-ignored) and any missing one is downloaded from its URL.

Normalized body: the text between the `*** START OF` and `*** END OF` marker
lines, with LF line endings and without leading/trailing blank lines (plus one
final newline). Hashing the body rather than the file survives Gutenberg
regenerating its header and license text.

The filler is the bodies of the books that have a position, in that order,
joined by a blank line. Its sha256 makes two runs comparable: same hash, same
text. A changed book is a warning, not an error; the result records it.
"""
from __future__ import annotations

import hashlib
import re
import tomllib
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

MANIFEST = Path(__file__).resolve().parent.parent / "data" / "filler-sources.toml"

_START_RE = re.compile(r"^\*\*\* ?START OF[^\n]*\n", re.MULTILINE)
_END_RE = re.compile(r"^\*\*\* ?END OF", re.MULTILINE)
_EBOOK_RE = re.compile(r"\[eBook #(\d+)\]")
FETCH_TIMEOUT_S = 60.0

T = TypeVar("T")


class FillerError(RuntimeError):
    """The filler cannot be built (missing books with no way to download them)."""


@dataclass(frozen=True)
class Book:
    ebook: int
    title: str
    url: str
    position: int | None   # 1-based place in the filler; None = listed only
    sha256: str            # of the normalized body


@dataclass(frozen=True)
class Filler:
    text: str
    sha256: str
    books: tuple[int, ...]          # eBook ids in filler order
    mismatches: tuple[int, ...] = ()  # eBook ids whose body hash differs from the manifest
    fetched: tuple[int, ...] = ()     # eBook ids downloaded during this build


def load_manifest(path: Path = MANIFEST) -> list[Book]:
    data = tomllib.loads(path.read_text())
    books = []
    for b in data.get("book", []):
        pos = b.get("filler")
        books.append(Book(ebook=int(b["ebook"]), title=str(b["title"]), url=str(b["url"]),
                          position=int(pos) if pos is not None else None,
                          sha256=str(b["sha256"])))
    return books


def filler_books(books: Sequence[Book]) -> list[Book]:
    """The books that make up the filler, in filler order."""
    return sorted((b for b in books if b.position is not None),
                  key=lambda b: b.position or 0)


def normalize_body(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    start = _START_RE.search(text)
    if start is None:
        raise ValueError("no '*** START OF' marker")
    end = _END_RE.search(text, start.end())
    if end is None:
        raise ValueError("no '*** END OF' marker")
    return text[start.end():end.start()].strip("\n") + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_path(cache_dir: Path, book: Book) -> Path:
    """Where a downloaded book is stored: named by eBook id, like its URL."""
    return cache_dir / f"pg{book.ebook}.txt"


def find_cached(cache_dir: Path, book: Book) -> Path | None:
    """`pg<id>.txt`, else any `*.txt` whose Gutenberg header names `[eBook #<id>]`
    (copies saved by hand under another name)."""
    exact = cache_path(cache_dir, book)
    if exact.is_file():
        return exact
    if not cache_dir.is_dir():
        return None
    for p in sorted(cache_dir.glob("*.txt")):
        try:
            with p.open("rb") as f:
                head = f.read(4096).decode("utf-8", errors="replace")
        except OSError:
            continue
        m = _EBOOK_RE.search(head)
        if m and int(m.group(1)) == book.ebook:
            return p
    return None


def default_fetcher(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "llamactl-filler"})
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT_S) as resp:
        return resp.read()


def load_filler(cache_dir: Path, books: Sequence[Book] | None = None, *,
                fetcher: Callable[[str], bytes] = default_fetcher,
                log: Callable[[str], None] = print) -> Filler:
    """Build the filler from cached books, downloading missing ones.

    Raises FillerError naming every URL that could not be fetched, so the caller
    fails before launching anything."""
    chosen = filler_books(load_manifest() if books is None else books)
    if not chosen:
        raise FillerError("the filler manifest lists no book with a filler position")
    raws: dict[int, str] = {}
    fetched: list[int] = []
    failed: list[str] = []
    for book in chosen:
        path = find_cached(cache_dir, book)
        if path is not None:
            raws[book.ebook] = path.read_bytes().decode("utf-8", errors="replace")
            continue
        log(f"fetching filler book {book.ebook} ({book.title}) from {book.url}")
        try:
            data = fetcher(book.url)
        except Exception as exc:  # network errors come in many types
            failed.append(f"{book.url} ({exc})")
            continue
        dest = cache_path(cache_dir, book)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        log(f"  saved {dest}")
        raws[book.ebook] = data.decode("utf-8", errors="replace")
        fetched.append(book.ebook)
    if failed:
        raise FillerError(f"filler books missing from {cache_dir} and not downloadable:\n  "
                          + "\n  ".join(failed)
                          + f"\nsave them as {cache_dir}/pg<eBook id>.txt by hand, or retry online")
    bodies: list[str] = []
    mismatches: list[int] = []
    for book in chosen:
        try:
            body = normalize_body(raws[book.ebook])
        except ValueError as exc:
            raise FillerError(f"filler book {book.ebook} ({book.title}): {exc}") from exc
        if sha256_text(body) != book.sha256:
            mismatches.append(book.ebook)
            log(f"warning: filler book {book.ebook} ({book.title}) differs from the pinned "
                "text (body sha256 mismatch); results record this")
        bodies.append(body)
    text = "\n".join(bodies)  # each body ends with "\n": a blank line between books
    return Filler(text=text, sha256=sha256_text(text), books=tuple(b.ebook for b in chosen),
                  mismatches=tuple(mismatches), fetched=tuple(fetched))


def take(seq: Sequence[T], n: int) -> tuple[list[T], bool]:
    """`seq[0:n]`, repeating `seq` from the start when it is shorter than `n`.
    Returns the slice and whether it wrapped. Repeating keeps every slice a
    prefix of every longer one, so the server's prompt cache still applies."""
    if n <= len(seq):
        return list(seq[:n]), False
    if not seq:
        raise ValueError("cannot take from an empty sequence")
    out: list[T] = []
    while len(out) < n:
        out.extend(seq[: n - len(out)])
    return out, True
