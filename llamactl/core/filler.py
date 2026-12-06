"""Filler text for deep-context measurements: pinned public-domain books, or code.

Two fillers, both downloaded on first use and never committed:
- books (`load_filler`): the default, described below.
- code (`load_code_filler`): pinned source files in four languages, see
  "Code filler" further down.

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
    kind: str = "books"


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


# ── Code filler ───────────────────────────────────────────────────────────────
#
# `llamactl/data/code-sources.toml` lists source files pinned to a tag or commit
# SHA, each with the sha256 of its LF-normalized content (the whole file: there
# is no header to strip) and `edit`, the first line of one function that must
# occur exactly once in the file. Files live in `code-filler/` (git-ignored),
# named `<name>`, downloaded when missing.
#
# The filler is the parts in listed order. A part is one comment line naming
# repo, ref and path, the file, and a blank line. Part boundaries are kept, so
# the bench can tokenize each part separately and know which source any token
# belongs to.

CODE_MANIFEST = Path(__file__).resolve().parent.parent / "data" / "code-sources.toml"
COMMENT_PREFIX = {"python": "#", "c": "//", "typescript": "//", "cpp": "//"}


@dataclass(frozen=True)
class CodeSource:
    name: str        # file name in code-filler/
    language: str
    licence: str
    repo: str
    ref: str         # release tag or commit SHA
    path: str        # path inside the repo
    url: str
    sha256: str      # of the file with LF line endings
    edit: str        # first line of the function the edit task may name


@dataclass(frozen=True)
class CodePart:
    """One source as it sits in the filler: header line, file, blank line."""
    name: str
    language: str
    text: str
    start: int       # character offset of the part in the filler
    edit: str
    edit_offset: int  # character offset of `edit` in the filler


@dataclass(frozen=True)
class EditAnchor:
    """A function the fill's edit request may name, at `offset` in the filler."""
    source: str
    language: str
    line: str
    offset: int


@dataclass(frozen=True)
class CodeFiller:
    text: str
    sha256: str
    parts: tuple[CodePart, ...]
    mismatches: tuple[str, ...] = ()  # source names whose sha256 differs from the manifest
    fetched: tuple[str, ...] = ()     # source names downloaded during this build
    kind: str = "code"

    @property
    def anchors(self) -> tuple[EditAnchor, ...]:
        return tuple(EditAnchor(p.name, p.language, p.edit, p.edit_offset) for p in self.parts)


def load_code_manifest(path: Path = CODE_MANIFEST) -> list[CodeSource]:
    data = tomllib.loads(path.read_text())
    return [CodeSource(name=str(s["name"]), language=str(s["language"]),
                       licence=str(s["licence"]), repo=str(s["repo"]), ref=str(s["ref"]),
                       path=str(s["path"]), url=str(s["url"]), sha256=str(s["sha256"]),
                       edit=str(s["edit"]))
            for s in data.get("source", [])]


def normalize_code(raw: str) -> str:
    """LF line endings and one final newline."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    return text if text.endswith("\n") else text + "\n"


def code_header(src: CodeSource) -> str:
    return f"{COMMENT_PREFIX.get(src.language, '//')} {src.repo}@{src.ref}: {src.path}\n"


def load_code_filler(cache_dir: Path, sources: Sequence[CodeSource] | None = None, *,
                     fetcher: Callable[[str], bytes] = default_fetcher,
                     log: Callable[[str], None] = print) -> CodeFiller:
    """Build the code filler from cached files, downloading missing ones.

    Raises FillerError naming every URL that could not be fetched, or a source
    whose edit line does not occur exactly once, so the caller fails before
    launching anything. A changed file (sha256 mismatch) only warns."""
    chosen = list(load_code_manifest() if sources is None else sources)
    if not chosen:
        raise FillerError("the code filler manifest lists no source")
    raws: dict[str, str] = {}
    fetched: list[str] = []
    failed: list[str] = []
    for src in chosen:
        path = cache_dir / src.name
        if path.is_file():
            raws[src.name] = path.read_bytes().decode("utf-8", errors="replace")
            continue
        log(f"fetching code source {src.name} ({src.repo}@{src.ref}: {src.path}) from {src.url}")
        try:
            data = fetcher(src.url)
        except Exception as exc:  # network errors come in many types
            failed.append(f"{src.url} ({exc})")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        log(f"  saved {path}")
        raws[src.name] = data.decode("utf-8", errors="replace")
        fetched.append(src.name)
    if failed:
        raise FillerError(f"code sources missing from {cache_dir} and not downloadable:\n  "
                          + "\n  ".join(failed)
                          + f"\nsave them in {cache_dir}/ under the manifest's `name` by hand, "
                            "or retry online")
    parts: list[CodePart] = []
    mismatches: list[str] = []
    pos = 0
    for src in chosen:
        body = normalize_code(raws[src.name])
        count = body.count(src.edit)
        if count != 1:
            raise FillerError(f"code source {src.name}: edit line {src.edit!r} occurs {count} "
                              "times in the file, expected exactly once")
        if sha256_text(body) != src.sha256:
            mismatches.append(src.name)
            log(f"warning: code source {src.name} differs from the pinned file "
                "(sha256 mismatch); results record this")
        header = code_header(src)
        text = header + body + "\n"
        parts.append(CodePart(src.name, src.language, text, pos, src.edit,
                              pos + len(header) + body.index(src.edit)))
        pos += len(text)
    full = "".join(p.text for p in parts)
    return CodeFiller(text=full, sha256=sha256_text(full), parts=tuple(parts),
                      mismatches=tuple(mismatches), fetched=tuple(fetched))


AnyFiller = Filler | CodeFiller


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
