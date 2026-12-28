"""Streaming, structure-aware PDF ingest (2026-07-13).

Built for the real target: the PostgreSQL manual — ~3,000 pages, ~15 MB,
~9-10 M chars of extracted text. The old path could not touch it:

  * ``MAX_PDF_PAGES = 1000``      → hard refusal before doing anything.
  * ``MAX_INGEST_TEXT_CHARS = 5M``→ silent loss of ~half the manual.
  * whole-document materialisation → the full text, then the full chunk
    list, then an enriched COPY of the chunk list, all in RAM at once.
  * ``[Source: file.pdf]`` was the ONLY context on a chunk — PDF text has
    no markdown headers, so ``semantic_split_text``'s header-prepending
    never fired and a chunk about ``wal_level`` had no idea it lived under
    "19.5. Write Ahead Log".

This module fixes all four:

  1. **Streaming.** Pages are read one at a time and flushed to the store
     in batches (``BATCH_CHUNKS``); peak memory is one batch, not one
     document. A 3,000-page manual ingests in bounded RAM.
  2. **TOC breadcrumbs.** ``pymupdf`` exposes the PDF outline
     (``doc.get_toc()``), which maps *page → chapter/section*. Every chunk
     is prefixed with its breadcrumb, so the embedded text carries the
     structure the raw page text lost. This is the single biggest
     retrieval win on a reference manual, where the same identifier
     recurs in twenty different contexts.
  3. **Bigger chunks.** 1,200 chars (vs 600) with 150 overlap — a manual's
     unit of meaning is a parameter description or a syntax block, and
     600 chars shredded those. Still well inside the embedder's window.
  4. **Progress + cancellation-safe.** The caller gets a per-batch
     callback for the live log; the doc handle is always closed.

Pure/synchronous by design — the caller runs it in a thread. It never
raises for per-page problems (a corrupt page is skipped, not fatal).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

from ..utils.helpers import semantic_split_text
from .readonly import ingest_batch  # (ok, msg) even from a read-only store

logger = logging.getLogger("GhostAgent")


# Ingest sizing. These are the ceilings the OLD code set far too low for a
# real manual; they are now high enough for the PostgreSQL docs (~3k pages,
# ~10M chars) with headroom, while still refusing something absurd that
# would OOM the box.
MAX_PDF_PAGES = 6000
MAX_TEXT_CHARS = 40_000_000        # ~40 MB of extracted text
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
BATCH_CHUNKS = 256                 # chunks flushed to the store per batch

# A digits-only line is a CANDIDATE page number, nothing more: §5AS (K2) it is removed only
# when it is the first or last line of its page AND it is that page's number (see
# `_clean_page_text`). Deleting every digits-only line removed the integers of every table
# (PyMuPDF gives one table cell per line) and an invoice number on a line of its own.
_PAGE_NUMBER_RE = re.compile(r"^\s*\d+\s*$")
_WS_RE = re.compile(r"[ \t]{2,}")


@dataclass
class IngestStats:
    pages: int = 0
    chars: int = 0
    chunks: int = 0
    sections: int = 0
    truncated: bool = False
    skipped_pages: int = 0
    errors: List[str] = field(default_factory=list)
    #: The document's own table of contents, ``[(level, title, page), ...]``
    #: in document order — the STRUCTURE, kept rather than thrown away once
    #: the breadcrumbs are built. Before 2026-09-09 this was computed and
    #: discarded, so "how many chapters does the manual have?" had no
    #: answerable route and the agent ground through 20+ semantic queries
    #: (request e0f4a8bd). Empty for a PDF with no outline.
    outline: List[Tuple[int, str, int]] = field(default_factory=list)
    #: Pages in the FILE (``st.pages`` counts pages that yielded text).
    pages_total: int = 0
    #: Pages that read without error but carried NO text — a scan (KB review
    #: 10-30: a 10-page PDF with 9 image-only pages reported plain SUCCESS,
    #: "1 pages, 1 chunks")
    empty_pages: List[int] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────
# Table of contents → per-page breadcrumb
# ──────────────────────────────────────────────────────────────────────

def normalise_toc(toc) -> List[Tuple[int, str, int]]:
    """PyMuPDF's ``[[level, title, page_1based], ...]`` → clean, sorted
    ``[(level, title, page), ...]``.

    ONE authority for the two readers — the breadcrumb builder below and the
    stored outline (`IngestStats.outline`). They disagreed about nothing
    while one of them existed; a second private normaliser is how the
    §4FN compound-age bug happened, so there is only ever this one.
    A malformed row is dropped, never fatal.
    """
    entries: List[Tuple[int, str, int]] = []
    for row in toc or ():
        try:
            level = int(row[0])
            title = " ".join(str(row[1]).split())
            page = int(row[2])
        except (TypeError, ValueError, IndexError):
            continue
        if page < 1 or not title:
            continue
        entries.append((max(1, level), title, page))
    # Stable sort by PAGE only: PyMuPDF returns the TOC in document order, and
    # the old (page, level) key put "5.9 Privileges" (level 2) before "5.8.8
    # Renaming a Table" (level 3) when both start on one page — 4% of the
    # live manual's breadcrumbs nested under the wrong section (§4LT M4).
    entries.sort(key=lambda e: e[2])
    return entries


def build_page_breadcrumbs(toc, page_count: int) -> List[str]:
    """Map every page index → a "Chapter › Section › Subsection" string.

    ``toc`` is PyMuPDF's ``[[level, title, page_1based], ...]``. Entries are
    in document order, so we sweep forward maintaining a level stack: each
    page inherits the most recent heading path that started at or before it.
    Pages before the first TOC entry (title/copyright/TOC itself) get "".

    Returns a list of length ``page_count`` (index 0 = page 1).
    """
    crumbs = [""] * max(0, int(page_count or 0))
    if not toc or not crumbs:
        return crumbs

    entries = normalise_toc(toc)
    if not entries:
        return crumbs

    stack: List[str] = []
    idx = 0
    for page_i in range(len(crumbs)):
        page_1 = page_i + 1
        # Apply every TOC entry that starts on or before this page.
        while idx < len(entries) and entries[idx][2] <= page_1:
            level, title, _ = entries[idx]
            del stack[level - 1:]          # pop deeper/equal levels
            while len(stack) < level - 1:  # tolerate skipped levels
                stack.append("")
            stack.append(title)
            idx += 1
        crumbs[page_i] = " › ".join(s for s in stack if s)
    return crumbs


def build_page_sections(toc, page_count: int) -> List[Tuple[str, List[Tuple[str, str]]]]:
    """Per page: ``(crumb at the page's START, [(title, crumb from that
    title on), ...])`` for the TOC entries that START on that page, in order.

    KB review 10-30: `build_page_breadcrumbs` gives a page ONE crumb — the
    LAST entry starting on it — so when several sections start on one page
    every one of them was filed under the last: 2,090 of the PostgreSQL
    manual's 4,027 TOC entries labelled no chunk, and "1. What Is PostgreSQL?"
    sat under "Preface › 2. A Brief History"."""
    n = max(0, int(page_count or 0))
    out: List[Tuple[str, List[Tuple[str, str]]]] = [("", []) for _ in range(n)]
    entries = normalise_toc(toc) if toc else []
    stack: List[str] = []
    idx = 0
    for page_i in range(n):
        start = " › ".join(s for s in stack if s)
        here: List[Tuple[str, str]] = []
        while idx < len(entries) and entries[idx][2] <= page_i + 1:
            level, title, _ = entries[idx]
            del stack[level - 1:]
            while len(stack) < level - 1:
                stack.append("")
            stack.append(title)
            here.append((title, " › ".join(s for s in stack if s)))
            idx += 1
        out[page_i] = (start, here)
    return out


def split_page_by_sections(text: str, start_crumb: str, here: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """``[(crumb, text), ...]`` — the page cut where each starting section's
    title appears (in order, searched forward; a title not found does not
    cut, its crumb rides the next found one). With no entry, or none found,
    the page is ONE piece under the page's final crumb (the old behaviour)."""
    if not here:
        return [(start_crumb, text)]
    cuts: List[Tuple[int, str]] = []
    pos = 0
    for title, crumb in here:
        words = title.split()
        if not words:
            continue
        # r2: at a LINE START and a word end — unanchored, "Notes" cut inside
        # "footnotes" and a glossary's "A" cut mid-word
        m = re.compile(r"(?m)^[ \t]*(?:[\dIVXLC]+(?:\.\d+)*\.?[ \t]+)?("
                       + r"\s+".join(re.escape(w) for w in words) + r")(?!\w)",
                       re.IGNORECASE).search(text, pos)
        if m:
            cuts.append((m.start(), crumb))     # the line, numbering included
            pos = m.end()
        elif cuts:
            cuts[-1] = (cuts[-1][0], crumb)       # an unfound entry nested after a found one
    if not cuts:
        return [(here[-1][1], text)]
    pieces: List[Tuple[str, str]] = []
    if cuts[0][0] > 0 and text[:cuts[0][0]].strip():
        pieces.append((start_crumb, text[:cuts[0][0]]))
    for i, (at, crumb) in enumerate(cuts):
        end = cuts[i + 1][0] if i + 1 < len(cuts) else len(text)
        if text[at:end].strip():
            pieces.append((crumb, text[at:end]))
    # the page's LAST crumb (entries after the last found title) carries on
    # to the next page through `build_page_sections`' start crumb
    return pieces


class IngestCancelled(RuntimeError):
    """§5AS (K1): the tool call that started this ingest was stopped. Raised between units of
    work (pages, windows, batches) so the ingest's own rollback runs: a stopped ingest leaves
    NO document. One class for the PDF, audio and YouTube routes."""

    def __init__(self, msg: str = "the ingest was stopped; nothing was kept"):
        super().__init__(msg)


def cancelled(cancel) -> bool:
    """True when ``cancel`` (a ``threading.Event`` or None) is set."""
    try:
        return bool(cancel is not None and cancel.is_set())
    except Exception:  # noqa: BLE001
        return False


def _clean_page_text(text: str, page_no: Optional[int] = None, seq: Optional[dict] = None,
                     pages: Optional[int] = None) -> str:
    """Blank lines and runs of spaces out; a PAGE NUMBER out.

    §5AS (K2): a digits-only line is a page number only when it is the FIRST or the LAST
    non-empty line of the page and either equals ``page_no`` (the page's 1-based position in
    the file) or continues the sequence of the earlier pages' candidates at the same edge
    (printed numbering that starts elsewhere: 17, 18, 19 …; the first of such a run is kept,
    which costs one stray number, never a value). ``seq`` carries those candidates between
    pages (``{"top": (page_no, value), "bottom": (page_no, value)}``). Every other
    digits-only line is CONTENT (a table cell, an invoice number) and stays. With no
    ``page_no`` nothing is taken for a page number.

    r2 (K2-m8): the sequence is followed only from the page DIRECTLY before (a candidate
    seen on page 3 said nothing about page 40, yet any digit line there that was 37 larger
    was dropped); and a document of ONE page (``pages == 1``) has no page number to remove
    (a one-page invoice that ends "Quantity / 1" lost the 1). What cannot be told apart
    from the text alone still goes: a digits-only last line that is the page's own number,
    or that rises by one on consecutive pages, IS what printed numbering looks like."""
    if not text:
        return ""
    lines = [_WS_RE.sub(" ", s) for s in (ln.strip() for ln in text.splitlines()) if s]
    if page_no is None or not lines or pages == 1:
        return "\n".join(lines)
    drop = set()
    edges = (("top", 0),) if len(lines) == 1 else (("top", 0), ("bottom", len(lines) - 1))
    for edge, i in edges:
        if not _PAGE_NUMBER_RE.match(lines[i]) or len(lines[i]) > 6:
            continue
        value = int(lines[i])
        prev = (seq or {}).get(edge)
        if value == int(page_no) or (prev and int(page_no) - prev[0] == 1 and value - prev[1] == 1):
            drop.add(i)
        if seq is not None:
            seq[edge] = (int(page_no), value)
    if len(lines) == 1 and seq is not None and "top" in seq and seq["top"][0] == int(page_no):
        seq["bottom"] = seq["top"]          # a page that is only its number: both edges saw it
    return "\n".join(ln for i, ln in enumerate(lines) if i not in drop)


# ──────────────────────────────────────────────────────────────────────
# Streaming chunk producer
# ──────────────────────────────────────────────────────────────────────

def iter_pdf_chunks(
    file_path: Path,
    filename: str,
    *,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    max_pages: int = MAX_PDF_PAGES,
    max_chars: int = MAX_TEXT_CHARS,
    stats: Optional[IngestStats] = None,
    cancel=None,
) -> Iterator[str]:
    """Yield breadcrumb-prefixed chunks from a PDF, one section at a time.

    Accumulates text per TOC SECTION (not per page): a section is the
    natural retrieval unit, and chunking at section boundaries stops a
    parameter description from being split across two unrelated headings.
    A section longer than the chunk size is split internally by
    ``semantic_split_text`` — every resulting piece keeps the breadcrumb.
    """
    import pymupdf  # imported here so the module is import-safe

    st = stats if stats is not None else IngestStats()
    # §4XC r1b: bytes already read through the pinned walk are parsed from memory
    # (the caller never hands a sandbox PATH here any more); a path is still accepted
    # for host-side callers (tests, the KB rebuild of agent-owned files).
    if isinstance(file_path, (bytes, bytearray, memoryview)):
        doc = pymupdf.open(stream=bytes(file_path), filetype="pdf")
    else:
        doc = pymupdf.open(str(file_path))
    try:
        page_count = len(doc)
        if page_count > max_pages:
            raise ValueError(
                f"PDF has {page_count} pages; ingest refuses more than "
                f"{max_pages}. Split it first."
            )
        st.pages_total = page_count
        try:
            _toc = doc.get_toc()
            sections = build_page_sections(_toc, page_count)
            # KEEP the structure, do not just consume it (request e0f4a8bd).
            st.outline = normalise_toc(_toc)
        except Exception as e:  # noqa: BLE001 — outline is optional
            logger.debug("PDF TOC unavailable (%s); ingesting without breadcrumbs", e)
            sections = [("", [])] * page_count
        _used: set = set()
        _page_seq: dict = {}               # §5AS (K2): page-number candidates, edge by edge

        buf: List[str] = []
        buf_crumb = ""
        buf_len = 0

        def _flush() -> Iterator[str]:
            nonlocal buf, buf_len
            if not buf:
                return
            body = "\n".join(buf).strip()
            buf, buf_len = [], 0
            if not body:
                return
            header = f"[{filename}]"
            if buf_crumb:
                header += f" {buf_crumb}"
            # Chunk the section, then stamp the breadcrumb on every piece so
            # the EMBEDDED text carries the structure (not just the metadata).
            for piece in semantic_split_text(body, chunk_size, chunk_overlap):
                piece = piece.strip()
                if piece:
                    st.chunks += 1
                    yield f"{header}\n{piece}"

        for page_i in range(page_count):
            if cancelled(cancel):          # §5AS (K1): stopped — the caller rolls back
                raise IngestCancelled()
            if st.chars >= max_chars:
                st.truncated = True
                break
            try:
                text = doc[page_i].get_text()
            except Exception as pe:  # noqa: BLE001 — skip the page, not the doc
                st.skipped_pages += 1
                st.errors.append(f"page {page_i + 1}: {pe}")
                continue
            text = _clean_page_text(text, page_i + 1, _page_seq, page_count)
            if not text:
                # r2: a blank page is not a scan — only a page with an image
                try:
                    _img = bool(doc[page_i].get_images() or doc[page_i].get_image_info())
                except Exception:  # noqa: BLE001
                    _img = True
                if _img:
                    st.empty_pages.append(page_i + 1)
                continue

            st.pages += 1
            st.chars += len(text)
            _start, _here = sections[page_i] if page_i < len(sections) else ("", [])
            for crumb, piece_text in split_page_by_sections(text, _start, _here):
                # Section boundary → flush what we have under the OLD breadcrumb.
                if crumb != buf_crumb and buf:
                    yield from _flush()
                buf_crumb = crumb
                if crumb:
                    _used.add(crumb)
                buf.append(piece_text)
                buf_len += len(piece_text)

                # Guard: a section with no TOC entries (or a huge one) must not
                # grow unbounded — flush once it exceeds a few chunks' worth.
                if buf_len >= chunk_size * 8:
                    yield from _flush()

        yield from _flush()
        st.sections = len(_used)
    finally:
        try:
            doc.close()
        except Exception:  # noqa: BLE001
            pass


import threading as _threading

#: PDF names being ingested right now (one ingest per name at a time)
_IN_FLIGHT: set = set()
_IN_FLIGHT_LOCK = _threading.Lock()


def ingest_pdf_streaming(
    file_path: Path,
    filename: str,
    memory_system,
    *,
    progress: Optional[Callable[[IngestStats], None]] = None,
    **kwargs,
) -> IngestStats:
    """Stream a PDF into the vector store in bounded memory.

    Chunks are flushed to ``memory_system.ingest_document`` in batches of
    ``BATCH_CHUNKS``, so peak RAM is one batch — not one document. Returns
    the ``IngestStats``; raises only on a fatal condition (unreadable PDF,
    page-cap breach), never on a single bad page.
    """
    # Claim the name for THIS call before anything is written (fix review N2):
    # two concurrent ingests of one PDF both passed the library check, and
    # one's rollback deleted the other's rows. The loser is refused here,
    # before the try, so its refusal never rolls anything back.
    with _IN_FLIGHT_LOCK:
        if filename in _IN_FLIGHT:
            raise RuntimeError(f"'{filename}' is already being ingested — wait for it to finish")
        _IN_FLIGHT.add(filename)
    try:
        _stats = _ingest_pdf_batches(file_path, filename, memory_system,
                                     progress=progress, **kwargs)
        _done = getattr(memory_system, "clear_ingest_marker", None)
        if callable(_done):  # KB review 10-30 (I5): the document is complete
            _done(filename)
        return _stats
    except BaseException:
        # A failure part-way left a permanent half-document: the library
        # entry is written on the FIRST batch, so a retry said "already in
        # KB" and queries answered from half a manual (§4LT M2). Roll the
        # partial rows and index entry back so the retry is a clean ingest.
        try:
            _del = getattr(memory_system, "delete_document_by_name", None)
            if callable(_del):
                _del(filename)
        except Exception:  # noqa: BLE001 — the original failure is the one to report
            pass
        raise
    finally:
        with _IN_FLIGHT_LOCK:
            _IN_FLIGHT.discard(filename)


def _ingest_pdf_batches(file_path, filename, memory_system, *, progress=None, **kwargs) -> IngestStats:
    stats = IngestStats()
    batch: List[str] = []
    flushed = 0

    cancel = kwargs.get("cancel")
    for chunk in iter_pdf_chunks(file_path, filename, stats=stats, **kwargs):
        batch.append(chunk)
        if len(batch) >= BATCH_CHUNKS:
            if cancelled(cancel):
                raise IngestCancelled()
            ok, msg = ingest_batch(memory_system, filename, batch)
            if not ok:
                raise RuntimeError(f"embedding failed at chunk {flushed}: {msg}")
            flushed += len(batch)
            batch = []
            if progress:
                try:
                    progress(stats)
                except Exception:  # noqa: BLE001 — progress must never break ingest
                    pass

    if cancelled(cancel):                  # §5AS (K1): before the last write and the "complete" mark
        raise IngestCancelled()
    if batch:
        ok, msg = ingest_batch(memory_system, filename, batch)
        if not ok:
            raise RuntimeError(f"embedding failed at chunk {flushed}: {msg}")
        flushed += len(batch)
        if progress:
            try:
                progress(stats)
            except Exception:  # noqa: BLE001
                pass

    return stats
