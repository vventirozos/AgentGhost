"""A project task's knowledge base is read-only: an ingest must say so, never crash.

Live 2026-12-16 (project 'AI consciousness', task 1): the task downloaded a 12 MB paper and called
knowledge_base ingest_document. Project tasks run on a leaf context whose memory is a
`ReadOnlyVectorMemory` (writers are no-ops returning None); the PDF ingester unpacked that None as
`ok, msg` and the tool answered "Ingest  cannot unpack non-iterable NoneType object". The model
blamed the PDF ("probably image-heavy") and dropped the paper from the review.
"""
import asyncio

import pymupdf
import pytest

from ghost_agent.memory.readonly import READ_ONLY_INGEST, ReadOnlyVectorMemory, ingest_batch
from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome


class _Store:
    """A writable store's surface, recording what reached it."""
    def __init__(self):
        self.calls = []

    def ingest_document(self, filename, chunks, _batch=False):
        self.calls.append((filename, list(chunks), _batch))
        return True, f"Successfully ingested {len(chunks)} chunks from {filename}."

    def get_library(self):
        return {}


def _pdf_bytes(pages=3):
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"Section {i}: the global workspace broadcasts content. " * 8)
    data = doc.tobytes()
    doc.close()
    return data


def test_ingest_batch_passes_a_real_result_through():
    store = _Store()
    assert ingest_batch(store, "a.pdf", ["x", "y"]) == (True, "Successfully ingested 2 chunks from a.pdf.")
    assert store.calls == [("a.pdf", ["x", "y"], True)]


def test_ingest_batch_names_a_read_only_store_instead_of_returning_none():
    store = _Store()
    ok, msg = ingest_batch(ReadOnlyVectorMemory(store), "a.pdf", ["x"])
    assert (ok, msg) == (False, READ_ONLY_INGEST)
    assert store.calls == []                                        # the write never reached the real store


def test_ingest_batch_a_store_returning_nothing_is_a_failure_not_a_crash():
    class _Odd:
        def ingest_document(self, *a, **k):
            return None
    ok, msg = ingest_batch(_Odd(), "a.pdf", ["x"])
    assert ok is False and "NoneType" in msg


def test_pdf_streaming_on_a_read_only_store_fails_with_the_reason():
    from ghost_agent.memory.pdf_ingest import ingest_pdf_streaming
    store = _Store()
    with pytest.raises(RuntimeError) as exc:
        ingest_pdf_streaming(_pdf_bytes(), "paper.pdf", ReadOnlyVectorMemory(store))
    assert READ_ONLY_INGEST in str(exc.value)
    assert "unpack" not in str(exc.value)
    assert store.calls == []


def test_the_tool_refuses_on_a_read_only_store_and_names_the_way_to_read_it(tmp_path):
    from ghost_agent.tools.memory import tool_gain_knowledge
    (tmp_path / "paper.pdf").write_bytes(_pdf_bytes())
    store = _Store()
    out = asyncio.run(tool_gain_knowledge("paper.pdf", tmp_path, ReadOnlyVectorMemory(store)))
    assert isinstance(out, ToolOutcome) and out.status is OutcomeStatus.REJECTED
    text = str(out)
    assert "read-only" in text and "'paper.pdf' was not ingested" in text
    assert "pdftotext" in text and "deep_research" in text           # (b): the route that works in a task
    assert store.calls == []


def test_the_refusal_comes_before_any_fetch_for_a_url(tmp_path, monkeypatch):
    """A URL ingest on a read-only store must not go out to the network first."""
    from ghost_agent.tools import memory as M

    async def _no_fetch(*a, **k):
        raise AssertionError("fetched before refusing")
    monkeypatch.setattr(M, "helper_fetch_url_content", _no_fetch)
    out = asyncio.run(M.tool_gain_knowledge("https://example.org/paper.pdf", tmp_path,
                                            ReadOnlyVectorMemory(_Store())))
    assert isinstance(out, ToolOutcome) and out.status is OutcomeStatus.REJECTED


@pytest.mark.parametrize("name", ["talk.mp4", "interview.m4a", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"])
def test_media_gets_the_media_answer_not_pdftotext(tmp_path, name):
    from ghost_agent.tools.memory import tool_gain_knowledge
    out = asyncio.run(tool_gain_knowledge(name, tmp_path, ReadOnlyVectorMemory(_Store())))
    text = str(out)
    assert out.status is OutcomeStatus.REJECTED
    assert "Transcription isn't available inside a project task" in text and "pdftotext" not in text


def test_isolated_replay_mock_store_is_left_as_it_is(tmp_path):
    """core.isolation's mock store reports a mock success by design: the read-only refusal is not for it."""
    from ghost_agent.core import isolation
    mock = isolation.ReadOnlyVectorMemory.__new__(isolation.ReadOnlyVectorMemory)
    assert ingest_batch(mock, "a.pdf", ["x"]) == (True, "Mock ingested")


def test_audio_and_youtube_batches_go_through_the_helper():
    """The two other streaming ingesters: a read-only store is a named failure, not an unpack crash."""
    from ghost_agent.memory import youtube_ingest
    with pytest.raises(RuntimeError) as exc:
        youtube_ingest._store_passages(ReadOnlyVectorMemory(_Store()), "v.txt", [(0.0, 5.0, "hello world")])
    assert READ_ONLY_INGEST in str(exc.value)
    from ghost_agent.memory import audio_ingest, readonly
    assert audio_ingest.ingest_batch is readonly.ingest_batch          # the audio flush uses the same helper


def test_the_dispatch_declares_the_refusal_rejected(tmp_path):
    from ghost_agent.tools.memory import _declare_ingest, tool_gain_knowledge
    out = asyncio.run(tool_gain_knowledge("paper.pdf", tmp_path, ReadOnlyVectorMemory(_Store())))
    assert _declare_ingest(out).status is OutcomeStatus.REJECTED


def test_a_writable_store_still_ingests_the_pdf(tmp_path):
    from ghost_agent.memory.pdf_ingest import ingest_pdf_streaming
    store = _Store()
    stats = ingest_pdf_streaming(_pdf_bytes(), "paper.pdf", store)
    assert stats.chunks > 0 and store.calls


def test_the_pdf_library_is_loaded_by_its_own_name():
    """12-21: `import fitz` prints a deprecation warning into the log (PyMuPDF 1.28) and will stop working."""
    import re
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "src"
    old = [str(p.relative_to(src)) for p in src.rglob("*.py")
           if re.search(r"^\s*(import|from) fitz\b|import_module\(.fitz", p.read_text(encoding="utf-8"), re.M)]
    assert old == []
