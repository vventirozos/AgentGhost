
import pytest
import asyncio
from unittest.mock import MagicMock, patch, AsyncMock, mock_open
from pathlib import Path
from ghost_agent.tools.memory import tool_gain_knowledge
from ghost_agent.memory.vector import VectorMemory

@pytest.mark.asyncio
async def test_tool_gain_knowledge_pdf_uses_streaming_ingest(tmp_path):
    """PDFs take the STREAMING path (2026-07-13), not the old whole-document
    extract → split → ingest. The old path materialised the full text, the
    full chunk list AND an enriched copy in RAM, refused >1000 pages and
    silently truncated at 5M chars — none of which survives a real reference
    manual (PostgreSQL: ~3k pages, ~10M chars)."""
    sandbox_dir = tmp_path
    filename = "test.pdf"
    (sandbox_dir / filename).touch()

    mock_memory = MagicMock(spec=VectorMemory)
    mock_memory.get_library.return_value = []

    from ghost_agent.memory.pdf_ingest import IngestStats
    stats = IngestStats(pages=3, chars=1200, chunks=2, sections=1)

    with patch("ghost_agent.memory.pdf_ingest.ingest_pdf_streaming",
               return_value=stats) as mock_stream, \
         patch("asyncio.to_thread", new_callable=AsyncMock) as mock_to_thread:

        async def side_effect(func, *args, **kwargs):
            if callable(func):
                return func(*args, **kwargs)
            return None
        mock_to_thread.side_effect = side_effect

        result = await tool_gain_knowledge(filename, sandbox_dir, mock_memory)

    # The streaming ingester ran, and it owns the store writes (the tool must
    # NOT also call ingest_document itself — that would double-embed).
    mock_stream.assert_called_once()
    assert mock_stream.call_args.args[1] == filename
    mock_memory.ingest_document.assert_not_called()
    # Reports real structure, and points the model at the doc-QA action.
    assert "3 pages" in result and "2 chunks" in result
    assert "action='query'" in result

@pytest.mark.asyncio
async def test_tool_gain_knowledge_async_extraction_text(tmp_path):
    """A text file is extracted OFF the event loop (asyncio.to_thread), read as
    utf-8-sig (a BOM is stripped) with errors replaced (non-UTF-8 bytes stay
    visible as U+FFFD, never dropped). §4XC: re-pinned behaviourally — the read
    now goes through a pinned descriptor, so the exact ``open(path, ...)`` call
    the old test asserted no longer exists; the property is the same."""
    filename = "test.txt"
    (tmp_path / filename).write_bytes(b"\xef\xbb\xbfText Content \xff end")
    mock_memory = MagicMock(spec=VectorMemory)
    seen = {}

    def split(text, *a, **k):
        seen["text"] = text
        return ["chunk1"]
    real_to_thread = asyncio.to_thread
    threaded = []

    async def spy(func, *args, **kwargs):
        threaded.append(getattr(func, "__name__", repr(func)))
        if func == mock_memory.ingest_document:
            return (True, "ok")
        return await real_to_thread(func, *args, **kwargs)

    with patch("ghost_agent.tools.memory.recursive_split_text", side_effect=split), \
         patch("ghost_agent.tools.memory.semantic_split_text", side_effect=split), \
         patch("asyncio.to_thread", side_effect=spy):
        await tool_gain_knowledge(filename, tmp_path, mock_memory)
    assert "_extract_text" in threaded                      # extraction ran in a thread
    assert seen["text"].startswith("Text Content")          # BOM stripped
    assert "\ufffd" in seen["text"]                         # bad byte replaced, not dropped
