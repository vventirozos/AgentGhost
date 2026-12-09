
import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.tools.memory import tool_gain_knowledge

@pytest.fixture
def mock_vector_memory():
    memory_dir = MagicMock()
    memory_dir.exists.return_value = True
    upstream_url = "http://localhost:11434"
    
    with pytest.MonkeyPatch.context() as m:
        m.setattr("ghost_agent.memory.vector.VectorMemory.__init__", lambda self, a, b, c=None: None)
        vm = VectorMemory(memory_dir, upstream_url)
        vm.collection = MagicMock()
        vm.library_file = MagicMock()
        # Mock ingest_document to return success
        vm.ingest_document = MagicMock(return_value=(True, "Success"))
        return vm

def test_ingest_document_enrichment(mock_vector_memory):
    # Test that chunks are enriched with source filename
    filename = "test_doc.txt"
    chunks = ["chunk1", "chunk2"]
    
    # Restore the real ingest_document method for this test, but mock collection
    with pytest.MonkeyPatch.context() as m:
        # We need to bind the real method to the mock object
        # Using a trick: define a simple wrapper or just import the class and use the unbound method
        from ghost_agent.memory.vector import VectorMemory as RealVectorMemory
        
        # Bind the real method to our mock instance
        mock_vector_memory.ingest_document = RealVectorMemory.ingest_document.__get__(mock_vector_memory, RealVectorMemory)
        
        # Initialize mock_vector_memory.collection.upsert
        mock_vector_memory.collection.upsert = MagicMock()
        mock_vector_memory._update_library_index = MagicMock()
        mock_vector_memory.get_library = MagicMock(return_value=[]) 
        
        # Run ingest
        mock_vector_memory.ingest_document(filename, chunks)
        
        # Check upsert call
        # upsert(documents=..., metadatas=..., ids=...)
        call_args = mock_vector_memory.collection.upsert.call_args
        assert call_args, "Upsert was not called"
        
        documents = call_args.kwargs['documents']
        
        # Verify enrichment
        assert documents[0] == f"[Source: {filename}]\nchunk1"
        assert documents[1] == f"[Source: {filename}]\nchunk2"

@pytest.mark.asyncio
async def test_tool_gain_knowledge_calls_ingest_async(mock_vector_memory, tmp_path):
    """tool_gain_knowledge hands the chunks to ``memory_system.ingest_document``
    through ``asyncio.to_thread`` (never on the event loop). §4XC: re-pinned on a
    REAL sandbox file — the read now goes through a pinned descriptor from the
    outer root, so mocking ``builtins.open`` on a MagicMock sandbox no longer
    describes the code path; the property asserted is unchanged."""
    filename = "test_doc.txt"
    (tmp_path / filename).write_text("File Content that will be chunked")
    import ghost_agent.tools.memory as ghost_memory_tools
    real_to_thread = asyncio.to_thread
    calls = []

    async def spy(func, *args, **kwargs):
        calls.append((func, args))
        if func == mock_vector_memory.ingest_document:
            return (True, "Success")
        return await real_to_thread(func, *args, **kwargs)

    with patch("ghost_agent.tools.memory.semantic_split_text", return_value=["chunk1", "chunk2"]), \
         patch("asyncio.to_thread", side_effect=spy):
        await tool_gain_knowledge(filename, tmp_path, mock_vector_memory)
    hits = [a for f, a in calls if f == mock_vector_memory.ingest_document]
    assert hits, "Did not call ingest_document via to_thread"
    assert hits[0][0] == filename and hits[0][1] == ["chunk1", "chunk2"]
