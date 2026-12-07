
import pytest
import shutil
from pathlib import Path
from ghost_agent.memory.vector import VectorMemory

@pytest.fixture
def memory_system(tmp_path):
    # Setup - use pytest's tmp_path which is unique per test function
    mem_dir = tmp_path / "memory_db"
    mem_dir.mkdir()
    
    # Initialize Memory (using Mock URL since we can't hit real LLM in tests usually)
    mem = VectorMemory(mem_dir, "http://mock-url")
    yield mem
    
    # Teardown handled by pytest's tmp_path cleanup, but we can reset if needed
    # mem.client.reset() 


def test_memory_add_and_retrieve(memory_system):
    """Test basic addition and retrieval."""
    memory_system.add("The capital of France is Paris.", {"type": "fact"})
    
    # Search should find it
    results = memory_system.search("What is the capital of France?", inject_identity=False)
    assert "Paris" in results

# §4WN (A4): the two `smart_update` tests went with the method (no production
# caller; it replaced owner text by embedding distance).
