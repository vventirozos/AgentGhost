"""Tests for the memory subsystem audit fixes.

Each test focuses on a single fix from the audit so a regression points
straight at the broken behaviour rather than tangling unrelated paths.
"""

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock, patch

import pytest

from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.scratchpad import Scratchpad
from ghost_agent.memory.journal import MemoryJournal
from ghost_agent.memory.vector import VectorMemory
from ghost_agent.tools import memory as memory_tools


# ---------------------------------------------------------------------------
# Fix 1: vector.py smart_update threshold
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_vector_memory():
    memory_dir = MagicMock()
    memory_dir.exists.return_value = True
    with pytest.MonkeyPatch.context() as m:
        m.setattr(
            "ghost_agent.memory.vector.VectorMemory.__init__",
            lambda self, a, b, c=None: None,
        )
        vm = VectorMemory(memory_dir, "http://localhost:11434")
        vm.collection = MagicMock()
        vm.add = MagicMock()
        # Provide the lock helper — a fresh instance bypassed __init__.
        import threading
        vm._lock = threading.RLock()
        return vm


# §4WN (A4): the three `smart_update` threshold tests went with the method —
# it had no production caller and replaced owner text by embedding distance.


# ---------------------------------------------------------------------------
# Fix 2: vector.py search() candidate pool widened to 30
# ---------------------------------------------------------------------------


def test_search_uses_wider_candidate_pool():
    """The chroma query in the selection core must request 30 candidates.

    (2026-07-07: search() was split into `_search_selection` (scoring/
    selection) + string/per-item renderers; the collection.query lives in
    the selection core now.)"""
    src = Path(__file__).resolve().parents[1] / "src/ghost_agent/memory/vector.py"
    text = src.read_text()
    start = text.index("def _search_selection(")
    rest = text[start:]
    end_rel = rest.index("\n    def ", 1)
    body = rest[:end_rel]
    assert "n_results=30" in body, "_search_selection() must query 30 candidates"
    assert "n_results=10" not in body, "stale n_results=10 left in _search_selection()"


# ---------------------------------------------------------------------------
# Fix 3: profile.py merge semantics
# ---------------------------------------------------------------------------


@pytest.fixture
def profile(tmp_path):
    return ProfileMemory(tmp_path)


def test_profile_merge_keeps_both_values(profile):
    profile.update("interests", "language", "python")
    profile.update("interests", "language", "rust")
    data = profile.load()
    assert data["interests"]["language"] == ["python", "rust"]


def test_profile_merge_dedups_repeats(profile):
    profile.update("interests", "language", "python")
    profile.update("interests", "language", "rust")
    profile.update("interests", "language", "python")  # duplicate of head
    data = profile.load()
    # Should not introduce a third "python"
    assert data["interests"]["language"] == ["python", "rust"]


def test_profile_noop_on_identical_scalar(profile):
    # Use a fresh category/key so we aren't tripping over the default
    # "{name: User}" seed in __init__.
    profile.update("interests", "sport", "tennis")
    profile.update("interests", "sport", "tennis")
    data = profile.load()
    # Stays a scalar — no spurious list promotion on identical writes.
    assert data["interests"]["sport"] == "tennis"


def test_profile_get_context_string_handles_lists(profile):
    profile.update("interests", "language", "python")
    profile.update("interests", "language", "rust")
    s = profile.get_context_string()
    assert "language: python, rust" in s


# ---------------------------------------------------------------------------
# Fix 4: scratchpad TTL on get()
# ---------------------------------------------------------------------------


def test_scratchpad_get_returns_none_after_ttl_in_memory():
    sp = Scratchpad(max_entries=10, ttl=1)
    sp.set("ephemeral", "value")
    assert sp.get("ephemeral") == "value"
    time.sleep(1.2)
    assert sp.get("ephemeral") is None
    # And the cache has been pruned
    assert sp.count() == 0


def test_scratchpad_get_returns_none_after_ttl_persistent(tmp_path):
    db_path = tmp_path / "scratchpad.db"
    sp = Scratchpad(max_entries=10, persist_path=db_path, ttl=1)
    sp.set("ephemeral", "value")
    time.sleep(1.2)
    assert sp.get("ephemeral") is None


# ---------------------------------------------------------------------------
# Fix 5 / 6: journal.push_front and journal.drain
# ---------------------------------------------------------------------------


def test_journal_push_front_preserves_requeued_at_head(tmp_path):
    journal = MemoryJournal(tmp_path, max_capacity=5)
    journal.append("a", {"i": 1})
    journal.append("b", {"i": 2})
    journal.append("c", {"i": 3})
    requeued = [{"type": "r1", "data": {}}, {"type": "r2", "data": {}}]
    journal.push_front(requeued)
    # Requeued work folds to the overflow HEAD (invisible to load(), drained
    # first); every original item is kept too.
    assert journal.pending_count() == 5
    assert [e["type"] for e in journal.pop_all()] == ["r1", "r2", "a", "b", "c"]


def test_journal_push_front_never_drops_tail_over_capacity(tmp_path):
    """Lossless: requeuing onto a full-ish hot buffer must NOT discard the
    oldest tail the way the old capacity-bounded merge did."""
    journal = MemoryJournal(tmp_path, max_capacity=4)
    journal.append("a", {"i": 1})
    journal.append("b", {"i": 2})
    journal.append("c", {"i": 3})
    requeued = [{"type": "r1", "data": {}}, {"type": "r2", "data": {}}]
    journal.push_front(requeued)
    drained = journal.pop_all()
    assert [e["type"] for e in drained] == ["r1", "r2", "a", "b", "c"]
    assert any(e["type"] == "c" for e in drained)   # 'c' used to be dropped


def test_journal_push_front_handles_oversized_items_list(tmp_path):
    journal = MemoryJournal(tmp_path, max_capacity=3)
    journal.append("orig", {"i": 0})
    requeued = [{"type": f"r{i}", "data": {}} for i in range(5)]
    journal.push_front(requeued)
    # Even when the requeue alone exceeds the hot cap, nothing is dropped —
    # it all lives in the overflow and drains requeued-first.
    drained = journal.pop_all()
    assert [e["type"] for e in drained] == ["r0", "r1", "r2", "r3", "r4", "orig"]


def test_journal_drain_returns_and_clears(tmp_path):
    journal = MemoryJournal(tmp_path, max_capacity=10)
    journal.append("a", {"i": 1})
    journal.append("b", {"i": 2})
    drained = journal.drain()
    assert [e["type"] for e in drained] == ["a", "b"]
    # Persistence is updated atomically.
    assert journal.load() == []
    # Subsequent drain on an empty journal is harmless.
    assert journal.drain() == []


def test_journal_drain_persists_to_file(tmp_path):
    journal = MemoryJournal(tmp_path, max_capacity=10)
    journal.append("a", {"i": 1})
    journal.drain()
    on_disk = json.loads(journal.file_path.read_text())
    assert on_disk == []


# ---------------------------------------------------------------------------
# Fix 8: tools/memory.py invokes get_library as a function
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unified_forget_invokes_get_library(tmp_path):
    """tool_unified_forget must actually CALL memory_system.get_library()."""
    memory_system = MagicMock()
    memory_system.get_library = MagicMock(return_value=["doc1.txt"])
    # collection.query returns no ids so the semantic sweep is a no-op.
    memory_system.collection.query.return_value = {
        "ids": [[]],
        "distances": [[]],
        "documents": [[]],
        "metadatas": [[]],
    }
    # delete_document_by_name shouldn't crash even though stem won't match
    memory_system.delete_document_by_name = MagicMock()

    await memory_tools.tool_unified_forget(
        target="doc1",
        sandbox_dir=tmp_path,
        memory_system=memory_system,
    )

    # §5AS: read more than once now (the forget first asks which stored names the target means,
    # before the disk half removes the file that answer is read from)
    memory_system.get_library.assert_called()
    # And because doc1 stem matches doc1.txt, the document deleter ran.
    memory_system.delete_document_by_name.assert_called_with("doc1.txt")
