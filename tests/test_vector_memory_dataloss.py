"""Regression tests for a vector-memory data-loss defect.

``correct_fragment`` id-collision loss — the replacement must persist even
when its text hashes to an id already occupied in the collection (Chroma's
``add`` silently no-ops on an existing id).

§4WN (A4): the ``smart_update`` / ``_subject_key`` tests that stood here went
with the code — `smart_update` had no production caller and replaced owner
text by embedding distance (delete-then-add), which is no longer done.
"""

import hashlib
import threading

import pytest
from unittest.mock import MagicMock

from ghost_agent.memory.vector import VectorMemory


# ---------------------------------------------------------------------------
# correct_fragment — id-collision loss
# ---------------------------------------------------------------------------

class _FaithfulChromaFake:
    """Reproduces the two Chroma semantics that create the loss bug:
    ``add()`` SILENTLY IGNORES an id that already exists, while ``upsert()``
    always writes. A store whose ``add`` overwrote would hide the defect."""

    def __init__(self):
        self.rows = {}  # id -> (document, metadata)

    def get(self, ids=None, include=None):
        if ids is not None:
            items = [(i, self.rows[i][0], self.rows[i][1])
                     for i in ids if i in self.rows]
        else:
            items = [(i, d, m) for i, (d, m) in self.rows.items()]
        return {"ids": [x[0] for x in items],
                "documents": [x[1] for x in items],
                "metadatas": [x[2] for x in items]}

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)

    def add(self, documents, metadatas, ids):
        if ids[0] in self.rows:  # Chroma no-ops on an existing id
            return
        self.rows[ids[0]] = (documents[0], metadatas[0])

    def upsert(self, documents, metadatas, ids):
        self.rows[ids[0]] = (documents[0], metadatas[0])


def _vm_with(collection):
    vm = object.__new__(VectorMemory)  # bypass heavy __init__
    vm.collection = collection
    return vm


def test_fake_models_chroma_add_noop():
    """Sanity: the fake's add() must ignore an existing id, or the collision
    test below would pass even against the buggy code."""
    col = _FaithfulChromaFake()
    col.add(documents=["first"], metadatas=[{}], ids=["dup"])
    col.add(documents=["second"], metadatas=[{}], ids=["dup"])
    assert col.rows["dup"][0] == "first"  # second add was a no-op


def test_correct_fragment_persists_under_id_collision():
    """The replacement text hashes to an id already occupied by a DIFFERENT
    fragment. Under the old delete-then-add, the correction was lost (old
    deleted, add() no-op). upsert must land it."""
    col = _FaithfulChromaFake()
    old_text = "User wants a single-file chess game against the assistant."
    replacement = "User wants a turn-based chess game against the assistant."

    old_id = hashlib.md5(old_text.encode()).hexdigest()
    new_id = hashlib.md5(replacement.encode()).hexdigest()
    assert old_id != new_id

    # Seed the fragment being corrected...
    col.rows[old_id] = (old_text, {"type": "auto", "timestamp": "t0"})
    # ...and force a hash collision: a squatter already occupies new_id.
    # §5AS (V6): a squatter of the SAME type — this test used a `manual`
    # squatter under an `auto` correction and pinned the row being retyped,
    # which is now refused (see the next test).
    col.rows[new_id] = ("unrelated squatter fragment", {"type": "auto"})

    vm = _vm_with(col)
    ok, detail = vm.correct_fragment(old_text, replacement)

    assert ok, detail
    assert old_id not in col.rows                      # old fragment removed
    assert col.rows[new_id][0] == replacement          # correction persisted
    assert col.rows[new_id][1]["type"] == "auto"       # original metadata kept


def test_correct_fragment_refuses_a_row_of_another_type():
    """§5AS (V6). World where it fails: the corrected text's id is held by a
    row of another type and the correction retypes it (a `manual` or
    `identity` row becomes `auto`, prunable)."""
    col = _FaithfulChromaFake()
    old_text = "User wants a single-file chess game against the assistant."
    replacement = "User wants a turn-based chess game against the assistant."
    old_id = hashlib.md5(old_text.encode()).hexdigest()
    new_id = hashlib.md5(replacement.encode()).hexdigest()
    col.rows[old_id] = (old_text, {"type": "auto", "timestamp": "t0"})
    col.rows[new_id] = (replacement, {"type": "manual"})

    ok, detail = _vm_with(col).correct_fragment(old_text, replacement)

    assert ok is False and "type 'manual'" in str(detail)
    assert col.rows[old_id][0] == old_text             # nothing changed
    assert col.rows[new_id] == (replacement, {"type": "manual"})


def test_correct_fragment_normal_path_still_works():
    """No collision → still a clean delete-then-write with metadata carried."""
    col = _FaithfulChromaFake()
    old_text = "User prefers the dark theme in the editor."
    replacement = "User prefers the light theme in the editor."
    old_id = hashlib.md5(old_text.encode()).hexdigest()
    new_id = hashlib.md5(replacement.encode()).hexdigest()
    col.rows[old_id] = (old_text, {"type": "manual", "timestamp": "t1"})

    vm = _vm_with(col)
    ok, _ = vm.correct_fragment(old_text, replacement)

    assert ok
    assert old_id not in col.rows
    assert col.rows[new_id][0] == replacement
    assert col.rows[new_id][1]["type"] == "manual"
