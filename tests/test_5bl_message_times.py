"""§5BL: when a stored message was said — kept in the file, never sent on."""
from __future__ import annotations

import json
import time

import pytest

from ghost_agent.core import sessions as S


def U(t, **kw):
    return {"role": "user", "content": t, **kw}


def A(t, **kw):
    return {"role": "assistant", "content": t, **kw}


@pytest.fixture
def store(tmp_path):
    return S.SessionStore(tmp_path / "sessions")


def test_each_new_message_keeps_its_time_and_nobody_else_sees_it(store, monkeypatch):
    """Fails where the time is lost on the next write, reaches a client or the model, or is the end of a long build
    instead of the moment the owner asked."""
    monkeypatch.setattr(S, "_now", lambda: 5000.0)
    store.append_turn("a", [U("one")], "first", started_at=time.monotonic() - 100)
    monkeypatch.setattr(S, "_now", lambda: 9000.0)
    store.append_turn("a", [U("two")], "second")
    rows = store.get("a").messages
    assert [round(m["at"]) for m in rows] == [4900, 5000, 9000, 9000]
    assert "at" not in json.dumps(store.get("a").to_dict()["messages"])
    assert S.model_messages(rows) == [U("one"), A("first"), U("two"), A("second")]


def test_a_time_a_client_sends_is_not_taken(store, monkeypatch):
    """Fails where a page's own copy of a message sets its date, or a message of a lost turn is dated today."""
    monkeypatch.setattr(S, "_now", lambda: 5000.0)
    store.append_turn("a", [U("lost", at=1.0), U("two", at=2.0)], "ok")
    assert [m.get("at") for m in store.get("a").messages] == [None, 5000.0, 5000.0]
    for bad in ("x", True, -5, None, [1]):
        assert "at" not in S._clean_messages([U("q", at=bad)])[0]


def test_an_older_file_reads_and_merges_as_before(store):
    """Fails where a conversation stored without times gets one, or its messages are taken for new ones."""
    store.append_turn("a", [U("one")], "first")
    path = store._path("a")
    d = json.loads(path.read_text())
    d["messages"] = [U("one"), A("first")]
    path.write_text(json.dumps(d))
    store.append_turn("a", [U("two")], "second")
    rows = store.get("a").messages
    assert ["at" in m for m in rows] == [False, False, True, True]
    merged, new = S.merge_history_detail(rows, [U("one"), A("first"), U("two"), A("second"), U("three")])
    assert [m["content"] for m in merged] == ["one", "first", "two", "second", "three"] and new == [U("three")]


def test_a_found_line_of_an_old_conversation_has_its_own_date(store, monkeypatch):
    """Fails where recall dates a line by the conversation's last activity although the store knows better."""
    monkeypatch.setattr(S, "_now", lambda: 5000.0)
    store.append_turn("a", [U("the ferry to Kos leaves at noon")], "Noted, ferry at noon.")
    monkeypatch.setattr(S, "_now", lambda: 900000.0)
    store.append_turn("a", [U("thanks a lot for that")], "You are welcome.")
    hits = store.search_messages("ferry Kos noon")
    assert hits and hits[0]["said_at"] == 5000.0 and hits[0]["updated_at"] == 900000.0
