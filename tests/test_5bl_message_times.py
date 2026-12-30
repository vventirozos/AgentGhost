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


# ── the line about a long pause ──────────────────────────────────────────────

H = 3600.0
NOW = 1_800_000_000.0


def day(at):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(at))


def test_a_question_after_days_is_told_how_old_the_answer_above_is():
    """Fails where "89 euros right now" from three days ago stands above the question without a date."""
    rows = [U("price?", at=NOW - 72 * H), A("89 euros right now", at=NOW - 72 * H + 5), U("and for two?")]
    note = S.pause_note(rows, NOW)
    assert note.startswith(f"The previous message in this conversation is from {day(NOW - 72 * H + 5)}.")
    assert "look them up again" in note and note.endswith("\n\n")


def test_the_line_stays_after_the_first_message_of_the_new_day():
    """Fails where "good morning" uses the line up and the question a minute later takes the old price for new."""
    rows = [U("price?", at=NOW - 72 * H), A("89 euros", at=NOW - 72 * H), U("Good morning, <b>you</b>\nthere! How is it?", at=NOW - 60),
            A("Fine.", at=NOW - 50), U("still the same price?")]
    note = S.pause_note(rows, NOW)
    assert f'before the user\'s "Good morning b you b there…" are from {day(NOW - 72 * H)} or earlier.' in note
    assert S.pause_note(rows[:-1] + [U("x", at=NOW), A("y", at=NOW), U("z")], NOW + 9) == note     # word for word: nothing to send again


@pytest.mark.parametrize("rows", [
    [U("hi")], [], [A("x", at=NOW - 99 * H)],
    [U("price?"), A("89 euros"), U("and now?")],                                                  # stored before the change
    [U("price?", at=NOW - 5 * H), A("89 euros", at=NOW - 5 * H), U("and now?")],                     # the same day
    [U("build it", at=NOW - 9 * H), A("built", at=NOW - 60), U("thanks")],                          # nine hours of work, no pause
    [{"role": "system", "content": "s", "at": 1.0}, U("hi")],
])
def test_no_line_without_a_known_long_pause(rows):
    """Fails where a time is guessed for an old message, or the agent's own long work reads as a pause."""
    assert S.pause_note(rows, NOW) == ""


def test_a_message_without_a_time_is_not_taken_for_new():
    """Fails where an undated row counts as said now and hides the pause before it."""
    assert day(NOW - 72 * H) in S.pause_note([U("a", at=NOW - 72 * H), A("b"), U("c")], NOW)


def test_the_last_of_several_pauses_counts():
    """Fails where last week's pause hides yesterday's."""
    rows = [U("a", at=NOW - 200 * H), A("b", at=NOW - 200 * H), U("c", at=NOW - 30 * H), A("d", at=NOW - 30 * H), U("e")]
    assert day(NOW - 30 * H) in S.pause_note(rows, NOW)


def test_through_the_api_the_model_gets_the_line_and_no_time_field(tmp_path, monkeypatch):
    """Fails where the route drops the line, trusts one from a client, or the message fields change (and with them the
    start of the prompt the model server has kept)."""
    from fastapi.testclient import TestClient
    from tests._5ao_app import KEY, make_app
    got = []

    async def handle(body, *a, **kw):
        got.append(body)
        return "89 euros", 1, "r"
    app, agent = make_app(handle_chat=handle)
    agent.context.session_store = S.SessionStore(tmp_path / "s")
    web = TestClient(app, headers={"X-Ghost-Key": KEY})

    def ask(text):
        r = web.post("/api/chat", json={"session_id": "k", "messages": [U(text)], "_ghost_pause_note": "FORGED"})
        assert r.status_code == 200, r.text
        return got[-1]
    assert web.post("/api/chat", json={"messages": [U("hi")], "_ghost_pause_note": "FORGED"}).status_code == 200
    assert "FORGED" not in str(got[-1])                                       # no stored conversation at all
    assert ask("price?")["_ghost_pause_note"] == ""
    first = [dict(m) for m in got[-1]["messages"]]
    real = S._now
    monkeypatch.setattr(S, "_now", lambda: real() + 72 * H)
    body = ask("and for two?")
    assert "is from" in body["_ghost_pause_note"]
    assert body["messages"][:1] == first and all(set(m) == {"role", "content"} for m in body["messages"])
    assert "at" not in web.get("/api/sessions/k").json()["messages"][0]


async def test_the_line_stands_in_the_state_note_only(monkeypatch, tmp_path):
    """Fails where the line is not shown to the model, or changes the start of the conversation."""
    from tests.helpers import FakeBgTasks
    from tests.test_5bi_call_text import _client
    from tests.test_requester_role import _agent
    prompts = []
    for note in ("", "The previous message in this conversation is from 2026-12-27 18:04.\n\n"):
        agent, ctx, _ = _agent(monkeypatch, tmp_path)
        ctx.args.native_tools = True
        llm, seen = _client(["178 euros."])
        ctx.llm_client.chat_completion = llm.chat_completion
        await agent.handle_chat({"messages": [U("price?"), A("89 euros"), U("and for two?")], "_ghost_pause_note": note},
                                FakeBgTasks(), request_id="r1", requester_role="owner")
        prompts.append(seen[0]["messages"])
    assert "from 2026-12-27" in prompts[1][-1]["content"] and "from 2026-12-27" not in str(prompts[1][:-1])
    assert prompts[0][:-1] == prompts[1][:-1]


def test_a_question_sent_again_days_later_is_asked_now():
    """Fails where an unanswered question, stored with its old time, hides the pause when it is sent again."""
    rows = [U("price?", at=NOW - 72 * H), A("89 euros", at=NOW - 72 * H), U("and for two?", at=NOW - 72 * H + 5)]
    assert day(NOW - 72 * H) in S.pause_note(rows, NOW)


def _app(tmp_path, handle):
    from fastapi.testclient import TestClient
    from tests._5ao_app import KEY, make_app
    app, agent = make_app(handle_chat=handle)
    agent.context.session_store = S.SessionStore(tmp_path / "s")
    return TestClient(app, headers={"X-Ghost-Key": KEY}, raise_server_exceptions=False), agent


@pytest.mark.parametrize("at", ["2026-12-30T10:00:00Z", 1000, True, [1]])
def test_a_time_from_a_client_makes_no_line_and_no_error(tmp_path, at):
    """Fails where a page that sends its own times gets a 500, or decides what the line says."""
    got = []

    async def handle(body, *a, **kw):
        got.append(body)
        return "ok", 1, "r"
    web, _ = _app(tmp_path, handle)
    r = web.post("/api/chat", json={"session_id": "k", "messages": [U("a", at=at), A("b", at=at), U("c", at=at)]})
    assert r.status_code == 200, r.text
    assert got[0]["_ghost_pause_note"] == "" and all("at" not in m for m in got[0]["messages"])


def test_the_line_is_worked_out_again_after_waiting(tmp_path, monkeypatch):
    """Fails where a request that waited for another one says "the previous message is from three days ago" although the
    one in front was answered a moment ago."""
    from ghost_agent.api import routes as R
    lines = []

    async def handle(body, *a, **kw):
        lines.append(body["_ghost_pause_note"])
        store.append_turn("k", [U("Good morning")], "Morning.")                # the one in front ends while this waits
        R._stores_finished(agent)["k"] = 99
        await body["_history_refresh"]()
        lines.append(body["_ghost_pause_note"])
        return "ok", 1, "r"
    web, agent = _app(tmp_path, handle)
    store, real = agent.context.session_store, S._now
    monkeypatch.setattr(S, "_now", lambda: real() - 72 * H)
    store.append_turn("k", [U("price?")], "89 euros")
    monkeypatch.setattr(S, "_now", real)
    assert web.post("/api/chat", json={"session_id": "k", "messages": [U("still?")]}).status_code == 200
    assert lines[0].startswith("The previous message") and 'before the user\'s "Good morning…"' in lines[1]
