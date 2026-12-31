"""§5CA: a request that was stopped is not an open question any more. Two stopped "look at my …" stood in the history
unmarked, and "what will the weather be tomorrow" got an answer to all three."""
import json

from ghost_agent.api import routes as R
from ghost_agent.core import sessions as S


def U(text, **k):
    return {"role": "user", "content": text, **k}


def A(text, **k):
    return {"role": "assistant", "content": text, **k}


def test_the_note_names_what_was_stopped_and_only_that():
    rows = [U("open one"), U("Look at my PMI.", stopped=True), U("Look at my\n monitor.", stopped=True), U("weather?")]
    note = S.stopped_note(rows)
    assert '"Look at my PMI.", "Look at my monitor."' in note and "open one" not in note and "weather" not in note
    assert note.endswith("\n\n") and S.stopped_note([U("a"), A("b"), U("c")]) == ""


def test_the_same_request_sent_again_is_the_request():
    """Fails where the note tells the model not to answer what it is asked now, or what was answered at the second try."""
    assert S.stopped_note([U("a", stopped=True)]) == ""
    assert S.stopped_note([U("a", stopped=True), A("done"), U("b")]) == ""
    again = S.stopped_note([U("one", stopped=True), U("two", stopped=True), U("one")])
    assert '"two"' in again and '"one"' not in again
    assert S.stopped_note([U([{"type": "image_url", "image_url": {"url": "x"}}], stopped=True), U("b")]) == ""


def test_the_note_stays_true_after_go_on():
    """Fails where the line goes (and is announced as no longer in force), or forbids what was taken up again."""
    rows = [U("Build X", stopped=True), U("go on")]
    first = S.stopped_note(rows)
    assert first == S.stopped_note(rows + [A("built"), U("make the header blue")]) and "took it up again after the stop" in first


def test_what_was_added_while_it_ran_is_stopped_with_it(tmp_path):
    store = S.SessionStore(tmp_path / "s")
    store.append_turn("k", [U("a lost one"), U("Look at my PMI"), U("and the monitor")], "", stopped=2)
    assert [bool(m.get("stopped")) for m in store.get("k").messages] == [False, True, True]


def test_the_note_stays_short():
    rows = [U(f"{i} " + 'x"y ' * 60, stopped=True) for i in range(9)] + [U("now")]
    note = S.stopped_note(rows)
    assert len(note) < 800 and '"4 x' in note and '"3 x' not in note and note.count('"') == 10


def test_through_the_api_an_added_message_is_marked_too(tmp_path):
    from fastapi.testclient import TestClient
    from tests._5ao_app import KEY, make_app

    async def handle(body, *a, **kw):
        body["_queued_delivered"] = [U("and the monitor")]
        return R._STOPPED_ALONE, 1, "r"
    app, agent = make_app(handle_chat=handle)
    store = agent.context.session_store = S.SessionStore(tmp_path / "s")
    TestClient(app, headers={"X-Ghost-Key": KEY}).post("/api/chat", json={"session_id": "k", "messages": [U("Look at my PMI")]})
    assert [(m["content"], m.get("stopped")) for m in store.get("k").messages] == [("Look at my PMI", True), ("and the monitor", True)]


def test_a_request_that_ran_out_of_time_is_not_called_cancelled(tmp_path):
    from fastapi.testclient import TestClient
    from tests._5ao_app import KEY, make_app

    async def handle(body, *a, **kw):
        return "_(Turn cancelled: hard limit of 900 s.)_\n\nNo output was produced before the cancellation.", 1, "r"
    app, agent = make_app(handle_chat=handle)
    store = agent.context.session_store = S.SessionStore(tmp_path / "s")
    TestClient(app, headers={"X-Ghost-Key": KEY}).post("/api/chat", json={"session_id": "k", "messages": [U("a long one")]})
    assert [(m["content"], m.get("stopped")) for m in store.get("k").messages] == [("a long one", None)]


def test_through_the_api(tmp_path):
    """Fails where the stop is not stored, the note does not reach the next request, or a client or the model sees the mark."""
    from fastapi.testclient import TestClient
    from tests._5ao_app import KEY, make_app
    got = []

    async def handle(body, *a, **kw):
        got.append(body)
        return (R._STOPPED_ALONE if len(got) == 1 else "Rain."), 1, "r"
    app, agent = make_app(handle_chat=handle)
    store = agent.context.session_store = S.SessionStore(tmp_path / "s")
    web = TestClient(app, headers={"X-Ghost-Key": KEY})

    def ask(*messages):
        r = web.post("/api/chat", json={"session_id": "k", "messages": list(messages)})
        assert r.status_code == 200, r.text
        return got[-1]
    ask(U("Look at my monitor."))
    assert store.get("k").messages[0].get("stopped") is True and len(store.get("k").messages) == 1
    assert S.SessionStore(tmp_path / "s").get("k").messages[0].get("stopped") is True          # from the file, too
    body = ask(U("weather?", stopped=True))
    assert '"Look at my monitor."' in body["_ghost_pause_note"]
    assert all(set(m) == {"role", "content"} for m in body["messages"])
    assert not store.get("k").messages[1].get("stopped")                       # not a client's to say
    assert "stopped" not in json.dumps(web.get("/api/sessions/k").json()["messages"])


def test_an_answered_request_is_not_marked(tmp_path):
    store = S.SessionStore(tmp_path / "s")
    store.append_turn("k", [U("a")], "half an answer", stopped=1)
    store.append_turn("k", [U("b")], "")
    store.append_turn("k", [], "half an answer to b", stopped=1, base_len=3, resent=U("b"))
    assert not any(m.get("stopped") for m in store.get("k").messages)


def test_a_page_that_sends_its_whole_history_keeps_the_mark(tmp_path):
    stored = [U("a"), A("b"), U("Look at my monitor.", stopped=True)]
    merged, new = S.merge_history_detail(stored, [U("a"), A("b"), U("Look at my monitor."), U("weather?")])
    assert '"Look at my monitor."' in S.history_notes(merged) and new == [U("weather?")]


def _web(tmp_path, outcomes):
    """An agent that ends its requests as told: "stop", "time", or a reply; ("…", added) delivers a message meanwhile."""
    from fastapi.testclient import TestClient
    from tests._5ao_app import KEY, make_app
    ends, got = iter(outcomes), []

    async def handle(body, *a, **kw):
        got.append(body)
        end = next(ends)
        if isinstance(end, tuple):
            end, added = end
            body["_queued_delivered"] = [U(added)]
        return {"stop": R._STOPPED_ALONE, "time": "_(Turn cancelled: hard limit of 900 s.)_"}.get(end, end), 1, "r"
    app, agent = make_app(handle_chat=handle)
    store = agent.context.session_store = S.SessionStore(tmp_path / "s")
    web = TestClient(app, headers={"X-Ghost-Key": KEY})

    def ask(text):
        r = web.post("/api/chat", json={"session_id": "k", "messages": [U(text)]})
        assert r.status_code == 200, r.text
        return got[-1]["_ghost_pause_note"]
    return ask, lambda: [(m["content"], bool(m.get("stopped"))) for m in store.get("k").messages], store, agent


def test_sent_again_and_then_stopped(tmp_path):
    """Fails where a request that ran out of time, sent again and stopped, stays an open question."""
    ask, rows, *_ = _web(tmp_path, ["time", "stop", "Rain."])
    ask("do a")
    assert rows() == [("do a", False)]
    ask("do a")
    assert rows() == [("do a", True)]
    assert '"do a"' in ask("weather?")


def test_sent_again_with_an_added_message_and_then_stopped(tmp_path):
    ask, rows, *_ = _web(tmp_path, ["time", ("stop", "and b")])
    ask("do a")
    ask("do a")
    assert rows() == [("do a", True), ("and b", True)]


def test_stopped_then_sent_again_and_answered(tmp_path):
    """Fails where a request that was answered at the second try is called cancelled for good."""
    ask, rows, *_ = _web(tmp_path, ["stop", ("Both done.", "and b"), "Rain."])
    ask("do a")
    ask("do a")
    assert rows() == [("do a", False), ("and b", False), ("Both done.", False)]
    assert ask("weather?") == ""


def test_stopped_then_sent_again_and_out_of_time(tmp_path):
    ask, rows, *_ = _web(tmp_path, ["stop", "time"])
    ask("do a")
    ask("do a")
    assert rows() == [("do a", False)]


def test_another_row_is_never_marked(tmp_path):
    """Fails where the row before this request gets the mark because its words were not compared."""
    store = S.SessionStore(tmp_path / "s")
    store.append_turn("k", [U("first")], "")
    assert store.append_turn("k", [], "", stopped=1, base_len=1, resent=U("other")) is False
    assert not store.get("k").messages[0].get("stopped")


def test_said_again_in_almost_the_same_words():
    assert S.stopped_note([U("Look at my PMI", stopped=True), U("look at my PMI.")]) == ""
    long = "Write the report about the harbour with all the prices of the last three years and send it "
    assert S.stopped_note([U(long + "to Elena", stopped=True), U(long + "to Markos")]) == ""
    assert "Look at my PMI" in S.stopped_note([U("Look at my PMI", stopped=True), U("Look at my PMI chart")])


def test_a_stop_that_is_stored_while_the_next_request_waits(tmp_path):
    """Fails where the note is not worked out again when the conversation is read again."""
    from fastapi.testclient import TestClient
    from tests._5ao_app import KEY, make_app
    notes = []

    async def handle(body, *a, **kw):
        notes.append(body["_ghost_pause_note"])
        store.append_turn("k", [U("Look at my monitor.")], "", stopped=1)
        R._stores_finished(agent)["k"] = 99
        await body["_history_refresh"]()
        notes.append(body["_ghost_pause_note"])
        return "Rain.", 1, "r"
    app, agent = make_app(handle_chat=handle)
    store = agent.context.session_store = S.SessionStore(tmp_path / "s")
    r = TestClient(app, headers={"X-Ghost-Key": KEY}).post("/api/chat", json={"session_id": "k", "messages": [U("weather?")]})
    assert r.status_code == 200 and notes[0] == "" and '"Look at my monitor."' in notes[1]
