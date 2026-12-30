"""§5BJ: the web server between the browser and the agent. Alerts that get through (or say they do not), one
alert per notice, plain words when the agent is away, and a stream cut by a restart.

Nothing here reaches a push service: `requests.post` is replaced, the signing and encryption are the real ones."""
import asyncio
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

os.environ.setdefault("GHOST_API_KEY", "an-invented-test-key")
ROOT = Path(__file__).resolve().parents[1]

import interface.server as server  # noqa: E402
from interface import webpush_notify as W  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from tests.helpers import eval_js  # noqa: E402
from tests.test_interface_batch3_2026_09_11 import _sw_env  # noqa: E402
from tests.test_interface_push_and_resume import _real_sub, _real_vapid_json  # noqa: E402

AUTH = {"X-Ghost-Key": server.GHOST_API_KEY}
APPLE, CHROME = "https://web.push.apple.com/", "https://fcm.googleapis.com/fcm/send/"
BAD_JWT = (403, '{"reason":"BadJwtToken"}')
OTHER_KEY = (400, '{"reason":"VapidPkHashMismatch"}')


@pytest.fixture(autouse=True)
def _no_chats_left_behind():
    yield
    server.active_chat_tasks.clear()


@pytest.fixture
def service(tmp_path, monkeypatch):
    """The push services. `answers[address]` = (status, body) or an exception; `sent` = (address, claims, key).
    Apple takes a contact as it does in the reports: not on localhost, not on a private name."""
    import requests
    s = SimpleNamespace(answers={}, sent=[], posts=[], default=(201, ""), delay=0.0)

    def post(url, data=None, headers=None, timeout=None, **kw):
        auth = headers.get("authorization") or headers.get("Authorization")
        claims = auth.split("t=")[1].split(",")[0].split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(claims + "=" * (-len(claims) % 4)))
        s.posts.append(SimpleNamespace(url=url, claims=claims, key=auth.split("k=")[1].split(",")[0], timeout=timeout))
        time.sleep(s.delay)
        a = s.answers.get(url, s.default)
        host = claims["sub"].rsplit("@", 1)[-1].replace("https://", "")
        if url.startswith(APPLE) and host.rsplit(".", 1)[-1] in ("localhost", "local", "internal", "invalid", "test"):
            a = BAD_JWT
        if isinstance(a, Exception):
            raise a
        return SimpleNamespace(status_code=a[0], reason="", text=a[1], headers={})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.delenv("GHOST_VAPID_SUB", raising=False)
    s.vapid = {k: v for k, v in _real_vapid_json().items() if k != "sub"}      # as the live file: no `sub`

    def keyfile(**more):
        (tmp_path / "vapid.json").write_text(json.dumps({**s.vapid, **more}))
        for name in ("_vapid_cache", "_vapid_signer"):
            monkeypatch.setattr(W, name, None)
    s.keyfile = keyfile
    keyfile()
    monkeypatch.setattr(W, "_VAPID_FILE", tmp_path / "vapid.json")
    monkeypatch.setattr(W, "_SUBS_FILE", tmp_path / "subs.json")
    monkeypatch.setattr(W, "_delivery", "unknown", raising=False)
    monkeypatch.setattr(W, "_sub_warned", False, raising=False)
    return s


def _left():
    return sorted(W._load_subs())


# ── the contact ─────────────────────────────────────────────────────────────
def test_with_no_contact_set_an_iphone_gets_the_alert(service):
    """Fails where the contact of a key file without one was `ghost@localhost`: Apple refused all 164 sends."""
    assert W.add_subscription(_real_sub(APPLE + "a"))
    assert W.broadcast("t", "b") == 1
    sub = service.posts[0].claims["sub"]
    assert sub.startswith("mailto:") and "localhost" not in sub and "ghost" not in sub


@pytest.mark.parametrize("env, file, used", [
    ("mailto:elena@example.org", "mailto:kos@example.net", "mailto:elena@example.org"),
    (None, "https://push.example.net/", "https://push.example.net"),
    ("", " mailto:kos@example.net ", "mailto:kos@example.net"),
    # not usable: the next one, and the send still goes out
    ("elena@example.org", "mailto:kos@example.net", "mailto:kos@example.net"),
    ("mailto:elena@localhost", None, None), ("mailto:elena@studio.local", "https://studio.internal", None),
    ("https://127.0.0.1", None, None), ("mailto:a@b", None, None), ("mailto:a b@example.org", None, None),
    ("https://example.org/contact", None, None), (None, 5, None), ("http://example.org", None, None)])
def test_the_contact_is_the_setting_then_the_file_then_neutral(service, monkeypatch, caplog, env, file, used):
    """Fails where a contact no push service takes went out as it was, or one it cannot sign stopped every send."""
    if env is not None:
        monkeypatch.setenv("GHOST_VAPID_SUB", env)
    service.keyfile(**({} if file is None else {"sub": file}))
    W.add_subscription(_real_sub(APPLE + "a"))
    assert W.broadcast("t", "b") == 1
    assert service.posts[-1].claims["sub"] == (used or W._DEFAULT_SUB)
    assert ("is not used" in caplog.text) == bool((env and used != env) or (file and used is None))


# ── what the page is told ───────────────────────────────────────────────────
def _vapid(c):
    return c.get("/api/push/vapid", headers=AUTH).json()


def test_the_page_learns_what_the_sends_met(service):
    """Fails where every send was refused and the page was told that alerts are on."""
    c = TestClient(server.app)
    d = _vapid(c)
    assert d["enabled"] is True and d["key"] == service.vapid["public_key_b64url"] and d["delivery"] == "unknown"
    a, b = _real_sub(APPLE + "a"), _real_sub(CHROME + "b")
    W.add_subscription(a), W.add_subscription(b)
    service.answers.update({APPLE + "a": BAD_JWT, CHROME + "b": (401, "")})
    W.broadcast("t", "b")
    assert _vapid(c)["delivery"] == "refused"
    # the page posts its old address at every load: nothing new
    c.post("/api/push/subscribe", headers=AUTH, json={"subscription": a})
    assert _vapid(c)["delivery"] == "refused"
    # one device reached is delivery
    service.answers[CHROME + "b"] = (201, "")
    W.broadcast("t", "b")
    assert _vapid(c)["delivery"] == "ok"
    # no answer is not a refusal: what is known stays
    service.answers[CHROME + "b"] = OSError("no route")
    W.broadcast("t", "b")
    assert _vapid(c)["delivery"] == "ok"


@pytest.mark.parametrize("answers, state", [
    ([BAD_JWT, (410, "")], "refused"), ([(410, "")], "unknown"), ([BAD_JWT, (503, "")], "unknown"),
    ([(500, "")], "unknown"), ([OTHER_KEY], "refused"), ([(429, "")], "unknown")])
def test_refused_means_every_device_left_was_refused(service, answers, state):
    """Fails where a push service that is down, or a device that left, read as "this server is refused"."""
    for i, a in enumerate(answers):
        W.add_subscription(_real_sub(f"{APPLE}{i}"))
        service.answers[f"{APPLE}{i}"] = a
    W.broadcast("t", "b")
    assert W.delivery_state() == state


def test_a_new_device_or_none_left_ends_the_refused_state(service):
    """Fails where one refusal silenced the notices for good."""
    service.default = BAD_JWT
    W.add_subscription(_real_sub(APPLE + "a")); W.broadcast("t", "b")
    W.add_subscription(_real_sub(APPLE + "b"))
    assert W.delivery_state() == "unknown"
    W.broadcast("t", "b")
    assert W.delivery_state() == "refused"
    W.remove_subscription(APPLE + "a")
    assert W.delivery_state() == "refused"
    W.remove_subscription(APPLE + "b")
    assert W.delivery_state() == "unknown"


def test_the_key_a_device_gets_is_the_one_that_signs(service):
    """Fails where a key file with halves of two pairs gave the devices a key nothing here signs for."""
    service.keyfile(public_key_b64url=_real_vapid_json()["public_key_b64url"])
    W.add_subscription(_real_sub(APPLE + "a")); W.broadcast("t", "b")
    assert W.public_key() == service.posts[0].key == service.vapid["public_key_b64url"]


# ── who is dropped ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("answers, left", [
    ({APPLE + "a": BAD_JWT, CHROME + "b": (201, "")}, [APPLE + "a", CHROME + "b"]),       # Apple's quarrel is with us
    ({APPLE + "a": OTHER_KEY, CHROME + "b": (201, "")}, [CHROME + "b"]),                   # its own words: another key
    ({CHROME + "a": (403, "the VAPID credentials in the authorization header do not correspond to the credentials "
                          "used to create the subscriptions."), APPLE + "b": (201, "")}, [APPLE + "b"]),
    ({APPLE + "a": BAD_JWT, APPLE + "b": (201, "")}, [APPLE + "b"]),                       # the same service took ours
    ({APPLE + "a": OTHER_KEY, CHROME + "b": OTHER_KEY}, [CHROME + "b", APPLE + "a"]),      # nobody took it: our key
    ({APPLE + "a": (410, ""), CHROME + "b": BAD_JWT}, [CHROME + "b"])])
def test_a_refusal_drops_a_device_only_when_it_is_the_devices(service, answers, left):
    """Fails where Apple refused our contact, Chrome's service took it, and the iPhone was dropped as stale."""
    for ep in answers:
        W.add_subscription(_real_sub(ep))
    service.answers.update(answers)
    W.broadcast("t", "b")
    assert _left() == sorted(left)


def test_a_store_that_cannot_be_written_does_not_undo_a_send(service, monkeypatch):
    """Fails where a dead device that could not be removed made the send look failed: it went out again."""
    W.add_subscription(_real_sub(APPLE + "a")), W.add_subscription(_real_sub(APPLE + "b"))
    service.answers[APPLE + "a"] = (410, "")
    monkeypatch.setattr(W, "_save_subs", lambda s: (_ for _ in ()).throw(OSError("read-only")))
    assert W.broadcast("t", "b") == 1


# ── the test alert ──────────────────────────────────────────────────────────
def _subscribe(ep, **more):
    r = TestClient(server.app).post("/api/push/subscribe", headers=AUTH,
                                    json={"subscription": _real_sub(ep), "page": "dash", **more})
    assert r.status_code == 200
    return r.json()


def test_only_an_asked_test_sends_and_only_to_this_device(service):
    """Fails where every page load sent an alert, or turning alerts on for one device rang the others."""
    W.add_subscription(_real_sub(APPLE + "other"))
    assert _subscribe(APPLE + "a") == {"ok": True, "count": 2, "test": None}
    assert _subscribe(APPLE + "a", test="yes")["test"] is None and not service.posts
    assert _subscribe(APPLE + "a", test=True) == {"ok": True, "count": 2, "test": {"sent": True}}
    assert [p.url for p in service.posts] == [APPLE + "a"] and W.delivery_state() == "ok"


@pytest.mark.parametrize("answer, stale, words, kept", [
    (BAD_JWT, False, "refuses this server (403 BadJwtToken).", True), ((410, ""), True, "no longer knows", False),
    (OTHER_KEY, True, "another key", False), ((500, ""), False, "did not take the alert (500).", True),
    (OSError("https://web.push.apple.com/secret"), False, "did not take the alert.", True)])
def test_a_test_that_fails_says_why_and_whether_to_subscribe_again(service, answer, stale, words, kept):
    """Fails where turning alerts on said "on" while the push service took nothing."""
    service.default = answer
    d = _subscribe(APPLE + "a", test=True)
    assert d["test"]["sent"] is False and d["test"]["stale"] is stale and words in d["test"]["reason"]
    assert "secret" not in d["test"]["reason"]
    assert (_left() == [APPLE + "a"]) is kept
    assert W.delivery_state() == ("refused" if answer is BAD_JWT else "unknown")


def test_one_refused_test_does_not_outweigh_a_device_that_works(service):
    """Fails where a phone that cannot be reached stopped the alerts of the computer that can."""
    W.add_subscription(_real_sub(CHROME + "b")); W.broadcast("t", "b")
    service.answers[APPLE + "a"] = BAD_JWT
    assert _subscribe(APPLE + "a", test=True)["test"]["sent"] is False
    assert W.delivery_state() == "ok"


def test_a_test_without_an_answer_ends(service, monkeypatch):
    """Fails where the page waited as long as the push service liked."""
    monkeypatch.setattr(W, "TEST_TIMEOUT_S", 0.3)
    service.delay = 1.5
    t = time.monotonic()
    W.add_subscription(_real_sub(APPLE + "a"))

    async def go():
        return await W.send_test_async(APPLE + "a"), time.monotonic() - t
    d, took = asyncio.run(go())
    assert d == {"sent": False, "reason": "The push service did not answer in time.", "stale": False} and took < 1.2
    assert service.posts[0].timeout == 0.3


def test_a_server_without_a_key_says_so(service, monkeypatch, tmp_path):
    """Fails where a missing key file read as a dead device, and the page subscribed again and again."""
    monkeypatch.setattr(W, "_VAPID_FILE", tmp_path / "none.json")
    d = _subscribe(APPLE + "a", test=True)["test"]
    assert d["sent"] is False and d["stale"] is False and "no usable key" in d["reason"]


# ── the notices of the agent ────────────────────────────────────────────────
class _Agent:
    """The agent's notice ledger behind its two routes."""
    def __init__(self, *notes):
        self.notes, self.at, self.asked, self.acks, self.ack_status = [], 0, 0, [], 200
        for n in notes:
            self.add(n)

    def add(self, text, age=0.0):
        self.notes.append({"ts": time.time() - age, "phase": "job", "summary": text})

    async def get(self, url, params=None, **kw):
        self.asked += 1
        return httpx.Response(200, json={"enabled": True, "watermark": min(len(self.notes), self.at + params["limit"]),
                                         "records": self.notes[self.at:self.at + params["limit"]]})

    async def post(self, url, json=None, **kw):
        self.acks.append(json["watermark"])
        if self.ack_status == 200:
            self.at = json["watermark"]
        return httpx.Response(self.ack_status, json={})


def _poll(monkeypatch, agent, cycles, each=None, send=None):
    """`cycles` rounds of the real poller; `each(i)` before round i; `send(text)` = the status a device's service
    answers for that text. Returns the payloads the devices got."""
    import pywebpush
    got, n = [], [0]
    real = pywebpush.webpush

    def one(**kw):
        p = json.loads(kw["data"])
        status = send(p["body"]) if send else None
        if status and status > 202:
            raise pywebpush.WebPushException("no", response=SimpleNamespace(status_code=status, text=""))
        out = None if status else real(**kw)
        got.append(p)
        return out

    async def nap(_):
        n[0] += 1
        if n[0] > cycles:
            raise asyncio.CancelledError
        if each:
            each(n[0])
    monkeypatch.setattr(pywebpush, "webpush", one)
    monkeypatch.setattr(server, "_get_http_client", lambda: agent)
    monkeypatch.setattr(server.asyncio, "sleep", nap)
    asyncio.run(server._notify_push_poller())
    return got


def test_while_every_send_is_refused_the_server_does_not_pose_as_a_client(service, monkeypatch):
    """Fails where the poller went on asking, and the agent told the owner his phone would get the notice."""
    W.add_subscription(_real_sub(APPLE + "a"))
    service.default = BAD_JWT
    agent = _Agent("one")
    got = _poll(monkeypatch, agent, 30)
    assert agent.asked == 1 and got == [] and agent.acks == []           # kept at the agent, not thrown away


@pytest.mark.parametrize("wake", ["a send works", "a new device"])
def test_the_notices_go_out_once_sends_work_again(service, monkeypatch, wake):
    """Fails where the server had to be restarted before an alert came again, or what had waited was lost."""
    W.add_subscription(_real_sub(APPLE + "a"))
    service.default = BAD_JWT
    agent = _Agent("one", "two")

    def each(i):
        if i == 6:
            service.default = (201, "")
            if wake == "a send works":
                W.broadcast("Ghost", "Reply ready")
            else:
                W.add_subscription(_real_sub(APPLE + "b"))
    got = _poll(monkeypatch, agent, 9, each)
    texts = [p["body"] for p in got if p["tag"] == "ghost-notify"]
    assert sorted(set(texts)) == ["one", "two"] and agent.acks == [2]


def test_one_notice_that_fails_holds_back_no_other_and_repeats_none(service, monkeypatch):
    """Fails where the second of three failed: the first went out ten times more, the third never."""
    W.add_subscription(_real_sub(APPLE + "a"))
    agent = _Agent("one", "two", "three")
    got = _poll(monkeypatch, agent, 12, send=lambda text: 503 if text == "two" else 201)
    assert [p["body"] for p in got] == ["one", "three"] and agent.acks[0] == 3


def test_a_refusal_after_a_long_outage_throws_nothing_away(service, monkeypatch):
    """Fails where the tenth try in a row was a refusal, and the notices that wait for a working send were given up."""
    W.add_subscription(_real_sub(APPLE + "a"))
    agent, tries = _Agent("one"), []
    _poll(monkeypatch, agent, 12, send=lambda text: tries.append(1) or (503 if len(tries) < 10 else 403))
    assert len(tries) == 10 and agent.acks == []


def test_a_position_the_agent_could_not_save_repeats_no_alert(service, monkeypatch):
    """Fails where a refused acknowledgement sent every notice of the batch again."""
    W.add_subscription(_real_sub(APPLE + "a"))
    agent = _Agent("one", "two")
    agent.ack_status = 503

    def each(i):
        if i == 4:
            agent.ack_status = 200
        if i == 5:
            agent.add("three")
    got = _poll(monkeypatch, agent, 6, each)
    assert [p["body"] for p in got] == ["one", "two", "three"] and agent.at == 3


def test_the_same_words_twice_are_two_notices(service, monkeypatch):
    """Fails where a second notice with the text of the first was taken for the first."""
    W.add_subscription(_real_sub(APPLE + "a"))
    agent = _Agent("backup done")
    got = _poll(monkeypatch, agent, 4, lambda i: agent.add("backup done") if i == 3 else None)
    assert len(got) == 2 and got[0]["key"] != got[1]["key"]


def test_what_waited_for_days_is_not_pushed_and_a_nights_notices_are(service, monkeypatch):
    """Fails where alerts that work again after weeks brought the weeks along; quiet hours still deliver."""
    W.add_subscription(_real_sub(APPLE + "a"))
    agent = _Agent()
    for i in range(6):
        agent.add(f"old {i}", age=3 * 86400)
    agent.add("last night", age=9 * 3600)
    got = _poll(monkeypatch, agent, 2)
    assert [p["body"] for p in got] == ["last night"] and agent.at == 7


# ── the worker of the page ──────────────────────────────────────────────────
_SHOW = """
const shown = []; self.registration.showNotification = async (t, o) => { shown.push(o); };
async function push(d) { const e = evt({ data: { json: () => d } }); h('push', e); await Promise.all(e._waits); }
"""


def test_two_notices_stand_side_by_side_and_a_click_names_the_kind():
    """Fails where every notice took the place of the one before it, silently; the page still gets `ghost-notify`,
    the word it opens its list for."""
    out = eval_js(_sw_env(server._render_sw()) + _SHOW + """
await push({ title: 'G', body: '1', url: '/', tag: 'ghost-notify', key: 'k1' });
await push({ title: 'G', body: '2', url: '/', tag: 'ghost-notify', key: 'k2' });
await push({ title: 'G', body: '3', url: '/', tag: 'ghost-turn-1' });
await push({});
const said = []; globalThis.__clients = [{ url: 'https://ghost.test/dash', focus: async () => {}, postMessage: (m) => said.push(m) }];
for (const o of [shown[0], shown[2], { tag: 'ghost-notify', data: { url: '/' } }]) {
  const e = evt({ notification: { close() {}, tag: o.tag, data: o.data } }); h('notificationclick', e); await Promise.all(e._waits); }
""", "({ tags: shown.map((o) => o.tag), said: said.map((m) => m.tag) })")
    assert out["tags"][0] != out["tags"][1] and out["tags"][2:] == ["ghost-turn-1", "ghost"]
    assert out["said"] == ["ghost-notify", "ghost-turn-1", "ghost-notify"]


def test_any_file_the_worker_keeps_retires_the_old_copies(tmp_path):
    """Fails where a new three.js never arrived: it is loaded without a version and was not in the stamp."""
    (tmp_path / "vendor" / "three" / "jsm").mkdir(parents=True), (tmp_path / "dash").mkdir()
    (tmp_path / "sw.js").write_text("")
    deep, dash = tmp_path / "vendor/three/jsm/Pass.js", tmp_path / "dash/ui.js"
    deep.write_text("1"), dash.write_text("1")
    a = server._sw_build_stamp(["/"], tmp_path)
    assert a == server._sw_build_stamp(["/"], tmp_path) != server._sw_build_stamp(["/", "/x"], tmp_path)
    dash.write_text("22")                       # the worker does not keep the dashboard's files
    assert server._sw_build_stamp(["/"], tmp_path) == a
    deep.write_text("22")
    assert server._sw_build_stamp(["/"], tmp_path) != a


def test_the_dashboard_has_the_offline_page_too():
    """Fails where the dashboard opened without a network showed the browser's own error."""
    out = eval_js(_sw_env(server._render_sw()) + """
globalThis.fetch = async () => { throw new TypeError('offline'); };
const e = evt({ request: { method: 'GET', url: 'https://ghost.test/dash?x=1', mode: 'navigate' } }); h('fetch', e);
const r = e.response ? await e.response : null, t = r ? await r.text() : '';
""", "({ status: r && r.status, said: t.includes('Ghost is unreachable') })")
    assert out == {"status": 503, "said": True}


# ── words when the agent is away ────────────────────────────────────────────
def _agent_answers(monkeypatch, fn):
    client = httpx.AsyncClient(transport=httpx.MockTransport(fn))
    monkeypatch.setattr(server, "_get_http_client", lambda: client)


def _chat():
    r = TestClient(server.app).post("/api/chat", headers=AUTH, json={
        "stream": True, "messages": [{"role": "user", "content": "hello"}]})
    line = next(ln for ln in r.text.splitlines() if ln.startswith("data: {\"error\""))
    return json.loads(line[6:])["error"]["message"]


def _raises(exc):
    def fn(req):
        raise exc
    return fn


@pytest.mark.parametrize("exc, words", [
    (httpx.ConnectError("All connection attempts failed"), "The agent is unreachable; it may be restarting."),
    (httpx.ConnectTimeout(""), "The agent is unreachable; it may be restarting."),
    (httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
     "The connection to the agent was lost"),
    (httpx.ReadError(""), "The connection to the agent was lost")])
def test_an_agent_that_is_away_is_said_in_words(monkeypatch, exc, words):
    """Fails where the chat said "upstream chat failed: All connection attempts failed" at every restart."""
    _agent_answers(monkeypatch, _raises(exc))
    assert _chat().startswith(words)
    r = TestClient(server.app).get("/api/health", headers=AUTH)
    assert r.status_code == 502 and r.json()["error"].startswith(words)


def test_an_error_the_agent_worded_reaches_the_chat_as_its_sentence(monkeypatch):
    """Fails where the chat showed `{"detail": ...}`, or a long error cut in the middle of its JSON."""
    whole = json.dumps({"detail": "A workspace is being loaded. " + "x" * 900}).encode()

    async def parts():
        yield whole[:600]
        yield whole[600:]
    _agent_answers(monkeypatch, lambda req: httpx.Response(409, content=parts()))
    said = _chat()
    assert said.startswith("The agent answered with an error (HTTP 409): A workspace is being loaded. x") and "{" not in said


def test_a_speech_host_that_drops_the_line_is_not_called_the_agent(monkeypatch):
    """Fails where a broken line to the speech server read "The connection to the agent was lost"."""
    async def broken(*a, **k):
        raise httpx.ReadError("x")
    monkeypatch.setattr(server.voice, "transcribe", broken)
    r = TestClient(server.app).post("/api/stt", headers=AUTH, files={"file": ("a.wav", b"1")})
    assert r.status_code == 502 and "agent" not in r.json()["error"]


# ── a restart in the middle of a reply ──────────────────────────────────────
_APP = '''
import asyncio, httpx, json
import interface.server as s
async def answer(req):
    if req.url.path != "/api/chat":
        return httpx.Response(200, json={"path": req.url.path})
    async def gen():
        i = 0
        while True:
            yield b'data: ' + json.dumps({"choices": [{"delta": {"content": "w%d " % i}}]}).encode() + b"\\n\\n"
            i += 1
            await asyncio.sleep(0.1)
    return httpx.Response(200, content=gen())
s.SHARED_HTTP_CLIENT = httpx.AsyncClient(transport=httpx.MockTransport(answer))
app = s.app
'''


def test_a_restart_cuts_a_running_reply_after_the_grace_and_the_page_can_tell(tmp_path):
    """Fails where the server closed its port and waited for the last reply to end: the page was unreachable as
    long as the reply ran. With `--timeout-graceful-shutdown` it goes down in that time; the cut stream has no
    end marker (a half reply is not taken for a whole one) and the next server answers the page's question
    about the request with "exists: false", from where it reads the stored conversation."""
    (tmp_path / "cutapp.py").write_text(_APP)
    with socket.socket() as q:
        q.bind(("127.0.0.1", 0))
        port = q.getsockname()[1]
    env = {**os.environ, "GHOST_API_KEY": "an-invented-test-key", "PYTHONPATH": f"{tmp_path}{os.pathsep}{ROOT}",
           "GHOST_AGENT_LOG": str(tmp_path / "agent.log"), "GHOST_PUSH_SUBS_FILE": str(tmp_path / "s.json"),
           "GHOST_VAPID_FILE": str(tmp_path / "v.json"), "GHOST_UI_PREFS_FILE": str(tmp_path / "p.json")}
    base, head = f"http://127.0.0.1:{port}", {"X-Ghost-Key": "an-invented-test-key"}
    log = open(tmp_path / "out.txt", "w+")

    def start():
        p = subprocess.Popen([sys.executable, "-m", "uvicorn", "cutapp:app", "--port", str(port),
                              "--timeout-graceful-shutdown", "1"], env=env, stdout=log, stderr=log)
        for _ in range(200):
            try:
                httpx.get(base + "/api/interface/health", headers=head, timeout=2)
                return p
            except httpx.TransportError:
                time.sleep(0.1)
        p.kill()
        log.seek(0)
        raise AssertionError(log.read()[-2000:])
    first = start()
    second = None
    try:
        text, cut = "", False
        with httpx.stream("POST", base + "/api/chat", headers=head, timeout=20, json={
                "stream": True, "messages": [{"role": "user", "content": "hello"}]}) as r:
            tid = r.headers["x-task-id"]
            try:
                for part in r.iter_text():
                    if not text:
                        first.send_signal(signal.SIGTERM)
                        t = time.monotonic()
                    text += part
            except httpx.TransportError:
                cut = True
        assert first.wait(timeout=10) is not None and time.monotonic() - t < 6
        assert "w0" in text and "[DONE]" not in text and cut
        second = start()                                            # the port is free
        assert httpx.get(f"{base}/api/chat/task/{tid}/state", headers=head).json() == {"exists": False}
        assert httpx.get(base + "/api/sessions/s1", headers=head).json() == {"path": "/api/sessions/s1"}
        log.seek(0)
        assert "Task was destroyed" not in log.read()
    finally:
        for p in (first, second):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()
        log.close()


def test_the_servers_own_log_has_no_line_per_question_to_the_agent(tmp_path):
    """Fails where 96 % of a log file that nothing rotates was "HTTP Request: GET …/api/health 200 OK"."""
    env = {**os.environ, "GHOST_API_KEY": "an-invented-test-key", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-c", (
        "import interface.server as s, logging\n"
        "logging.getLogger('httpx').info('HTTP Request: x')\nlogging.getLogger('httpx').warning('odd')\n"
        "s.logger.info('ours')")], env=env, capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert "HTTP Request" not in r.stderr and "odd" in r.stderr and "ours" in r.stderr
