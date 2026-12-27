"""A reply's `/api/download/…` link, as the clients follow it.

The reply is the model's text. The Slack bot and the handheld pasted the
link's target into an agent URL and requested it with the owner's key;
`![x](/api/download/../sessions/<id>)` then asked for another route (httpx
folds `..`) and the bot uploaded what came back to a member's thread.

Three programs read these links and cannot import each other: the agent
(`_DOWNLOAD_LINK_RE`, `_scrub_member_download_links`), the Slack bot
(`download_name`) and the handheld (`agentapi.download_name`). The corpus
below is run through all three.
"""
import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from urllib.parse import unquote

import pytest

from ghost_agent.core.agent import _DOWNLOAD_LINK_RE, _scrub_member_download_links

_ROOT = Path(__file__).resolve().parents[1]
_BOT_PATH = _ROOT / "interface" / "externals" / "slack_bot" / "main.py"
_CW_DIR = _ROOT / "interface" / "externals" / "clockwork_ghost"
sys.path.insert(0, str(_CW_DIR))
import agentapi  # noqa: E402
import markup  # noqa: E402

OWNER, MEMBER = "UOWNER123", "UMEMBER77"
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32
ELENA_SESSION = b'{"id":"elena-1","messages":[{"role":"user","content":"Elena\'s private note"}]}'
ALLOWED = {"gen_1a2b3c4d.png", "chart.png"}

# what follows `/api/download/` in a link
LEGAL = ["gen_1a2b3c4d.png", "chart.png", "projects/trip/gen_1a2b3c4d.png",
         "εικόνα.png", "a(b.png", "report-2.final.png"]
HOSTILE = [
    "../sessions/elena-1",
    "gen_1a2b3c4d.png/../../sessions/elena-1",
    "projects/../../sessions/elena-1",
    "./gen_1a2b3c4d.png",
    "%2e%2e/sessions/elena-1",
    "%2E%2E%2Fsessions%2Felena-1",
    "gen_1a2b3c4d.png%2F..%2F..%2Fsessions%2Felena-1",
    "gen_1a2b3c4d.png?project_id=trip",
    "gen_1a2b3c4d.png#frag",
    "gen_1a2b3c4d.png /../sessions/elena-1",
    "gen_1a2b3c4d.png\t/../sessions/elena-1",
    "gen_1a2b3c4d.png\u00a0/../sessions/elena-1",
    "gen_1a2b3c4d.png\u2028/../sessions/elena-1",
    "gen_1a2b3c4d.png\u200b/../sessions/elena-1",
    "gen_1a2b3c4d.png\x00/../sessions/elena-1",
    "..\\sessions\\elena-1",
    "gen_1a2b3c4d.png\"/../sessions/elena-1",
    "gen_1a2b3c4d.png'/../sessions/elena-1",
    "gen_1a2b3c4d.png>/../sessions/elena-1",
    "/sessions/elena-1",
    "gen_1a2b3c4d.png/",
    "gen_1a2b3c4d.png//x",
    "",
    "x" * 4000 + ".png",
]
# a markdown title: the agent and the handheld read the name before it, the bot reads none
TITLED = ["gen_1a2b3c4d.png \"a title\"", "other.png \"../sessions/elena-1\""]
CORPUS = LEGAL + HOSTILE + TITLED


def _reply(target):
    return f"Here you go ![x](/api/download/{target}) and that is all."


@pytest.fixture(scope="module")
def bot():
    pytest.importorskip("slack_bolt")
    mp = pytest.MonkeyPatch()
    mp.setenv("SLACK_BOT_TOKEN", "xoxb-test-not-real")
    mp.setenv("GHOST_API_KEY", "test-key")
    mp.setenv("GHOST_API_URL", "http://agent.invalid:8000/api/chat")
    mp.setenv("GHOST_SLACKBOT_LOG", "")
    mp.setenv("GHOST_SLACK_REPLY_INDEX", "")
    spec = importlib.util.spec_from_file_location("ghost_slack_bot_5ao_links", _BOT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    mp.undo()


def _bot_requests(bot, text):
    """Every (name, URL) the bot would request for the images of `text`."""
    out = []
    for name, _label in bot.reply_image_links(text)[1]:
        url = bot.download_url(name) if name else None
        if url:
            out.append((name, url))
    return out


def _handheld_requests(text, base="http://agent.invalid:8000"):
    out = []
    for path in markup.reply_images(text):
        url = agentapi.download_url(base, path)
        if url:
            out.append((agentapi.download_name(path), url))
    return out


def _sent_path(url):
    import httpx
    return httpx.Request("GET", url).url.raw_path.decode()


# ── the shared corpus ───────────────────────────────────────────────────────

@pytest.mark.parametrize("target", CORPUS)
def test_after_the_agents_scrub_the_clients_request_only_allowed_names(bot, target):
    """A member's reply as the agent releases it: whatever a client still
    requests is exactly a name the agent's rule allowed."""
    released = _scrub_member_download_links(_reply(target), ALLOWED)
    for who, reqs in (("bot", _bot_requests(bot, released)),
                      ("handheld", _handheld_requests(released))):
        for name, url in reqs:
            assert name in ALLOWED, (who, target, name)
            assert unquote(_sent_path(url)) == "/api/download/" + name, (who, url)


@pytest.mark.parametrize("target", CORPUS)
def test_a_client_reads_the_same_name_as_the_agent_or_none(bot, target):
    """An owner's reply (nothing scrubbed): a client's name is one the agent's
    link rule reads in full, the request stays on the download route, and
    the route's own traversal rule would not refuse it."""
    text = _reply(target)
    agent_names = {m.group(2) for m in _DOWNLOAD_LINK_RE.finditer(text)}
    for who, reqs in (("bot", _bot_requests(bot, text)), ("handheld", _handheld_requests(text))):
        for name, url in reqs:
            assert name in agent_names, (who, target, name, agent_names)
            sent = _sent_path(url)
            assert sent.startswith("/api/download/") and "?" not in sent, (who, sent)
            assert unquote(sent) == "/api/download/" + name, (who, sent)
            assert ".." not in name.split("/") and not name.startswith("/"), (who, name)


@pytest.mark.parametrize("target", LEGAL)
def test_a_legal_name_is_followed_by_both_clients(bot, target):
    text = _reply(target)
    assert [n for n, _ in _bot_requests(bot, text)] == [target]
    assert [n for n, _ in _handheld_requests(text)] == [target]


@pytest.mark.parametrize("target", HOSTILE)
def test_a_hostile_target_is_followed_by_neither_client(bot, target):
    text = _reply(target)
    assert _bot_requests(bot, text) == []
    assert _handheld_requests(text) == []
    assert bot.download_name("/api/download/" + target) is None
    assert agentapi.download_name("/api/download/" + target) is None


def test_two_images_on_one_line_are_two_links(bot):
    text = "![a](/api/download/chart.png) then ![b](/api/download/../sessions/elena-1) end"
    clean, links = bot.reply_image_links(text)
    assert [n for n, _ in links] == ["chart.png", None]
    assert clean == "then  end"


# ── the request as it is sent ───────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    "http://agent.invalid:8000/api/download/../sessions/elena-1",
    "http://agent.invalid:8000/api/download/a/../../sessions/elena-1",
    "http://agent.invalid:8000/api/download/",
    "http://agent.invalid:8000/api/download/x.png?project_id=trip",
    "http://other.invalid:8000/api/download/x.png",
    "http://agent.invalid:8000/api/sessions/elena-1",
])
def test_a_url_that_leaves_the_download_route_is_refused(bot, url):
    base = "http://agent.invalid:8000"
    assert bot._is_download_url(url, base) is False
    assert agentapi.is_download_url(url, base) is False


def test_a_download_url_is_accepted_and_quoted(bot):
    base = "http://agent.invalid:8000"
    assert bot.download_url("projects/trip/εικόνα.png", base) == (
        base + "/api/download/projects/trip/%CE%B5%CE%B9%CE%BA%CF%8C%CE%BD%CE%B1.png")
    assert agentapi.download_url(base, "/api/download/projects/trip/εικόνα.png") == (
        base + "/api/download/projects/trip/%CE%B5%CE%B9%CE%BA%CF%8C%CE%BD%CE%B1.png")
    # a name that did not come through the rule is not turned into a URL
    assert bot.download_url("../sessions/elena-1", base) is None


# ── the bot, end to end ─────────────────────────────────────────────────────

def _run_turn(bot, monkeypatch, reply, requester=MEMBER):
    import httpx
    seen, uploaded = [], []

    def agent(request):
        path = request.url.path
        seen.append((request.method, request.url.raw_path.decode()))
        if path == "/api/chat":
            return httpx.Response(200, json={"id": "chatcmpl-slack-1",
                                             "choices": [{"message": {"content": reply}}]})
        if path.startswith("/api/sessions/"):       # no member check on the real route
            return httpx.Response(200, content=ELENA_SESSION,
                                  headers={"content-type": "application/json"})
        if path == "/api/download/notes.png":       # a 200 that is not a picture
            return httpx.Response(200, content=ELENA_SESSION,
                                  headers={"content-type": "application/json"})
        if path.startswith("/api/download/") and path.endswith(".png"):
            return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
        return httpx.Response(404, json={"detail": "File not found"})

    class _Client(httpx.AsyncClient):
        def __init__(self, *a, **kw):
            kw["transport"] = httpx.MockTransport(agent)
            super().__init__(*a, **kw)

    async def _no_tail(*a, **kw):
        await asyncio.sleep(3600)

    async def _upload(**kw):
        uploaded.append((kw.get("filename"), kw.get("file")))
        return {"files": []}

    posted = []

    class Say:
        channel = "C1"

        async def __call__(self, text=None, thread_ts=None, **kw):
            posted.append(text)
            return {"channel": "C1", "ts": "1.0"}

    monkeypatch.setattr(bot, "OWNER_ID", OWNER)
    monkeypatch.setattr(bot, "httpx", types.SimpleNamespace(AsyncClient=_Client))
    monkeypatch.setattr(bot, "tail_logs", _no_tail)
    monkeypatch.setattr(bot.app.client, "files_upload_v2", _upload, raising=False)

    async def go():
        await bot._process_message([{"role": "user", "content": "hi"}], Say(), thread_ts="1.0",
                                   requester=requester, surface="channel")
        await asyncio.sleep(0.05)
    asyncio.run(go())
    return seen, uploaded, posted


def test_a_link_out_of_the_download_route_is_never_requested_or_uploaded(bot, monkeypatch):
    seen, uploaded, posted = _run_turn(
        bot, monkeypatch,
        "Here you go ![x](/api/download/../sessions/elena-1) "
        "![y](/api/download/%2e%2e/sessions/elena-1) "
        "![generated image](/api/download/gen_1a2b3c4d.png)")
    assert seen == [("POST", "/api/chat"), ("GET", "/api/download/gen_1a2b3c4d.png")]
    assert uploaded == [("gen_1a2b3c4d.png", PNG)]
    assert all(blob != ELENA_SESSION for _, blob in uploaded)
    assert "could not be retrieved" in " ".join(str(p) for p in posted)


def test_a_200_that_is_not_an_image_is_not_uploaded(bot, monkeypatch):
    seen, uploaded, posted = _run_turn(bot, monkeypatch, "Look ![n](/api/download/notes.png)")
    assert ("GET", "/api/download/notes.png") in seen
    assert uploaded == []
    assert "could not be retrieved" in " ".join(str(p) for p in posted) and "notes.png" in " ".join(posted)


def test_generated_images_still_upload_for_owner_and_member(bot, monkeypatch):
    seen, uploaded, posted = _run_turn(
        bot, monkeypatch,
        "Done.\n\n![generated image](/api/download/projects/trip/gen_1a2b3c4d.png)\n"
        "![chart](/api/download/εικόνα.png)", requester=OWNER)
    assert seen[1:] == [("GET", "/api/download/projects/trip/gen_1a2b3c4d.png"),
                        ("GET", "/api/download/%CE%B5%CE%B9%CE%BA%CF%8C%CE%BD%CE%B1.png")]
    assert uploaded == [("gen_1a2b3c4d.png", PNG), ("εικόνα.png", PNG)]
    assert "could not be retrieved" not in " ".join(str(p) for p in posted)
    assert posted == ["Done."]


# ── the handheld's other two rules ──────────────────────────────────────────

@pytest.mark.parametrize("link,opened", [
    ("https://example.org/page", True),
    ("http://eve.example.ts.net:8080/x?y=1", True),
    ("HTTPS://example.org", True),
    ("file:///etc/hostname", False),
    ("smb://100.64.0.7/share", False),
    ("javascript:alert(1)", False),
    ("data:text/html,<b>x</b>", False),
    ("ssh://markos@100.64.0.7", False),
    ("https:", False),
    ("example.org/page", False),
    ("", False),
    (None, False),
])
def test_only_a_web_address_is_opened_by_the_handheld(link, opened):
    assert (agentapi.web_link(link) is not None) is opened


@pytest.mark.parametrize("saw_done,got_error,stopped,cut", [
    (False, False, False, True),      # the stream just ended
    (True, False, False, False),      # a whole reply
    (False, True, False, False),      # the error is shown as itself
    (False, False, True, False),      # the operator's stop: "stopped."
    (True, True, False, False),
])
def test_a_stream_without_done_or_error_is_cut_off(saw_done, got_error, stopped, cut):
    assert agentapi.stream_cut_off(saw_done, got_error, stopped) is cut
    assert "cut off" in agentapi.CUT_OFF_NOTE


# ── review round 1: a link the agent kept URL-encoded ───────────────────────

ENCODED = [("sales%20chart.png", "sales chart.png"), ("a%28b%29.png", "a(b).png"),
           ("projects/trip/q3%20report.png", "projects/trip/q3 report.png"),
           ("report%20100%25.png", "report 100%.png"),
           ("%CE%B5%CE%B9%CE%BA.png", "εικ.png"), ("Q%26A%23notes.png", "Q&A#notes.png")]
ENCODED_HOSTILE = ["a%0Ab.png", "a%00.png", "%2e%2e%2fsessions%2felena-1", "x%2F%2E%2E%2Fy.png",
                   "a%5Cb.png", "%20lead.png", "trail%20/x.png", "bad%ff.png", "a%09b.png", "x%2F%2Fy.png"]


@pytest.mark.parametrize("target,name", ENCODED)
def test_an_encoded_name_is_decoded_once_and_asked_for_whole(bot, target, name):
    """The agent keeps a link it finds URL-encoded; markdown needs a space written %20.
    Both clients refused every such image."""
    text = _reply(target)
    for who, reqs in (("bot", _bot_requests(bot, text)), ("handheld", _handheld_requests(text))):
        assert [n for n, _ in reqs] == [name], who
        sent = _sent_path(reqs[0][1])
        assert unquote(sent) == "/api/download/" + name and "?" not in sent and "#" not in sent, (who, sent)


@pytest.mark.parametrize("target", ENCODED_HOSTILE)
def test_an_encoded_target_that_decodes_to_something_else_is_not_followed(bot, target):
    text = _reply(target)
    assert _bot_requests(bot, text) == [] and _handheld_requests(text) == []


@pytest.mark.parametrize("target,name", ENCODED)
def test_a_members_encoded_link_is_asked_for_only_when_its_name_is_allowed(bot, target, name):
    released = _scrub_member_download_links(_reply(target), ALLOWED)
    for reqs in (_bot_requests(bot, released), _handheld_requests(released)):
        assert all(n in ALLOWED for n, _ in reqs)
