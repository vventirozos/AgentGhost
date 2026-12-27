"""§5AP: the dashboard's Owner / Member selector, on the real page in Chromium (the scene is a stub, the agent is made up).

A member conversation is one the agent recalls and keeps nothing of the owner's for. The page's part: the chat request alone
carries the member marks, every change of the selector starts a new conversation, and what would reach the owner's data from
the page (an upload, a label on the reply, a message into the running request) is not sent."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_interface_dash_sessions as H  # noqa: E402
from test_interface_dash_sessions import _add, _ask, _chats, _file, _idle, _open, _sid, browser  # noqa: E402,F401

MARKS = {"x-ghost-requester": "member", "x-ghost-member": "dash"}


class Agent(H.Agent):
    """Also keeps the caller marks of every request to the API, by path."""

    def __init__(self):
        super().__init__()
        self.marks = []

    def route(self, route):
        path = route.request.url.split("://", 1)[1].split("/", 1)[1].split("?")[0]
        if path.startswith("api/"):
            heads = route.request.headers
            self.marks.append((path, {k: heads[k] for k in MARKS if k in heads}))
        return super().route(route)

    def of(self, path):
        return [m for p, m in self.marks if p == path]


@pytest.fixture
def page(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, service_workers="block")
    pg, pg.agent = ctx.new_page(), Agent()
    pg.set_default_timeout(15000)
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.route("**/*", pg.agent.route)
    pg.goto("http://localhost/dash")
    pg.wait_for_function("window.__ready")
    pg.wait_for_function("!document.querySelector('#who').disabled")
    yield pg
    assert pg.errors == []
    ctx.close()


def _member(page):
    page.select_option("#who", "member")
    page.wait_for_function("document.body.classList.contains('guest')")


def test_the_owner_is_the_default_and_sends_no_mark(page):
    assert page.input_value("#who") == "owner" and not page.evaluate("document.body.classList.contains('guest')")
    _ask(page)
    page.agent.answer("Done.", id="chatcmpl-r1")
    _idle(page)
    assert page.agent.of("api/chat") == [{}]
    assert page.locator(".msg.bot [title='Good answer']").count() == 1


def test_a_member_conversation_marks_the_chat_request_and_no_other(page):
    _ask(page, "Mine")
    page.agent.answer("Yours.")
    _idle(page)
    mine = _sid(page)
    _member(page)
    assert _sid(page) != mine and page.inner_text("#log").strip() == ""      # a new conversation: the owner's is not sent as a member's
    _ask(page, "What is a fjord?")
    sent = page.agent.chats[-1]
    assert [m["content"] for m in sent["messages"]] == ["What is a fjord?"] and sent["session_id"] == _sid(page)
    page.agent.answer("A sea inlet.", id="chatcmpl-r2")
    _idle(page)
    page.wait_for_function("document.querySelector('#log').textContent.includes('A sea inlet.')")
    assert page.agent.of("api/chat") == [{}, MARKS]
    # the web server's own routes and the owner's routes refuse a member: nothing else is marked
    assert all(m == {} for p, m in page.agent.marks if p != "api/chat")
    # the reply is not labelled: a label is written to the owner's record
    assert page.locator(".msg.bot [title=Copy]").count() == 1 and page.locator(".msg.bot [title='Good answer']").count() == 0
    # the follow-up carries the conversation, which only the page holds
    _ask(page, "Where?")
    assert [m["content"] for m in page.agent.chats[-1]["messages"]] == ["What is a fjord?", "A sea inlet.", "Where?"]
    assert page.agent.of("api/chat")[-1] == MARKS


def test_back_to_owner_starts_a_new_conversation_without_the_mark(page):
    _member(page)
    _ask(page, "Private")
    page.agent.answer("Kept nowhere.")
    _idle(page)
    theirs = _sid(page)
    page.select_option("#who", "owner")
    page.wait_for_function("!document.body.classList.contains('guest')")
    assert _sid(page) != theirs and page.inner_text("#log").strip() == ""
    _ask(page, "Hello")
    sent = page.agent.chats[-1]
    # a member conversation sent as the owner's would be stored as a session
    assert [m["content"] for m in sent["messages"]] == ["Hello"] and sent["session_id"] != theirs
    assert page.agent.of("api/chat") == [MARKS, {}]


def test_a_new_chat_stays_a_members_and_a_stored_session_is_the_owners(page):
    _member(page)
    first = _sid(page)
    page.click("#new")
    assert _sid(page) != first and page.input_value("#who") == "member"
    _ask(page, "Again")
    page.agent.answer("Yes.")
    _idle(page)
    assert page.agent.of("api/chat") == [MARKS]
    _open(page)
    page.click("#slist li:nth-child(1) button")
    page.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    assert page.input_value("#who") == "owner" and not page.evaluate("document.body.classList.contains('guest')")
    _ask(page, "More")
    assert page.agent.of("api/chat") == [MARKS, {}]


def test_a_reload_keeps_the_member_conversation_a_members(page):
    _member(page)
    theirs = _sid(page)
    page.reload()
    page.wait_for_function("window.__ready")
    page.wait_for_function("!document.querySelector('#who').disabled")
    assert _sid(page) == theirs and page.input_value("#who") == "member" and page.evaluate("document.body.classList.contains('guest')")
    _ask(page, "Still private?")
    assert page.agent.of("api/chat") == [MARKS]


def test_another_tab_does_not_inherit_the_mark_of_a_conversation_it_is_not_in(page):
    _member(page)
    other = page.context.new_page()
    other.agent = page.agent
    other.route("**/*", page.agent.route)
    other.goto("http://localhost/dash")
    other.wait_for_function("window.__ready")
    other.click("#new")
    assert other.input_value("#who") == "member"            # a new tab opens the conversation the last tab was in, as it is
    _open(other)
    other.click("#slist li:nth-child(1) button")
    other.wait_for_function("document.querySelector('#log').textContent.includes('Snow')")
    assert other.input_value("#who") == "owner"
    assert page.input_value("#who") == "member"             # and this tab's own stays


def test_what_is_typed_while_a_member_request_runs_goes_out_after_it_as_a_members(page):
    _member(page)
    _ask(page)
    _add(page, "and a hotel", "Goes out after")
    assert page.agent.inbox == []                           # the inbox route would look for an owner's request
    page.agent.answer("Done.")
    assert [m["content"] for m in _chats(page, 2)] == ["Plan a trip", "Done.", "and a hotel"]
    assert page.agent.of("api/chat") == [MARKS, MARKS] and page.agent.of("api/turn/inbox") == []


def test_the_selector_waits_for_a_running_request(page):
    _ask(page)
    assert page.is_disabled("#who")
    page.agent.answer("Done.")
    _idle(page)
    page.wait_for_function("!document.querySelector('#who').disabled")


def test_a_file_is_not_sent_in_a_member_conversation(page):
    _member(page)
    page.set_input_files("#pick", [_file()])
    page.wait_for_function("document.querySelector('#note').textContent.includes('member conversation')")
    assert page.is_hidden("#chips") and page.agent.uploads == []
    page.select_option("#who", "owner")
    page.set_input_files("#pick", [_file()])
    page.wait_for_selector("#chips li")


# ---------- review round 1: the mark stays with the conversation id wherever that id comes back ----------
def _left_unsent(page):
    """A member conversation that keeps an unsent message: typed beside a request that was then stopped."""
    _member(page)
    _ask(page)
    _add(page, "and a hotel", "Goes out after")
    page.click("#go")
    page.agent.answer("Done.")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('stopped')")
    _idle(page)
    page.wait_for_function("!document.querySelector('#who').disabled")


def _reopen(page):
    _open(page)
    page.click("#slist .open:has-text('and a hotel')")
    page.wait_for_function("document.querySelector('#queue').textContent.includes('and a hotel')")
    page.wait_for_function("!document.querySelector('#who').disabled")


@pytest.mark.parametrize("left_by", ["owner", "new"])
def test_a_member_conversation_opened_again_from_the_list_is_still_a_members(page, left_by):
    _left_unsent(page)
    theirs = _sid(page)
    if left_by == "owner":
        page.select_option("#who", "owner")
        page.wait_for_function("!document.body.classList.contains('guest')")
    else:
        page.click("#new")
        assert page.input_value("#who") == "member" and _sid(page) != theirs
    _reopen(page)
    assert _sid(page) == theirs and page.input_value("#who") == "member" and page.evaluate("document.body.classList.contains('guest')")
    n = len(page.agent.chats)
    page.click("#queue button:has-text('Send')")
    _chats(page, n + 1)
    assert page.agent.chats[-1]["session_id"] == theirs and page.agent.of("api/chat")[-1] == MARKS


def test_a_tab_that_was_open_before_knows_the_member_conversation_too(page):
    other = page.context.new_page()
    other.route("**/*", page.agent.route)
    other.goto("http://localhost/dash")
    other.wait_for_function("window.__ready")
    other.wait_for_function("!document.querySelector('#who').disabled")
    _left_unsent(page)
    _open(other)
    other.click("#slist .open:has-text('and a hotel')")
    other.wait_for_function("document.body.classList.contains('guest')")
    assert other.input_value("#who") == "member" and other.evaluate("sessionStorage.ghost_dash_session") == _sid(page)


def test_clear_all_leaves_a_member_conversation_a_members(page):
    _left_unsent(page)
    theirs = _sid(page)
    _open(page)
    page.click("#wipe")
    page.click("#wipe")
    page.wait_for_function("t => sessionStorage.ghost_dash_session !== t", arg=theirs)
    page.wait_for_function("!document.querySelector('#who').disabled")
    assert page.input_value("#who") == "member" and page.evaluate("document.body.classList.contains('guest')")
    _ask(page, "Next")
    assert page.agent.of("api/chat")[-1] == MARKS


def test_the_list_of_member_conversations_is_bounded_and_takes_unsent_messages_with_it(page):
    _left_unsent(page)
    theirs = _sid(page)
    for _ in range(200):
        page.evaluate("document.querySelector('#new').click()")
    kept = page.evaluate("JSON.parse(localStorage.ghost_dash_members)")
    assert len(kept) == 200 and theirs not in kept and _sid(page) == kept[-1]
    # an id that left the list would come back as the owner's: its unsent messages go with it
    assert theirs not in page.evaluate("JSON.parse(localStorage.ghost_dash_queue || '{}')")


class _Away(Agent):
    def route(self, route):
        if "/api/health" in route.request.url:
            return route.fulfill(status=502, body="{}")
        return super().route(route)


@pytest.mark.parametrize("width", [320, 346, 375, 393, 430])
@pytest.mark.parametrize("away", [False, True])
def test_on_a_phone_the_selector_stands_clear_of_the_status_and_the_bell(browser, width, away):
    ctx = browser.new_context(viewport={"width": width, "height": 740}, service_workers="block", has_touch=True, is_mobile=True)
    pg = ctx.new_page()
    pg.agent = (_Away if away else Agent)()
    pg.route("**/*", pg.agent.route)
    pg.goto("http://localhost/dash")
    pg.wait_for_function("window.__ready")
    pg.wait_for_function("!document.querySelector('#who').disabled")
    if away:
        pg.wait_for_function("document.querySelector('#state').classList.contains('off')", timeout=30000)
    else:
        pg.wait_for_function("!document.querySelector('#state').hidden")
    _member(pg)
    who, rest = pg.evaluate("['who', 'alerts'].map(i => document.getElementById(i).getBoundingClientRect()).map(b => [b.left, b.right])")
    assert who[1] <= rest[0] and rest[1] <= width
    ctx.close()
