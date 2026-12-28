"""§5AU round 2, slice `context`: a page looked at again after a while is not a loop; a message too long for the window
is refused before the turn takes anything, and cut (with a line for the model) where nobody would read the refusal."""
import re
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import fetch_memo as FM
from ghost_agent.core import strikes as S
from ghost_agent.core import write_continuation as W
from ghost_agent.tools import file_system as FS
from ghost_agent.tools.outcome import ToolOutcome as TO
from tests.helpers import FakeBgTasks
from tests.test_5au_context import LIVE, SMALL, Loop, a, both, loop, text_of, u  # noqa: F401 (loop: the fixture)

#: model calls after which `main` has ended a loop on the same thing
LIMIT = {"browser": 6, "file_system": 7, "lab": 7}
STOPPED = "A safety check stopped this turn"


class Watch:
    """The loop with a clock: every model reply takes `dt` seconds, `execute` (the model's wait) 60."""

    def __init__(self, r, monkeypatch, dt, page):
        self.r, self.now, self.reads, self.searches, self.steps = r, 1000.0, 0, 0, 0
        monkeypatch.setattr(FM, "time", SimpleNamespace(monotonic=lambda: self.now, strftime=lambda f: "14:32:05"))

        def browser(**k):
            self.reads += 1
            return page(self.reads, k["url"])

        def search(**k):
            self.searches += 1
            return f"### 1. {k['query']}\nhttps://example.org/x\nferries leave at 9"

        def execute(**k):
            self.now += 60
            return "--- EXECUTION RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\n"
        r.agent.available_tools = {n: AsyncMock(side_effect=f) for n, f in
                                   (("browser", browser), ("web_search", search), ("execute", execute))}
        inner = r._complete

        async def reply(payload, *args, **k):
            if payload.get("tools"):
                self.now += dt
                self.steps += 1
            return await inner(payload, *args, **k)
        r.ctx.llm_client.chat_completion = AsyncMock(side_effect=reply)


def shown(url, body):
    return f"--- BROWSER RESULT ---\nSTATUS: OK\nOP: extract_text\nURL: {url}\n--- PAGE TEXT ---\n{body}\n" + "menu " * 60


def open_page(p, base="https://example.org/"):
    return [("browser", {"operation": "extract_text", "url": base + p})]


WAIT = [("execute", {"command": "sleep 60"})]


# ── R2B-1 ──────────────────────────────────────────────────────────────────────────────────────────────────────────

@both
@pytest.mark.parametrize("dt", [5, 30])
async def test_a_page_that_stays_the_same_for_five_reads_is_watched_to_its_change(loop, monkeypatch, profile, dt):
    """World where it fails: the second unchanged reading ends the turn ("repeated 2x"), one minute into the watch."""
    r = loop(profile)
    w = Watch(r, monkeypatch, dt, lambda n, url: shown(url, "build 17: " + ("passed" if n > 5 else "queued")))
    r.script = [s for _ in range(6) for s in (open_page("17"), WAIT)][:-1] + ["It passed."]
    assert await r.ask([u("Watch the build page and tell me when it passes.")]) == "It passed."
    assert w.reads == 6 and "build 17: passed" in text_of(r.sent[-1]) and "SYSTEM ALERT" not in text_of(r.sent[-1])


@both
@pytest.mark.parametrize("dt", [10, 30, 70])
@pytest.mark.parametrize("pages", ["ABCADE", "ABCADEAFG"])
async def test_a_research_that_opens_one_page_again_reaches_its_report(loop, monkeypatch, profile, dt, pages):
    """World where it fails: on `main` the report comes after every page; the second real reading of A forced the
    answer after four of them."""
    r = loop(profile)
    Watch(r, monkeypatch, dt, lambda n, url: shown(url, f"page {url[-1]} " + f"fact {url[-1]} " * 60))
    r.script = [open_page(p) for p in pages] + ["The full report."]
    out = await r.ask([u("Read the pages on example.org and write a report.")])
    assert out.startswith("The full report.") and len(r.sent) == len(pages) + 1      # `main`: the same number of calls
    assert all(f"fact {p} " in text_of(r.sent[-1]) for p in pages)
    assert "SYSTEM ALERT" not in text_of(r.sent[-1])


@both
@pytest.mark.parametrize("dt", [1, 10, 30, 45, 70, 300])
@pytest.mark.parametrize("moving", [False, True])
async def test_reading_one_page_again_without_a_wait_ends_as_before(loop, monkeypatch, profile, dt, moving):
    """World where it fails: every second reading is a real one, resets the count of repeats, and the model reads the
    page to the end of the turn's budget. `main` closes the tools after four rounds, whatever the clock says."""
    r = loop(profile)
    w = Watch(r, monkeypatch, dt, lambda n, url: shown(url, f"queued {n if moving else ''}"))
    r.script = [open_page("17")] * 30
    assert STOPPED in await r.ask([u("Watch the build page.")])
    assert len(r.sent) <= 6 and w.reads <= 4
    alert = next(str(m["content"]) for m in r.sent[-1] if "no more will be attempted" in str(m["content"]))
    if dt >= 60:                                                     # they did run: the alert does not say they did not
        assert "asked again for pages" in alert and "before they ran" not in alert


@both
@pytest.mark.parametrize("together", [False, True])
async def test_a_page_not_up_yet_can_be_waited_for(loop, monkeypatch, profile, together):
    """World where it fails: each look at the 404 is a strike, and the sixth ends the turn; on `main` the memory's
    "already failed" was none."""
    r = loop(profile)
    url = "https://example.org/release"

    def page(n, _):
        return shown(url, "version 2 is out") if n > (14 if together else 8) else TO.failed(
            f"--- BROWSER RESULT ---\nSTATUS: ERROR (HTTP 404)\nOP: extract_text\nURL: {url}\nNot Found", world_changed=False)
    w = Watch(r, monkeypatch, 5, page)
    # `together`: the wait in the same reply, so no clean round takes a strike off again
    # (the reading is then as old as the wait's end: every second look is a real one)
    r.script = [s for _ in range(29 if together else 9) for s in ([open_page("release") + WAIT] if together else (open_page("release"), WAIT))]
    r.script = (r.script if together else r.script[:-1]) + ["It is out."]
    assert (await r.ask([u(f"Tell me when {url} is up.")])).startswith("It is out.")
    assert w.reads == (15 if together else 9)


@both
async def test_new_failures_beside_a_page_tried_again_still_count(loop, monkeypatch, profile):
    """World where it fails: a batch whose last failure is the page tried again takes no strike for the other one."""
    r = loop(profile)
    w = Watch(r, monkeypatch, 70, lambda n, url: TO.failed(
        f"--- BROWSER RESULT ---\nSTATUS: ERROR (HTTP 404)\nURL: {url}\nNot Found", world_changed=False))
    r.script = [open_page(f"new{i}") + open_page("old") for i in range(30)]
    await r.ask([u("Read https://example.org/old and the new pages: "
                   + " ".join(f"https://example.org/new{i}" for i in range(30)))])
    assert len(r.sent) < 12 and w.reads < 24


@both
async def test_a_search_repeated_after_ten_minutes(loop, monkeypatch, profile):
    """World where it fails: the third reading of the same results stops the turn, or each counts against the cap on
    searches of a request."""
    r = loop(profile)
    w = Watch(r, monkeypatch, 5, lambda n, url: shown(url, "x"))
    again = [("web_search", {"query": "ferries to Kos"})]
    r.script = [s for _ in range(5) for s in [again] + [WAIT] * 10] + ["At nine."]
    ledgers = []
    init = S.StrikeLedger.__init__
    monkeypatch.setattr(S.StrikeLedger, "__init__", lambda self: (init(self), ledgers.append(self))[0])
    out = await r.ask([u("When does the ferry leave? Keep looking until noon.")])
    assert out.startswith("At nine.") and w.searches == 5
    assert max(x.search_total for x in ledgers) == 1 and "gotten the SAME result" not in text_of(r.sent[-1])


@both
@pytest.mark.parametrize("base", ["file:///workspace/", "http://localhost:8000/"])
async def test_the_breaker_still_ends_the_loops_of_local_pages_files_and_commands(loop, tmp_path, monkeypatch, profile, base):
    """World where it fails: with the clock, the same file or command output again is "a look after a while" too, or
    nothing ends the loop of a local page."""
    for step in (open_page("index.html", base), [("file_system", {"operation": "read", "path": "notes.txt"})],
                 [("lab", {"action": "status", "name": "db"})]):
        folder = tmp_path / step[0][0]
        folder.mkdir()
        r = Loop(monkeypatch, folder, profile, LIVE)
        Watch(r, monkeypatch, 70, lambda n, url: shown(url, "hello"))
        for name in ("file_system", "lab"):
            r.agent.available_tools[name] = AsyncMock(side_effect=lambda **k: "the same text " * 30)
        r.script = [step] * 30
        out = await r.ask([u("look")])
        print("ENDS", step[0], len(r.sent))
        assert len(r.sent) <= LIMIT[step[0][0]] and out != "Done."


def test_what_counts_as_a_second_look(monkeypatch):
    """World where it fails: a first call, or a call the memory still answers passes as a second look; or an old local page does not."""
    now = [0.0]
    monkeypatch.setattr(FM, "time", SimpleNamespace(monotonic=lambda: now[0], strftime=lambda f: "09:00:00"))
    page = FM.fetch_key("browser", {"operation": "navigate", "url": "https://example.org/a"})
    local = FM.fetch_key("browser", {"operation": "navigate", "url": "http://127.0.0.1:9000/a"})
    memo = {}
    assert not FM.is_refetch(memo, page) and not FM.is_refetch(memo, None) and not FM.is_refetch(None, page)
    FM.remember(memo, page, "text")
    FM.remember(memo, local, "text")
    assert not FM.is_refetch(memo, page)
    now[0] = 61
    assert FM.is_refetch(memo, page) and FM.is_refetch(memo, local)
    FM.forget_local(memo)                                    # the workspace changed: the next look is a new one
    assert not FM.is_refetch(memo, local)
    FM.remember_failure(memo, page, "STATUS: ERROR (HTTP 500)")
    assert not FM.is_refetch(memo, page)                     # the failure answers now
    now[0] = 122
    assert FM.is_refetch(memo, page)


# ── R2B-2 ──────────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("period,copies", [(5, 40), (15, 20), (40, 10), (200, 3), (12, 1)])
async def test_a_round_that_repeats_the_file_is_not_added(tmp_path, period, copies):
    """World where it fails: the block already stands twice, so its next copies pass as "how this file goes on" and
    30 KB of a stuck model go into the file."""
    block = "".join(f"{i + 1}. Elena counts the nets of boat {i} in the harbour.\n" for i in range(period))
    before = "START\n" + block * copies

    async def reply(payload, **k):
        return {"choices": [{"message": {"content": (block * (30000 // len(block)))[:-1] + "\n"}, "finish_reason": "length"}]}
    ctx = SimpleNamespace(sandbox_dir=tmp_path, current_project_id=None, llm_client=SimpleNamespace(chat_completion=reply),
                          args=SimpleNamespace(model="m", temperature=0.6))
    said = str(await W.continue_cut_write(ctx, "a.md", FS.tool_file_system(
        operation="write", sandbox_dir=tmp_path, path="a.md", content=before, more_parts=True, cut_off_saved=70000), ask="w"))
    assert (tmp_path / "a.md").read_text() == before and "is complete" not in said


# ── R2B-5 ──────────────────────────────────────────────────────────────────────────────────────────────────────────

LEFT_OUT = re.compile(r"\[\.\.\. ([\d,]+) characters of this message were left out here: it does not fit")


async def turn(r, messages, rid, member=False):
    body = {"messages": messages, "model": "m", "session_id": "s1", "stream": False}
    who = {"requester_role": "member", "requester_member": "U1"} if member else {"requester_role": "owner"}
    return (await r.agent.handle_chat(body, FakeBgTasks(), request_id=rid, **who))[0]


@both
@pytest.mark.parametrize("window,words", [(SMALL, 90000), (LIVE, 1300000)])
@pytest.mark.parametrize("rid,member", [("sub-7", False), ("sched-news", False), ("job-3", False), ("r9", True)])
async def test_where_nobody_reads_the_refusal_the_request_is_cut_and_the_model_told(loop, profile, window, words, rid, member):
    """World where it fails: a scheduled task's result, a sub-agent's answer or a channel reply is "your message is too
    long, send it in smaller parts"; or the model works on two ends of a text as if they were all of it."""
    r = loop(profile, window)
    big = "BEGIN " + "word " * words + "THE-END"
    assert await turn(r, [u("q0"), a("a0"), u(big)], rid, member) == "Done."
    row = next(str(m["content"]) for m in r.sent[0] if LEFT_OUT.search(str(m["content"])))
    left = int(LEFT_OUT.search(row).group(1).replace(",", ""))
    assert "BEGIN word" in row and "THE-END" in row and "You have not read them" in row
    assert left + row.count("word ") * 5 == pytest.approx(len(big), abs=60)
    assert sum(A._msg_token_cost(m) for m in r.sent[0]) < window
    assert "q0" in text_of(r.sent[0])


@both
async def test_a_list_message_is_cut_too(loop, profile):
    """World where it fails: a request whose text is a part of a list (it came with a picture) goes whole, too large."""
    r = loop(profile, SMALL)
    await turn(r, [{"role": "user", "content": [{"type": "text", "text": "Look: "},
                                                {"type": "text", "text": "word " * 90000}]}], "sched-x")
    assert LEFT_OUT.search(text_of(r.sent[0])) and "Look: " in text_of(r.sent[0])


@both
async def test_a_request_that_fits_is_not_cut_for_anyone(loop, profile):
    """World where it fails: the cut (or its line) reaches unattended requests that fit."""
    r = loop(profile, SMALL)
    big = "BEGIN " + "word " * 20000 + "THE-END"
    await turn(r, [u(big)], "sched-x")
    assert big in text_of(r.sent[0]) and not LEFT_OUT.search(text_of(r.sent[0]))


@both
async def test_an_overflow_of_an_unattended_turn_is_answered_as_before(loop, profile):
    """World where it fails: the retry of a scheduled task sends the request whole again, or its result is the text
    meant for a person at the keyboard."""
    r = loop(profile, SMALL)
    big = "BEGIN " + "word " * 25000 + "THE-END"
    r.script = ["overflow", "overflow"]
    out = await turn(r, [u(big)], "sched-x")
    retry = text_of(r.sent[-1])
    assert "I hit my context limit" in out and "too long for the model" not in out
    assert LEFT_OUT.search(retry) and "THE-END" in retry and retry.count("word ") <= 2001


# ── R2B-6 ──────────────────────────────────────────────────────────────────────────────────────────────────────────

@both
async def test_a_refused_message_leaves_what_waits_for_the_next_one(loop, monkeypatch, profile):
    """World where it fails: the correction that waited for the owner's next message is taken by the refused one and
    never shown; or a promise to notify, a project note or a mood is taken from a message nobody read."""
    r = loop(profile, SMALL)
    taken, surfaced = [], []
    plain = r.agent._consume_pending_corrections

    def consume(messages, conv_fp=None):
        taken.append(conv_fp)
        out = plain(messages, conv_fp=conv_fp)
        surfaced.append(r.agent._active_correction)
        return out
    monkeypatch.setattr(r.agent, "_consume_pending_corrections", consume)
    monkeypatch.setattr(r.agent, "_mood_read_owner_words", lambda text: taken.append("mood"))
    history = [u("What is the ferry's name?"), a("It is called Aura.")]
    await turn(r, history + [u("Thanks.")], "r0")
    conv = taken[0]
    for seen in (taken, surfaced, r.sent):
        seen.clear()
    r.agent._pending_corrections = [{"note": "The ferry is called Thetis, not Aura.", "traj": "t1", "member": True,
                                     "conv": conv, "ts": time.monotonic()}]
    big = "notify me when done. " + "word " * 90000
    out = await turn(r, history + [u(big)], "r1")
    assert "too long for the model" in out and taken == [] and r.sent == []
    assert [c["note"] for c in r.agent._pending_corrections] == ["The ferry is called Thetis, not Aura."]
    await turn(r, history + [u("And when does it leave?")], "r2")
    assert "Thetis" in surfaced[0] and r.agent._pending_corrections == []


@both
async def test_the_refusal_starts_where_the_message_stops_fitting(loop, profile):
    """World where it fails: the check that runs first counts another system text than the turn sends, and a message
    that fits is refused, or one that does not is cut without a word to the owner."""
    r = loop(profile, SMALL)
    await turn(r, [u("hi")], "r0")
    system = A.estimate_tokens(str(r.sent[0][0]["content"]))
    room = r.agent._history_budget_tokens("r1") - system
    r.sent.clear()
    assert await turn(r, [u("w" * 4 * (room - 1))], "r1") == "Done." and not LEFT_OUT.search(text_of(r.sent[0]))
    assert "too long for the model" in await turn(r, [u("w" * 4 * (room + 2))], "r2")
