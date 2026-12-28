"""§5AU round 3, slice `context`: a page looked at again because the memory of it got old counts in the turn's books as the
memory's own answer did, so every pattern of calls ends where it ends when the memory never gets old; and the cut of a
request too long for the window says one true number and leaves the caller's message alone."""
import copy
import random
import re
from unittest.mock import AsyncMock

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core import fetch_memo as FM
from ghost_agent.tools.outcome import ToolOutcome as TO
from tests.test_5au_context import LIVE, SMALL, Loop, a, both, loop, text_of, u  # noqa: F401 (loop: the fixture)
from tests.test_5au_r2_context import LEFT_OUT, Watch, shown, turn

R, L = "https://example.org/", "http://localhost:3000/"
CAP = 45          # a pattern that runs this long is not going to be ended


def pg(url):
    return "browser", {"operation": "extract_text", "url": url}


def ex(command):
    return "execute", {"command": command}


def ed(i):
    return "file_system", {"operation": "write", "path": "app.js", "content": f"let v={i};"}


def rd(name):
    return "file_system", {"operation": "read", "path": name}


Q = ("web_search", {"query": "ferries to Kos"})


def turns(*steps):
    return lambda i: steps[i % len(steps)](i)


PAGE = lambda i: [pg(R + "a")]                                          # noqa: E731
BAD = lambda i: [ex(f"bad{i}")]                                         # noqa: E731
RED = lambda i: [ex(f"red{i}")]                                         # noqa: E731
EDIT = lambda i: [ed(i)]                                                # noqa: E731
OK = lambda i: [ex("sleep 1")]                                          # noqa: E731
#: name: (does the page load, the calls of step i)
PATTERNS = {
    "ok page alone": ("ok", PAGE),
    "moving page alone": ("moving", PAGE),
    "failing page alone": ("fail", PAGE),
    "failing page, wait": ("fail", turns(PAGE, lambda i: [ex("sleep 1")])),
    "search alone": ("ok", lambda i: [Q]),
    "ok page beside a failing command": ("ok", lambda i: PAGE(i) + BAD(i)),
    "failing page, then a failing command": ("fail", lambda i: PAGE(i) + BAD(i)),
    "failing command, then a failing page": ("fail", lambda i: BAD(i) + PAGE(i)),
    "ok page between failing commands": ("ok", turns(PAGE, BAD)),
    "failing page between failing commands": ("fail", turns(PAGE, BAD)),
    "search between failing commands": ("ok", turns(lambda i: [Q], BAD)),
    "search beside a failing command": ("ok", lambda i: [Q] + BAD(i)),
    "ok page between red tests": ("ok", turns(PAGE, RED)),
    "red test, then a failing page": ("fail", lambda i: RED(i) + PAGE(i)),
    "failing page, then a red test": ("fail", lambda i: PAGE(i) + RED(i)),
    "edit, red test and failing page": ("fail", turns(EDIT, lambda i: RED(i) + PAGE(i))),
    "edit, failing page and red test": ("fail", turns(EDIT, lambda i: PAGE(i) + RED(i))),
    "failing page and a missing file": ("fail", lambda i: PAGE(i) + [rd(f"missing{i}")]),
    "missing file and a failing page": ("fail", lambda i: [rd(f"missing{i}")] + PAGE(i)),
    "ok page between missing files": ("ok", turns(PAGE, lambda i: [rd(f"missing{i}")])),
    "failing page twice in one reply": ("fail", turns(lambda i: PAGE(i) * 2, lambda i: [pg(f"{R}new{i}")])),
    "local page twice, then a red test": ("fail", turns(lambda i: [pg(L + "a")], lambda i: [pg(L + "a")], RED)),
    "local page between edits": ("fail", turns(lambda i: [pg(L + "a")], EDIT)),
}


def random_pattern(seed):
    r = random.Random(seed)
    pool = [PAGE, PAGE, lambda i: [pg(R + "b")], lambda i: [ex("sleep 1")], lambda i: [ex("bad")], BAD, RED, EDIT,
            lambda i: [Q], lambda i: [rd("notes.txt")], lambda i: [rd("missing")], lambda i: [pg(L + "a")],
            lambda i: [pg(f"{R}new{i}")]]
    cycle = [[r.choice(pool) for _ in range(r.choice([1, 1, 2, 2, 3]))] for _ in range(r.choice([1, 2, 2, 3]))]
    return r.choice(["ok", "fail", "fail", "moving"]), lambda i: [c for f in cycle[i % len(cycle)] for c in f(i)]


async def run(folder, profile, pattern, dt, never_old=False, steps=CAP, project=None):
    """(model calls, the reply, page and search executions, the books) of one turn in which every step does what
    `pattern` says. The books: strikes and "the last call failed" as the end of the turn reads them, what the model is
    told of a mixed batch, the failed work noted for the project."""
    kind, step = pattern
    folder.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        if never_old:
            mp.setattr(FM, "PAGE_FRESH_S", 1e9)
            mp.setattr(FM, "SEARCH_FRESH_S", 1e9)
        r = Loop(mp, folder, profile, LIVE)

        def page(n, url):
            if kind == "fail":
                return TO.failed(f"--- BROWSER RESULT ---\nSTATUS: ERROR (HTTP 500)\nOP: extract_text\nURL: {url}\n"
                                 "Server Error", world_changed=False)
            return shown(url, f"state {n if kind == 'moving' else 'queued'}")
        w = Watch(r, mp, dt, page)
        ran = []

        def execute(command):
            ran.append(command)
            code, out = ((127, f"bash: {command}: command not found") if command.startswith("bad") else
                         (1, f"Traceback (most recent call last):\n  File \"t.py\", line {len(ran)}, in <module>\n"
                             f"AssertionError: got {len(ran)}") if command.startswith("red") else (0, ""))
            return f"--- EXECUTION RESULT ---\nEXIT CODE: {code}\nSTDOUT/STDERR:\n{out}"

        def files(**k):
            if "missing" in k["path"]:
                return TO.failed(f"Error: file {k['path']} not found", world_changed=False)
            return "SUCCESS: wrote app.js" if k["operation"] == "write" else "text of " + k["path"]
        r.agent.available_tools["execute"] = AsyncMock(side_effect=execute)
        r.agent.available_tools["file_system"] = AsyncMock(side_effect=files)
        r.script = [step(i) for i in range(steps)]
        books = []
        judge = A._terminal_failure
        mp.setattr(A, "_terminal_failure", lambda n, last, *x: (books.append((n, bool(last))), judge(n, last, *x))[1])
        noted, answer = [], r.ctx.llm_client.chat_completion

        async def reply(*x, **k):
            noted.append(dict(getattr(r.ctx, "_project_work_failed_tools", None) or {}))     # emptied at the turn's end
            r.ctx.current_project_id = project          # a request starts without one
            return await answer(*x, **k)
        r.ctx.llm_client.chat_completion = AsyncMock(side_effect=reply)
        out = await r.ask([u(f"Work on {R}a {R}b {L}a until it is good."
                             + " ".join(f"{R}new{i}" for i in range(CAP)))])
        books += re.findall(r"MULTI-STEP OUTCOME[^\n]*", text_of(r.sent[-1]))
        books.append(max(noted, key=lambda d: sum(d.values())))
        return len(r.sent), out, w.reads + w.searches, books


def ending(out):
    """The reply without what may differ between the two runs: the text of the last result."""
    return re.sub(r"\d+", "N", str(out))[:70]


async def same_ending(tmp_path, profile, pattern, dt):
    old, never = await run(tmp_path / "a", profile, pattern, dt), await run(tmp_path / "b", profile, pattern, dt, True)
    if min(old[0], never[0]) <= CAP:        # else neither was ended (a real look after an edit may also spare the
        assert (old[0], ending(old[1])) == (never[0], ending(never[1]))      # "you never checked it" round at the end)
    return old, never


# ── R3B-1, 2, 3: one rule ──────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("dt", [5, 35, 75])
@pytest.mark.parametrize("name", list(PATTERNS))
async def test_a_page_looked_at_again_ends_no_turn_and_saves_none(loop, tmp_path, name, dt):
    """World where it fails: the second look takes the strike of the failing command beside it (endless), gives one
    back to the command before it (endless), or puts its failure in the place of a red test's (cut short)."""
    loop()
    profile = "muse" if list(PATTERNS).index(name) % 2 else "qwen"
    old, never = await same_ending(tmp_path, profile, PATTERNS[name], dt)
    if dt == 75 and old[0] > 6 and "local" not in name and "search" not in name:
        assert old[2] > never[2]          # the page did run again: the two runs are two different things


@pytest.mark.parametrize("seed", range(100))
async def test_random_patterns_end_as_if_the_memory_never_got_old(loop, tmp_path, seed):
    """World where it fails: any mix of looks, commands, edits and reads whose length depends on the clock."""
    loop()
    await same_ending(tmp_path, "qwen" if seed % 4 == 0 else "muse", random_pattern(seed), (5, 35, 75, 75)[seed % 4])


def then(*batches):
    return lambda i: [c for f in batches[min(i, len(batches) - 1)] for c in f(i)]


@pytest.mark.parametrize("name,pattern,steps", [
    ("a good command, then the page still failing", ("fail", then([PAGE], [BAD], [OK, PAGE])), 3),
    ("a failing command, then the page still there", ("ok", then([PAGE], [BAD, PAGE])), 2),
    ("a failing command beside the page still failing", ("fail", then([PAGE], [BAD, PAGE])), 2),
    ("two failing commands beside the page", ("ok", then([PAGE], [BAD, OK, PAGE])), 2),
    ("the page alone after a failing command", ("ok", then([PAGE], [BAD], [PAGE])), 3),
])
@both
async def test_the_books_of_a_turn_do_not_know_the_second_look(loop, tmp_path, profile, name, pattern, steps):
    """World where it fails: a turn whose last command worked is filed as failed (or the other way round) because of
    the page beside it; "1 of 3 calls succeeded" counts the look; the project's notes get one more failed step."""
    loop()
    old, never = [await run(tmp_path / d, profile, pattern, 75, d == "never", steps, "p1") for d in ("old", "never")]
    assert old[2] == never[2] + 1 and old[3] == never[3] and len(old[3]) > 1


@both
async def test_the_model_still_reads_what_the_page_shows_now(loop, monkeypatch, profile):
    """World where it fails: a look kept out of the books is kept from the model as well."""
    r = loop(profile)
    Watch(r, monkeypatch, 75, lambda n, url: shown(url, f"build {n}"))
    r.script = [PAGE(0), PAGE(0), "Seen."]
    assert (await r.ask([u(f"Watch {R}a")])).startswith("Seen.")
    assert "build 2" in text_of(r.sent[-1])


@both
@pytest.mark.parametrize("dt", [5, 75])
@pytest.mark.parametrize("together", [False, True])
@pytest.mark.parametrize("queue", ["1", "0"])
async def test_a_page_that_does_not_change_can_be_watched_for_long(loop, monkeypatch, profile, dt, together, queue):
    """World where it fails: a stop that counts the same result of the same look over the whole request (ten, whatever
    lies between) counts the looks of a watch too; or the turn dies when queued messages are off."""
    r = loop(profile)
    monkeypatch.setenv("GHOST_QUEUED_MESSAGES", queue)
    w = Watch(r, monkeypatch, dt, lambda n, url: shown(url, "queued"))
    wait = [ex("sleep 60")]
    r.script = [s for _ in range(25) for s in ([PAGE(0) + wait] if together else [PAGE(0), wait])] + ["Still queued."]
    n = len(r.script)
    assert (await r.ask([u(f"Watch {R}a until noon.")])).startswith("Still queued.")
    assert len(r.sent) == n and w.reads > 10 and "SYSTEM ALERT" not in text_of(r.sent[-1])


# ── R3B-m1, m2, m3: the cut ────────────────────────────────────────────────────────────────────────────────────────

def left_out(messages):
    row = next(str(m["content"]) for m in messages if LEFT_OUT.search(str(m["content"])))
    found = LEFT_OUT.findall(row)
    assert len(found) == 1
    return int(found[0].replace(",", "")), row


@both
async def test_the_number_left_out_counts_both_cuts(loop, profile):
    """World where it fails: the overflow's second cut says how much of the ALREADY CUT text it left out."""
    r = loop(profile, SMALL)
    big = "BEGIN " + "word " * 90000 + "THE-END"
    r.script = ["overflow", "Done."]
    await turn(r, [u(big)], "sched-x")
    assert len(r.sent) == 2
    first, second = left_out(r.sent[0]), left_out(r.sent[1])
    assert second[0] == len(big) - 10000 > first[0] and "THE-END" in second[1] and "BEGIN" in second[1]


@both
async def test_every_text_part_is_cut_and_counted(loop, profile):
    """World where it fails: only the longest part of a list is cut, so two long ones go whole and too large; or the
    line counts one of them."""
    r = loop(profile, SMALL)
    parts = [{"type": "text", "text": f"PART{i} " + "word " * 60000 + f"END{i}"} for i in range(3)]
    r.script = ["overflow", "Done."]
    await turn(r, [{"role": "user", "content": copy.deepcopy(parts)}], "sched-x")
    total = sum(len(p["text"]) for p in parts)
    for sent in r.sent:
        left, row = left_out(sent)
        assert "PART0" in row and "END2" in row and "PART1" not in row
        assert left + row.count("word ") * 5 == pytest.approx(total, abs=60)
        assert sum(A._msg_token_cost(m) for m in sent) < SMALL
    assert left == total - 10000


@both
@pytest.mark.parametrize("as_list", [False, True])
async def test_the_callers_message_stays_as_it_was(loop, profile, as_list):
    """World where it fails: the cut is written into the caller's own message, and what is saved or sent next is the
    text with a hole; or the server's marks stay on it."""
    r = loop(profile, SMALL)
    big = "BEGIN " + "word " * 90000 + "THE-END"
    mine = u([{"type": "text", "text": big}] if as_list else big)
    before = copy.deepcopy(mine)
    r.script = ["overflow", "Done."]
    await turn(r, [mine], "sched-x")
    assert mine == before and left_out(r.sent[0])


def test_the_cut_of_a_request():
    """World where it fails: the line is missing or doubled where the cut falls between two parts, a picture is lost,
    or a picture shown as a line of text comes back as a picture."""
    pic = {"type": "image_url", "image_url": {"url": "file:///workspace/nets.png"}}
    for n in range(1, 40):
        parts = [{"type": "text", "text": "a" * n}, pic, {"type": "text", "text": "b" * (40 - n)}]
        out = A.cut_request_text(parts, 10)
        text = "".join(p.get("text", "") for p in out)
        assert LEFT_OUT.findall(text) == ["30"] and pic in out
        assert text.startswith(("a" * n + "b" * 40)[:5]) and text.endswith(("a" * n + "b" * (40 - n))[-5:])
    assert A.cut_request_text(parts, 40) is parts and A.cut_request_text("short", 40) == "short"
    whole = "x" * 500 + "y" * 500
    cut = [{"type": "text", "text": A.cut_request_text(whole, 200)}, pic]
    row = {"content": cut, "_whole": [{"type": "text", "text": whole}, pic],
           "_rendered": "NOTE\n" + cut[0]["text"] + "\n[Image attached: nets.png]"}
    again = A.recut_request(row, 100)
    assert again.startswith("NOTE\nxxx") and again.endswith("y\n[Image attached: nets.png]")
    assert LEFT_OUT.findall(again) == ["900"]
    native = A.recut_request({**row, "_rendered": cut}, 100)
    assert pic in native and LEFT_OUT.findall(native[0]["text"]) == ["900"]
