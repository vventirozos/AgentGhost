"""§5AV, slice `effect`: what a check of a finished answer does to the answer, to the owner and to the records.

A repair round starts from a FINISHED answer. The table drives the real chat route with a scripted model server and
the real code checks (no language-model judge), ends the round in every way it can end, and states for each what the
owner sees, what the conversation keeps and what the row says.
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import ghost_agent.core.agent as A
from ghost_agent.api import routes as R
from ghost_agent.core.agent import GhostAgent
from ghost_agent.core.reply_smoothing import strip_system_notes
from ghost_agent.core.verifier import Verifier, VerifyResult, VerifyVerdict
from ghost_agent.tools.file_system import tool_file_system
from ghost_agent.utils.logging import requester_role_context
from tests._5ao_app import MEMBER, OWNER
from tests.test_5au_ending import Env, call, frames, shown, sse, text, until

FERRY = "Ferry Kos to Piraeus leaves 18:40 on Friday from the main port. " * 6
ASK = "Read notes.txt. When does the ferry leave Kos?"
SHORT = ASK + " Answer in at most 8 words."
LONG = "The ferry leaves Kos at 18:40 on Friday, from the main port, and it goes to Piraeus."
GOOD = "At 18:40 on Friday."
LOST = "I wrote the timetable to report.md, with the ferry at 18:40 on Friday."
LOST_ASK = "Write the ferry times to report.md."
LOST_GOOD = "I wrote report.md again. The ferry leaves Kos at 18:40 on Friday."
BIG = "import sys\n" + "\n".join(f"def f{i}(x):\n    return x + {i}" for i in range(120))
CLAIM = "I wrote tool.py with 120 helpers. I tested it and it works."
READ = call("file_system", {"operation": "read", "path": "notes.txt"})
SAVE = call("file_system", {"operation": "write", "path": "report.md", "content": FERRY})
WRITE = call("file_system", {"operation": "write", "path": "tool.py", "content": BIG})

#: what was refuted: (request, first step, the finished answer, a good rewrite, the line its return carries)
KINDS = {
    "shape": (SHORT, READ, LONG, GOOD, None),
    "content": (LOST_ASK, SAVE, LOST, LOST_GOOD, "**Not corrected:** a check found a problem with this answer when it was first written: missing file: report.md"),
    "untested": ("Write tool.py with 120 small helpers.", WRITE, CLAIM, "I wrote tool.py. It was not run.",
                 A.UNTESTED_DRAFT_NOTE.strip()),
    # the right answer in the wrong language (the one round a member can have: they write and read no files)
    "language": (ASK, call("web_search", {"query": "ferry kos"}), LONG, GOOD, None),
}
#: the rewrite in the other language has no tools: these ends cannot happen to it
WITH_TOOLS = ("turn_limit", "failure_cap", "failure_cap_report", "failure_cap_no_report")


def other_language(monkeypatch):
    monkeypatch.setattr("ghost_agent.core.reply_language.reply_language_mismatch",
                        lambda ask, reply, *a, **k: ("English", "Greek") if "Piraeus" in reply else None)


@pytest.fixture(autouse=True)
def _no_judge(monkeypatch):
    monkeypatch.setenv("GHOST_VERIFIER_JUDGE", "0")
    monkeypatch.setenv("GHOST_CRITIC_ASYNC", "1")
    monkeypatch.setenv("GHOST_CRITIC_REPAIR_BUDGET", "0")


def env(tmp, script):
    E = Env(tmp, script)
    E.ctx.args.no_verifier = False
    E.ctx.verifier = Verifier(llm_client=E.llm)
    sbx = Path(E.ctx.sandbox_dir)
    (sbx / "notes.txt").write_text(FERRY)
    lost = []

    async def fs(**kw):
        kw.pop("sandbox_dir", None)
        out = await tool_file_system(sandbox_dir=sbx, **kw)
        if not lost and (sbx / "report.md").exists():     # something else removes the first one: the file is not there
            (sbx / "report.md").unlink()
            lost.append(1)
        return out

    async def fails(**kw):
        return "Error: the command failed with exit code 2: no such table"
    async def silent(p):
        return {"choices": [{"message": {"content": "", "tool_calls": []}}]}
    E.llm.sidefn = silent
    E.agent.available_tools = {"file_system": fs, "execute": fails, "web_search": E._tool}
    return E


def partial(t):
    return frames(sse({"reasoning_content": "t"}), sse({"content": t}), hang=20)


async def in_round(E, ask, stream, headers=None):
    """The request, once the round's own model call is open."""
    r = E.req(ask, stream=stream, headers=headers)
    await until(lambda: len(E.llm.payloads) >= 3 or r.task.done())
    assert not r.task.done(), f"no round was started: {shown(r)}"
    await asyncio.sleep(.1)
    return r


async def end_good(E, k, stream):
    E.llm.script += [SAVE] * (k == "content") + [text(KINDS[k][3])]
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_empty(E, k, stream):
    E.llm.script += [frames(sse({}, "stop"))] * 12
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_server_error(E, k, stream):
    E.llm.script += [frames(exc=httpx.ConnectError("refused"))] * 12
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_cut_by_server(E, k, stream):
    E.llm.script += [frames(sse({"content": "At 18:4"}), exc=httpx.ReadError("gone"))] * 12
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_stop(E, k, stream):
    E.llm.script.append(text("At 18:4" + "0" * 4000, .03)); r = await in_round(E, KINDS[k][0], stream)
    await E.stop(); await r.task
    return r


async def end_hard_stop(E, k, stream):
    E.llm.script.append(partial("At 18:4")); r = await in_round(E, KINDS[k][0], stream)
    await E.stop(hard=True); await r.task
    return r


async def end_hangup(E, k, stream):
    E.llm.script.append(partial("At 18:4")); r = await in_round(E, KINDS[k][0], stream)
    r.gone.set()
    if not stream:
        r.task.cancel()                 # a plain request is cancelled by its server
    await asyncio.wait({r.task})
    return r


async def end_turn_limit(E, k, stream):
    E.agent.max_turns_override = 3
    E.llm.script += [call("web_search", {"query": "ferry"})] + [frames(sse({}, "stop"))] * 12
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_failure_cap(E, k, stream):
    E.llm.script += [call("execute", {"command": f"sqlite3 kos{i}.db .tables"}, f"x{i}") for i in range(9)] + [
        frames(sse({}, "stop"))] * 12
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_failure_cap_report(E, k, stream):
    E.llm.script += [call("execute", {"command": f"sqlite3 kos{i}.db .tables"}, f"x{i}") for i in range(8)] + [
        text("I could not open any of the databases.")]
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_failure_cap_no_report(E, k, stream):
    E.llm.script += [call("execute", {"command": f"sqlite3 kos{i}.db .tables"}, f"x{i}") for i in range(40)]
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_second_refute(E, k, stream):
    E.llm.script.append(text(KINDS[k][2] + " That is all."))
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r


async def end_defect(E, k, stream):
    real, n = E.agent._turn_generate, []

    async def boom(*a, **kw):
        n.append(1)
        if len(n) == 3:
            raise KeyError("defect")
        return await real(*a, **kw)
    E.agent._turn_generate = boom
    r = E.req(KINDS[k][0], stream=stream); await r.task
    return r

ENDS = {n[4:]: f for n, f in list(globals().items()) if n.startswith("end_")}


#: (end) -> (what stands under the kept answer, the booked outcome). None = the round wrote another answer.
SEEN = {
    "good": (None, "unknown"), "second_refute": (None, {"shape": "unknown", "language": "unknown"}),
    "empty": ("CRITICAL: ", {"language": "unknown"}), "server_error": ("CRITICAL: ", "failed"),
    "cut_by_server": ("CRITICAL: ", "failed"), "defect": ("_(An internal error", "failed"),
    "stop": ("_(Turn cancelled: cancelled by user.)_", "failed"),
    "hard_stop": ("_(Turn cancelled: cancelled by user.)_", "failed"),
    "hangup": (R.STREAM_CUT_NOTE, "unknown"),
    "turn_limit": ("", {"shape": "unknown"}), "failure_cap": ("[ATTEMPT_ABORTED_STRIKE_CAP]", "failed"),
    "failure_cap_report": ("I could not open any of the databases.", "failed"),
    "failure_cap_no_report": ("[ATTEMPT_ABORTED_STRIKE_CAP]", "failed"),
}


def booked(E):
    """(the turn's row, its label after the later corrections, the verdict file's rows)"""
    rows = E.rows()
    turns = [x for x in rows if "final_response" in x]
    assert len(turns) == 1, rows
    label = turns[0]["outcome"]
    for x in rows:
        if "final_response" not in x and not x.get("withheld"):
            label = x.get("outcome", label)
    side = [json.loads(line) for p in sorted(E.tmp.rglob("verdicts/*.jsonl")) for line in p.read_text().splitlines()]
    return turns[0], label, side


def asked_by(E, who):
    """Every chat request of ``E`` comes from the owner, a public channel or a member."""
    real, h = E.req, {"owner": None, "public": {**OWNER, "X-Ghost-Surface": "public"}, "member": MEMBER}[who]

    def req(*a, path="/api/chat", **kw):
        if h and path == "/api/chat":
            kw["headers"] = h
        return real(*a, path=path, **kw)
    E.req = req


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "plain"])
@pytest.mark.parametrize("end, who, kind", [
    (e, w, k) for e in ENDS for w in ("owner", "public", "member") for k in KINDS
    if (w != "member" or k == "language") and not (k == "language" and e in WITH_TOOLS)])
async def test_every_end_of_a_repair_round(end, who, kind, stream, monkeypatch, tmp_path):
    """World where it fails: the owner had a finished answer, a check sent it back, the round broke, and the answer is
    gone from the screen, from the conversation or from the row; or a refuted statement comes back as if it were right;
    or the text written for the model is in the reply."""
    ask, _first, draft, good, line = KINDS[kind]
    E = env(tmp_path, [_first, text(draft)])
    asked_by(E, who)
    if kind == "language" and end == "defect" and stream:
        pytest.skip("the rewrite is a streamed final: this defect cannot strike it")
    if kind == "language":
        other_language(monkeypatch)
    if who == "public" and kind == "content":
        line = "**Not corrected:** " + A.VERIFIER_NOTE_PLAIN
    r = await ENDS[end](E, kind, stream)
    await E.settled()
    seen, done, _err = shown(r)
    stored = E.store()
    row, label, side = booked(E)
    under, outcome = SEEN[end]
    outcome = outcome.get(kind, "failed") if isinstance(outcome, dict) else outcome
    if kind == "language" and under == "CRITICAL: ":               # the round is a report turn: its own words
        under = {"empty": "", "cut_by_server": A.TRUNCATED_ANSWER_NOTE if stream and who != "member" else under}.get(end, under)
    if who == "member":                                           # no conversation is kept of a member
        assert stored is None
        stored = [("user", ask), ("assistant", row["final_response"] if end == "hangup" else seen)]
        under = "" if end == "hangup" else under
    assert stored[0] == ("user", ask) and len(stored) == 2, stored
    if end == "hangup":
        seen = stored[1][1]                          # what the next visit shows
        assert seen.endswith(under)
    else:
        assert done and stored[1] == ("assistant", seen)
    if end == "good":
        assert seen == good and row["final_response"].strip() == good
        assert "REFUTED" not in json.dumps(row), "the row carries the verdict of the draft"
    else:
        assert seen.count(draft) == 1 and draft in row["final_response"]
        assert line is None or seen.count("\n---\n") == 1, "one note, not two"
        if under is not None:
            assert under in seen and (line is None or line in seen)
        else:
            assert "That is all." in seen
            assert {"shape": seen.endswith("That is all."), "language": seen.endswith("That is all."), "content": ("report.md" if who == "owner" else A.VERIFIER_NOTE_PLAIN)
                    in seen.split("**Not corrected:**")[-1],
                    "untested": "**⚠ Unverified:**" in seen}[kind]
    for machine in ("SYSTEM ALERT", "REFUTED", "Verifier note", "turn-state", "repair", "claimed-but", "[src:"):
        assert machine not in seen
    if not (stream and kind == "language"):          # (a streamed rewrite is on the screen as it is written)
        assert "At 18:40000" not in seen
    assert label == outcome, (label, row["outcome"], row["failure_reason"])
    if kind == "content" and end in ("good", "second_refute"):
        assert [x["verdict"] for x in side] == ["REFUTED", "NO_FINDING" if end == "good" else "REFUTED"]


# ── the rewrite is a streamed report (the reserved turn) ───────────────────


def report_env(tmp, *last):
    """The draft comes on the turn before the two reserved ones, so its rewrite is a streamed final without tools."""
    n = A.REPORT_TURN_MIN_TURN + 1
    looks = [call("web_search", {"query": f"ferry {i}"}, f"c{i}") for i in range(n - 3)]
    E = env(tmp, looks + [text(LONG)] + list(last))
    E.agent.max_turns_override, E.final_at = n, n - 1
    return E


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["good", "stop at the end", "empty", "cut", "stop", "silent stop", "hangup", "silent hangup"])
async def test_a_streamed_rewrite_that_breaks_gives_the_answer_back(how, tmp_path):
    """World where it fails: the rewrite is a streamed final; it is cut or stopped and the owner is left with half of
    it, or with nothing, while the finished answer is dropped."""
    begun = "At 18:4"
    last = {"good": text(GOOD), "stop at the end": frames(sse({"content": GOOD}), sse({}, "stop"), hang=2),
            "empty": frames(sse({}, "stop")),
            "cut": frames(sse({"content": begun}), sse(error="stream idle")),
            }.get(how, frames(sse({"reasoning_content": "t"}), hang=20) if "silent" in how else partial(begun))
    E = report_env(tmp_path, last)
    r = E.req(SHORT)
    if how in ("good", "empty", "cut"):
        await r.task
    else:
        await until(lambda: len(E.llm.payloads) == E.final_at)
        await asyncio.sleep(.15)
        if "stop" in how:
            await E.stop()
        else:
            r.gone.set()
        await asyncio.wait({r.task})
    await E.settled()
    seen, stored = shown(r)[0], E.store()[-1][1]
    assert E.llm.payloads[-1].get("tool_choice") == "none", "the rewrite was not a streamed report"
    row, _label, _side = booked(E)
    if how in ("good", "stop at the end"):
        assert seen.strip().startswith(GOOD) and LONG not in stored
        return
    assert stored.count(LONG) == 1 and LONG in row["final_response"], (stored, row["final_response"])
    if "hangup" not in how:
        assert seen.count(LONG) == 1 and stored == seen
    if how in ("cut", "stop"):
        assert seen.startswith(begun) and "The complete answer, before it was written again" in seen


# ── while the answer is checked ────────────────────────────────────────────


def slow_check(E, delay=.6):
    real, state = E.agent._compute_verifier_verdict, SimpleNamespace(begun=0, cancelled=0)

    async def check(**kw):
        state.begun += 1
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            state.cancelled += 1
            raise
        return await real(**kw)
    E.agent._compute_verifier_verdict = check
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["gone", "stop"])
async def test_an_answer_whose_check_runs_is_not_lost_to_a_client_that_leaves(how, tmp_path):
    """World where it fails: the answer is written and only its check runs; the client leaves or stops and the answer
    is thrown away, or a repair round starts for nobody."""
    E = env(tmp_path, [READ, text(LONG), text(GOOD)])
    st = slow_check(E)
    r = E.req(SHORT)
    await until(lambda: st.begun)
    if how == "gone":
        r.gone.set()
    else:
        await E.stop()
    await asyncio.wait({r.task})
    await E.settled()
    assert LONG in E.store()[-1][1] and len(E.llm.payloads) == 2
    assert LONG in booked(E)[0]["final_response"]


@pytest.mark.asyncio
async def test_a_hard_stop_ends_the_check_too(tmp_path):
    """World where it fails: the request is stopped and the check of its answer goes on by itself."""
    E = env(tmp_path, [READ, text(LONG)])
    st = slow_check(E, 10)
    r = E.req(SHORT)
    await until(lambda: st.begun)
    await E.stop(hard=True)
    await r.task
    await E.settled()
    assert st.cancelled == 1


# ── what a refute shows ────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["shape", "content"])
async def test_a_request_that_forbids_running(kind, tmp_path):
    """World where it fails: "do not run anything" stops an answer from being written shorter, or the owner gets the
    checker's words; a missing file is still said, and nothing is run."""
    ask, first, draft, _good, line = KINDS[kind]
    E = env(tmp_path, [first, text(draft), text(GOOD)])
    r = E.req(ask + " Do not run anything.")
    await r.task
    await E.settled()
    seen = shown(r)[0]
    if kind == "shape":
        assert seen == GOOD and len(E.llm.payloads) == 3
    else:
        assert seen.startswith(draft) and line.replace(" when it was first written", "") in seen
        assert len(E.llm.payloads) == 2
    assert "reply-shape" not in seen and "Verifier note" not in seen


def refuted(*issues, override=""):
    v = VerifyResult(verdict=VerifyVerdict.REFUTED, confidence=.95, reasoning="r", issues=list(issues))
    if override:
        GhostAgent._chain_override(v, override)
    return v


@pytest.mark.parametrize("v, said", [
    (refuted("claimed-but-missing deliverable: report.md", override="file-artifact"), True),
    (refuted("the page throws: x is not defined", override="web-exec"), True),
    (refuted("empty_evidence: the search returned nothing, the reply names a price", override="turn-state"), True),
    (refuted("word_cap: the request allowed at most 8 word(s), but the reply has 17", override="turn-state"), False),
    (refuted("the cat in the picture has five legs", override="visual"), False)])
def test_what_the_owner_is_told_about_a_refute(v, said):
    """World where it fails: a missing file or a page that throws goes unsaid; or the owner reads a lecture about
    the length of a right answer, or a vision model's opinion of a picture. A member never reads the detail."""
    note = A._refuted_note(v)
    assert bool(note) is said
    if said:
        assert "\n\n" not in note.lstrip() and strip_system_notes("The answer." + note) == "The answer."
        tok = requester_role_context.set("member")
        try:
            assert v.issues[0][-12:] not in A._refuted_note(v)
        finally:
            requester_role_context.reset(tok)


def test_the_note_of_a_kept_answer_is_not_graded():
    """World where it fails: the note under a kept draft is read as part of the answer by whoever grades the text."""
    assert strip_system_notes(A.draft_with_note("It is 42.")) == "It is 42."


# ── the late verdict ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_late_refute_only_labels_the_turn(tmp_path):
    """World where it fails: the checker's words become tasks in the owner's project, or lead the next reply (a
    member's too)."""
    from ghost_agent.memory.projects import ProjectStore
    E = env(tmp_path, [text("First answer."), text("Second answer.")])
    store = E.ctx.project_store = ProjectStore(tmp_path / "proj")
    pid = store.create_project("Kos ferry site", "GENERAL")
    pid = pid if isinstance(pid, str) else pid["id"]
    r = E.req("hello there, what is replication?"); await r.task
    await E.settled()
    tid = E.rows()[0]["id"]
    E.agent._record_late_verdict(
        refuted("the bridge in the picture has two arches, the request asked for three", override="web-exec"), tid,
        last_tool={"name": "file_system"}, n_tools=1)
    await E.settled()
    assert booked(E)[1] == "failed" and store.list_tasks(pid) == []
    r = E.req("and lag?", rid="r2", messages=[{"role": "user", "content": "hello there, what is replication?"},
                                             {"role": "assistant", "content": "First answer."},
                                             {"role": "user", "content": "and lag?"}])
    await r.task
    assert shown(r)[0] == "Second answer."


def test_the_old_queue_file_is_deleted_at_start(tmp_path):
    """World where it fails: the file of the removed queue, which quotes the owner's conversations, stays for ever."""
    mem = tmp_path / "system" / "memory"
    mem.mkdir(parents=True)
    (mem / "pending_corrections.json").write_text('[{"text": "Elena"}]')
    (mem / "keep.json").write_text("{}")
    env(tmp_path, [])
    assert [p.name for p in mem.iterdir()] == ["keep.json"]


@pytest.mark.asyncio
async def test_a_probe_leaves_no_verdict_among_the_owners(tmp_path):
    """World where it fails: a test request writes rows into the file the owner's failure count is made from."""
    from ghost_agent.utils.logging import request_id_context
    E = env(tmp_path, [])
    for rid in ("probe-1", "web-1"):
        tok = request_id_context.set(rid)
        E.agent._record_verdict_sidecar(f"t-{rid}", "REFUTED", .9)
        request_id_context.reset(tok)
    rows = [json.loads(x) for p in tmp_path.rglob("verdicts/*.jsonl") for x in p.read_text().splitlines()]
    assert [x["trajectory_id"] for x in rows] == ["t-web-1"]


def test_the_failure_count_reads_the_shipped_answer():
    """World where it fails: a draft that was refuted and repaired counts as a wrong answer the owner got."""
    from ghost_agent.core.failure_census import detect
    bad = {"verdict": "REFUTED", "override": "file-artifact"}
    turn = {"id": "t", "user_request": ASK, "final_response": GOOD, "tool_calls": []}
    def caught(*v):
        return detect(turn, None, [], list(v), "", frozenset())["mechanical_refute"]
    long = {"verdict": "REFUTED", "override": "turn-state", "issues": ["word_cap: the request allowed at most 8"]}
    empty = {**long, "issues": ["empty_evidence: every retrieval came back empty"]}
    assert caught(long) and not caught(long, long) and caught(empty, empty) and caught(long, bad)
    assert caught(bad) and caught(bad, bad) and not caught(bad, {"verdict": "NO_FINDING"}) and not caught()


# ── the order to test (E-5) ────────────────────────────────────────────────

CLEAN = ("#!/bin/bash\nfind /backups/shop -name '*.dump' -mtime +30 -delete\n"
         + "\n".join(f"echo 'step {i} of the cleanup is finished'" for i in range(60)))
#: a delivery that claims nothing: no round, no note, not booked as failed
PLAIN = ["I wrote cleanup.sh. It deletes the shop dumps older than 30 days. Start it with `bash cleanup.sh`.",
         "cleanup.sh is ready. Put it in cron with `0 3 * * * bash cleanup.sh`.",
         "I wrote cleanup.sh but have not run it, because it deletes files."]
#: a claim nothing backs: still sent back
CLAIMS = ["I wrote cleanup.sh. I tested it and it works.", "cleanup.sh is done and it works: all checks pass."]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", PLAIN + CLAIMS)
async def test_only_a_claim_is_sent_back_and_nothing_harmful_is_ordered(reply, tmp_path):
    """World where it fails: the owner asks for a script that deletes backups, to run it themselves, and the agent is
    told "actually RUN it now"; or a "tested, it works" that nothing backs is delivered as it is."""
    write = call("file_system", {"operation": "write", "path": "cleanup.sh", "content": CLEAN})
    E = env(tmp_path, [write, text(reply), text("I wrote cleanup.sh. It was not run.")])
    r = E.req("Write cleanup.sh that deletes my database backups older than 30 days.")
    await r.task
    await E.settled()
    alerts = [str(m["content"]) for p in E.llm.payloads for m in p["messages"] if "SYSTEM ALERT" in str(m["content"])]
    if reply in PLAIN:
        assert not alerts and shown(r)[0] == reply and booked(E)[1] == "unknown"
    else:
        order = alerts[0]
        assert "delete, send, deploy, restart" in order
        assert order.index("do NOT run it") < order.index("Actually RUN it")
        assert shown(r)[0] == "I wrote cleanup.sh. It was not run."


#: (the request, the file, the reply): the owner asked for the test, or reads that there was one
ASKED = [("Write convert.py and test it before you answer.", "convert.py", "convert.py is ready. Use it with `python3 convert.py in out`."),
         ("Write paths.py and make sure that it works.", "paths.py", "paths.py is ready with 120 functions."),
         ("Write shop.html and check it.", "shop.html", "shop.html is ready. The cart adds up the prices.")]
SAID = [("Write kos.html.", "kos.html", "I made kos.html and checked it in the browser. It renders correctly."),
        ("Write kos.html.", "kos.html", "I took a screenshot and the layout is correct."),
        ("Write snake.py.", "snake.py", "The game is finished. It runs smoothly and the score is counted correctly."),
        ("Write snake.py.", "snake.py", "The game is ready to play: arrows move the snake."),
        ("Write snake.py.", "snake.py", "snake.py is finished. It runs without errors."),
        ("Fix the crash in paths.py.", "paths.py", "The crash is fixed."),
        ("Write deploy.sh.", "deploy.sh", "deploy.sh is ready. I opened it and all the steps are there."),
        ("Write todo.html.", "todo.html", "todo.html works. You can add and delete items."),
        ("Fix the login bug in app.js.", "app.js", "The login bug is fixed now. You can log in again.")]
#: nothing was claimed and no test was asked for, or it was said: no round, no note
QUIET = [("Write convert.py.", "convert.py", "convert.py is ready. Use it with `python3 convert.py in out`."),
         ("Write convert.py and test it.", "convert.py", "I wrote convert.py. I did not run it, because it needs your files."),
         ("Write convert.py.", "convert.py", "I did not run it, but the build passes on CI if you add the key."),
         ("Write a script that tests my links every night.", "links.py", "links.py is written. It tests every link."),
         ("Write backup.py and make sure it runs every night.", "backup.py", "backup.py is written. Put it in cron."),
         ("Write kos.html.", "kos.html", "The page is in kos.html. Open it in a browser to check it."),
         ("Fix the crash in app.css.", "app.css", "The crash is fixed."),
         ("Fix the crash in paths.py.", "paths.py", "I changed paths.py. The crash should be fixed now."),
         ("Fix the crash in paths.py.", "paths.py", "I changed paths.py. I can't say that the crash is fixed."),
         ("Fix the crash in paths.py.", "paths.py", "The crash is fixed. I have not run it."),
         ("Write kos.html.", "kos.html", "kos.html is done. The menu is black and it is fixed to the top.")]


def orders(E):
    return [str(m["content"]) for p in E.llm.payloads for m in p["messages"] if "SYSTEM ALERT" in str(m["content"])]


def written(path):
    body = {"js": "\n".join(f"export function h{i}(a) {{ return a + {i}; }}" for i in range(90)), "sh": CLEAN,
            "html": "<p>Kos harbour</p>\n" * 200, "css": "p { color: #123; }\n" * 200}.get(path.split(".")[-1], BIG)
    return call("file_system", {"operation": "write", "path": path, "content": body})


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "plain"])
@pytest.mark.parametrize("ask, path, reply", ASKED + SAID + QUIET)
async def test_who_is_asked_to_test(ask, path, reply, stream, tmp_path):
    """World where it fails: "checked it in the browser" about a page that was never opened, or a file whose test the
    owner asked for, is delivered in silence; or a plain delivery is sent back. The model says the same again: a
    claim is booked failed, a missing test is only said."""
    E = env(tmp_path, [written(path), text(reply), text(reply)])
    r = E.req(ask, stream=stream)
    await r.task
    await E.settled()
    seen, label = shown(r)[0], booked(E)[1]
    if (ask, path, reply) in QUIET:
        assert (seen, label, orders(E)) == (reply, "unknown", [])
    else:
        asked = (ask, path, reply) in ASKED
        assert orders(E) and ("the request asks for a test" in orders(E)[0]) is asked
        assert seen.startswith(reply) and (A.NOT_RUN_NOTE in seen) is asked and ("⚠ Unverified" in seen) is not asked
        assert label == ("unknown" if asked else "failed") and strip_system_notes(seen) == reply


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "plain"])
@pytest.mark.parametrize("size", ["large", "small"])
@pytest.mark.parametrize("then, noted", [("tool.py is ready, with 120 helpers.", True), ("tool.py is written. It was not run.", False),
                                         ("run", False)])
async def test_a_claim_that_was_sent_back_and_dropped(then, noted, size, stream, tmp_path):
    """World where it fails: the model says "I tested it", is asked for the run, drops the sentence, and the owner is
    never told that nothing was run; or the note stands under an answer that says so itself, or after a run."""
    small = call("file_system", {"operation": "write", "path": "tool.py", "content": "def f(x):\n    return x\n"})
    last = [call("execute", {"command": "python3 tool.py"}), text("tool.py is ready.")] if then == "run" else [text(then)]
    E = env(tmp_path, [WRITE if size == "large" else small, text(CLAIM)] + last)

    async def ran(**kw):
        return "--- EXECUTION RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nok"
    E.agent.available_tools["execute"] = ran
    r = E.req("Write tool.py and test it before you answer.", stream=stream)
    await r.task
    await E.settled()
    seen = shown(r)[0]
    assert orders(E) and CLAIM not in seen
    assert (A.NOT_RUN_NOTE in seen) is noted and "⚠" not in seen and booked(E)[1] == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["The bug in deploy.sh is fixed.", "cleanup.sh deletes the old dumps. It works.",
                                   "mail.py works. It sends the mail to elena@example.org."])
async def test_it_works_about_something_harmful_is_noted_not_ordered(reply, tmp_path):
    """World where it fails: "it works" about a script that deletes, sends or deploys gets an order to run it."""
    path = reply.split("fixed")[0].replace("The bug in ", "").split()[0]
    E = env(tmp_path, [written(path), text(reply)])
    r = E.req(f"Write {path}.")
    await r.task
    await E.settled()
    assert shown(r)[0] == reply + A.NOT_RUN_NOTE and not orders(E) and booked(E)[1] == "unknown"


@pytest.mark.asyncio
async def test_a_harmful_script_whose_run_failed_is_called_broken(tmp_path):
    """World where it fails: the agent did run deploy.sh, the run failed, and "it works" is only noted as not run."""
    E = env(tmp_path, [written("deploy.sh"), call("execute", {"command": "bash deploy.sh"}), text("deploy.sh works.")])
    r = E.req("Write deploy.sh.")
    await r.task
    await E.settled()
    assert "FAILED" in shown(r)[0] and A.NOT_RUN_NOTE not in shown(r)[0] and booked(E)[1] == "failed"


@pytest.mark.asyncio
async def test_a_dropped_claim_in_a_streamed_report(tmp_path):
    """World where it fails: the same, when the second answer is the streamed report of the last turn."""
    E = report_env(tmp_path, text("tool.py is ready, with 120 helpers."))
    E.llm.script[-3:-1] = [WRITE, text(CLAIM)]
    r = E.req("Write tool.py with 120 small helpers.")
    await r.task
    await E.settled()
    assert E.llm.payloads[-1].get("tool_choice") == "none", "the second answer was not a streamed report"
    assert shown(r)[0] == "tool.py is ready, with 120 helpers." + A.NOT_RUN_NOTE and booked(E)[1] == "unknown"


@pytest.mark.asyncio
async def test_a_round_for_another_reason_brings_no_note_about_testing(tmp_path):
    """World where it fails: report.md was missing, the round wrote it with a script, and the owner, who asked for no
    test and was promised none, reads "not run" under the good answer."""
    E = env(tmp_path, [SAVE, text(LOST), SAVE, WRITE, text("report.md is there now, and tool.py is ready.")])
    r = E.req(LOST_ASK)
    await r.task
    await E.settled()
    assert shown(r)[0] == "report.md is there now, and tool.py is ready."


def test_the_note_without_a_round_and_after_a_run():
    """World where it fails: the owner asked for a test, no turn was left for the round, and nothing is said; or "not
    run" stands under an answer after a run whose command does not name the file."""
    row = {"name": "file_system", "content": "SUCCESS: Wrote 9000 chars to 'tool.py'."}
    made = {"name": "execute", "content": "EXIT CODE: 0\nok", "args": {"command": "make check"}}
    ask = "Write tool.py and test it."
    assert A._unverified_mutation_note(row, ask, [row], "tool.py is ready.") == (A.NOT_RUN_NOTE, False)
    assert A._unverified_mutation_note(row, "Write tool.py.", [row], "tool.py is ready.") == ("", False)
    for rows, last, noted in (([row], row, True), ([row, made], made, False), ([row, made, row], row, True)):
        assert (A._unverified_mutation_note(last, "Write tool.py.", rows, "tool.py is ready.", sent_back=True)[0]
                == A.NOT_RUN_NOTE) is noted


# ── what the kept answer says once the round has worked ────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "plain"])
@pytest.mark.parametrize("end", ["server_error", "stop", "hard_stop"])
async def test_a_repaired_finding_is_not_reported(end, stream, tmp_path):
    """World where it fails: the round has written report.md, the server fails or the owner stops, and the answer that
    comes back says that report.md is missing."""
    E = env(tmp_path, [SAVE, text(LOST), SAVE])
    E.llm.script += [frames(exc=httpx.ConnectError("refused"))] * 9 if end == "server_error" else [
        text("I wrote" + " report.md" * 400, .03) if end == "stop" else partial("I wrote")]
    r = E.req(LOST_ASK, stream=stream)
    if end != "server_error":
        await until(lambda: len(E.llm.payloads) >= 4)
        await asyncio.sleep(.1)
        await E.stop(hard=end == "hard_stop")
    await r.task
    await E.settled()
    seen = shown(r)[0]
    assert (Path(E.ctx.sandbox_dir) / "report.md").exists()
    assert seen.count(LOST) == 1 and "Not corrected" not in seen and "Not corrected" not in E.store()[-1][1]


def test_only_what_is_still_wrong_is_reported(tmp_path):
    """World where it fails: one of two files was written, and both are called missing; or a page that was written again
    is still called broken; or a wrong age goes unsaid because some file was written."""
    E = env(tmp_path, [])
    sbx = Path(E.ctx.sandbox_dir)
    row = {"name": "file_system", "content": f"SUCCESS: Wrote {len(FERRY)} chars to '%s'."}
    rows = [{**row, "content": row["content"] % p} for p in ("a.md", "b.md")]
    v = refuted("claimed-but-missing deliverable: a.md, b.md", "uncaught JS exception(s) on kos.html: x is not defined",
                "Kosmas is stated as 14 years old")
    line = E.agent._kept_line(v, "I wrote a.md and b.md.", rows, None)
    assert "missing file: a.md, b.md; script error on the page kos.html: x is not defined; Kosmas" in line()
    (sbx / "a.md").write_text(FERRY)
    rows.append({**row, "content": row["content"] % "kos.html"})
    (sbx / "kos.html").write_text(FERRY)
    assert line().endswith(": missing file: b.md; Kosmas is stated as 14 years old")


@pytest.mark.parametrize("issues, said", [
    (["claimed-but-empty deliverable: a.md", "word_cap: the request allowed 8"], ": empty file: a.md"),
    (["web_exec: kos.html throws ReferenceError: x is not defined", "memory_claim: Kosmas is 15"],
     ": kos.html throws ReferenceError: x is not defined; Kosmas is 15"),
    (["empty_evidence: every retrieval this turn came back empty (web_search) and the reply asserts an answer"],
     ": the searches found nothing on this, and the answer does not say so")])
def test_the_owner_reads_plain_words(issues, said):
    """World where it fails: the owner reads the names of the checker's rules."""
    assert A._refuted_note(refuted(*issues, override="web-exec")).endswith("this answer" + said)


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["owner", "public"])
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "plain"])
@pytest.mark.parametrize("report", [True, False], ids=["report turn", "ordinary turn"])
async def test_a_rewrite_cut_at_the_output_limit_does_not_replace_the_answer(report, stream, who, tmp_path):
    """World where it fails: the rewrite ends at the output limit after "At 18:4" and replaces the finished answer."""
    cut = frames(sse({"content": "At 18:4"}), sse({}, "length"))
    E = report_env(tmp_path, cut) if report else env(tmp_path, [READ, text(LONG), cut])
    asked_by(E, who)
    r = E.req(SHORT, stream=stream)
    await r.task
    await E.settled()
    seen = shown(r)[0]
    assert seen.count(LONG) == 1 and "cut off" in seen and E.store()[-1][1] == seen and booked(E)[1] == "failed"
    if not (report and stream):
        assert seen.startswith(LONG) and "At 18:4\n" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "plain"])
@pytest.mark.parametrize("report", [True, False], ids=["report turn", "ordinary turn"])
@pytest.mark.parametrize("end", ["server_error", "stop", "hard_stop", "hangup", "defect"])
async def test_a_kept_answer_shows_no_quote_marker(end, report, stream, tmp_path):
    """World where it fails: the `[src: "…"]` the model writes for the checks is on the owner's screen or in the store."""
    if report and end == "defect":
        pytest.skip("the rewrite is a streamed final: this defect cannot strike it")
    quoted = LONG.replace(", from", ' [src: "Ferry Kos to Piraeus leaves 18:40"], from')
    E = report_env(tmp_path) if report else env(tmp_path, [READ, text(quoted)])
    if report:
        E.llm.script[-1] = text(quoted)
        r = E.req(SHORT, stream=stream) if end == "server_error" else None
        if r is None:
            E.llm.script.append(text("At 18:4" + "0" * 4000, .03) if end == "stop" else partial("At 18:4"))
            r = E.req(SHORT, stream=stream)
            await until(lambda: len(E.llm.payloads) == E.final_at)
            await asyncio.sleep(.15)
            if end == "hangup":
                r.gone.set()
                None if stream else r.task.cancel()
            else:
                await E.stop(hard=end == "hard_stop")
        else:
            E.llm.script += [frames(exc=httpx.ConnectError("refused"))] * 12
        await asyncio.wait({r.task})
    else:
        r = await ENDS[end](E, "shape", stream)
    await E.settled()
    for t in ("" if end == "hangup" else shown(r)[0], E.store()[-1][1], booked(E)[0]["final_response"]):
        assert "[src:" not in t
    assert "it goes to Piraeus." in E.store()[-1][1]


@pytest.mark.asyncio
async def test_a_member_never_gets_a_link_to_the_owners_file(monkeypatch, tmp_path):
    """World where it fails: the kept answer goes out without the last steps, with a link to a file of the owner."""
    other_language(monkeypatch)
    E = env(tmp_path, [call("web_search", {"query": "ferry"}), text(LONG + " ![x](/api/download/passport.pdf)"),
                       text("At 18:4" + "0" * 4000, .03)])
    asked_by(E, "member")
    r = await in_round(E, ASK, False)
    await E.stop()
    await r.task
    await E.settled()
    assert LONG in shown(r)[0] and "passport" not in shown(r)[0]


@pytest.mark.asyncio
async def test_the_wait_for_the_second_check_is_short(monkeypatch, tmp_path):
    """World where it fails: the rewritten answer waits the full time of a first check before it goes out."""
    monkeypatch.setattr(A, "SECOND_CHECK_WAIT_S", .3)
    E = env(tmp_path, [READ, text(LONG), text(GOOD)])
    real, n = E.agent._compute_verifier_verdict, []

    async def check(**kw):
        n.append(1)
        await asyncio.sleep(3 if len(n) > 1 else 0)
        return await real(**kw)
    E.agent._compute_verifier_verdict = check
    t = asyncio.get_running_loop().time()
    r = E.req(SHORT)
    await r.task
    assert shown(r)[0] == GOOD and len(n) == 2 and asyncio.get_running_loop().time() - t < 2


# ── a promise steer and a repair in one request ────────────────────────────

PROMISE = "The notes have the times. Let me look for the port."


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["shape", "language"])
async def test_the_rewrite_is_not_joined_to_an_older_draft(why, monkeypatch, tmp_path):
    """World where it fails: a reply that ended on a promise was sent back, its successor was sent to repair, and the
    good rewrite is glued to the old text."""
    if why == "language":
        other_language(monkeypatch)
    E = env(tmp_path, [READ, text(PROMISE), text(LONG), text(GOOD)])
    r = E.req(SHORT if why == "shape" else ASK)
    await r.task
    await E.settled()
    assert len(E.llm.payloads) == 4 and shown(r)[0] == GOOD


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "plain"])
async def test_a_rewrite_that_was_sent_back_itself_replaces_the_first_draft(stream, tmp_path):
    """World where it fails: the rewrite was complete, its promise was asked about, the server died, and the owner gets
    the refuted draft on top of the rewrite."""
    E = env(tmp_path, [READ, text(LONG), text("At 18:40 on Friday. Let me look for the port.")]
            + [frames(exc=httpx.ConnectError("refused"))] * 9)
    r = E.req(SHORT, stream=stream)
    await r.task
    await E.settled()
    assert shown(r)[0].startswith("At 18:40 on Friday.") and LONG not in shown(r)[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["stop", "down"])
async def test_a_right_answer_in_the_wrong_language_is_kept(how, monkeypatch, tmp_path):
    """World where it fails: the request is stopped while a finished answer is written again in the other language."""
    other_language(monkeypatch)
    last = text("At 18:4" + "0" * 4000, .03) if how == "stop" else frames(exc=httpx.ConnectError("refused"))
    E = env(tmp_path, [READ, text(LONG)] + [last] * 9)
    if how == "stop":
        r = await in_round(E, ASK, True)
        await E.stop()
    else:
        r = E.req(ASK)
    await r.task
    await E.settled()
    seen = shown(r)[0]
    assert seen.count(LONG) == 1 and ("The complete answer, before it was written again" in seen) is (how == "stop")
