"""§5AU `calls`, round 2: what an independent reader found inside the first fixes (R2C-1 … R2C-12).

The loop is driven with the harness of `test_5au_calls.py` (scripted model, real workspace); the project tests use the
model-facing `manage_projects` over a real `ProjectStore`."""
import json
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import ghost_agent.core.agent as A
import ghost_agent.tools.projects as P
from ghost_agent.core import stream_guards as SG
from ghost_agent.core.request_effects import call_only_reads, side_by_side
from ghost_agent.memory.projects import ProjectStore
from tests.test_5au_calls import (AVAILABLE, N, P as CLOSE, QUOTES, W, X, Overlap, block, call, calls, drive, make, nxt,
                                  parse, quoted, _repaired)


# ───────────── R2C-1: closes of one message, in any order ─────────────

def _project(tmp_path, n):
    """An agent whose `manage_projects` is the real one, over a project with ``n`` tasks, each after the one before."""
    (tmp_path / "ws").mkdir()
    agent = make(tmp_path / "ws")
    store = ProjectStore(tmp_path / "store")
    pid = store.create_project("Kos trip", kind="GENERAL", goal="plan the trip")
    tids = [store.add_task(pid, f"Step {i}") for i in range(n)]
    for a, b in zip(tids, tids[1:]):
        store.update_task(b, depends_on=[a])
    ctx = SimpleNamespace(project_store=store, current_project_id=pid, sandbox_dir=str(tmp_path / "ws"),
                          args=SimpleNamespace(), llm_client=None, memory_system=None)
    agent.context.project_store, agent.context.current_project_id = store, pid

    async def projects(**kw):
        return await P.tool_manage_projects_for_model(ctx, **kw)
    agent.available_tools["manage_projects"] = projects
    return agent, store, pid, tids


def _close(tid, i):
    return ("manage_projects", {"action": "task_update", "task_id": tid, "status": "DONE",
                                "result": f"step {i} is finished: the ferry and the hotel are booked"})


@pytest.mark.parametrize("order", [(0, 1), (1, 0), (0, 1, 2), (2, 1, 0), (1, 2, 0), (2, 0, 1)])
async def test_dependent_closes_of_one_message_all_land(tmp_path, order):
    """World where it fails: each close waits for the one before it, so a dependent written first is refused — its
    dependency's close has not even started."""
    agent, store, _, tids = _project(tmp_path, len(order))
    await drive(agent, {"calls": calls(*[_close(tids[i], i) for i in order])}, user="mark the steps done")
    assert [store.get_task(t)["status"] for t in tids] == ["DONE"] * len(order)


async def test_closes_next_to_other_calls_keep_their_place(tmp_path):
    """The closes run as one group; the calls around them keep the written order (the write before, the read after)."""
    agent, store, pid, (a, b) = _project(tmp_path, 2)
    _, m = await drive(agent, {"calls": calls(W("trip.md", "booked\n"), _close(b, 1), _close(a, 0),
                                              ("manage_projects", {"action": "task_list", "project_id": pid}),
                                              X("cat trip.md > copy.md"))}, user="mark the steps done")
    assert [store.get_task(t)["status"] for t in (a, b)] == ["DONE"] * 2
    assert (tmp_path / "ws/copy.md").read_text() == "booked\n"
    listed = [str(x["content"]) for x in m.seen[1] if '"count": 2' in str(x.get("content"))][-1]
    assert "PENDING" not in listed and "WAITING" not in listed and "READY" not in listed, listed


async def test_a_close_whose_dependency_stays_open_is_still_refused(tmp_path):
    agent, store, _, (a, b) = _project(tmp_path, 2)
    await drive(agent, {"calls": calls(_close(b, 1))}, user="mark step 2 done")
    assert store.get_task(b)["status"] != "DONE" and store.get_task(a)["status"] != "DONE"


# ───────────── R2C-2: what runs side by side ─────────────

@pytest.mark.parametrize("action", ["list", "get", "status", "changes", "task_list", "artifact_list"])
async def test_the_project_look_ups_write_nothing(tmp_path, action):
    """The reason they may run beside another call. World where it fails: a look-up that writes to the store is
    listed as a read."""
    agent, store, pid, tids = _project(tmp_path, 2)
    db = next(p for p in (tmp_path / "store").rglob("*") if p.is_file() and p.read_bytes()[:6] == b"SQLite")

    def dump():
        with sqlite3.connect(db) as c:
            return list(c.iterdump())
    before = dump()
    for args in ({}, {"project_id": pid}, {"title": "Kos trip"}):
        await agent.available_tools["manage_projects"](action=action, **args)
    assert dump() == before and call_only_reads("manage_projects", {"action": action})


SIDES = {
    "system_utility": [{"action": "check_weather", "location": c} for c in ("Kos", "Rhodes", "Athens")],
    "portfolio": [{"action": "position", "symbol": s} for s in "ABC"],
    "workspace": [{"action": a} for a in ("summary", "files", "changes")],
    "manage_projects": [{"action": "get", "project_id": str(i)} for i in range(3)],
    "youtube_transcribe": [{"url": f"https://youtu.be/abcdefghij{i}"} for i in range(3)],
    "lab": [{"action": "create", "template": "web"}, {"action": "exec", "lab_id": "lab_00000001", "command": "ls"},
            {"action": "exec", "lab_id": "lab_00000002", "command": "ls"}],
}


@pytest.mark.parametrize("tool", sorted(SIDES))
async def test_these_neighbours_run_at_the_same_time(tmp_path, tool):
    """World where it fails: three weather look-ups or three transcriptions take three times as long."""
    o = Overlap(0.03)
    await drive(make(tmp_path, **{tool: o.tool(tool)}), {"calls": calls(*[(tool, a) for a in SIDES[tool]])})
    assert o.peak == 3


VIDEO = "https://www.youtube.com/watch?v=abcdefghij0"
APART = {
    "the same video twice": [("youtube_transcribe", {"url": VIDEO}),
                             ("youtube_transcribe", {"url": "https://youtu.be/abcdefghij0"})],
    "the same lab twice": [("lab", {"action": "exec", "lab_id": "lab_1", "command": "a"}),
                           ("lab", {"action": "exec", "lab_id": "lab_1", "command": "b"})],
    "a lab call with no lab": [("lab", {"action": "exec", "command": "a"}), ("lab", {"action": "exec", "command": "b"})],
    "a destroy, then a create": [("lab", {"action": "destroy", "lab_id": "lab_1"}), ("lab", {"action": "create"})],
    "two puts": [("lab", {"action": "put", "lab_id": "lab_1"}), ("lab", {"action": "put", "lab_id": "lab_2"})],
    "a video beside a search": [("youtube_transcribe", {"url": VIDEO}), ("web_search", {"query": "x"})],
    "a lab exec beside a read": [("lab", {"action": "exec", "lab_id": "lab_1"}), ("web_search", {"query": "x"})],
    "a lab exec beside a video": [("lab", {"action": "exec", "lab_id": "lab_1"}), ("youtube_transcribe", {"url": VIDEO})],
    "a close beside a read": [("manage_projects", {"action": "task_update", "task_id": "t1", "status": "DONE"}),
                              ("manage_projects", {"action": "get"})],
    "two closes of one task": [("manage_projects", {"action": "task_update", "task_id": "t1", "status": "DONE", "result": r})
                               for r in ("a", "b")],
    "a task update that is no close": [("manage_projects", {"action": "task_update", "task_id": t, "status": "FAILED"})
                                       for t in ("t1", "t2")],
    "two scratchpad reads": [("scratchpad", {"action": "get", "key": k}) for k in "ab"],
}


@pytest.mark.parametrize("name", sorted(APART))
async def test_these_neighbours_do_not_overlap(tmp_path, name):
    """The other list. World where it fails: a group takes in a call that is not of its kind, or the same target
    twice."""
    o = Overlap(0.01)
    batch = APART[name]
    await drive(make(tmp_path, **{t: o.tool(t) for t, _ in batch}), {"calls": calls(*batch)})
    assert o.peak == 1 and len(o.order) == 4


async def test_the_same_lab_again_starts_a_new_group(tmp_path):
    """exec A, exec B, exec A, exec B: A and B together, then A and B together."""
    o = Overlap(0.02)
    lab = lambda i: ("lab", {"action": "exec", "lab_id": f"lab_{i}", "command": "ls"})      # noqa: E731
    await drive(make(tmp_path, lab=o.tool("lab")), {"calls": calls(lab(1), lab(2), lab(1), lab(2))})
    assert o.peak == 2 and [e for _, e in o.order] == ["start", "start", "end", "end"] * 2


async def test_a_lab_cancel_runs_while_its_exec_runs(tmp_path):
    """R2C-12 (§4UD). World where it fails: the cancel waits for the end of the exec it is there to end."""
    import asyncio
    stopped = asyncio.Event()

    async def lab(action=None, **kw):
        if action == "cancel":
            stopped.set()
            return "cancelled"
        await asyncio.wait_for(stopped.wait(), 3)
        return "the exec was ended"
    _, m = await drive(make(tmp_path, lab=lab), {"calls": calls(
        ("lab", {"action": "exec", "lab_id": "lab_1", "command": "sleep 99"}), ("lab", {"action": "cancel", "lab_id": "lab_1"}))})
    assert "the exec was ended" in m.text(1)
    assert side_by_side("lab", {"action": "cancel", "lab_id": ""}) is None


# ───────────── R2C-3: over the ceiling twice ─────────────

async def test_a_second_message_over_the_ceiling_is_a_flood(tmp_path):
    """World where it fails: a model that writes 150 different calls in every step runs 32 of them each time, up to
    the turn limit."""
    agent = make(tmp_path)
    _, m = await drive(agent, *[{"calls": [call(i, "execute", command=f"echo {j}-{i}") for i in range(150)]}
                                for j in range(12)])
    assert len(agent.log) == SG.TOOL_CALL_BATCH_CEILING and len(m.seen) < 7
    assert agent.context._breaker_reason == A.LOOP_REASON_FLOOD


async def test_a_full_message_after_one_over_the_ceiling_still_runs(tmp_path):
    agent = make(tmp_path)
    batch = [call(i, "execute", command=f"echo {i}") for i in range(64)]
    await drive(agent, {"calls": batch}, {"calls": batch[32:]})
    assert len(agent.log) == 64


async def test_a_second_text_message_over_the_ceiling_runs_five(tmp_path):
    agent = make(tmp_path)
    text = lambda j: "".join(block("execute", command=f"echo {j}-{i}") for i in range(40))      # noqa: E731
    _, m = await drive(agent, {"content": text(0)}, {"content": text(1)})
    assert len(agent.log) == SG.TOOL_CALL_BATCH_CEILING + 5 and "these 35 did NOT run" in m.text(2)


# ───────────── R2C-4: a leak in any argument that is not a text body ─────────────

LEAK_AT = {
    "query": (("web_search", {"query": "kos ferry" + CLOSE + N + nxt("web_search", query="rhodes ferry")}),
              [("web_search", {"query": "kos ferry"}), ("web_search", {"query": "rhodes ferry"})]),
    "key": (("update_profile", {"category": "root", "key": "city" + CLOSE + "<parameter=value>\nKos"}),
            [("update_profile", {"category": "root", "key": "city", "value": "Kos"})]),
    "category": (("update_profile", {"category": "root" + CLOSE + "<parameter=key>\ncity" + CLOSE + "<parameter=value>\nKos"}),
                 [("update_profile", {"category": "root", "key": "city", "value": "Kos"})]),
    "task_id": (("manage_projects", {"action": "task_update", "task_id": "t1" + CLOSE + "<parameter=status>\nDONE"}),
                [("manage_projects", {"action": "task_update", "task_id": "t1", "status": "DONE"})]),
    "name": (("run", {"action": "start", "name": "api" + CLOSE + "<parameter=command>\npython3 app.py"}),
             [("run", {"action": "start", "name": "api", "command": "python3 app.py"})]),
    "lab_id": (("lab", {"action": "exec", "lab_id": "lab_12345678" + CLOSE + "<parameter=cmd>\nls"}),
               [("lab", {"action": "exec", "lab_id": "lab_12345678", "cmd": "ls"})]),
    "target": (("vision_analysis", {"action": "describe_picture", "target": "s.png" + CLOSE + N + nxt("execute", command="ls")}),
               [("vision_analysis", {"action": "describe_picture", "target": "s.png"}), ("execute", {"command": "ls"})]),
    "pattern": (("file_system", {"operation": "find", "pattern": "*.py" + CLOSE + "<parameter=path>\nsrc"}),
                [("file_system", {"operation": "find", "pattern": "*.py", "path": "src"})]),
    "destination": (("file_system", {"operation": "copy", "path": "a", "destination": "b.txt" + CLOSE + N + nxt("execute", command="ls")}),
                    [("file_system", {"operation": "copy", "path": "a", "destination": "b.txt"}), ("execute", {"command": "ls"})]),
    "path, then a file": (("file_system", {"operation": "write", "path": "a.txt" + CLOSE
                                           + "<parameter=content>\n\n  <h1>hi</h1>\nx\n\n"}),
                          [("file_system", {"operation": "write", "path": "a.txt", "content": "\n  <h1>hi</h1>\nx\n"})]),
}


@pytest.mark.parametrize("name", sorted(LEAK_AT))
def test_a_leak_is_split_back_wherever_it_lands(name):
    """World where it fails: only `action`, `path` and three more are looked at; the tag soup goes out as a search."""
    (tool, args), expected = LEAK_AT[name]
    with patch.object(A, "_native_call_identity", A._native_call_identity):
        out, changed = A._repair_native_tool_calls([call(0, tool, **args)], AVAILABLE + ["run", "lab", "update_profile"])
    assert [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in out] == expected and changed


TEXT_ARGUMENTS = (
    "content old_string new_string replace_with text fact payload data command cmd check_command stdin python_code "
    "test_payload parameters_schema expression prompt system message description summary context_summary directions "
    "ledger result failure_reason evidence reason goal quote config_value value title question "
    "caption script").split()


@pytest.mark.parametrize("arg", TEXT_ARGUMENTS)
def test_a_text_argument_that_holds_a_whole_leak_arrives_as_sent(arg):
    """World where it fails: a document, script or sentence that quotes a leak is cut, and its quoted `rm` runs."""
    args = {"action": "x", arg: "summary" + CLOSE + N + nxt("execute", command="rm -rf build")}
    for tool in ("file_system", "execute", "manage_projects", "my_skill"):
        assert _repaired(tool, args) == ([(tool, args)], False)


def test_a_search_for_the_format_is_a_search():
    """`path` is no parameter of a web search, and a leaked parameter always has a value."""
    for name in ("a search about the format", "a search pattern"):
        tool, args = QUOTES[name]
        assert _repaired(tool, args) == ([(tool, args)], False)


# ───────────── R2C-5: linear time ─────────────

MB = 1_000_000
DEGENERATE = {
    "open fences": "```py\nx = 1\ny = 2\n", "two marks": "`````\nabc\n~~~\n", "bare fences": "```\n", "tildes": "~~~a\n",
    "fences with a call": "```py\n<tool_call>\n", "open calls": "<tool_call>", "json openers": "<tool_call>{",
    "open json calls": '<tool_call>{"a": [', "open parameters": "<parameter=a>",
    "mentions": "use <parameter=path> here\n", "spaces": " ", "newlines": "\n",
}


@pytest.mark.parametrize("name", sorted(DEGENERATE))
def test_a_megabyte_of_degenerate_text_is_read_in_a_second(name):
    """World where it fails: every opening is tried to the end of the text (100 KB of unclosed fences took over a
    second, 1 MB minutes) — with the event loop standing still."""
    text = DEGENERATE[name] * (MB // len(DEGENERATE[name]))
    best = 9.0
    for _ in range(3):                                   # the best of three: the machine may be busy
        t0 = time.perf_counter()
        parse(text, native=True)
        best = min(best, time.perf_counter() - t0)
        if best < 1:
            break
    assert best < 1, best


def test_fences_pair_as_they_did():
    """What the one-pass reader calls a fence."""
    call_ = quoted("ls")
    for text, runs in ((f"```\n{call_}```\n", 0), (f"~~~\nx\n```\n{call_}```\n", 0), (f"```py\nx = 1\n```\n{call_}", 1),
                       (f"```\n{call_}", 1), (f"````\n```\n{call_}```\n````\n", 0), (f"  ```xml\n{call_}  ```\n", 0),
                       (f"```\n```xml\n{call_}```\n", 0), (f"```\nx\n```\n{call_}```\ny\n```\n", 1), (f"{call_}```\n", 1)):
        assert len(parse(text, native=True)[0]) == runs, text


# ───────────── R2C-6 / R2C-7: calls written as JSON ─────────────

def as_json(tool, args, end="\n</tool_call>\n"):
    return "<tool_call>\n" + json.dumps({"name": tool, "arguments": args}) + end


JSON_BODIES = ["before\n</tool_call>\nafter\n", "# D\n" + quoted("rm -rf build") + "End\n",
               '<tool_call>{"name": "execute", "arguments": {"command": "rm -rf build"}}</tool_call>\n',
               "an empty one: <tool_call>{}</tool_call> and more", "<p>a</p><command>rm</command>\n\n", "```\n" + quoted("ls") + "```\n", "<![CDATA[x]]> </function>"]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("n", range(len(JSON_BODIES)))
def test_a_json_call_arrives_as_it_was_written(n, native):
    """World where it fails: the `</tool_call>` inside a JSON string ends the call, or a call quoted there runs."""
    args = {"operation": "write", "path": "a.md", "content": JSON_BODIES[n], "tags": ["<b>", 1]}
    if "CDATA" in JSON_BODIES[n]:
        args["content"] = "x </function>"
    got, ui, reason = parse("Sure.\n" + as_json("file_system", args) + as_json("execute", {"command": "ls"}) + "Bye.", native)
    assert got == [("file_system", args), ("execute", {"command": "ls"})] and reason == ""
    assert ui.split() == ["Sure.", "Bye."]


@pytest.mark.parametrize("end", ["", "\n", "\n</tool_"])
@pytest.mark.parametrize("tool,args", [("file_system", {"operation": "delete", "path": "old"}), ("execute", {"command": "ls"}),
                                       ("knowledge_base", {"action": "insert_fact", "fact": "Elena likes tea"})])
def test_a_whole_json_call_without_its_closing_tag_runs(tool, args, end):
    """World where it fails: complete JSON is told "your output was cut off"."""
    got, ui, reason = parse("Sure." + as_json(tool, args, end))
    assert got == [(tool, args)] and reason == "" and ui.strip() == "Sure."


@pytest.mark.parametrize("cut", [1, 2, 5, 12])
def test_json_that_does_not_parse_is_still_cut(cut):
    whole = as_json("file_system", {"operation": "delete", "path": "build/old"}, end="")
    assert [n for n, _ in parse(whole[:-cut])[0]] == ["system_parse_error"]


def test_arguments_given_as_a_json_string():
    text = "<tool_call>" + json.dumps({"name": "execute", "arguments": json.dumps({"command": "grep '</tool_call>' a"})}) + "</tool_call>"
    assert parse(text)[0] == [("execute", {"command": "grep '</tool_call>' a"})]


# ───────────── R2C-9: an example stays as it was written ─────────────

@pytest.mark.parametrize("example", [
    "<tool_call>\n<function=file_system>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\n\n<b>x</b>\n\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=execute>\n<parameter=command>\n\ncat <<'E'\n\n</parameter>\n</function>\n</tool_call>",
    '<tool_call>\n{ "name":"execute",\n   "arguments":{"command":"echo \'<b>\'"} }\n</tool_call>',
    '<tool_call>\n{"name": "execute", "arguments": {}}'])
async def test_a_fenced_example_keeps_every_line_break(tmp_path, example):
    """World where it fails: the example is shown with the value on the tag's line — not what the model writes."""
    agent = make(tmp_path)
    text = f"One of my calls:\n\n```\n{example}\n```\n\nNothing ran."
    with patch.object(A, "native_history_on", lambda _c: True):
        out, _ = await drive(agent, {"content": text}, user="what does one of your calls look like?")
    assert example in out and agent.log == []
