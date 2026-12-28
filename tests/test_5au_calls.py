"""§5AU `calls`: how the calls of one reply are read, ordered, run and answered.

Every test that concerns the turn loop drives `handle_chat` with a scripted model over a REAL workspace folder: the
scripted model streams calls, the real file tool and a real shell run them, and the assertions read the disk and the
messages the model gets back. The parser and the native repair are driven through their own entry points."""
import asyncio
import json
import subprocess
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import ghost_agent.core.agent as A
from ghost_agent.core import stream_guards as SG
from ghost_agent.core.agent import GhostAgent, GhostContext
from ghost_agent.core.request_effects import call_only_reads
from ghost_agent.tools.file_system import tool_file_system
from ghost_agent.tools.outcome import ToolOutcome


# ───────────── the harness ─────────────

def call(i, tool, _raw=None, /, **args):
    return {"id": f"c{i}", "type": "function",
            "function": {"name": tool, "arguments": _raw if _raw is not None else json.dumps(args)}}


def calls(*pairs):
    return [call(i, n, **a) for i, (n, a) in enumerate(pairs)]


def _sse(delta, fin=None):
    return f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': fin}]})}\n\n".encode()


class Model:
    """Streams one scripted reply per model call, records what it was sent."""

    def __init__(self, steps):
        self.steps, self.seen = list(steps), []

    def __call__(self, payload, *a, **k):
        self.seen.append(json.loads(json.dumps(payload["messages"], default=str)))
        n = len(self.seen) - 1
        step = self.steps[n] if n < len(self.steps) else {"content": "All done."}

        async def gen():
            yield _sse({"reasoning_content": f"step {n}"})
            if step.get("content"):
                yield _sse({"content": step["content"]})
            for i, c in enumerate(step.get("calls") or []):
                yield _sse({"tool_calls": [{"index": i, "id": c["id"], "function": c["function"]}]})
            yield _sse({}, step.get("fin") or ("tool_calls" if step.get("calls") else "stop"))
            yield b"data: [DONE]\n\n"
        return gen()

    def text(self, n=-1):
        return "\n".join(str(m.get("content")) for m in self.seen[n])


def make(tmp, **tools):
    ctx = MagicMock(spec=GhostContext)
    ctx.args = MagicMock(smart_memory=0.0, max_context=128000, temperature=0.6, model="test-model",
                         native_tools=True, perfect_it=False)
    ctx.llm_client = MagicMock()
    ctx.llm_client.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": ""}}]})
    ctx.sandbox_dir = str(tmp)
    ctx.memory_system = ctx.profile_memory = ctx.semantic_memory = ctx.journal = ctx.current_project_id = None
    ctx.scratchpad = MagicMock()
    ctx.scratchpad.list_all.return_value = ""
    agent = GhostAgent(context=ctx)
    agent.log = []

    async def fs(**kw):
        agent.log.append(("file_system", kw.get("operation"), kw.get("path")))
        return await tool_file_system(sandbox_dir=Path(tmp), max_context=128000, **kw)

    async def ex(command=None, **kw):
        agent.log.append(("execute", command))
        p = await asyncio.create_subprocess_shell(command or "true", cwd=str(tmp), stdout=subprocess.PIPE,
                                                  stderr=subprocess.STDOUT)
        out, _ = await p.communicate()
        return f"--- EXECUTION RESULT ---\nEXIT CODE: {p.returncode}\nSTDOUT/STDERR:\n{out.decode()}"
    agent.available_tools = {"file_system": fs, "execute": ex, **tools}
    agent.disabled_tools = set()
    agent._rebuild_available_tools = lambda: None
    return agent


async def drive(agent, *steps, user="fix the app"):
    model = Model(steps)
    agent.context.llm_client.stream_chat_completion = model
    defs = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {}}}}
            for n in agent.available_tools]
    with patch("ghost_agent.core.agent.get_active_tool_definitions", return_value=defs):
        out = await asyncio.wait_for(
            agent.handle_chat({"messages": [{"role": "user", "content": user}], "stream": False},
                              background_tasks=MagicMock(), request_id="r5au"), 50)
    return (out[0] if isinstance(out, tuple) else out), model


W = lambda path, content, **k: ("file_system", {"operation": "write", "path": path, "content": content, **k})  # noqa: E731
R = lambda path: ("file_system", {"operation": "read", "path": path})                                         # noqa: E731
E = lambda path, old, new: ("file_system", {"operation": "edit", "path": path,                                 # noqa: E731
                                            "old_string": old, "new_string": new})
X = lambda command: ("execute", {"command": command})                                                         # noqa: E731


# ───────────── C-1: the written order ─────────────

READ = A._side_by_side("web_search", {})

ORDER = {
    "backup then edit": ([X("cp app.py app.py.bak"), E("app.py", "OLD", "NEW")],
                         {"app.py.bak": "x = 'OLD'\n", "app.py": "x = 'NEW'\n"}),
    "restore then edit": ([X("cp orig.txt app.py"), E("app.py", "restored", "restored and edited")],
                          {"app.py": "restored and edited\n"}),
    "clear then write": ([X("rm -rf dist"), W("dist/index.html", "<h1>Kos</h1>\n")],
                         {"dist/index.html": "<h1>Kos</h1>\n"}),
    "write then use": ([W("in.txt", "b\na\n"), X("sort in.txt > out.txt")], {"out.txt": "a\nb\n"}),
    "write, use, write": ([W("v.txt", "1\n"), X("cp v.txt v1.txt"), W("v.txt", "2\n"), X("cp v.txt v2.txt")],
                          {"v1.txt": "1\n", "v2.txt": "2\n"}),
}


@pytest.mark.parametrize("name", sorted(ORDER))
async def test_the_calls_of_one_reply_take_effect_in_the_written_order(tmp_path, name):
    """World where it fails: file calls run before every other call of the reply (the backup holds the edited file,
    the page is removed after it was written)."""
    (tmp_path / "app.py").write_text("x = 'OLD'\n")
    (tmp_path / "orig.txt").write_text("restored\n")
    batch, expected = ORDER[name]
    await drive(make(tmp_path), {"calls": calls(*batch)})
    assert {p: (tmp_path / p).read_text() for p in expected} == expected


async def test_a_read_sees_what_the_call_before_it_wrote(tmp_path):
    (tmp_path / "out.txt").write_text("before\n")
    _, m = await drive(make(tmp_path), {"calls": calls(X("echo after > out.txt"), R("out.txt"))})
    assert "--- out.txt CONTENTS ---\nafter\n" in m.text(1)


async def test_a_repeated_read_across_a_command_is_read_again(tmp_path):
    """World where it fails: the second read of the batch is a copy of the first (dedup) though a call in between
    changed the file."""
    (tmp_path / "s.txt").write_text("one\n")
    agent = make(tmp_path)
    _, m = await drive(agent, {"calls": calls(R("s.txt"), X("echo two > s.txt"), R("s.txt"))})
    assert [c for c in agent.log if c[0] == "file_system"] == [("file_system", "read", "s.txt")] * 2
    assert "two" in m.text(1)


class Overlap:
    """Tools that record when they run, to see which ones ran side by side."""

    def __init__(self, delay=0.05):
        self.delay, self.running, self.peak, self.order = delay, 0, 0, []

    def tool(self, name):
        async def run(**kw):
            self.order.append((name, "start"))
            self.running += 1
            self.peak = max(self.peak, self.running)
            await asyncio.sleep(self.delay)
            self.running -= 1
            self.order.append((name, "end"))
            return f"{name} result {sorted(kw.items())}"
        return run


async def test_neighbouring_reads_still_run_together(tmp_path):
    """World where it fails: everything is serialised — four searches take four times as long."""
    o = Overlap()
    agent = make(tmp_path, web_search=o.tool("web_search"), recall=o.tool("recall"))
    await drive(agent, {"calls": calls(*[("web_search", {"query": f"ferry {i}"}) for i in range(3)],
                                       ("recall", {"query": "Kos"}))})
    assert o.peak == 4


@pytest.mark.parametrize("middle", ["my_skill", "manage_projects", "chart"])
async def test_a_call_not_known_as_a_read_has_its_own_place(tmp_path, middle):
    """World where it fails: an unknown tool (an acquired skill) is taken for a read and runs beside its
    neighbours."""
    o = Overlap(0.02)
    agent = make(tmp_path, web_search=o.tool("web_search"), **{middle: o.tool(middle)})
    await drive(agent, {"calls": calls(("web_search", {"query": "a"}), (middle, {"action": "go"}),
                                       ("web_search", {"query": "b"}))})
    names = [n for n, _ in o.order]
    assert o.peak == 1 and names == ["web_search"] * 2 + [middle] * 2 + ["web_search"] * 2


@pytest.mark.parametrize("tool,args,reads", [
    ("web_search", {"query": "x"}, True), ("recall", {}, True), ("deep_research", {"query": "x"}, True),
    ("file_system", {"operation": "read", "path": "a"}, True), ("file_system", {"operation": " Search "}, True),
    ("file_system", {"operation": "write"}, False), ("file_system", {"operation": "write_append"}, False),
    ("file_system", {}, False), ("file_system", {"operation": "unzip"}, False),
    ("file_system", {"operation": "write", "action": "read"}, False),
    ("browser", {"operation": "navigate", "url": "http://example.org"}, True),
    ("browser", {"operation": "screenshot"}, False), ("browser", {"operation": "click"}, False),
    ("browser", {"operation": "navigate", "actions": [{"click": "#go"}]}, False), ("browser", {}, False),
    ("knowledge_base", {"action": "query"}, True), ("knowledge_base", {"action": "insert_fact"}, False),
    ("knowledge_base", {"action": "forget"}, False), ("update_profile", {}, False),
    ("execute", {"command": "ls"}, False), ("execute", {"command": "cat a"}, False),
    ("manage_projects", {"action": "get"}, True), ("manage_projects", {"action": "budget"}, False),
    ("system_utility", {"action": "check_weather"}, True), ("scratchpad", {"action": "get"}, False), ("my_skill", {}, False), ("", {}, False), (None, None, False),
    ("lab", {"action": "status"}, True), ("lab", {"action": "exec"}, False), ("lab", {"action": "create"}, False),
    ("run", {"action": "status"}, True), ("run", {"action": "restart"}, False),
    ("checklist", {"action": "view"}, True), ("checklist", {"action": "write", "items": ["a"]}, False),
])
def test_what_counts_as_a_read(tool, args, reads):
    """World where it fails: a call that can change something (or is unknown) may run beside its neighbours."""
    assert call_only_reads(tool, args) is reads


async def test_file_reads_of_one_batch_are_charged_one_by_one(tmp_path):
    """The batch's read budget is checked, then charged after the read: two whole-file reads at the same time would
    both pass the check. World where it fails: the file reads of a group are not chained."""
    running = {"now": 0, "peak": 0}

    async def fs(**kw):
        running["now"] += 1
        running["peak"] = max(running["peak"], running["now"])
        await asyncio.sleep(0.01)
        running["now"] -= 1
        return "text"
    agent = make(tmp_path)
    agent.available_tools["file_system"] = fs
    await drive(agent, {"calls": calls(R("a"), R("b"), R("c"))})
    assert running["peak"] == 1


async def test_browser_reads_keep_their_order(tmp_path):
    """One browser profile: `extract_text` with no url reads the page the call before it opened."""
    o = Overlap(0.01)
    agent = make(tmp_path, browser=o.tool("browser"), web_search=o.tool("web_search"))
    await drive(agent, {"calls": calls(("browser", {"operation": "navigate", "url": "http://example.org/a"}),
                                       ("browser", {"operation": "extract_text"}),
                                       ("web_search", {"query": "x"}))})
    assert [x for x in o.order if x[0] == "browser"] == [("browser", "start"), ("browser", "end")] * 2
    assert o.peak == 2, "the search beside the browser calls had to wait"


async def test_a_raising_call_does_not_take_the_rest_with_it(tmp_path):
    async def boom(**kw):
        raise OSError("No space left on device")
    _, m = await drive(make(tmp_path, my_skill=boom),
                       {"calls": calls(("my_skill", {}), W("after.txt", "written\n"))})
    assert (tmp_path / "after.txt").read_text() == "written\n"
    assert "No space left on device" in m.text(1)


async def test_the_owners_stop_ends_the_running_call_and_the_rest_never_starts():
    from ghost_agent.utils.tool_stop import Interrupted, ToolStop
    stop, ran = ToolStop(), []

    async def slow(name):
        ran.append(name)
        await asyncio.sleep(30)

    async def later(name):
        ran.append(name)
        return name
    task = asyncio.ensure_future(A._run_in_written_order(
        [(0, "execute", False, slow("a")), (1, "execute", False, later("b")),
         (2, "web_search", READ, later("c"))], stop))
    await asyncio.sleep(0.05)
    stop.request()
    res = await asyncio.wait_for(task, 5)
    assert ran == ["a"] and all(isinstance(res[i], Interrupted) for i in range(3))


async def test_a_cancelled_turn_starts_nothing_more():
    """World where it fails: the coroutines of the later groups are left un-awaited, or run after the cancel."""
    ran = []

    async def work(name, t):
        ran.append(name)
        await asyncio.sleep(t)
    later = [work("b", 0), work("c", 0)]
    task = asyncio.ensure_future(A._run_in_written_order(
        [(0, "execute", False, work("a", 30)), (1, "execute", False, later[0]),
         (2, "web_search", READ, later[1])], None))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ran == ["a"] and all(c.cr_frame is None for c in later), "a coroutine was left open"


# ───────────── C-2: a complete native call runs as it is ─────────────

P = "</parameter>\n"
N = "</function>\n</tool_call>\n<tool_call>\n"
AVAILABLE = ["introspect", "list_lessons", "self_state", "file_system", "manage_tasks", "execute", "browser",
             "vision_analysis", "web_search", "knowledge_base", "manage_projects", "manage_skills", "image_generation"]


def nxt(tool, **kw):
    items = list(kw.items())
    return f"<function={tool}>\n" + "".join(
        f"<parameter={k}>\n{v}" + (P if i < len(items) - 1 else "") for i, (k, v) in enumerate(items))


def quoted(command):
    return f"<tool_call>\n<function=execute>\n<parameter=command>\n{command}\n</parameter>\n</function>\n</tool_call>\n"


LEAKS = {
    # recorded in production (tests/test_native_toolcall_repair.py)
    "summary + list_lessons": (("introspect", {"action": "summary" + P + N + nxt("list_lessons", scope="all"), "limit": 10}),
                               [("introspect", {"action": "summary", "limit": 10}), ("list_lessons", {"scope": "all"})]),
    "three calls": (("introspect", {"action": "narrative" + P + N + nxt("introspect", action="stats") + P + N
                                    + nxt("self_state", action="list")}),
                    [("introspect", {"action": "narrative"}), ("introspect", {"action": "stats"}),
                     ("self_state", {"action": "list"})]),
    "all framing": (("file_system", {"path": P + N + nxt("file_system", operation="read", path="n.txt")}),
                    [("file_system", {"operation": "read", "path": "n.txt"})]),
    "sibling parameter": (("manage_tasks", {"action": "stop" + P + "<parameter=task_identifier>\ntask_1"}),
                          [("manage_tasks", {"action": "stop", "task_identifier": "task_1"})]),
    "browser + vision": (("browser", {"operation": "screenshot", "out_path": "a.png" + P + N
                                      + nxt("vision_analysis", target="a.png")}),
                         [("browser", {"operation": "screenshot", "out_path": "a.png"}),
                          ("vision_analysis", {"target": "a.png"})]),
    # the same shape at other calls
    "url": (("browser", {"operation": "navigate", "url": "http://example.org" + P + N + nxt("web_search", query="kos")}),
            [("browser", {"operation": "navigate", "url": "http://example.org"}), ("web_search", {"query": "kos"})]),
    "two siblings": (("file_system", {"operation": "replace" + P + "<parameter=path>\na.py" + P
                                      + "<parameter=content>\nx = 1\ny = 2"}),
                     [("file_system", {"operation": "replace", "path": "a.py", "content": "x = 1\ny = 2"})]),
    "sibling then call": (("manage_projects", {"action": "get" + P + "<parameter=project_id>\nabc" + P + N
                                               + nxt("web_search", query="kos")}),
                          [("manage_projects", {"action": "get", "project_id": "abc"}), ("web_search", {"query": "kos"})]),
    "path then call": (("file_system", {"operation": "read", "path": "a.py" + P + N + nxt("execute", command="ls")}),
                       [("file_system", {"operation": "read", "path": "a.py"}), ("execute", {"command": "ls"})]),
    "knowledge_base": (("knowledge_base", {"action": "query" + P + "<parameter=query>\nwhat is WAL"}),
                       [("knowledge_base", {"action": "query", "query": "what is WAL"})]),
    "skills": (("manage_skills", {"action": "list" + P + N + nxt("introspect", action="stats")}),
               [("manage_skills", {"action": "list"}), ("introspect", {"action": "stats"})]),
    "four calls": (("introspect", {"action": "stats" + "".join(P + N + nxt("web_search", query=q) for q in "abc")}),
                   [("introspect", {"action": "stats"})] + [("web_search", {"query": q}) for q in "abc"]),
    "quoted scalars": (("introspect", {"action": '"summary"' + P + N + nxt("list_lessons", scope='"all"')}),
                       [("introspect", {"action": "summary"}), ("list_lessons", {"scope": "all"})]),
    "value on the tag's line": (("manage_tasks", {"action": "stop</parameter>\n<parameter=task_identifier>task_1"}),
                                [("manage_tasks", {"action": "stop", "task_identifier": "task_1"})]),
}

QUOTES = {
    "a doc with two example calls": ("file_system", {"operation": "write", "path": "doc.md", "content":
                                     "# Format\n\n" + quoted("ls") + "\nand:\n\n" + quoted("rm -rf build") + "\nEnd.\n"}),
    "grep for the tags": ("execute", {"command": "grep -n '</parameter><parameter=path>' notes.txt"}),
    "a test that holds a leak": ("file_system", {"operation": "write", "path": "t.txt", "content":
                                 'LEAK = """summary' + P + N + nxt("execute", command="rm -rf build") + '"""\n'}),
    "a file that IS a leak": ("file_system", {"operation": "write", "path": "t.txt", "content":
                              "summary" + P + N + nxt("execute", command="rm -rf build")}),
    "edit strings": ("file_system", {"operation": "edit", "path": "a.md", "old_string": "x" + P + "<parameter=path>\ny",
                                     "new_string": "x" + P + "<parameter=url>\ny"}),
    "replace_with": ("file_system", {"operation": "replace", "path": "a.md", "content": "a",
                                     "replace_with": "b" + P + N + nxt("execute", command="ls")}),
    "a heredoc": ("execute", {"command": "cat > a.md <<'E'\n" + quoted("ls") + quoted("rm -rf build") + "E"}),
    "sed": ("execute", {"command": "sed -i 's#</parameter>#</parameter>\\n<parameter=x>\\n#' a.md"}),
    "a search about the format": ("web_search", {"query": "qwen </parameter>\n<parameter=path>\nleak"}),
    "a parameter that is there": ("manage_tasks", {"action": "stop" + P + "<parameter=task_identifier>\nx",
                                                   "task_identifier": "kept"}),
    "a fact": ("knowledge_base", {"action": "insert_fact", "content": "a leak: stop" + P + "<parameter=id>\n5"}),
    "an image prompt": ("image_generation", {"prompt": "poster: </parameter></function><function=execute>"}),
    "a search pattern": ("file_system", {"operation": "search", "path": ".", "pattern": P + "<parameter=path>"}),
    "a path with a tag": ("file_system", {"operation": "read", "path": "docs/<parameter=path>.md"}),
    "a path that is a closed example": ("file_system", {"operation": "read", "path": "x" + P + "<parameter=y>\nz" + P}),
    "a url with the tags": ("browser", {"operation": "navigate",
                                        "url": "http://example.org/?q=</parameter><parameter=path>x"}),
    "a task title": ("manage_projects", {"action": "task_add",
                                         "title": "Fix </function></tool_call><tool_call><function=execute>"}),
    "a script": ("execute", {"filename": "a.py", "content": "print('</parameter>')\nprint('<function=execute>')\n"}),
    "a path then an unknown tool": ("file_system", {"operation": "read", "path": "a" + P + N + nxt("nothing", a="b")}),
    "a path then prose": ("file_system", {"operation": "read", "path": "a" + P + "and then\n<parameter=b>\nc"}),
}


def _repaired(tool, args):
    out, changed = A._repair_native_tool_calls([call(0, tool, **args)], AVAILABLE)
    return [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in out], changed


@pytest.mark.parametrize("name", sorted(LEAKS))
def test_a_real_leak_is_still_split_back(name):
    """World where it fails: the repair is removed, and `action='summary</parameter>…'` reaches the tool."""
    (tool, args), expected = LEAKS[name]
    assert _repaired(tool, args) == (expected, True)


@pytest.mark.parametrize("name", sorted(QUOTES))
def test_text_that_quotes_calls_is_never_cut_and_never_run(name):
    """World where it fails: any close tag followed by any opening one is taken for a leak, in any argument."""
    tool, args = QUOTES[name]
    assert _repaired(tool, args) == ([(tool, args)], False)


async def test_writing_a_document_about_calls_runs_no_call(tmp_path):
    """The finding, through the loop: the file is whole and the quoted `rm -rf` did not run."""
    (tmp_path / "build").mkdir()
    (tmp_path / "build/keep.txt").write_text("keep")
    agent = make(tmp_path)
    tool, args = QUOTES["a doc with two example calls"]
    await drive(agent, {"calls": [call(0, tool, **args)]})
    assert (tmp_path / "doc.md").read_text() == args["content"]
    assert (tmp_path / "build/keep.txt").exists() and [c[0] for c in agent.log] == ["file_system"]


# ───────────── the text parser: C-5, C-6, C-8, C-15 ─────────────

TOOLS = ("execute", "file_system", "web_search", "update_profile", "knowledge_base", "manage_projects")


def parse(text, native=False):
    a = GhostAgent.__new__(GhostAgent)
    a.available_tools = {n: (lambda **kw: None) for n in TOOLS}
    with patch.object(A, "native_history_on", lambda _c: native):
        tcs, ui, reason = a._parse_assistant_tool_calls(text, {})
    return [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in tcs], ui, reason


def block(tool, **kw):
    return (f"<tool_call>\n<function={tool}>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in kw.items())
            + "</function>\n</tool_call>\n")


BODIES = {
    "blank lines at both ends": "\n\nfirst\n\nlast\n\n",
    "no trailing newline": "x = 1",
    "indented first line": "    return 1\n",
    "a closing call tag": "before\n</tool_call>\nafter\n",
    "a whole quoted call": "# Format\n" + quoted("rm -rf build") + "End.\n",
    "two quoted calls": quoted("ls") + quoted("rm -rf build"),
    "html": "<html>\n<body><p>hi</p><b>x</b></body>\n</html>\n",
    "tags with a name in them": '<command>rm</command>\n<path>/etc</path>\n<parameter operation="delete" />\n',
    "xml attributes": '<path="other.txt">\n',
    "a closing parameter in a string": 's = "</parameter>"\nprint(s)\n',
    "a quoted parameter pair": "use <parameter=path>\nx\n</parameter> like this\n",
    "crlf": "a\r\n\r\nb\r\n",
    "think tags": "a <think>b</think> c\n",
    "a fence": "```\n" + quoted("ls") + "```\n",
    "json": '{"name": "execute", "arguments": {"command": "ls"}}\n',
}


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("name", sorted(set(BODIES) - {"think tags"}))
def test_a_text_body_arrives_as_it_was_written(name, native):
    """World where it fails: the body is read as structure (its tags become arguments, a quoted call becomes a call,
    a `</tool_call>` ends the file) or its blank lines are stripped."""
    got, ui, reason = parse(block("file_system", operation="write", path="a.txt", content=BODIES[name]), native)
    assert got == [("file_system", {"operation": "write", "path": "a.txt", "content": BODIES[name]})]
    assert ui == "" and reason == "", "part of the body was shown as the reply"


@pytest.mark.parametrize("name", ["a whole quoted call", "a closing call tag", "html"])
def test_text_around_the_call_is_kept_and_the_next_call_is_read(name):
    got, ui, _ = parse("Writing it.\n" + block("file_system", operation="write", path="a.txt", content=BODIES[name])
                       + block("execute", command="ls") + "Done.")
    assert [g[0] for g in got] == ["file_system", "execute"] and got[0][1]["content"] == BODIES[name]
    assert ui.split() == ["Writing", "it.", "Done."]


def test_edit_strings_keep_their_edges():
    args = {"operation": "edit", "path": "a.py", "old_string": "\nif a:\n    b\n", "new_string": "    c\n\n"}
    assert parse(block("file_system", **args))[0] == [("file_system", args)]


def test_a_short_argument_is_still_trimmed():
    """The other direction: `path` and `operation` are names; the lines around them are the format's."""
    text = "<tool_call><function=file_system><parameter=operation>\n\nread\n\n</parameter><parameter=path>\na.py\n\n</parameter></function></tool_call>"
    assert parse(text)[0] == [("file_system", {"operation": "read", "path": "a.py"})]


@pytest.mark.parametrize("n", [5, 6, 8, 20])
def test_every_distinct_call_written_as_text_is_read(n):
    """World where it fails: the sixth block and all after it are dropped without a word (C-5)."""
    text = "".join(block("file_system", operation="write", path=f"f{i}.txt", content=f"{i}") for i in range(n))
    assert [a["path"] for _, a in parse(text)[0]] == [f"f{i}.txt" for i in range(n)]


def test_real_calls_behind_repeats_and_broken_blocks():
    """What is a flood stays bounded: repeats and broken blocks past the fifth add nothing, a new call still runs;
    after five broken ones the parse ends."""
    one = block("web_search", query="kos")
    new = block("web_search", query="rhodes")
    bad = "<tool_call>garbage</tool_call>\n"
    assert [a["query"] for _, a in parse(one * 9 + new)[0]] == ["kos"] * 5 + ["rhodes"]
    got = [n for n, _ in parse(one * 5 + bad * 2 + new)[0]]
    assert got == ["web_search"] * 6
    got = [n for n, _ in parse(bad * 12 + new)[0]]
    assert got == ["system_parse_error"] * 5


async def test_eight_text_calls_write_eight_files(tmp_path):
    text = "".join(block("file_system", operation="write", path=f"f{i}.txt", content=f"{i}") for i in range(8))
    await drive(make(tmp_path), {"content": text})
    assert sorted(p.name for p in tmp_path.glob("f*.txt")) == [f"f{i}.txt" for i in range(8)]


CUT_CALLS = {
    "delete, path cut": ("file_system", "<parameter=operation>\ndelete\n</parameter>\n<parameter=path>\nbuild"),
    "move, target cut": ("file_system", "<parameter=operation>\nmove\n</parameter>\n<parameter=path>\na\n</parameter>\n"
                                        "<parameter=destination>\nb"),
    "write": ("file_system", "<parameter=operation>\nwrite\n</parameter>\n<parameter=path>\na\n</parameter>\n<parameter=content>\nx"),
    "no operation yet": ("file_system", "<parameter=path>\nbuild"),
    "command": ("execute", "<parameter=command>\nrm -rf build"),
    "profile": ("update_profile", "<parameter=category>\nhome\n</parameter>\n<parameter=key>\ncity\n</parameter>\n<parameter=value>\nKo"),
    "fact": ("knowledge_base", "<parameter=action>\ninsert_fact\n</parameter>\n<parameter=content>\nElena does not"),
    "forget": ("knowledge_base", "<parameter=action>\nforget\n</parameter>\n<parameter=target>\nMa"),
    "project": ("manage_projects", "<parameter=action>\ntask_add\n</parameter>\n<parameter=title>\nBuy"),
}


@pytest.mark.parametrize("closed", ["", "\n</para", "\n</parameter>\n"])
@pytest.mark.parametrize("name", sorted(CUT_CALLS))
def test_a_cut_call_that_changes_something_does_not_run(name, closed):
    """World where it fails: only file writes and `execute` are refused; `delete` ran on the first part of its path,
    half a fact was stored (C-8)."""
    tool, body = CUT_CALLS[name]
    got, _, reason = parse(f"<tool_call>\n<function={tool}>\n{body}{closed}")
    assert [n for n, _ in got] == ["system_parse_error"] and reason == "truncated"


def test_a_call_that_only_lost_its_last_tag_is_complete():
    """The other list: `</function>` closed, every argument whole; only `</tool_call>` is missing."""
    got = parse("<tool_call>\n<function=execute>\n<parameter=command>\nls\n</parameter>\n</function>\n")[0]
    assert got == [("execute", {"command": "ls"})]


@pytest.mark.parametrize("tool,body", [
    ("file_system", "<parameter=operation>\nread\n</parameter>\n<parameter=path>\nREADME"),
    ("web_search", "<parameter=query>\nkos ferry"),
    ("knowledge_base", "<parameter=action>\nquery\n</parameter>\n<parameter=query>\nkos")])
def test_a_cut_read_still_runs(tool, body):
    assert [n for n, _ in parse(f"<tool_call>\n<function={tool}>\n{body}")[0]] == [tool]


def test_complete_calls_before_a_cut_one_run():
    got = [n for n, _ in parse(block("execute", command="ls") + "<tool_call>\n<function=update_profile>\n<parameter=key>\nci")[0]]
    assert got == ["execute", "system_parse_error"]


@pytest.mark.parametrize("cut", [40, 90, 130, 175, 200])
def test_a_write_cut_inside_the_calls_it_quotes_runs_none_of_them(cut):
    """World where it fails: the file's body is open (cut), so the example calls in it are read as calls."""
    whole = block("file_system", operation="write", path="d.md", content="# Doc\n" + quoted("rm -rf build") + "\n" + quoted("ls"))
    got = parse(whole[:whole.index("# Doc") + cut])[0]
    assert all(n == "system_parse_error" for n, _ in got), got


@pytest.mark.parametrize("fence", ["```", "```xml", "~~~", "````"])
def test_a_call_quoted_in_a_fence_is_an_example_for_a_native_model(fence):
    """C-6. World where it fails: "how do I call you?" is answered with an example, and the example is executed and
    cut out of the answer."""
    text = f"Like this:\n\n{fence}\n{quoted('rm -rf build')}{fence.rstrip('xml')}\n\nThat is all."
    got, ui, reason = parse(text, native=True)
    assert got == [] and reason == "" and "rm -rf build" in ui and ui.endswith("That is all.")


def test_a_fenced_call_still_runs_where_calls_are_text():
    """The other list: a model whose calls ARE text sometimes puts one in a fence."""
    text = "```\n" + block("execute", command="ls") + "```"
    assert parse(text, native=False)[0] == [("execute", {"command": "ls"})]


def test_an_unfenced_call_of_a_native_model_still_runs_beside_an_example():
    text = "Example:\n```\n" + quoted("rm -rf build") + "```\n" + block("execute", command="ls")
    assert parse(text, native=True)[0] == [("execute", {"command": "ls"})]


async def test_the_answer_with_the_example_reaches_the_owner_whole(tmp_path):
    (tmp_path / "build").mkdir()
    agent = make(tmp_path)
    text = "This is how I write a call:\n\n```\n" + quoted("rm -rf build") + "```\n\nNothing was run just now."
    with patch.object(A, "native_history_on", lambda _c: True):
        out, m = await drive(agent, {"content": text}, user="what does one of your calls look like?")
    assert agent.log == [] and (tmp_path / "build").exists()
    assert "rm -rf build" in out and "Nothing was run just now." in out and "FENCE-" not in out and "PBODY-" not in out


def test_thousands_of_open_tags_are_read_in_bounded_time():
    t0 = time.monotonic()
    parse("<tool_call><function=execute><parameter=command>x" * 20000)
    parse("```\n<parameter=content>" * 20000, native=True)
    assert time.monotonic() - t0 < 20          # about 1 s; a scan to the end for each opening takes over a minute


# ───────────── C-7: more calls than one message may run ─────────────

async def test_the_calls_over_the_ceiling_are_named_to_the_model(tmp_path):
    """World where it fails: 40 different writes are discarded as "a runaway burst", or 32 run and nobody tells the
    model about the other eight."""
    batch = [call(i, "file_system", operation="write", path=f"f{i:02d}.txt", content=str(i)) for i in range(40)]
    _, m = await drive(make(tmp_path), {"calls": batch})
    assert len(list(tmp_path.glob("f*.txt"))) == SG.TOOL_CALL_BATCH_CEILING
    note = str(m.seen[1][-1]["content"]) if "did NOT run" in str(m.seen[1][-1]["content"]) else m.text(1)
    assert "these 8 did NOT run" in note
    assert all(f"f{i}.txt" in note.split("did NOT run")[1] for i in range(32, 40))
    assert "f31.txt" not in note.split("did NOT run")[1]


async def test_the_model_can_finish_the_rest_in_its_next_message(tmp_path):
    batch = [call(i, "file_system", operation="write", path=f"f{i:02d}.txt", content=str(i)) for i in range(40)]
    await drive(make(tmp_path), {"calls": batch}, {"calls": batch[32:]})
    assert len(list(tmp_path.glob("f*.txt"))) == 40


def test_repeats_over_the_ceiling_are_not_reported_as_lost_work():
    kept = [call(i, "execute", command=f"echo {i}") for i in range(32)]
    assert A._calls_not_run_note(kept, kept[:5]) == ""
    note = A._calls_not_run_note(kept, kept[:5] + [call(9, "execute", command="echo new")] * 3)
    assert "these 1 did NOT run" in note and note.count("echo new") == 1


async def test_reading_stops_at_the_stream_limit(tmp_path):
    """Different calls without end: reading stops, the first ones run, and it is not called a flood of repeats."""
    agent = make(tmp_path)
    batch = [call(i, "execute", command=f"echo {i}") for i in range(SG.NATIVE_TOOL_CALL_STREAM_MAX * 3)]
    _, m = await drive(agent, {"calls": batch})
    assert len(agent.log) == SG.TOOL_CALL_BATCH_CEILING
    assert f"these {SG.NATIVE_TOOL_CALL_STREAM_MAX - SG.TOOL_CALL_BATCH_CEILING} did NOT run" in m.text(1)


async def test_a_flood_of_repeats_is_named_for_what_it_was(tmp_path):
    """World where it fails: the reply says the thinking ran past its limit; the thinking was one line."""
    agent = make(tmp_path)
    flood = {"calls": [call(i, "execute", command="echo same") for i in range(20)]}
    seen = []
    real = A._no_answer_fallback_reply
    with patch.object(A, "_no_answer_fallback_reply", lambda *a, **k: seen.append(k.get("stopped_by")) or real(*a, **k)):
        _, m = await drive(agent, flood, flood, flood)
    assert agent.log == []
    assert agent.context._breaker_reason == A.LOOP_REASON_FLOOD and set(seen) <= {A.LOOP_REASON_FLOOD}
    assert "tool-call flood" in m.text() and "your reasoning entered" not in m.text()


# ───────────── C-9: arguments that are not an object ─────────────

SHAPES = {"list": '["ls"]', "null": "null", "string": '"ls"', "number": "42", "float": "1.5", "true": "true",
          "nested list": '[{"command": "ls"}]', "empty": "", "blank": "  ", "broken": '{"command": ', "text": "ls -la",
          "huge number": "9" * 5000, "deep": "[" * 3000 + "]" * 3000}


@pytest.mark.parametrize("tool", ["execute", "file_system", "knowledge_base", "manage_projects", "no_such_tool", ""])
@pytest.mark.parametrize("shape", sorted(SHAPES))
async def test_no_shape_of_arguments_ends_the_request(tmp_path, shape, tool):
    """World where it fails: `["ls"]` leaves the loop as an AttributeError and the owner gets an error page."""
    async def other(**kw):
        return "ran"
    agent = make(tmp_path, knowledge_base=other, manage_projects=other)
    out, m = await drive(agent, {"calls": [call(0, tool, SHAPES[shape]), call(1, "execute", command="echo beside")]})
    assert "All done." in out
    assert agent.log == [("execute", "echo beside")], "the good call of the same message was lost"


@pytest.mark.parametrize("shape,named", [("list", "a list"), ("null", "null"), ("string", "a string"),
                                         ("number", "a number"), ("true", "true/false")])
async def test_the_model_reads_what_was_wrong(tmp_path, shape, named):
    _, m = await drive(make(tmp_path), {"calls": [call(0, "execute", SHAPES[shape])]})
    text = m.text(1)
    assert "ONE JSON object" in text and f"You sent {named}: {SHAPES[shape]}" in text and "Nothing ran" in text


# ───────────── C-10: "already applied" ─────────────

def _stores(tmp_path, fail_first=0):
    """`update_profile` / `knowledge_base` over a dict; the first ``fail_first`` writes fail."""
    state = {"facts": [], "n": 0}

    async def prof(**kw):
        state["n"] += 1
        if state["n"] <= fail_first:
            return ToolOutcome.failed("Error: the store is locked", world_changed=False)
        state[kw["key"]] = kw["value"]
        return f"Profile updated: {kw['key']} = {kw['value']}"

    async def kb(**kw):
        state["n"] += 1
        if state["n"] <= fail_first:
            return ToolOutcome.failed("Error: the store is locked", world_changed=False)
        if kw["action"] == "insert_fact":
            state["facts"].append(kw["content"])
        elif kw["action"] == "forget":
            state["facts"] = [f for f in state["facts"] if kw["target"] not in f]
        return f"{kw['action']} done"
    return make(tmp_path, update_profile=prof, knowledge_base=kb), state


CITY = lambda v: ("update_profile", {"category": "home", "key": "city", "value": v})                 # noqa: E731
FACT = ("knowledge_base", {"action": "insert_fact", "content": "Elena lives in Kos"})
GONE = ("knowledge_base", {"action": "forget", "target": "Elena", "confirm": True})


@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize("batch,key,expected", [
    ([CITY("Kos"), CITY("Rhodes"), CITY("Kos")], "city", "Kos"),
    ([FACT, GONE, FACT], "facts", ["Elena lives in Kos"]),
    ([GONE, FACT, GONE], "facts", []),
])
async def test_a_setter_runs_again_after_something_else_changed_the_store(tmp_path, together, batch, key, expected):
    """World where it fails: the third call is refused with "The intended state is already applied" — it is not."""
    agent, state = _stores(tmp_path)
    steps = [{"calls": calls(*batch)}] if together else [{"calls": calls(b)} for b in batch]
    _, m = await drive(agent, *steps)
    assert state[key] == expected and state["n"] == 3 and "already applied" not in m.text()


async def test_a_setter_of_an_earlier_message_runs_after_a_change_in_this_one(tmp_path):
    """World where it fails: only the hashes of finished calls are looked at; the write queued before this one in the
    same message is not."""
    agent, state = _stores(tmp_path)
    await drive(agent, {"calls": calls(CITY("Kos"))}, {"calls": calls(CITY("Rhodes"), CITY("Kos"))})
    assert state["city"] == "Kos" and state["n"] == 3


async def test_an_exact_repeat_is_still_refused(tmp_path):
    """The other list: nothing changed since — the loop guard stands, across messages and beside a read."""
    async def recall(**kw):
        return "nothing"
    agent, state = _stores(tmp_path)
    agent.available_tools["recall"] = recall
    _, m = await drive(agent, {"calls": calls(CITY("Kos"))}, {"calls": calls(("recall", {"query": "x"}))},
                       {"calls": calls(CITY("Kos"))})
    assert state["n"] == 1 and "already applied" in m.text()


async def test_a_repeat_in_one_message_shares_the_real_result(tmp_path):
    """World where it fails: the first of two identical inserts fails and the second is told it is applied."""
    agent, state = _stores(tmp_path, fail_first=1)
    _, m = await drive(agent, {"calls": calls(FACT, FACT)})
    assert state["n"] == 1 and "already applied" not in m.text(1) and m.text(1).count("the store is locked") >= 2
    agent, state = _stores(tmp_path)
    _, m = await drive(agent, {"calls": calls(FACT, FACT)})
    assert state["facts"] == ["Elena lives in Kos"]


async def test_two_setters_taking_turns_do_not_run_for_ever(tmp_path):
    """World where it fails: A, B, A, B… is applied until the turn limit (each one changed the store for the other)."""
    agent, state = _stores(tmp_path)
    _, m = await drive(agent, *[{"calls": calls(CITY("Kos" if i % 2 else "Rhodes"))} for i in range(60)])
    assert state["n"] == 2 * A.MAX_SETTER_RUNS and len(m.seen) < 12
    assert "has run 3 times" in m.text()


# ───────────── C-12: what an error says ─────────────

@pytest.mark.parametrize("exc,says,not_says", [
    (OSError("No space left on device"), ["OSError", "No space left", "may already have done part"], ["required argument"]),
    (TypeError("unsupported operand type(s) for +: 'int' and 'str'"), ["TypeError", "unsupported"], ["required argument"]),
    (KeyError("path"), ["KeyError", "path"], ["required argument"]),
    (RuntimeError(""), ["RuntimeError", "no message"], ["required argument"]),
    (TypeError("f() missing 1 required positional argument: 'path'"), ["required argument", "'path'"], ["may already"]),
])
async def test_a_raised_error_says_what_happened(tmp_path, exc, says, not_says):
    """World where it fails: every exception is "(did you forget a required argument?)"."""
    async def boom(**kw):
        raise exc
    _, m = await drive(make(tmp_path, my_skill=boom), {"calls": calls(("my_skill", {}))})
    text = "\n".join(str(x["content"]) for x in m.seen[1] if "my_skill" in str(x.get("content")))
    assert all(s in text for s in says) and not any(s in text for s in not_says), text
    assert ToolOutcome.coerce(A.describe_invocation_error("my_skill", exc)).is_failure


async def test_a_call_that_was_cancelled_inside_is_a_failure_with_words(tmp_path):
    """World where it fails: a CancelledError from inside a tool is an empty SUCCESS."""
    async def inner(**kw):
        raise asyncio.CancelledError()
    agent = make(tmp_path, my_skill=inner)
    _, m = await drive(agent, {"calls": calls(("my_skill", {}), X("echo beside"))})
    assert "'my_skill' stopped with CancelledError" in m.text(1) and "cancelled before it finished" in m.text(1)


@pytest.mark.parametrize("value", [None, "", "  \n"])
async def test_a_tool_that_returns_nothing_says_so(tmp_path, value):
    async def quiet(**kw):
        return value
    _, m = await drive(make(tmp_path, my_skill=quiet), {"calls": calls(("my_skill", {}))})
    assert "'my_skill' finished and returned no result" in m.text(1)


# ───────────── C-17: the strike cap inside a batch ─────────────

async def test_the_calls_after_the_strike_cap_are_answered(tmp_path):
    """World where it fails: the calls after the sixth failure have no result: a dangling id, and a model that
    believes its last write is on the disk."""
    from tests.test_turnloop_r2_fixes import _dispatch_agent, _ts
    agent = _dispatch_agent()
    batch = [call(i, "no_such_tool", '["x"]') for i in range(6)] + [call(6, "file_system", **W("last.txt", "x")[1]),
                                                                    call(7, "execute", command="ls")]
    ts = _ts(tool_calls=batch)
    await agent._dispatch_and_process_tool_batch(ts)
    answered = [m["tool_call_id"] for m in ts.messages if m.get("role") == "tool"]
    assert sorted(answered) == [f"c{i}" for i in range(8)]
    last = [m["content"] for m in ts.messages if m.get("tool_call_id") in ("c6", "c7")]
    assert all(str(c).startswith("NOT RUN") and c.is_rejection for c in last)
