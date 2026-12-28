"""§5AU `calls`, round 3: the first call block decides how a reply is read; one object is one call; what the model is
told after a flood; what may quote a leak (R3C-1 … R3C-6)."""
import json
from unittest.mock import patch

import pytest

import ghost_agent.core.agent as A
from ghost_agent.core import stream_guards as SG
from tests.test_5au_calls import AVAILABLE, N, P as CLOSE, _repaired, block, call, drive, make, nxt, parse, quoted
from tests.test_5au_r2_calls import as_json

LS = ("execute", {"command": "ls"})


def xml(tool, **kw):
    return (f"<tool_call>\n<function={tool}>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in kw.items())
            + "</function>\n</tool_call>\n")


# ───────────── R3C-1: a reply that opens with parameters is not read as JSON ─────────────

QUOTED_JSON = {
    "a whole call": 'The format is <tool_call>{"name": "execute", "arguments": {"command": "rm -rf b"}}</tool_call>.\n',
    "a call with no close": 'It is <tool_call>{"name": "execute", "arguments": {"command": "rm -rf b"}}\nand so on\n',
    "its own spacing": '<tool_call>\n{ "name":"x",   "arguments":{"a":"<b>","n":1.10} }\n</tool_call>\n',
    "an escape": '<tool_call>\n{"name":"x","u":"\\u00e9","arguments":{}}\n',
    "another tag": '<tool>{"a": 1, "b":  2}</tool>\n<p>',
    "a small object": 'old:\n<tool_call>{"a":1}\nmore',
}


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("name", sorted(QUOTED_JSON))
def test_json_quoted_in_a_body_is_written_as_sent(name, native):
    """World where it fails: the quoted call is parsed and dumped again (its spacing, `1.10` and `\\u00e9` change), or
    it gets a closing tag the file never had."""
    body = QUOTED_JSON[name]
    text = xml("file_system", operation="write", path="a.md", content=body) + xml("execute", command="ls")
    got, _, reason = parse(text, native)
    assert got == [("file_system", {"operation": "write", "path": "a.md", "content": body}), LS] and reason == ""


async def test_the_file_on_disk_is_the_text_the_model_wrote(tmp_path):
    body = QUOTED_JSON["its own spacing"]
    await drive(make(tmp_path), {"content": xml("file_system", operation="write", path="d.md", content=body)})
    assert (tmp_path / "d.md").read_text() == body


OPENINGS = {
    "a call": xml("execute", command="ls"), "a bare function": "<function=execute>\n<parameter=command>ls</parameter>\n</function>\n",
    "a mention": "Use `<tool_call>` tags.\n", "a named tag": '<tool_call name="execute"><parameter name="command">ls</parameter></tool_call>\n',
}


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("opening", sorted(OPENINGS))
def test_the_first_block_decides_for_the_whole_reply(opening, native):
    """A reply that does not open with JSON is read exactly as if there were no JSON reading. World where it fails: a
    later `<tool_call>{` is taken out of it."""
    for rest in (as_json(*LS), as_json("file_system", {"operation": "write", "path": "a", "content": "</tool_call>"}),
                 as_json(*LS, end=""), quoted("pwd"), "```\n" + as_json(*LS) + "```\n"):
        text = OPENINGS[opening] + rest
        with patch.object(A, "_mask_json_calls", lambda t, tokens: t):
            without = parse(text, native)
        assert parse(text, native) == without


def test_a_later_call_with_parameters_keeps_the_json_it_quotes():
    """World where it fails: after a JSON call, the object quoted in the next call's file is completed with a tag."""
    body = QUOTED_JSON["a call with no close"]
    got, _, _ = parse(as_json(*LS) + xml("file_system", operation="write", path="a.md", content=body))
    assert got == [LS, ("file_system", {"operation": "write", "path": "a.md", "content": body})]


# ───────────── R3C-2: a block holds one object ─────────────

@pytest.mark.parametrize("lt", ["pwd", "cat <x"])
@pytest.mark.parametrize("end", ["\n</tool_call>\n", ""])
def test_two_objects_in_one_block_are_an_error_the_model_sees(lt, end):
    """World where it fails: the first runs, the second is lost without a word."""
    text = "<tool_call>\n" + json.dumps({"name": "execute", "arguments": {"command": "ls"}}) + "\n" + json.dumps(
        {"name": "execute", "arguments": {"command": lt}}) + end
    assert [n for n, _ in parse(text)[0]] == ["system_parse_error"]


async def test_the_model_is_told_about_two_objects(tmp_path):
    agent = make(tmp_path)
    two = "\n".join(json.dumps({"name": "execute", "arguments": {"command": f"touch {f}"}}) for f in ("one", "two"))
    _, m = await drive(agent, {"content": f"<tool_call>\n{two}\n</tool_call>"})
    assert agent.log == [] and "<function=the_tool_name>" in m.text(1).rsplit("tool_response", 2)[1]


def test_whole_calls_before_a_bad_one_still_run():
    body = "a </tool_call> b"
    write = ("file_system", {"operation": "write", "path": "a", "content": body})
    got, _, _ = parse(as_json(*write) + as_json(*LS)[:-13] + "}\n</tool_call>\n")
    assert got == [write, ("system_parse_error", {})]


def test_values_of_a_json_call_are_the_ones_written():
    """World where it fails: a tag in a string of the object is read."""
    args = {"operation": "write", "path": "a.md", "content": "<function=execute> é \\u00e9 \"q\"\n", "n": 1.10}
    for end in ("\n</tool_call>\n", "", "\n</tool"):
        assert parse(as_json("file_system", args, end))[0] == [("file_system", args)]
    assert parse("<tool_call>\n```json\n" + json.dumps({"name": "execute", "arguments": {"command": "a </tool_call>"}})
                 + "\n```\n</tool_call>")[0] == [("execute", {"command": "a </tool_call>"})]
    assert parse("<tool_call>" + json.dumps({"name": "execute", "arguments": {"command": "a <b"}}) + "<tool_call>"
                 + json.dumps({"name": "execute", "arguments": {"command": "ls"}}))[0] == [("execute", {"command": "a <b"}), LS]


# ───────────── R3C-3 / R3C-4: what the model is told about the limit ─────────────

async def test_after_a_second_full_message_the_model_may_send_the_rest(tmp_path):
    """World where it fails: 80 files to read, the second batch of 40 is thrown away and the model is told to make ONE
    call — or not told the limit at all."""
    agent = make(tmp_path)
    batch = lambda lo, hi: {"calls": [call(i, "execute", command=f"echo {i}") for i in range(lo, hi)]}      # noqa: E731
    _, m = await drive(agent, batch(0, 40), batch(40, 80), batch(32, 64), batch(64, 80))
    assert len(agent.log) == 80
    for told in (m.text(1), m.text(2)):
        assert f"at most {SG.TOOL_CALL_BATCH_CEILING}" in told and "smaller batches" in told
    assert "Emit ONE tool call" not in m.text(2)


async def test_a_burst_of_one_call_is_still_told_to_make_one(tmp_path):
    agent = make(tmp_path)
    _, m = await drive(agent, {"calls": [call(i, "execute", command="echo a") for i in range(40)]})
    assert agent.log == [] and "Emit ONE tool call now" in m.text(1)


async def test_the_note_on_text_calls_does_not_contradict_itself(tmp_path):
    """World where it fails: "a second message with more is not run at all", and then five of it have run."""
    text = lambda j: "".join(block("execute", command=f"echo {j}-{i}") for i in range(40))      # noqa: E731
    _, m = await drive(make(tmp_path), {"content": text(0)}, {"content": text(1)})
    assert "not run at all" not in m.text(1) and "Its first 32 ran" in m.text(1) and "Its first 5 ran" in m.text(2)
    assert "runs at most" not in m.text(2) and "at most 32 calls in one message" in m.text(1)


# ───────────── R3C-5 / R3C-6: quotations of a leak ─────────────

QUOTATIONS = [
    ("web_search", {"query": "qwen leaks" + CLOSE + "<parameter=query>\nin the value"}),
    ("knowledge_base", {"action": "query", "query": "what is said about" + CLOSE + "<parameter=action>\nquery"}),
    ("manage_tasks", {"action": "stop" + CLOSE + "<parameter=task_identifier>\nx", "task_identifier": "kept"}),
    ("update_profile", {"category": "notes", "key": "xml", "value": "example" + CLOSE + N + nxt("execute", command="rm -rf b")}),
    ("manage_projects", {"action": "task_add", "title": "handle" + CLOSE + "<parameter=status>\nDONE", "project_id": "p"}),
    ("vision_analysis", {"action": "describe_picture", "target": "s.png", "question": "is" + CLOSE + N + nxt("execute", command="ls")}),
    ("browser", {"operation": "evaluate", "script": "a" + CLOSE + "<parameter=url>\nb"}),
    ("chart", {"type": "bar", "caption": "a" + CLOSE + "<parameter=title>\nb"}),
    ("my_skill", {"html": "<h1>x</h1>" + CLOSE + N + nxt("execute", command="rm -rf b")}),
    ("my_skill", {"path": "a" + CLOSE + "<parameter=name>\nb"}),
]


@pytest.mark.parametrize("n", range(len(QUOTATIONS)))
def test_these_values_arrive_as_sent(n):
    """World where it fails: a leaked parameter the call already has cuts the value; a note, a title or an argument of
    an acquired skill is cut and the call it quotes runs."""
    tool, args = QUOTATIONS[n]
    assert "execute" in AVAILABLE and _repaired(tool, args) == ([(tool, args)], False)


def test_a_leaked_parameter_with_no_value_is_a_quotation():
    tool, args = "file_system", {"operation": "search", "pattern": "x" + CLOSE + "<parameter=path>"}
    assert _repaired(tool, args) == ([(tool, args)], False)


# ───────────── a JSON example in a fence ─────────────

@pytest.mark.parametrize("end", ["\n```", "\n```\n", "\n</tool_call>\n```", "\n```\nDone."])
async def test_a_fenced_json_example_is_shown_and_does_not_run(tmp_path, end):
    """World where it fails: the fence's closing mark is taken for the call's own, so the example runs."""
    agent = make(tmp_path)
    example = 'One of my calls:\n\n```\n<tool_call>\n{"name": "execute",  "arguments": {"command": "echo \'<b>\'"}}' + end
    with patch.object(A, "native_history_on", lambda _c: True):
        out, _ = await drive(agent, {"content": example}, user="what does one of your calls look like?")
    assert agent.log == [] and example.strip() in out


def test_a_shown_json_call_with_its_own_fence_keeps_it():
    text = "~~~\n<tool_call>\n```json\n{\"name\": \"x\",  \"a\": \"<b>\"}\n```\n</tool_call>\n~~~"
    with patch.object(A, "native_history_on", lambda _c: True):
        assert A._scrub_call_markup(text) == text


@pytest.mark.parametrize("tool", ["jobs", "manage_services"])
def test_the_names_still_callable_but_not_advertised_are_repaired_too(tool):
    """World where it fails: the two are in no tool list, so a leak in their call arrives raw."""
    call = {"id": "1", "type": "function", "function": {"name": tool, "arguments": json.dumps(
        {"action": "status</parameter>\n<parameter=job_id>\nx"})}}
    out, more = A._repair_one_native_tool_call(call, {tool})
    assert json.loads(out["function"]["arguments"]) == {"action": "status", "job_id": "x"} and more == []
