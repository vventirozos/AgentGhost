"""§4XP P0 (operator 12-14): the final-reply steers BEFORE the arbiter refactor.

Every steer that fires writes one `Final Steer` line naming its kind (the baseline the refactor is measured
against, and the hook its shadow mode reads). The pins below also hold today's behaviour where a steer had no
test, INCLUDING the quirks the refactor must preserve until the operator approves a policy change (P7):
the image-markdown latch scans every message, not just this request's; the order of the checks is the priority.
"""
from __future__ import annotations

import pytest

from ghost_agent.core import agent as A

SEARCH = ("call", "web_search", {"query": "x"})


async def _run(monkeypatch, tmp_path, script, *, request, tools=("web_search",), role="owner"):
    from tests import test_4kv_slack12_fixes as K
    return await K._drive(monkeypatch, tmp_path, script, request=request, tools=tools, role=role)


def _kinds(logged):
    return [c.split(" · ")[0] for t, c, _ in logged if t == "Final Steer"]


def _users(model, i):
    from tests.test_4kv_slack12_fixes import _user_texts
    return _user_texts(model.payloads[i])


# --- one line per kind -------------------------------------------------------------------------------------

CASES = {  # meta_task = the §4TD meta-task nudge (log title "Checklist Nudge", NOT the verifier's "Checklist")
    "announced_work": dict(request="what are the latest GDP figures?",
                           script=[("say", "I'll start by searching the web for the latest figures."),
                                   ("say", "The latest figures are not available to me."), ("say", "x")]),
    "notify": dict(request="Build the report and notify me when it is done.",
                   script=[SEARCH, ("say", "The report is built."), ("say", "Built."), ("say", "x")]),
    "image_markdown": dict(request="describe a cat",
                           script=[("say", "Here it is: ![cat](cat.png)"), ("say", "A cat is a small animal."),
                                   ("say", "x")]),
    "filler": dict(request="what is the weather in Kos?",
                   script=[("say", "Let me use `web_search` to look that up for you."),
                           ("say", "I cannot tell."), ("say", "x")]),
    "promise": dict(request="summarise the page about Kos",
                    script=[SEARCH, ("say", "I fetched the page. I will now summarise it for you."),
                            ("say", "Kos is an island."), ("say", "x")]),
    "meta_task": dict(request="Remember that my favourite colour is blue.",
                      tools=("web_search", "update_profile"),
                      script=[("say", "Noted, blue it is."), ("say", "Noted."), ("say", "x")]),
}


@pytest.mark.parametrize("kind", sorted(CASES))
async def test_each_steer_that_fires_writes_one_final_steer_line_with_its_kind(monkeypatch, tmp_path, kind):
    c = CASES[kind]
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, c["script"], request=c["request"],
                                        tools=c.get("tools", ("web_search",)))
    assert _kinds(logged) == [kind], [(t, x[:90]) for t, x, _ in logged if t in ("Final Steer", "Agent Parser")]
    line = [x for t, x, _ in logged if t == "Final Steer"][0]
    assert " · turn " in line and line.endswith("owner request")


def _loop_tree():
    import ast
    import inspect
    import textwrap
    return ast.parse(textwrap.dedent(inspect.getsource(A.GhostAgent._turn_final_reply)))   # §4XP P5


def _steer_calls(tree):
    import ast
    return sorted((n.lineno, n.args[1].value) for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_final_reply_steer")


def test_the_kinds_list_is_the_order_the_arbiter_tries_them():
    """§4XP P4: the loop's inline blocks are gone — the order lives in the module. The two stages together are
    the seven kinds in today's order; the loop asks the "reply" stage before the "after_recovery" one."""
    from ghost_agent.core import final_steers as FS
    assert A.FINAL_STEER_KINDS == FS.FINAL_STEER_KINDS == (
        "announced_work", "notify", "image_markdown", "filler", "promise", "look", "meta_task")
    assert FS.STAGE_REPLY + FS.STAGE_AFTER_RECOVERY == FS.FINAL_STEER_KINDS
    assert [k for _, k in _steer_calls(_loop_tree())] == ["reply", "after_recovery"]


def test_the_meta_stage_runs_after_the_empty_reply_recovery():
    import ast
    tree = _loop_tree()
    (l1, _), (l2, _) = _steer_calls(tree)
    ue = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "_upstream_empty_by_req"]
    assert ue and l1 < min(ue) and max(ue) < l2


def test_every_steer_that_fires_continues_the_loop():
    """Each stage's call is followed by: a proposal applied → `final_ai_content` replaced, `return "continue"`."""
    import ast
    seen = 0
    for node in ast.walk(_loop_tree()):
        for field in ("body", "orelse"):
            stmts = getattr(node, field, None)
            if not isinstance(stmts, list):
                continue
            for i, st in enumerate(stmts):
                if (isinstance(st, ast.Assign) and isinstance(st.value, ast.Await)
                        and getattr(st.value.value.func, "id", "") == "_final_reply_steer"):
                    nxt = stmts[i + 1]
                    assert ast.unparse(nxt.test) == f"{st.targets[0].id} is not None"
                    assert [ast.unparse(x) for x in nxt.body] == [f"final_ai_content = {st.targets[0].id}",
                                                                  "return 'continue'"]
                    seen += 1
    assert seen == 2


# --- pins for steers that had none -------------------------------------------------------------------------

async def test_notify_steer_text_and_once_per_request(monkeypatch, tmp_path):
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        SEARCH, ("say", "The report is built."), ("say", "Built, as asked."), ("say", "x")],
        request="Build the report and notify me when it is done.")
    assert _kinds(logged) == ["notify"]
    assert any("Call `notify_operator`" in u for u in _users(model, 2))
    assert len(model.payloads) == 3                   # the second final reply ships: once


async def test_notify_is_not_steered_for_a_member(monkeypatch, tmp_path):
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        SEARCH, ("say", "The report is built."), ("say", "x")],
        request="Build the report and notify me when it is done.", role="member")
    assert "notify" not in _kinds(logged)


async def test_notify_is_not_steered_when_notify_operator_ran(monkeypatch, tmp_path):
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        ("call", "notify_operator", {"message": "done"}), ("say", "Done and you were notified."), ("say", "x")],
        request="Build the report and notify me when it is done.", tools=("web_search", "notify_operator"))
    assert "notify" not in _kinds(logged)


async def test_image_markdown_is_steered_once_by_its_message_scan(monkeypatch, tmp_path):
    """Its latch is a scan of the messages for its own alert head (`_image_markdown_alert`) — over ALL messages,
    not only this request's (the filler scan is request-scoped): a P7 policy item, kept as is until then."""
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        ("say", "Here it is: ![cat](cat.png)"), ("say", "Again: ![cat](cat.png)"),
        ("say", "A cat is a small animal."), ("say", "x")], request="describe a cat")
    assert _kinds(logged) == ["image_markdown"]


async def test_filler_is_steered_once_per_request(monkeypatch, tmp_path):
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        ("say", "Let me use `web_search` to look that up for you."),
        ("say", "Let me use `web_search` to look that up for you."), ("say", "x")],
        request="what is the weather in Kos?")
    assert _kinds(logged) == ["filler"]


async def test_checklist_is_steered_once_and_not_for_a_member(monkeypatch, tmp_path):
    script = [("say", "Noted, blue it is."), ("say", "Noted, blue."), ("say", "x")]
    _, _, logged, _, _ = await _run(monkeypatch, tmp_path, list(script),
                                    request="Remember that my favourite colour is blue.",
                                    tools=("web_search", "update_profile"))
    assert _kinds(logged) == ["meta_task"]
    _, _, logged, _, _ = await _run(monkeypatch, tmp_path, list(script),
                                    request="Remember that my favourite colour is blue.",
                                    tools=("web_search", "update_profile"), role="member")
    assert "meta_task" not in _kinds(logged)


async def test_the_earlier_steer_wins_when_two_would_fire(monkeypatch, tmp_path):
    """Order = priority today: notify is tried before image markdown, so only notify fires on that reply."""
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        SEARCH, ("say", "Built: ![chart](chart.png)"), ("say", "Built, as asked."), ("say", "x")],
        request="Build the report and notify me when it is done.")
    assert _kinds(logged)[0] == "notify"


# --- r1 (fresh-eye review) ---------------------------------------------------------------------------------

async def test_notify_is_not_steered_when_the_turn_launched_a_background_job(monkeypatch, tmp_path):
    """§4LD: the job's own completion is the notice — the gate, wired (the harness's tool stub says no job id)."""
    monkeypatch.setattr(A, "_launched_background_jobs", lambda tools_run: ["job-abc123"])
    _, _, logged, _, _ = await _run(monkeypatch, tmp_path, [
        SEARCH, ("say", "Started the build; it runs in the background."), ("say", "x")],
        request="Build the report and notify me when it is done.")
    assert "notify" not in _kinds(logged)


async def test_meta_task_drops_the_draft_the_other_steers_keep(monkeypatch, tmp_path):
    """r1 M1: the meta-task nudge appends ONLY its reminder — the model's draft is not kept as an assistant
    message (every other steer keeps it). The refactor's apply step must preserve that difference."""
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        ("say", "Noted, blue it is."), ("say", "Noted."), ("say", "x")],
        request="Remember that my favourite colour is blue.", tools=("web_search", "update_profile"))
    assert _kinds(logged) == ["meta_task"]
    sent = [str(m.get("content")) for m in model.payloads[1]["messages"] if m.get("role") == "assistant"]
    assert not any("Noted, blue it is." in c for c in sent), sent
    # …while the filler steer keeps its draft
    _, model, logged, _, _ = await _run(monkeypatch, tmp_path, [
        ("say", "Let me use `web_search` to look that up for you."), ("say", "I cannot tell."), ("say", "x")],
        request="what is the weather in Kos?")
    sent = [str(m.get("content")) for m in model.payloads[1]["messages"] if m.get("role") == "assistant"]
    assert any("Let me use `web_search`" in c for c in sent), sent


async def test_image_markdown_latch_is_this_request_only(monkeypatch, tmp_path):
    """r1 m6 found the scan covered ALL messages — an alert from an earlier request silenced a real one now.
    §4XP P7 (operator 12-14): it fires again in a new request."""
    from tests import test_4kv_slack12_fixes as K
    hist = [{"role": "user", "content": "draw nothing"},
            {"role": "user", "content": A._UNBACKED_IMAGE_ALERT_HEAD + " your reply shows `old.png` …"},
            {"role": "assistant", "content": "Sorry, no picture."},
            {"role": "user", "content": "describe a cat"}]
    _, _, logged, _, _ = await K._drive(monkeypatch, tmp_path, [
        ("say", "Here it is: ![cat](cat.png)"), ("say", "x")], messages=hist, tools=("web_search",))
    assert _kinds(logged) == ["image_markdown"]


def test_the_note_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("log sink down")
    monkeypatch.setattr(A, "pretty_log", boom)
    A._final_steer_note("look", 3)                    # no exception
