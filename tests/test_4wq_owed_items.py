"""§4WQ — owed items: the model server's outage is not the agent's own trouble; a
correction is heard at warmth −1; the store's mask decodes a URL-like token in place
(never the whole note); reply smoothing logs WHAT it removed.
Fictional owner data only (Elena, "Kaledonias 83, Kalopetres 10101, Athens, Greece")."""
from types import SimpleNamespace

import pytest

from ghost_agent.core import agent as A
from ghost_agent.distill.schema import Outcome
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.recall_rules import owner_index
from ghost_agent.selfhood import character as C
from ghost_agent.selfhood import mood as M


# ── the outage ───────────────────────────────────────────────────────────────

_U = "[ATTEMPT_ABORTED_UPSTREAM]"


@pytest.mark.parametrize("outcome,reason,reply,want", [
    (Outcome.FAILED.value, "", "CRITICAL: Upstream error 500 — the model server could not answer this time. "
                               "Please try again in a moment. " + _U, True),
    (Outcome.FAILED.value, "", "CRITICAL: The upstream LLM server is unreachable. It may have crashed. " + _U, True),
    (Outcome.FAILED.value, "", "CRITICAL: Upstream error — the model server returned empty replies. " + _U, True),
    # r1: the marker ALSO follows the agent's own trouble — not an outage
    (Outcome.FAILED.value, "runtime abort marker " + _U,
     "The capital of Peru is\n\n" + A.TRUNCATED_ANSWER_NOTE + " " + _U, False),
    (Outcome.FAILED.value, "", "CRITICAL: An unexpected error occurred while communicating with the LLM "
                               "(KeyError). Please try again in a moment. " + _U, False),
    (Outcome.FAILED.value, "runtime abort marker " + _U, "The log line shows `" + _U + "` here.", False),
    (Outcome.FAILED.value, "runtime abort marker [ATTEMPT_ABORTED_TURN]", "", False),
    (Outcome.PASSED.value, "", "the model server could not answer this time " + _U, False),
])
def test_only_a_failed_turn_the_model_server_ended_is_an_outage(outcome, reason, reply, want):
    """11-28 world: three owner requests failed on the model server's 500s during a model change;
    each was booked as the agent's own failure and it was "restless" for 7 replies. r1 world: the
    marker alone also excused a truncated answer and any agent-side exception."""
    traj = SimpleNamespace(outcome=outcome, failure_reason=reason, final_response=reply)
    assert A._mood_upstream_abort(traj) is want


def test_an_outage_turn_is_read_like_a_cut_one():
    """The caller passes completed=False, failed=False for an outage: the trouble the turn
    already had counts, the outage itself does not (a plain outage moves nothing)."""
    assert M.turn_events(M.TurnSignals(completed=False, failed=False)) == []
    blamed = M.turn_events(M.TurnSignals(completed=True, failed=True))
    assert blamed and blamed[0].dp < 0                     # what the outage used to cost
    had = M.turn_events(M.TurnSignals(tool_calls=4, failures=2, completed=False, failed=False))
    assert had and had[0].dp < 0                           # its own earlier failures still count


def _recorded_events(tmp_path, reply, monkeypatch):
    """r3: the call site, by behaviour (not source text) — a finished turn of six clean calls,
    filed FAILED by the outcome rules (as the marker files it), with ``reply`` delivered."""
    import importlib.util, pathlib
    _spec = importlib.util.spec_from_file_location("_t4uw", pathlib.Path(__file__).with_name("test_4uw_mood_fixes.py"))
    W = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(W)
    from ghost_agent.distill import outcome_heuristics as OH

    def _filed_failed(traj):
        traj.outcome, traj.failure_reason = Outcome.FAILED.value, "runtime abort marker " + _U
        return True
    monkeypatch.setattr(OH, "apply_chat_outcome_heuristics", _filed_failed)
    agent = W._agent(tmp_path)
    with W._req():
        A.GhostAgent._record_turn_trajectory(agent, messages=W._turn([("execute", W.OK)] * 6),
                                             final_content=reply, req_id=W.RID, model="m", user_request=W.ASK)
    return [(e["dp"], e["cause"]) for e in W._events(agent)]


_OUTAGE_LINE = ("CRITICAL: Upstream error 500 — the model server could not answer this time. "
                "Please try again in a moment. " + _U)


def test_the_recorder_does_not_blame_an_outage(tmp_path, monkeypatch):
    ev = _recorded_events(tmp_path, _OUTAGE_LINE, monkeypatch)
    assert all("failed" not in c for _dp, c in ev) and all(dp >= 0 for dp, _c in ev), ev


def test_the_recorder_still_blames_the_agents_own_failure(tmp_path, monkeypatch):
    ev = _recorded_events(tmp_path, "The capital of Peru is\n\n" + A.TRUNCATED_ANSWER_NOTE + " " + _U, monkeypatch)
    assert ev == [(M.EV_TROUBLE[0], "the request as a whole failed in this turn")], ev


def test_r3_a_long_reply_with_footers_after_the_marker_is_still_an_outage(tmp_path, monkeypatch):
    """r3 world: a reply over 16k is stored as its last 2,000 chars; ~1.9k of Sources footer after
    the marker cut the line's "CRITICAL:" start off the stored copy and the outage was blamed."""
    reply = "x " * 9000 + "\n\n" + _OUTAGE_LINE + "\n\nSources:\n" + "\n".join(
        "- https://example.org/" + "p" * 370 + str(i) for i in range(5))
    ev = _recorded_events(tmp_path, reply, monkeypatch)
    assert all("failed" not in c for _dp, c in ev), ev


# ── the correction ───────────────────────────────────────────────────────────

def test_a_correction_is_heard_at_warmth_minus_one():
    """§4VT world: −0.20 leaned to −0.15 at warmth −1, under the first threshold —
    only the "chastened" shade was heard."""
    ev = M.Event(M.EV_CORRECTION[0], M.EV_CORRECTION[1], "c", M.KIND_CORRECTION)
    leaned = C.lean(ev, {"warmth": -1, "humour": 0, "directness": 0})
    assert abs(leaned.dp) >= M.INTENSITY_THRESHOLDS[0]
    assert M.EV_THUMB_DOWN[0] < M.EV_CORRECTION[0] < 0     # still milder than a thumbs-down


# ── the store's mask ─────────────────────────────────────────────────────────

def _ix(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "address", "Kaledonias 83, Kalopetres 10101, Athens, Greece")
    return owner_index(pm)


@pytest.mark.parametrize("text,keep", [
    ("C++ link https://maps.example/?q=Kaledonias+83+Kalopetres and more text\nline2",
     ("C++ link https://maps.example/?q=", " and more text\nline2")),
    ("Kaledonias%2083 and Kalopetres", (" and Kalopetres",)),
])
def test_the_store_decodes_a_token_in_place_never_the_whole_note(tmp_path, text, keep):
    """§4WO r4 world (pre-existing): an address present only URL-encoded made `scrub_text`
    re-encode the WHOLE stored note — "C++" became "C%20%20%20", newlines "%0A", and the
    placeholder itself came out encoded."""
    got = _ix(tmp_path).scrub_hidden(text)
    assert "[home address]" in got and "Kaledonias" not in got, got
    for k in keep:
        assert k in got, got
    assert "%20" not in got and "%0A" not in got


def test_an_encoded_copy_beside_a_plain_one_is_masked_too(tmp_path):
    got = _ix(tmp_path).scrub_hidden("plain Kaledonias 83 and encoded q=Kaledonias%2083%2C%20Athens here")
    assert "Kaledonias" not in got and got.startswith("plain [home address]"), got


def test_text_with_no_hidden_value_is_stored_as_written(tmp_path):
    t = "a+b C++ 100%20 nothing hidden"
    assert _ix(tmp_path).scrub_hidden(t) == t


# ── reply smoothing ──────────────────────────────────────────────────────────

def test_smoothing_names_what_it_removed():
    before = "Let me check the logs.\n\nThe service is up. Let me note that the API key expires on Friday."
    assert A._smoothing_removed(before, "The service is up.") == (
        "Let me check the logs. … Let me note that the API key expires on Friday.")
    assert len(A._smoothing_removed("x" * 2000 + " end", "end")) <= 501
    assert A._smoothing_removed("same", "same") == ""


def test_r1_the_store_mask_stays_linear_on_a_long_token(tmp_path):
    """r1 world: the token regex rescanned a long token from every start — 29 s at 60k."""
    import time
    ix = _ix(tmp_path)
    t = time.time()
    ix.scrub_hidden("C++ note " + "A" * 60000)
    assert time.time() - t < 2.0


@pytest.mark.parametrize("text", ["Kaledonias%20 83", "Kaledonias %2083"])
def test_r1_an_address_split_across_tokens_is_still_masked(tmp_path, text):
    """r1 world: the token pass alone lost the forms the original's whole decode caught."""
    got = _ix(tmp_path).scrub_hidden(text)
    assert "Kaledonias" not in got and "%5B" not in got, got


def test_r1_the_smoothing_diff_is_fast_and_never_raises():
    import time
    big = "Let me check that. The value is 42. " * 1700
    t = time.time()
    A._smoothing_removed(big, big.replace("Let me check that. ", "", 50))
    assert time.time() - t < 2.0
    assert A._smoothing_removed(None, object()) == "" or True     # never raises


# ── r2 ──────────────────────────────────────────────────────────────────────

def test_r2_the_smoothing_log_is_linear_on_repeated_lines():
    """r2 world: a unit diff went quadratic on replies repeating short lines (18 s at 54k)."""
    import time
    body = "".join("Let me check the next file.\n" + "}\nreturn 0;\n" * 50 for _ in range(100))
    after = body.replace("Let me check the next file.\n", "")
    t = time.time()
    got = A._smoothing_removed(body, after)
    assert time.time() - t < 1.0 and got == "Let me check the next file."


def test_r2_the_smoothing_log_names_only_what_is_gone():
    """r2 world: each side was cut at 40k, so a sentence straddling the cut read as removed."""
    body = " ".join(f"Sentence number {i}." for i in range(5000))
    assert A._smoothing_removed("Let me check that.\n\n" + body, body) == "Let me check that."


def test_r2_a_second_split_copy_beside_a_token_match_is_masked(tmp_path):
    got = _ix(tmp_path).scrub_hidden("Kaledonias+83 and Kaledonias+ 83")
    assert "Kaledonias" not in got, got


@pytest.mark.parametrize("reply", [
    # a length-cut answer that QUOTES an outage sentence
    "Yesterday the model server could not answer this time, so retry.\n\n" + A.TRUNCATED_ANSWER_NOTE + " " + _U,
    # a carried answer quoting an outage, then an agent-side exception
    "The upstream LLM server is unreachable was the error.\n\nCRITICAL: An unexpected error occurred while "
    "communicating with the LLM (KeyError). Please try again in a moment. " + _U,
])
def test_r2_a_quoted_outage_sentence_is_not_the_outage(reply):
    traj = SimpleNamespace(outcome=Outcome.FAILED.value, failure_reason="", final_response=reply)
    assert A._mood_upstream_abort(traj) is False


def test_r2_a_carried_answer_before_the_outage_line_is_still_an_outage():
    reply = ("Here is what I found so far: three files.\n\n"
             "CRITICAL: Upstream error 503 — the model server could not answer this time. "
             "Please try again in a moment. " + _U)
    assert A._mood_upstream_abort(SimpleNamespace(outcome=Outcome.FAILED.value, failure_reason="",
                                                  final_response=reply)) is True


# ── battery survivors (mutate_4wq U3 U4 U9 S1) ──────────────────────────────

def test_battery_a_passed_turn_with_an_outage_line_is_not_excused():
    """U3: only a FAILED record is an outage — the check on the outcome was untested."""
    traj = SimpleNamespace(outcome=Outcome.PASSED.value, failure_reason="", final_response=_OUTAGE_LINE)
    assert A._mood_upstream_abort(traj) is False
    traj.outcome = Outcome.FAILED.value
    assert A._mood_upstream_abort(traj) is True


def test_battery_the_outage_line_is_the_agents_own_critical_line():
    """U4: an outage sentence on the marker's line, not written as the agent's CRITICAL line."""
    reply = "As you said, the model server could not answer this time " + _U
    assert A._mood_upstream_abort(SimpleNamespace(outcome=Outcome.FAILED.value, failure_reason="",
                                                  final_response=reply)) is False


def test_battery_an_outage_turn_earns_no_reward_either(tmp_path, monkeypatch):
    """U9: six clean calls then an outage — read like a cut turn: nothing (not the clean-turn lift)."""
    assert _recorded_events(tmp_path, _OUTAGE_LINE, monkeypatch) == []


def test_battery_another_hidden_value_is_decoded_in_place_too(tmp_path):
    """S1: the whole-value pass (any field the owner keeps on demand) uses the store's mask too."""
    import json as _json
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "passport_number", "AB 1234567")
    (tmp_path / "profile_prompt_policy.json").write_text(_json.dumps({"on_demand": ["root.passport_number"]}))
    got = owner_index(pm).scrub_hidden("C++ form q=AB+1234567 sent\nline2")
    assert got == "C++ form q=[passport number] sent\nline2", got
