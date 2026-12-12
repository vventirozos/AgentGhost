"""§4XN (2026-12-12): fixes from the mood / tone / correction review.

* the mood's end-of-turn readers read a stored tool row UNDER the loop's `[FAILURE BANNER]` line — a failed
  batch's tasks and a refusal's excuse were lost behind it;
* every who-may-act wall is blind for the mood, not the three codes of 11-06;
* the character's lean makes the owner's single reactions land lighter, never silent;
* a level held by the margin does not cross to another mood;
* the correction judge is reached by a phrase that opens a later sentence, and by a "correcting" intent score
  under another top label; the loop's hint row is not the user's message;
* a shade taken by a request that was cut goes back; pride heard mid-turn has its journal row;
* a mood with a manner gets a level sentence for each; journal rows carry the pair of their own date.

All owner data here is fictional (Elena, her dog Bruno)."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import time

import pytest

from ghost_agent.core import agent as A
from ghost_agent.core.agent import GhostAgent
from ghost_agent.distill import user_correction as UC
from ghost_agent.selfhood import character as C
from ghost_agent.selfhood import intent as I
from ghost_agent.selfhood import mood as M
from ghost_agent.selfhood import shade as S
from ghost_agent.selfhood import SelfModel
from ghost_agent.tools.outcome import OutcomeStatus, ToolOutcome, WHO_MAY_ACT_REASONS

from tests.test_4uw_mood_fixes import ADVANCE, ASK, BAD, OK, RID, _agent, _batch, _events, _record, _req, _turn

T0 = dt.datetime(2026, 12, 1, 10, 0, 0, tzinfo=dt.timezone.utc)


def _stored(outcome):
    """The row as the LOOP stores a failure-shaped result: under its mark (`_with_failure_banner`, the loop's
    own function; the label is the result's first line, as in the loop's fallback)."""
    text = str(outcome)
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    marked = A._with_failure_banner(text, first)
    assert marked.startswith("[FAILURE BANNER]") and marked != text
    return ToolOutcome(marked, status=outcome.status, reason_code=outcome.reason_code)   # as the loop re-wraps it


# ── under the loop's failure mark ───────────────────────────────────────────

def test_a_failed_batch_is_read_under_the_failure_mark(tmp_path):
    """The world it fails in: the stored row is `[FAILURE BANNER]\\n{"advanced": …}`; `raw_decode` raised on
    the mark, the batch read 0 done / 0 failed and counted as ONE failed call (live: 0 "project task failed"
    causes in 234 turn events since the rule shipped)."""
    agent = _agent(tmp_path)
    row = _stored(ToolOutcome.partial(_batch(["DONE", "DONE", "FAILED"], "completed_with_failures"),
                                      reason_code="autoadvance_completed_with_failures"))
    msgs = _turn([("manage_projects", row, ADVANCE)])
    with _req():
        sig = agent._mood_turn_signals(msgs, ASK, RID)
        assert (sig.tool_calls, sig.failures, sig.tasks_done, sig.tasks_failed) == (1, 0, 2, 1)
        _record(agent, msgs)
    cause = _events(agent)[-1]["cause"]
    assert cause.startswith("1 project task failed") and "finished 2 project tasks" in cause
    # the mid-turn reader (given the result before the mark) and the end-of-turn reader agree
    assert A.mood_payload_tasks(A._mood_tool_json(str(row))) == A.mood_payload_tasks(
        A._mood_tool_json(_batch(["DONE", "DONE", "FAILED"], "completed_with_failures"))) == (2, 1)


@pytest.mark.parametrize("head", ["REJECTED: that path is outside the project.",
                                  "REJECTED: `prompts` must be a list of strings.",
                                  "SYSTEM BLOCK: a foreground server would block the turn.",
                                  "SYSTEM INSTRUCTION: You used operation='replace' but forgot 'replace_with'.",
                                  "Unknown action 'frobnicate'.",
                                  "PARTIAL: 2 of 5 files were written."])
def test_a_marked_refusal_counts_as_it_did(tmp_path, head):
    """Decided after two review rounds: the excuse reads the row AS STORED. Read under the mark, every refusal
    head was excused (a bad argument twice in a turn of three read "0 failed, 2 excused"); a list of own-mistake
    heads then blamed and excused the wrong ones. Whose trouble a refusal was is declared by its reason code
    (the walls are blind), not read off its head."""
    agent = _agent(tmp_path)
    row = _stored(ToolOutcome.rejected(head, reason_code="bad_arguments"))
    assert A.mood_excuses_failure(str(row)) is False
    with _req():
        sig = agent._mood_turn_signals(_turn([("file_system", row), ("file_system", row), ("execute", OK)]), ASK, RID)
    assert (sig.tool_calls, sig.failures, sig.excused) == (3, 2, 0)


def test_a_transient_failure_is_excused_by_the_marks_own_label():
    """The caller's copy of a long result is cut (4,000 characters) before its error line; the mark's label IS
    that line (so the excuse must not be read under the mark)."""
    body = "\n".join(f"fetching part {i} of the page for Bruno's vet …" for i in range(120))
    err = "Error: connection timed out after 30s (Tor circuit)"
    marked = A._with_failure_banner(body + "\n" + err, err)
    assert marked.startswith("[FAILURE BANNER]")
    assert A.mood_excuses_failure(marked[:4000]) is True
    assert A.mood_excuses_failure(A._with_failure_banner(body + "\nValueError: bad value", "ValueError: bad value")[:4000]) is False


def test_a_real_failure_under_the_mark_still_counts(tmp_path):
    agent = _agent(tmp_path)
    with _req():
        sig = agent._mood_turn_signals(_turn([("execute", _stored(BAD)), ("execute", OK)]), ASK, RID)
    assert (sig.failures, sig.excused) == (1, 0)
    assert A._mood_tool_json("[FAILURE BANNER] x\nnot json") is None and A._mood_tool_json("") is None


# ── every wall is blind ─────────────────────────────────────────────────────

@pytest.mark.parametrize("code", sorted(WHO_MAY_ACT_REASONS))
def test_every_who_may_act_wall_is_not_the_agents_trouble(tmp_path, code):
    """Enumeration: a wall code added to `WHO_MAY_ACT_REASONS` is blind the day it is added. The world it fails
    in: `question_not_instruction` tried twice = "2 tool calls failed (of 3)", −0.24, no clean reward."""
    agent = _agent(tmp_path)
    wall = _stored(ToolOutcome.rejected("LAB ERROR (not_allowed): NOT done — the request only asked.",
                                        reason_code=code))
    msgs = _turn([("execute", OK), ("lab", wall), ("lab", wall)])
    with _req():
        sig = agent._mood_turn_signals(msgs, ASK, RID)
    assert (sig.tool_calls, sig.failures, sig.excused) == (1, 0, 0), code


def test_a_refusal_that_is_no_wall_is_still_seen(tmp_path):
    agent = _agent(tmp_path)
    other = ToolOutcome.failed("LAB ERROR (starting): the lab is still starting", reason_code="lab_starting")
    with _req():
        sig = agent._mood_turn_signals(_turn([("lab", other)]), ASK, RID)
    assert sig.tool_calls == 1 and "lab_starting" not in A.MOOD_BLIND_REASONS


# ── lighter, never silent ───────────────────────────────────────────────────

@pytest.mark.parametrize("warmth", [-2, -1])
@pytest.mark.parametrize("kind", ["thumb_up", "thumb_down", "correction", "return"])
def test_a_dry_character_still_hears_the_owners_single_reactions(tmp_path, monkeypatch, kind, warmth):
    """The world it fails in: warmth −1 (live) → the return lift 0.15 and a thumbs-up 0.1875 read NEUTRAL."""
    monkeypatch.setattr(C, "lean_dials", lambda home: {"warmth": warmth, "humour": 0, "directness": 0})
    monkeypatch.setattr(C, "lean_enabled", lambda: True)
    monkeypatch.setattr(C, "unreadable", lambda home: False)
    sm = SelfModel(root=tmp_path)
    ev = M.return_event(9 * 3600.0) if kind == "return" else M.reaction_event(kind)
    plain = C.lean(ev, {"warmth": warmth})
    assert max(abs(plain.dp), abs(plain.de)) < max(abs(ev.dp), abs(ev.de))     # the lean did make it lighter
    got = sm._lean(ev)
    mag = max(abs(got.dp), abs(got.de))
    assert M.INTENSITY_THRESHOLDS[0] <= mag <= max(abs(ev.dp), abs(ev.de))
    assert (got.dp > 0) == (ev.dp > 0) and got.kind == ev.kind
    if max(abs(plain.dp), abs(plain.de)) >= M.INTENSITY_THRESHOLDS[0] + M.AUDIBLE_EPS:
        assert got == plain                                                    # clearly audible: untouched
    after = sm._apply(ev, now=T0)
    assert not after.neutral and after.intensity == 1


def test_only_those_reactions_and_only_a_lean_that_silenced_them(tmp_path):
    praise = M.reaction_event("praise")
    assert M.keep_audible(praise, dataclasses.replace(praise, dp=praise.dp * 0.75)).dp == praise.dp * 0.75
    turn = M.Event(-0.24, 0.16, "2 tool calls failed", M.KIND_TURN)
    lighter = dataclasses.replace(turn, dp=-0.18, de=0.12)
    assert M.keep_audible(turn, lighter) is lighter              # a playful character shrugs a bad turn off
    up = M.reaction_event("thumb_up")
    stronger = dataclasses.replace(up, dp=up.dp * 1.25)
    assert M.keep_audible(up, stronger) is stronger and M.keep_audible(up, up) is up
    assert M.keep_audible(None, None) is None and M.keep_audible(up, None) is None
    kept = M.keep_audible(M.return_event(9 * 3600.0), M.Event(0.10, 0.05, "x", M.KIND_RETURN))
    # (the return lift is 0.20: it lands whole)
    assert kept.dp == pytest.approx(0.20) and kept.de == pytest.approx(0.10, abs=1e-4)   # its own size, its direction
    small = M.Event(0.15, 0.0, "x", M.KIND_THUMB_UP)            # never audible alone: the lean stands
    lean_small = dataclasses.replace(small, dp=0.11)
    assert M.keep_audible(small, lean_small) is lean_small
    big = M.Event(0.30, 0.0, "x", M.KIND_THUMB_UP)
    assert M.keep_audible(big, dataclasses.replace(big, dp=0.15)).dp == pytest.approx(0.22)
    # review r2: by the event's own size, so the order thumbs-down > correction > thumbs-up holds at every warmth
    # (a flat 0.22 put a thumbs-up over a correction at warmth −1: the two on one reply netted positive)
    for w in (-2, -1, 0, 1, 2):
        down, corr, up = (abs(M.keep_audible(e, C.lean(e, {"warmth": w})).dp)
                          for e in (M.reaction_event("thumb_down"), M.reaction_event("correction"),
                                    M.reaction_event("thumb_up")))
        assert down > corr > up >= M.INTENSITY_THRESHOLDS[0], (w, down, corr, up)
    assert M.AUDIBLE_REF == 0.30
    # the room over the threshold is what OTHER readers get (they read the level afresh, with no margin): at
    # 0.0025 a member heard a thumbs-up for four minutes (review r1); 0.02 is about half an hour of the 4 h decay
    assert M.AUDIBLE_EPS == 0.02
    up = M.reaction_event("thumb_up")
    kept = abs(M.keep_audible(up, C.lean(up, {"warmth": -1})).dp)
    assert M.decay(kept, 20 * 60) >= M.INTENSITY_THRESHOLDS[0] > M.decay(kept, 40 * 60)


# ── a level belongs to the mood that earned it ──────────────────────────────

def test_a_held_level_does_not_cross_to_another_mood():
    """A thumbs-down changed to a thumbs-up: −0.225 → +0.1875 read "content, 1" on the level "down" earned."""
    assert M.read_off(0.1875, 0.0, held_label="down", held_intensity=1) == (M.NEUTRAL, 0, False)
    assert M.read_off(0.1875, 0.0) == (M.NEUTRAL, 0, False)                       # the same on a fresh state
    assert M.read_off(0.17, 0.0, held_label="content", held_intensity=1) == ("content", 1, False)   # decay: kept
    assert M.read_off(-0.17, 0.0, held_label="content", held_intensity=1) == (M.NEUTRAL, 0, False)
    assert M.read_off(0.43, 0.0, held_label="down", held_intensity=2) == ("content", 1, False)      # raw level
    assert M.read_off(0.43, 0.0, held_label="content", held_intensity=2) == ("content", 2, False)
    assert M.read_off(0.17, 0.17, held_label=M.CURIOUS, held_intensity=1, novelty=True)[1] == 1     # curious keeps


# ── the way in to the correction judge ──────────────────────────────────────

@pytest.mark.parametrize("msg,inside", [
    ("Thanks for the list. No, that's wrong - Bruno's vet is on Elm Street.", True),
    ("ok.\nthat's not what I asked for", True),
    ("Thanks. No - the other one.", True),
    ("Nice. Redo it with blue.", True),
    # review r1 (16 ordinary messages fired): what opens a later sentence without being a verdict on the reply
    ("Great work! Actually the second file is missing.", False),
    ("Thanks! No need to do anything else today.", False),
    ("Book the vet for Bruno. Actually, make it Thursday.", False),
    ("Please translate this: I said hello to Elena", False),
    ("Send it to elena@example.no", False),
    ("Read https://example.no/page and that.failed/x", False),
    ("1. no onions 2. extra cheese", False),
    ("Open report.wrong.txt and summarise it for Elena", False),          # a dot inside a name starts no sentence
    ("the log says:\nno such file or directory", False),
    ("Can you check the logs? It says no route to host.", False),
    ("The walk was nice. I know it is not easy for Bruno.", False),
    ("It works now, thanks", False),
    ("", False),
])
def test_a_correction_phrase_that_opens_a_later_sentence_reaches_the_judge(msg, inside):
    assert UC.correction_phrase_inside(msg) is inside
    assert UC.is_correction_candidate(msg, "Bruno's vet is on Oak Street.") is (inside or UC.has_correction_phrase(msg))


def test_the_phrase_inside_is_judge_only():
    """It lets the message IN; without a ruling the prior turn is never relabelled by it."""
    msg = "Thanks for the list. No, that's wrong - Bruno's vet is on Elm Street."
    assert UC.correction_phrase_inside(msg) and not UC.has_correction_phrase(msg)
    for ruling in (None, False):
        got = UC.classify_user_correction(prev_user_request="where is Bruno's vet?",
                                          prev_assistant_response="Bruno's vet is on Oak Street.",
                                          current_user_text=msg, contradicts=ruling)
        assert not got.is_correction, (ruling, got)
    assert UC.correction_phrase_inside(None) is False and UC.correction_phrase_inside(12) is False
    far = "x " * 400 + ". No, that's wrong."
    assert UC.correction_phrase_inside(far) is False                    # past REBUTTAL_SCAN_CHARS: commentary
    t0 = time.perf_counter()
    UC.correction_phrase_inside("a. " * 30000)
    assert time.perf_counter() - t0 < 0.2


def test_the_loops_hint_row_is_not_the_users_message():
    assert A._is_loop_hint_row({"role": "user", "content": "SYSTEM HINT (repro-first): The message above …"})
    assert not A._is_loop_hint_row({"role": "user", "content": "the page shows SYSTEM HINT (x) in red"})
    assert not A._is_loop_hint_row({"role": "assistant", "content": "SYSTEM HINT (x)"})
    assert not A._is_loop_hint_row({"role": "user", "content": [{"type": "text", "text": "SYSTEM HINT (x)"}]})
    assert not A._is_loop_hint_row(None)


# ── the shade ───────────────────────────────────────────────────────────────

def test_a_shade_taken_by_a_request_that_was_cut_goes_back(tmp_path):
    store = S.ShadeStore(tmp_path)
    store.set(S.CHASTENED, "the owner corrected a reply", now=T0)
    assert store.take(now=T0) == S.CHASTENED and store.take(now=T0) == ""
    assert store.give_back(S.PROUD, now=T0) is False                    # not the current shade
    assert store.give_back(S.CHASTENED, now=T0) is True
    assert store.take(now=T0) == S.CHASTENED                            # heard by the reply that does answer
    # the stamp is the shade's identity: a LATER shade of the same name is another reply's
    first = store.taken_at()
    assert first
    later = T0 + dt.timedelta(seconds=60)
    store.set(S.CHASTENED, "the owner corrected another reply", now=later)
    assert store.take(now=later) == S.CHASTENED and store.taken_at() != first
    assert store.give_back(S.CHASTENED, at=first, now=later) is False
    assert store.take(now=later) == ""
    assert store.give_back(S.CHASTENED, at=store.taken_at(), now=later) is True
    assert store.take(now=later) == S.CHASTENED
    assert store.give_back(S.CHASTENED, now=later + dt.timedelta(seconds=S.TTL_S + 5)) is False     # too old
    fresh = S.ShadeStore(tmp_path / "f")
    fresh.set(S.RELIEVED, "x", now=T0)
    assert fresh.give_back(S.RELIEVED, now=T0) is False                 # never taken: nothing to give back


def test_the_request_hands_back_only_what_it_took_and_only_when_cut(tmp_path):
    agent = _agent(tmp_path)
    sm = agent.context.self_model
    sm.shade.set(S.CHASTENED, "the owner corrected a reply")
    with A._MOOD_MEMO_LOCK:
        A._MOOD_SHADE_TAKEN.clear()
    assert sm.shade.take() == S.CHASTENED
    assert A.mood_shade_hand_back(agent.context, "r-none", cut=True) is False          # it took nothing
    assert sm.shade.take() == ""                                                       # … and gave nothing back
    with A._MOOD_MEMO_LOCK:
        A._MOOD_SHADE_TAKEN["r1"] = (S.CHASTENED, sm.shade.taken_at())
    assert A.mood_shade_hand_back(agent.context, "r1", cut=False) is False             # it answered: heard
    assert sm.shade.take() == "" and "r1" not in A._MOOD_SHADE_TAKEN
    with A._MOOD_MEMO_LOCK:
        A._MOOD_SHADE_TAKEN["r0"] = (S.CHASTENED, "2026-01-01T00:00:00Z")              # an older shade's stamp
    assert A.mood_shade_hand_back(agent.context, "r0", cut=True) is False
    with A._MOOD_MEMO_LOCK:
        A._MOOD_SHADE_TAKEN["r2"] = (S.CHASTENED, sm.shade.taken_at())
    assert A.mood_shade_hand_back(agent.context, "r2", cut=True) is True
    assert sm.shade.take() == S.CHASTENED and "r2" not in A._MOOD_SHADE_TAKEN


def test_pride_heard_in_a_turn_that_ended_badly_has_its_journal_row(tmp_path):
    """The turn record said `mood_shade: proud`, the shade journal had no row. The row only: a shade waiting
    for the next reply stays, and the face does not turn proud after a turn that lowered the mood (review r1)."""
    sm = SelfModel(root=tmp_path)
    sm.shade.set(S.CHASTENED, "the owner corrected one of my replies", now=T0)       # landed beside the turn
    sig = M.TurnSignals(tool_calls=5, failures=3, tasks_done=1)
    assert sm.note_owner_turn(sig, now=T0, shade_heard=S.PROUD) is not None
    rows = [json.loads(ln) for ln in (sm.shade.root / S.SHADES_LOG).read_text().splitlines()]
    assert [r["shade"] for r in rows].count(S.PROUD) == 1
    assert sm.shade.current(now=T0)["shade"] != S.PROUD
    other = SelfModel(root=tmp_path / "o")
    other.shade.set(S.CHASTENED, "the owner corrected one of my replies", now=T0)
    other.note_owner_turn(sig, now=T0, shade_heard="")
    assert S.PROUD not in (other.shade.root / S.SHADES_LOG).read_text()       # not heard: no row invented
    assert S.ShadeStore(tmp_path / "j").journal("smug") is False


# ── the tone line ───────────────────────────────────────────────────────────

def test_a_mood_with_a_manner_gets_a_level_sentence_for_each():
    line = M.tone_line("content", 1, "formal", 3)
    assert "Speak in that mood and that manner: both must be audible" in line
    assert "The mood, at 1 it is a faint tint: word choice only" in line
    assert "The manner, at 3 it is strong throughout." in line
    again = M.tone_line("content", 2, "formal", 3, remarked=True)
    assert "The manner, at 3 it is strong throughout; it already showed" in again
    alone = M.tone_line("content", 1)
    assert "The mood, at" not in alone and "manner, at" not in alone and "Speak in that mood: it must" in alone
    assert "nor does text written for someone else to use" in alone


# ── journal rows carry the pair of their own date ───────────────────────────

def test_a_decay_row_carries_the_pair_of_the_moment_it_is_dated(tmp_path):
    sm = SelfModel(root=tmp_path)
    st = sm.state
    st.nudge(0.5, 0.0, "praise", M.KIND_PRAISE, now=T0)
    st.settle(now=T0 + dt.timedelta(hours=30))                          # read long after it wore off
    row = st.mood_history(limit=5)[-1]
    assert row["kind"] == M.KIND_DECAY
    assert row["p"] == pytest.approx(M.INTENSITY_THRESHOLDS[0] - M.INTENSITY_MARGIN, abs=2e-3)   # as dated
    assert st.state.mood.p == pytest.approx(M.decay(0.5, 30 * 3600), abs=1e-3)                   # as stored


# ── wiring ──────────────────────────────────────────────────────────────────

def test_the_prior_pair_is_found_behind_the_loops_hint_row():
    """The world it fails in: with the hint row last, the user's own message was the "prior request"."""
    history = [{"role": "user", "content": "build Bruno's feeding chart"},
               {"role": "assistant", "content": "Done - the chart is at chart.html."},
               {"role": "user", "content": "no, the chart is empty, it does not work"}]
    hint = {"role": "user", "content": "SYSTEM HINT (repro-first): The message above reports …"}
    want = ("build Bruno's feeding chart", "Done - the chart is at chart.html.")
    assert A.correction_prior_pair(history) == want
    assert A.correction_prior_pair(history + [hint]) == want
    assert A.correction_prior_pair(history + [hint, dict(hint)]) == want
    assert A.correction_prior_pair([]) == ("", "") and A.correction_prior_pair([hint]) == ("", "")
    parts = [{"role": "user", "content": [{"type": "text", "text": "what is"}, {"type": "image_url"},
                                         {"type": "text", "text": "this?"}]},
             {"role": "assistant", "content": "A beagle."}, {"role": "user", "content": "no"}]
    assert A.correction_prior_pair(parts) == ("what is this?", "A beagle.")


def test_the_shade_block_notes_what_it_took_from_the_store_and_not_its_own_pride(tmp_path):
    from tests.test_4uw_mood_fixes import _ctx, _home
    home = _home(tmp_path)
    sm = SelfModel(root=home / "system" / "selfhood")
    ctx = _ctx(home, sm)
    sm.shade.set(S.CHASTENED, "the owner corrected one of my replies")
    with _req("web-4xn-s1"):
        assert A._mood_shade_block(ctx) == S.line(S.CHASTENED)
    assert A._MOOD_SHADE_TAKEN.get("web-4xn-s1") == (S.CHASTENED, sm.shade.taken_at())
    # the request is cut before it answers: the shade is the next request's
    assert A.mood_shade_hand_back(ctx, "web-4xn-s1", cut=True) is True
    with _req("web-4xn-s2"):
        assert A._mood_shade_block(ctx) == S.line(S.CHASTENED)
    assert A.mood_shade_hand_back(ctx, "web-4xn-s2", cut=False) is False
    with _req("web-4xn-s3"):
        A.mood_note_task_result("web-4xn-s3", "manage_projects", json.dumps({"closed": ["t1"]}))
        assert A._mood_shade_block(ctx) == S.line(S.PROUD)              # its own pride: never in the store
    assert "web-4xn-s3" not in A._MOOD_SHADE_TAKEN


def test_a_cut_request_hands_the_shade_back_through_the_real_abort_record(tmp_path):
    """Through `_record_aborted_turn`, the one caller that records a cut (review r1: the first cut of this fix
    looked for an EMPTY final text, and that recorder always writes its marker note — it could never fire)."""
    agent = _agent(tmp_path)
    sm = agent.context.self_model
    for rid, partial, back in (("web-4xn-cut", "", True), ("web-4xn-cut-ws", "  \n", True),
                               ("web-4xn-cut-said", "half an answer", False)):
        sm.shade.set(S.CHASTENED, "the owner corrected one of my replies")
        assert sm.shade.take() == S.CHASTENED
        with A._MOOD_MEMO_LOCK:
            A._MOOD_SHADE_TAKEN[rid] = (S.CHASTENED, sm.shade.taken_at())
        with _req(rid):
            agent._record_aborted_turn(req_id=rid, reason="the client went away", messages=_turn([("execute", OK)]),
                                       user_request=ASK, model="m", partial=partial)
        assert (sm.shade.take() == S.CHASTENED) is back, rid
        assert rid not in A._MOOD_SHADE_TAKEN
    # a request that finished keeps what it heard
    sm.shade.set(S.CHASTENED, "the owner corrected one of my replies")
    assert sm.shade.take() == S.CHASTENED
    with A._MOOD_MEMO_LOCK:
        A._MOOD_SHADE_TAKEN["web-4xn-done"] = (S.CHASTENED, sm.shade.taken_at())
    with _req("web-4xn-done"):
        _record(agent, _turn([("execute", OK)]), rid="web-4xn-done")
    assert sm.shade.take() == "" and "web-4xn-done" not in A._MOOD_SHADE_TAKEN


async def test_the_judge_is_shown_the_request_that_carried_a_picture(tmp_path):
    from tests.test_4vt_correction_judge import _Client, _agent as _judge_agent
    client = _Client('{"correct": true}')
    agent = _judge_agent(tmp_path, client)
    msgs = [{"role": "user", "content": "how old is Bruno?"}, {"role": "assistant", "content": "Bruno is seven."},
            {"role": "user", "content": [{"type": "text", "text": "what breed is the dog in this photo?"},
                                         {"type": "image_url", "image_url": {"url": "data:,"}}]},
            {"role": "assistant", "content": "A beagle."},
            {"role": "user", "content": "no, that's wrong - look at the ears"}]
    assert await agent._adjudicate_correction(msgs, msgs[-1]["content"]) is True
    shown = json.dumps(client.calls[0][0])
    assert "what breed is the dog in this photo?" in shown and "how old is Bruno?" not in shown


def test_a_cut_request_that_heard_its_own_pride_leaves_it_for_the_next_reply(tmp_path):
    """Review r2: the pride of a task the request closed is not in the store when it is heard — but the turn's
    record then stored it AS HEARD, though the request was cut before any reply."""
    from tests.test_4uw_mood_fixes import _ctx, _home
    home = _home(tmp_path)
    agent = _agent(home / "x")
    sm = SelfModel(root=home / "system" / "selfhood")
    agent.context.self_model = sm
    ctx = _ctx(home, sm)
    done = _turn([("manage_projects", ToolOutcome.ok(json.dumps({"closed": ["t1"]})), {"action": "task_update"})])
    for rid, partial, next_hears in (("web-4xn-pc", "", S.line(S.PROUD)), ("web-4xn-pa", "Built it.", "")):
        with _req(rid):
            A.mood_note_task_result(rid, "manage_projects", json.dumps({"closed": ["t1"]}))
            assert A._mood_shade_block(ctx) == S.line(S.PROUD)
            agent._record_aborted_turn(req_id=rid, reason="the client went away", messages=done,
                                       user_request=ASK, model="m", partial=partial)
        with _req(rid + "-next"):
            assert A._mood_shade_block(ctx) == next_hears, rid
        sm.shade.take()


def test_the_hand_back_does_not_wait_for_a_request_context(tmp_path):
    """The shutdown stamp records a cut turn outside any request's context (nothing there may move the mood)."""
    agent = _agent(tmp_path)
    sm = agent.context.self_model
    sm.shade.set(S.CHASTENED, "the owner corrected one of my replies")
    assert sm.shade.take() == S.CHASTENED
    with A._MOOD_MEMO_LOCK:
        A._MOOD_SHADE_TAKEN["web-4xn-down"] = (S.CHASTENED, sm.shade.taken_at())
    with _req("", role="member"):
        assert not A.mood_moves_on_this_request(agent.context)
        agent._record_aborted_turn(req_id="web-4xn-down", reason="the agent is shutting down",
                                   messages=_turn([("execute", OK)]), user_request=ASK, model="m", partial="")
    assert sm.shade.take() == S.CHASTENED


def test_a_tone_block_that_raises_says_so(tmp_path, monkeypatch, caplog):
    from tests.test_4uw_mood_fixes import _ctx, _home
    home = _home(tmp_path)
    sm = SelfModel(root=home / "system" / "selfhood")
    sm.note_owner_reaction(M.KIND_THUMB_UP, reply_id="r1")
    ctx = _ctx(home, sm)
    with _req("web-4xn-t1"):
        assert A._mood_tone_block(ctx).startswith("YOUR MOOD RIGHT NOW")
        monkeypatch.setattr(A, "_mood_conversation", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        with caplog.at_level("WARNING"):
            assert A._mood_tone_block(ctx) == ""
    assert any("mood tone block failed" in r.getMessage() and "RuntimeError" in r.getMessage()
               for r in caplog.records)
