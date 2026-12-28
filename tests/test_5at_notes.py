"""§5AT, slice `notes`: the project scratchpad, the owner's rules kept at create, the workspace load's
scratchpad / jobs handling, and three report findings.

The scratchpad invariant (stated in `tools.projects._hydrate_scratchpad`), checked mechanically below against a
dict per scope: a project's notes are the ones the pad holds under its tag (shown or hidden) while the project
is resident in the pad, and its latest stored snapshot otherwise; a project stops being resident only when a
snapshot of exactly those notes was stored; a write in one scope never removes a note of another.
"""
import asyncio
import io
import json
import os
import random
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ghost_agent.core import request_scope as RS
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.memory.scratchpad import Scratchpad
from ghost_agent.tools import projects as P
from ghost_agent.tools.memory import tool_scratchpad


# ------------------------------------------------------------------ a small world

class World:
    """One project store, one scratchpad file, and the model the pad is checked against: a dict per scope."""

    def __init__(self, tmp_path, max_entries=50, projects=("Kos trip", "Invoices of Markos", "Thesis of Elena")):
        self.dir = Path(tmp_path)
        self.max_entries = max_entries
        self.store = ProjectStore(self.dir / "mem", self.dir / "sandbox")
        self.pids = [self.store.create_project(t) for t in projects]
        self.model = {None: {}, **{p: {} for p in self.pids}}
        self.cur = None
        self._real_log = self.store.log_event
        self.boot()

    def boot(self):
        """The process starts: a new pad object over the same file, a context that knows no project yet."""
        self.sp = Scratchpad(max_entries=self.max_entries, persist_path=self.dir / "mem" / "scratchpad.db")
        self.ctx = SimpleNamespace(scratchpad=self.sp, project_store=self.store, current_project_id=None,
                                   job_registry=None, workspace_model=None, activity_log=None,
                                   conversation_key=None)

    def snapshots_fail(self, fail: bool):
        def boom(*a, **k):
            if a[2] == "scratchpad_snapshot":
                raise RuntimeError("database is locked")
            return self._real_log(*a, **k)
        self.store.log_event = boom if fail else self._real_log

    def go(self, scope, by_request=False):
        """The pad moves to ``scope``: a switch / leave inside a request, or the start of a request of the
        conversation whose focus is ``scope``."""
        if by_request:
            conv = f"conv-{scope or 'free'}"
            if scope:
                self.store.set_focus(conv, scope)
            sc = RS.RequestScope(conversation_key=conv, origin=RS.ORIGIN_OWNER, persist=True, context=self.ctx)
            tok = RS.install(sc)
            try:
                assert P.begin_request_focus(self.ctx) == scope
            finally:
                RS.reset(tok)
        else:
            P._set_current(self.ctx, scope)
        self.cur = scope

    def set(self, key, value):
        out = str(self.sp.set(key, value))
        if not out.startswith("Error"):
            self.model[self.cur][key] = value                    # the scope the owner is in, never another one
        return out

    def delete(self, key):
        for scope in (self.cur, None):
            if key in self.model[scope]:
                assert self.sp.delete(key) is True, (key, scope)
                del self.model[scope][key]
                return True
        return False

    def a_day_passes(self):
        """25 hours: free-chat notes are past their lifetime, a project's notes have none."""
        for k in list(self.sp._timestamps):
            self.sp._timestamps[k] -= 90000
        for pk, (v, at) in list(self.sp._parked.items()):
            self.sp._parked[pk] = (v, at - 90000)
        self.model[None].clear()

    # -- what the system holds

    def held(self, scope):
        """The notes of ``scope`` in the pad, shown or hidden."""
        self.sp.list_all()                                       # a listing drops what is past its lifetime
        out = {k: self.sp._data[k] for k in self.sp.keys_in_namespace(scope)}
        hidden = self.sp.parked_in_namespace(scope)
        assert not set(out) & set(hidden), (scope, set(out) & set(hidden))
        out.update(hidden)
        return out

    def stored(self, pid):
        ev = self.store.list_events(pid, limit=1, event_type="scratchpad_snapshot")
        return dict((ev[0].get("payload") or {}).get("keys") or {}) if ev else {}

    def truth(self, scope):
        if scope is None or scope == self.cur or scope in self.sp.loaded_namespaces():
            return self.held(scope)
        assert self.held(scope) == {}, f"{scope} is not resident and the pad still holds its notes"
        return self.stored(scope)

    def check(self, where="", view=True):
        for scope in self.model:
            assert self.truth(scope) == self.model[scope], (
                f"{where}: notes of {scope or 'free chat'} are {self.truth(scope)}, the model says "
                f"{self.model[scope]} (pad on {self.cur or 'free chat'})")
        if view:
            # the one value a reader sees under a key: the active scope's note, else the free-chat note
            for k in set(self.model[self.cur]) | set(self.model[None]):
                want = self.model[self.cur].get(k, self.model[None].get(k))
                assert self.sp.get(k, renew=False) == want, (where, k, self.sp.get(k, renew=False), want)


KEYS = ["plan", "todo", "status", "next_step", "budget", "contact"]


def _random_walk(tmp_path, seed, steps, max_entries, view):
    rnd = random.Random(seed)
    w = World(tmp_path, max_entries=max_entries)
    scopes = [None] + w.pids
    trail = []
    for i in range(steps):
        r = rnd.random()
        if r < 0.40:
            k, v = rnd.choice(KEYS), f"v{i}"
            trail.append(f"set {k}={v} in {w.cur}")
            w.set(k, v)
        elif r < 0.55:
            k = rnd.choice(KEYS)
            trail.append(f"delete {k} in {w.cur}")
            w.delete(k)
        elif r < 0.85:
            fail = rnd.random() < 0.3
            to, by_request = rnd.choice(scopes), rnd.random() < 0.5
            trail.append(f"go {to} by_request={by_request} snapshot_fails={fail}")
            w.snapshots_fail(fail)
            w.go(to, by_request)
            w.snapshots_fail(False)
        elif r < 0.95:
            fail = rnd.random() < 0.3
            to, by_request = rnd.choice(scopes), rnd.random() < 0.5
            trail.append(f"RESTART then go {to} by_request={by_request} snapshot_fails={fail}")
            w.boot()
            w.snapshots_fail(fail)
            w.go(to, by_request)
            w.snapshots_fail(False)
        else:
            trail.append("a day passes")
            w.a_day_passes()
        w.check(where=f"seed {seed} step {i}: " + " | ".join(trail[-8:]), view=view)
    return w


@pytest.mark.parametrize("seed", range(12))
def test_the_notes_of_every_scope_follow_the_model(tmp_path, seed):
    """World where it fails: any state in which the pad and a project's stored snapshot disagree and the wrong
    one is believed — an older snapshot loaded over newer notes after a restart (D-M1), notes cleared when their
    snapshot could not be stored (D-M2), a project note written over the free-chat note of the same key (D-M3),
    a project note that expired after a day (delta m3). 260 random steps a seed: set / delete / switch / leave /
    restart / a snapshot write that fails / a day passing, after each of which every scope must hold exactly
    what a dict per scope holds, and every key must read as the active scope's note, else the free-chat one."""
    _random_walk(tmp_path, seed, steps=260, max_entries=50, view=True)


@pytest.mark.parametrize("seed", range(100, 108))
def test_the_notes_follow_the_model_in_a_pad_that_is_too_small(tmp_path, seed):
    """World where it fails: a pad of four notes — project notes that do not fit are hidden, not shown; a
    snapshot that records only the shown ones, a restart that forgets the hidden ones (they were a dict in
    memory) or a rewritten-then-deleted note that returns from the hidden copy (delta m1) loses or revives
    notes. Same walk; the per-key view is not asserted (what is shown depends on room)."""
    _random_walk(tmp_path, seed, steps=260, max_entries=4, view=False)


def test_the_walk_reaches_the_states_it_is_for(tmp_path):
    """World where it fails: the walk never leaves a project with a failed snapshot, never hides a note, never
    restarts inside a project — the model test would pass on any code."""
    seen = set()
    for seed in range(4):
        rnd_dir = tmp_path / str(seed)
        rnd_dir.mkdir()
        w = World(rnd_dir, max_entries=4)
        rnd = random.Random(seed)
        for i in range(200):
            r = rnd.random()
            if r < 0.5:
                w.set(rnd.choice(KEYS), f"v{i}")
            elif r < 0.8:
                fail = rnd.random() < 0.4
                w.snapshots_fail(fail)
                w.go(rnd.choice([None] + w.pids), rnd.random() < 0.5)
                w.snapshots_fail(False)
                if fail and len(w.sp.loaded_namespaces() - {w.cur}) > 0:
                    seen.add("kept after a failed snapshot")
            else:
                if w.cur:
                    seen.add("restart inside a project")
                w.boot()
                w.go(rnd.choice([None] + w.pids), True)
            if w.sp._parked:
                seen.add("hidden notes")
            if any(n for (n, _k) in w.sp._parked):
                seen.add("hidden project notes")
            if any(not n for (n, _k) in w.sp._parked):
                seen.add("hidden free-chat notes")
    assert seen == {"kept after a failed snapshot", "restart inside a project", "hidden notes",
                    "hidden project notes", "hidden free-chat notes"}


# ------------------------------------------------------------------ the findings, each by name

def test_dm1_after_a_restart_the_same_conversation_keeps_its_newer_notes(tmp_path):
    """World where it fails (the reader's sp3.py): the project was left once (snapshot: "phase 1"), re-entered,
    its note rewritten to "phase 2" and a second one added; the process restarts; the pad did not know it was on
    the project, loaded the old snapshot over the pad and "phase 2" became "phase 1" again."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a, True)
    w.set("status", "phase 1: quotes requested")
    w.go(b, True)
    w.go(a, True)
    w.set("status", "phase 2: Markos chosen, deposit paid")
    w.set("next_step", "call Elena on Monday")
    assert w.stored(a) == {"status": "phase 1: quotes requested"}
    w.boot()
    assert w.sp.is_loaded(a)                                    # the pad knows it holds the project's notes whole
    w.go(a, True)
    assert w.sp.get("status") == "phase 2: Markos chosen, deposit paid" and w.sp.get("next_step")
    w.check()


def test_dm1_after_a_restart_another_projects_request_does_not_delete_the_notes(tmp_path):
    """World where it fails (sp.py part 3): after the restart the FIRST request is in another project's
    conversation — the pad's notes of project A (newer than A's snapshot) were cleared with no snapshot taken,
    and A came back with the old ones."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a)
    w.set("old", "from the first visit")
    w.go(b)
    w.go(a)
    w.set("next_step", "ask Markos for the keys")
    w.delete("old")
    w.boot()
    w.go(b, True)
    assert w.stored(a) == {"next_step": "ask Markos for the keys"}
    w.go(a, True)
    assert w.held(a) == {"next_step": "ask Markos for the keys"}
    w.check()


def test_dm1_a_pad_file_written_before_the_fix_is_believed(tmp_path):
    """World where it fails: the first start after this change — the file holds project A's latest notes and no
    record of where the pad was; they must not be replaced by A's older snapshot, nor cleared unsaved."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a)
    w.set("status", "old")
    w.go(b)
    w.go(a)
    w.set("status", "new")
    import sqlite3
    c = sqlite3.connect(w.dir / "mem" / "scratchpad.db")
    c.execute("DROP TABLE scratchpad_state")
    c.execute("DROP TABLE scratchpad_parked")
    c.commit()
    c.close()
    w.boot()
    w.cur = None                                                 # the old file says nothing: free chat
    # §5AT r2: nothing says the rows are whole — they are read OVER the stored snapshot, never cleared unsaved
    assert w.sp.active_namespace is None and w.sp.loaded_namespaces() == set()
    w.go(a, True)
    assert w.sp.get("status") == "new"
    w.check()
    w.boot()
    w.go(b, True)
    assert w.stored(a) == {"status": "new"}


@pytest.mark.parametrize("by_request", [False, True])
def test_dm2_a_snapshot_that_cannot_be_stored_keeps_the_notes(tmp_path, by_request):
    """World where it fails (sp.py part 4, sp3.py last part): project → project while the snapshot write fails:
    the outgoing project's notes were deleted from the pad and existed nowhere."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a, by_request)
    w.set("only_here", "not yet stored")
    w.snapshots_fail(True)
    w.go(b, by_request)
    w.snapshots_fail(False)
    assert w.stored(a) == {} and a in w.sp.loaded_namespaces()
    assert w.held(a) == {"only_here": "not yet stored"}
    w.check()
    w.go(None, by_request)                                       # the next clear stores it and lets it go
    assert w.stored(a) == {"only_here": "not yet stored"} and a not in w.sp.loaded_namespaces()
    assert w.held(a) == {}
    w.go(a, by_request)
    assert w.sp.get("only_here") == "not yet stored"


def test_dm2_an_emptied_project_whose_emptiness_was_not_recorded_stays_empty(tmp_path):
    """World where it fails: the owner deletes a project's last note; the write that records the emptiness
    fails; it counted as saved, and the next visit loaded the deleted note back from the older snapshot."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a)
    w.set("plan", "ferry on the 3rd")
    w.go(b)
    w.go(a)
    w.delete("plan")
    w.snapshots_fail(True)
    w.go(b)
    w.snapshots_fail(False)
    w.go(a)
    assert w.sp.get("plan") is None
    w.check()


def test_dm3_a_free_chat_note_and_a_project_note_of_one_key_both_survive(tmp_path):
    """World where it fails (sp.py part 1): `plan` in a project, `plan` in free chat; entering the project put
    the project's over the free-chat one (same key, retagged), leaving cleared it — the free-chat note was
    gone."""
    w = World(tmp_path)
    a = w.pids[0]
    w.go(a)
    w.set("plan", "project plan: ferry on the 3rd")
    w.go(None)
    w.set("plan", "FREE CHAT: call Elena about the invoice")
    w.go(a)
    assert w.sp.get("plan") == "project plan: ferry on the 3rd" and w.sp.namespace_of("plan") == a
    assert w.sp.list_all() == "plan: project plan: ferry on the 3rd"     # one key, one value shown
    w.boot()                                                     # the hidden note is on disk, not in memory
    w.go(None, True)
    assert w.sp.get("plan") == "FREE CHAT: call Elena about the invoice" and w.sp.namespace_of("plan") is None
    w.go(a)
    assert w.sp.get("plan") == "project plan: ferry on the 3rd"
    w.check()


def test_dm3_a_note_written_in_a_project_does_not_replace_the_free_chat_note(tmp_path):
    """World where it fails: the other order — the free-chat `todo` exists, the project writes `todo`: the
    write retagged the entry, and leaving the project cleared it."""
    w = World(tmp_path)
    a = w.pids[0]
    w.set("todo", "buy stamps")
    w.go(a)
    assert w.sp.get("todo") == "buy stamps"                      # free-chat notes are readable in a project

    def tool_set(value):
        out = asyncio.run(tool_scratchpad(action="set", scratchpad=w.sp, key="todo", value=value))
        assert out == f"Stored: todo = {value} (this project's note; free chat has its own 'todo', unchanged)"
        w.model[a]["todo"] = value
    tool_set("order tiles")
    w.check()
    assert w.delete("todo") and w.sp.get("todo") == "buy stamps"  # the project's note goes, the other shows
    tool_set("order tiles")
    w.go(None)
    assert w.sp.get("todo") == "buy stamps"
    w.check()


def test_dm3_a_job_result_still_replaces_under_its_bare_key(tmp_path):
    """World where it fails: the hidden-note rule taken too far — a key the runtime owns (a turn checkpoint, a
    `__sentinel__`, a `proj::` key) starts keeping an old copy per scope, and readers that address it by its
    bare key get a stale one back after a delete."""
    sp = Scratchpad(persist_path=tmp_path / "s.db")
    for key in ("__current__", "_checkpoint_t15", "proj::x::k", "_session_abc"):
        sp.set(key, "one", namespace="aaaaaaaaaaaa")
        sp.set(key, "two", namespace=None)
        assert sp.get(key) == "two" and sp._parked == {}
        sp.delete(key)
        assert sp.get(key) is None


def test_m1_a_note_that_did_not_fit_does_not_return_after_it_was_rewritten_and_deleted(tmp_path):
    """World where it fails (sp.py part 2): the pad was full when the project was entered; the owner made room,
    wrote the note again and deleted it; the old value was still on the "could not load" list and the next
    snapshot stored it, so the deleted note returned at the next visit."""
    w = World(tmp_path, max_entries=3)
    a = w.pids[0]
    w.go(a)
    w.set("a1", "old-1")
    w.set("a2", "old-2")
    w.go(None)
    for i in range(3):
        w.set(f"g{i}", f"free {i}")
    w.go(a)
    assert set(w.sp.parked_in_namespace(a)) == {"a1", "a2"}
    w.delete("g0")
    w.delete("g1")
    assert w.set("a1", "NEW-1").startswith("Stored")
    assert w.delete("a1")
    w.go(None)
    assert w.stored(a) == {"a2": "old-2"}
    w.go(a)
    assert w.sp.get("a1") is None and w.sp.get("a2") == "old-2"
    w.check(view=False)


def test_m1_a_note_that_did_not_fit_can_be_deleted_by_name_and_survives_a_restart(tmp_path):
    """World where it fails: the notes that did not fit lived in a dict in memory — a restart inside the project
    forgot them and the next snapshot recorded the partial pad."""
    w = World(tmp_path, max_entries=2)
    a = w.pids[0]
    w.go(a)
    w.set("a1", "one")
    w.set("a2", "two")
    w.go(None)
    w.set("g0", "x")
    w.set("g1", "y")
    w.go(a)
    w.boot()
    w.go(a, True)
    assert w.held(a) == {"a1": "one", "a2": "two"}
    assert w.delete("a1")                                        # not shown, still the project's: deleted by name
    w.go(None, True)
    assert w.stored(a) == {"a2": "two"}


def test_m2_room_made_is_used_without_leaving_the_project(tmp_path):
    """World where it fails (sp2.py): the owner was told "delete notes you no longer need, then switch to the
    project again" — a switch to the project the conversation is in loaded nothing."""
    said = []
    w = World(tmp_path, max_entries=3)
    w.ctx.activity_log = SimpleNamespace(record=lambda phase, text, **kw: said.append(text) or True)
    a = w.pids[0]
    w.go(a)
    w.set("a1", "v1")
    w.set("a2", "v2")
    w.go(None)
    for i in range(3):
        w.set(f"g{i}", "x")
    w.go(a)
    assert w.sp.get("a1") is None and len(said) == 1 and "a1" in said[0] and "a2" in said[0]
    assert "switch to the project again" not in said[0]          # the advice that did not work is not given
    w.delete("g0")
    w.delete("g1")
    w.go(a)                                                      # the switch the old advice named
    assert (w.sp.get("a1"), w.sp.get("a2")) == ("v1", "v2")
    assert P._unloaded_notes(w.sp).get(a) is None and len(said) == 1


def test_m2_room_made_is_used_at_the_next_request_too(tmp_path):
    """World where it fails: no switch at all — the next request of the same conversation starts, and the notes
    that did not fit are still out."""
    w = World(tmp_path, max_entries=3)
    a = w.pids[0]
    w.go(a, True)
    w.set("a1", "v1")
    w.go(None, True)
    for i in range(3):
        w.set(f"g{i}", "x")
    w.go(a, True)
    assert w.sp.get("a1") is None
    w.delete("g0")
    w.go(a, True)
    assert w.sp.get("a1") == "v1"


def test_m3_a_project_note_has_no_lifetime(tmp_path):
    """World where it fails (sp.py part 5): the conversation stays in the project for 25 hours; the listing
    dropped the note, and leaving recorded an empty snapshot over it."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a)
    w.set("n", "note of A")
    w.go(None)
    w.set("g", "a free-chat note")
    w.go(a)
    w.a_day_passes()
    assert "n: note of A" in w.sp.list_all() and "a free-chat note" not in w.sp.list_all()
    assert w.sp.get("n") == "note of A" and w.sp.get("g") is None        # free chat keeps its lifetime
    w.go(b)
    assert w.stored(a) == {"n": "note of A"}


def test_m3_a_project_note_is_not_purged_when_the_file_is_opened(tmp_path):
    """World where it fails: the purge at load (`accessed_at < cutoff`) — two days off, and the project the pad
    was on starts with no notes."""
    import sqlite3
    w = World(tmp_path)
    a = w.pids[0]
    w.go(a)
    w.set("n", "note of A")
    w.sp.set("g", "free", namespace=None)
    w.sp.set("_session_count", "runtime", namespace=a)
    c = sqlite3.connect(w.dir / "mem" / "scratchpad.db")
    c.execute("UPDATE scratchpad SET accessed_at = accessed_at - 200000")
    c.commit()
    c.close()
    w.boot()
    assert w.sp.keys() == ["n"]                                  # the free-chat note and the runtime's key aged out


# ------------------------------------------------------------------ D-M4: the owner's rules at create

_K = P._rule_already_kept

# (the clause extracted from the owner's message, a rule already kept) — the clause must be STORED
MUST_KEEP = [
    ("Never commit to the release branch directly", "Never commit to the main branch directly"),
    ("Do not store more than 5 orders per customer record", "Do not store more than 50 orders per customer record"),
    ("the admin panel must never be reachable from the public network",
     "the admin panel must always be reachable from the public network"),
    ("the admin panel must be reachable from the public network",
     "the admin panel must never be reachable from the public network"),
    ("never delete backups", "always delete old backups"),
    ("retry at most 3 times before giving up on the upload", "retry at most 30 times before giving up on the upload"),
    ("keep the response time under 1.5 seconds on the search page",
     "keep the response time under 5.1 seconds on the search page"),
    ("do not send mail to customers on weekends", "send mail to customers on weekends"),
    ("don't log the password of the user anywhere", "log the password of the user anywhere"),
    ("never write to the production database from tests", "never write to the staging database from tests"),
    ("the export must use UTF-8 and semicolons", "the export must use UTF-16 and semicolons"),
    ("no dependencies outside the standard library for the parser",
     "no dependencies outside the standard library for the renderer"),
    ("never use react", "never use jquery"),
    ("Blocks: the selected block on the hotbar (never inside the player)",
     "Placed block goes on the targeted face and never inside the player."),
    ("deploy only with Markos present", "deploy only without Markos present"),
    ("cannot be changed after signing", "can be changed after signing"),
]
# the same rule, letter for letter up to case, whitespace and the punctuation at its end: NOT stored a second time
MUST_DROP = [
    ("Never commit to the main branch directly", "never commit to the main branch directly"),
    ("never  commit to the main   branch directly.", "Never commit to the main branch directly"),
    ("NEVER USE JQUERY", "never use jquery"),
    ("never use jquery!", "Never use jQuery."),
    ("Keep it under 1.5 seconds", "keep it\n under 1.5 seconds ;"),
    ("   ", "never use jquery"),
]
# §5AT r2 (decided): these say nothing the kept rule does not, and are stored beside it all the same — no rule on
# words told them from a real difference (round 1's dropped 21 of 46 differing pairs)
STORED_TWICE = [
    ("never floating or overlapping each other",
     "Trees scattered on grass with minimum spacing, never floating or overlapping each other"),
    ("the selected block on the targeted face (never inside the player)",
     "Right click places the selected block on the targeted face, never inside the player"),
    ("Trees: never floating or overlapping each other", "Trees never floating and never overlapping each other."),
    ("never use more than 4 chunks", "Never use more than 4 chunks in the world."),
    ("do not store more than 5 orders", "Do not store more than 5 orders per customer record"),
    ("don't log passwords", "do not log the password"),
    ("no test may write to the production database", "No tests may write to the production database."),
    ("keep it under 1.5 seconds", "Keep it under 1.5 seconds on the search page"),
    ("never use the tabs", "never use tabs"),
]
# the reader's pairs that round 1 dropped: the same words in another order, a condition the kept rule adds
MUST_KEEP += [
    ("Run the tests before the deploy", "Run the deploy before the tests"),
    ("Tabs for Makefiles, spaces for Python", "Spaces for Makefiles, tabs for Python"),
    ("Never deploy on Monday, deploy on Friday", "Never deploy on Friday, deploy on Monday"),
    ("Copy from staging to production", "Copy from production to staging"),
    ("At most 5 retries and at least 2 workers", "At most 2 retries and at least 5 workers"),
    ("Budget 1,500 euros", "Budget 1.500 euros"),
    ("Never delete files", "Never delete files in the release folder"),
    ("No network calls", "No network calls in tests"),
    ("Back up the database", "Back up the database when the disk is under 80%"),
]


@pytest.mark.parametrize("clause, kept", MUST_KEEP + STORED_TWICE)
def test_dm4_a_rule_that_differs_is_kept(clause, kept):
    """World where it fails: "at most one meaning word in five missing" called these copies — the owner's rule
    for the release branch, the limit of 5, the "never" were not stored with the project."""
    assert not _K(clause, [kept]), (clause, kept)
    assert not _K(clause, ["Use two spaces for indentation", kept])


@pytest.mark.parametrize("clause, kept", MUST_DROP)
def test_dm4_a_copy_is_still_not_stored_twice(clause, kept):
    """World where it fails: the comparison as plain `==` — the owner's rule, repeated by the model with a capital
    or a full stop, is replayed twice into every task turn (§4XO)."""
    assert _K(clause, ["Use two spaces for indentation", kept]), (clause, kept)


def test_dm4_the_owners_message_keeps_each_of_its_rules():
    """World where it fails (the reader's rules.py): three rules in one message, two stored."""
    from ghost_agent.utils.constraints import extract_constraints
    msg = ("Build the shop page for Elena.\n"
           "Never commit to the main branch directly.\n"
           "Never commit to the release branch directly.\n"
           "Do not store more than 5 orders per customer record.\n")
    kept = ["Do not store more than 50 orders per customer record"]          # the model's own, wrong, version
    for clause in extract_constraints(msg):
        if not _K(clause, kept):
            kept.append(clause)
    assert len(kept) == 4 and any("release" in k for k in kept) and any(" 5 " in k for k in kept)


# ------------------------------------------------------------------ the workspace load

def _load_app(tmp_path, sandbox_manager=None):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import ghost_agent.api.routes as R
    from ghost_agent.api.callers import CallerGate
    base = Path(tmp_path).resolve()
    sb = base / "sandbox"
    sb.mkdir()
    store = ProjectStore(base / "mem", sandbox_root=sb)
    sp = Scratchpad(persist_path=base / "mem" / "scratchpad.db")
    app = FastAPI()
    app.add_middleware(CallerGate)
    app.include_router(R.router)
    agent, ctx = MagicMock(), MagicMock()
    ctx.args.api_key = "k"
    ctx.sandbox_dir, ctx.project_store, ctx.scratchpad, ctx.sandbox_manager = sb, store, sp, sandbox_manager
    agent.context = ctx
    agent.agent_semaphore = asyncio.Semaphore(1)
    app.state.agent, app.state.context, app.state.args = agent, ctx, ctx.args
    return TestClient(app, raise_server_exceptions=False), sb, store, sp


def _archive(scratchpad=None, files=(("sandbox/hello.txt", "from the archive"),)):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("session.json", json.dumps({"chat_history": [{"role": "user", "content": "hi"}],
                                               "scratchpad": scratchpad or {}}))
        for name, text in files:
            z.writestr(name, text)
    return {"file": ("ws.zip", buf.getvalue(), "application/zip")}


def test_sweep_m3_a_load_keeps_the_notes_of_the_projects_it_keeps_and_says_what_it_cleared(tmp_path, monkeypatch):
    """World where it fails (the reader's h4.py): the load keeps `projects/` and answered "success" after one
    `scratchpad.clear()` — the notes of every project, shown or hidden, were gone, and nothing said so."""
    import ghost_agent.api.routes as R
    monkeypatch.setattr(R, "_turns_in_flight", lambda a: 0)
    c, sb, store, sp = _load_app(tmp_path)
    pid = store.create_project("Kos tides")
    sp.set("design_decision", "use tide API v2 (the owner said so)", namespace=pid)
    sp.park("hidden_one", "did not fit", pid)
    sp.set("gone_note", "a project that was deleted", namespace="0123456789ab")
    sp.set("free_note", "old free-chat note", namespace=None)
    sp.set("_checkpoint_t15", "runtime", namespace="req:1")
    sp.park("old_hidden_free", "a free-chat note out of view", None)
    sp.park("old_hidden_gone", "a deleted project's note out of view", "0123456789ab")
    r = c.post("/api/workspace/load", headers={"X-Ghost-Key": "k"}, files=_archive({
        "free_note": {"value": "free-chat note of the archive", "namespace": None},
        "design_decision": {"value": "the archive's older decision", "namespace": pid},
        "extra": {"value": "a note of the project only the archive has", "namespace": pid},
        "legacy": "a flat value"}))
    j = r.json()
    assert r.status_code == 200 and j["status"] == "success", j
    assert sp.get("design_decision") == "use tide API v2 (the owner said so)"
    assert sp.parked_in_namespace(pid) == {"hidden_one": "did not fit"}
    assert sp.export_hidden() == [{"key": "hidden_one", "value": "did not fit", "namespace": pid}]
    # §5AT r2 (R2-N2): the project has notes of its own, so NONE of the archive's are loaded for it, and it is named
    assert sp.get("extra") is None
    assert sp.get("free_note") == "free-chat note of the archive" and sp.get("legacy") == "a flat value"
    assert sp.get("gone_note") is None and sp.get("_checkpoint_t15") is None
    assert j["scratchpad"] == {
        "cleared": 5, "kept": 2, "kept_projects": [pid], "restored": 2, "given": 2, "project_notes_restored": 0,
        "skipped_projects": [{"project": pid, "notes": 2, "reason": "the project has notes of its own"}]}
    assert f"NOT loaded: {pid} (2 note(s)" in j["note"]
    assert "5 note(s) outside the kept projects were removed" in j["note"] and "2 note(s) of 1 project(s)" in j["note"]


def test_sweep_m3_a_load_with_no_project_notes_still_replaces_the_pad(tmp_path, monkeypatch):
    """World where it fails: the keep rule keeps too much — free-chat notes of before the load stay beside the
    archive's."""
    import ghost_agent.api.routes as R
    monkeypatch.setattr(R, "_turns_in_flight", lambda a: 0)
    c, sb, store, sp = _load_app(tmp_path)
    sp.set("a", "1")
    sp.set("b", "2")
    r = c.post("/api/workspace/load", headers={"X-Ghost-Key": "k"},
               files=_archive({"c": {"value": "3", "namespace": None}}))
    assert r.status_code == 200 and sp.keys() == ["c"] and r.json()["scratchpad"]["cleared"] == 2


def test_sweep_m3_a_save_and_a_load_keep_the_free_chat_note_a_project_note_hides(tmp_path, monkeypatch):
    """World where it fails: `plan` in free chat and `plan` in a project; the pad is on the project, so the
    free-chat one is out of view. A save wrote only what is shown, and the load cleared the rest: the round trip
    lost the free-chat note. Also: a malformed hidden list in an archive is ignored, never an error."""
    import ghost_agent.api.routes as R
    monkeypatch.setattr(R, "_turns_in_flight", lambda a: 0)
    monkeypatch.setattr(R, "_refuse_during_a_load", lambda a: None)
    c, sb, store, sp = _load_app(tmp_path)
    pid = store.create_project("Kos tides")
    sp.set("plan", "FREE CHAT: call Elena about the invoice")
    sp.active_namespace = pid
    sp.set("plan", "project plan: ferry on the 3rd", namespace=pid)
    saved = c.post("/api/workspace/save", headers={"X-Ghost-Key": "k"}, json={"chat_history": []})
    assert saved.status_code == 200
    with zipfile.ZipFile(io.BytesIO(saved.content)) as z:
        session = json.loads(z.read("session.json"))
    assert session["scratchpad_hidden"] == [{"key": "plan", "value": "FREE CHAT: call Elena about the invoice",
                                             "namespace": None}]
    sp.park("did_not_fit", "the project's note, as it is now", pid)
    session["scratchpad_hidden"] += [{"key": "plan", "value": "an older project plan", "namespace": pid},
                                     {"key": "did_not_fit", "value": "the archive's older copy", "namespace": pid},
                                     {"key": "lonely", "value": "nothing stands under this key", "namespace": None},
                                     {"key": 5, "value": "x"}, "junk", {"key": "no_value"},
                                     {"key": "bad_scope", "value": 1, "namespace": 7}]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("session.json", json.dumps(session))
    r = c.post("/api/workspace/load", headers={"X-Ghost-Key": "k"},
               files={"file": ("ws.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 200 and r.json()["status"] == "success", r.json()
    assert sp.get("plan") == "project plan: ferry on the 3rd"               # the kept project's own note
    assert sp.get("did_not_fit") == "the project's note, as it is now" and sp.namespace_of("did_not_fit") == pid
    assert sp.export_hidden() == [
        {"key": "plan", "value": "FREE CHAT: call Elena about the invoice", "namespace": None}]
    assert sp.get("lonely") == "nothing stands under this key" and sp.namespace_of("lonely") is None
    sp.active_namespace = None
    sp.surface(None)                                             # the next request of free chat
    assert sp.get("plan") == "FREE CHAT: call Elena about the invoice"


def test_sweep_m3_hidden_notes_of_an_archive_do_not_overfill_the_pad(tmp_path):
    """World where it fails: an archive's hidden notes are shown without the capacity rule — a pad of three
    notes holds five after a load."""
    sp = Scratchpad(max_entries=3, persist_path=tmp_path / "s.db")
    for i in range(3):
        sp.set(f"n{i}", "x")
    assert sp.restore_hidden([{"key": f"h{i}", "value": "y", "namespace": None} for i in range(2)]) == 2
    assert len(sp.keys()) == 3 and set(sp.parked_in_namespace(None)) == {"h0", "h1"}
    sp.delete("n0")
    sp.surface(None)                                             # the next request: room is used
    assert len(sp.keys()) == 3 and len(sp.parked_in_namespace(None)) == 1


def test_dm3_a_runtime_scopes_write_does_not_destroy_the_owners_note(tmp_path):
    """World where it fails: a write tagged with a request's or a background job's scope lands on the key of
    one of the owner's notes — the note was replaced for good. It is kept out of view and is back when the
    runtime's entry expires, is deleted, or its scope is cleared."""
    for how in ("expire", "delete", "clear"):
        sp = Scratchpad(persist_path=tmp_path / f"{how}.db")
        sp.set("todo", "the owner's list")
        sp.set("todo", "a job's scribble", namespace="req:77")
        assert sp.get("todo") == "a job's scribble"
        if how == "expire":
            sp._timestamps["todo"] -= 90000
            sp._parked[("", "todo")] = (sp._parked[("", "todo")][0], time.time())    # the owner's note is fresh
            assert sp.get("todo") == "the owner's list"
        elif how == "delete":
            assert sp.delete("todo") and sp.get("todo") == "the owner's list"
        else:
            assert sp.clear_namespace("req:77") == ["todo"] and sp.get("todo") == "the owner's list"
        assert sp.namespace_of("todo") is None and sp.export_hidden() == []
        assert Scratchpad(persist_path=tmp_path / f"{how}.db").get("todo") == "the owner's list"


def test_dm1_a_snapshot_that_could_not_be_read_is_loaded_at_the_next_request(tmp_path):
    """World where it fails: the project's stored notes cannot be read when the conversation enters it (the
    store is locked). The pad is on the project, so no later request loaded them: the project went on with an
    empty pad, and leaving it stored that over the real notes."""
    w = World(tmp_path)
    a = w.pids[0]
    w.go(a, True)
    w.set("status", "phase 2")
    w.go(None, True)
    real = w.store.list_events

    def locked(*args, **kw):
        if kw.get("event_type") == "scratchpad_snapshot":
            raise RuntimeError("database is locked")
        return real(*args, **kw)
    w.store.list_events = locked
    w.go(a, True)
    assert w.sp.get("status") is None and a not in w.sp.loaded_namespaces()
    w.sp.set("next_step", "written while the store was locked")
    w.store.list_events = real
    w.model[a]["next_step"] = "written while the store was locked"
    w.go(a, True)                                                # the next request of the same conversation
    assert w.sp.get("status") == "phase 2" and a in w.sp.loaded_namespaces()
    w.check()


# §5AT r2 (R2-N3): "a load is refused while a job or a service runs" moved to `test_5at_r2_notes.py`: the test here
# stubbed `live_count`, and so agreed with the code that refused every load beside a stopped container.


# ------------------------------------------------------------------ reports

def _pdf(root, **kw):
    from ghost_agent.tools.report_pdf import tool_generate_pdf
    kw.setdefault("title", "Disk report")
    return asyncio.run(tool_generate_pdf(sandbox_dir=Path(root), **kw))


@pytest.mark.parametrize("sections", [
    [{}], [{"heading": "Findings", "body": ""}], [{"heading": "", "body": "   "}],
    [{"heading": "A", "body": ""}, {"heading": "B", "body": "\n\t"}], {"heading": "Only a heading"},
    '[{"heading": "Findings", "body": ""}]'])
def test_m6_an_empty_report_is_not_a_success(tmp_path, sections):
    """World where it fails (rep.py part 3): sections with no text made a one-page PDF of a title, "SUCCESS"."""
    out = _pdf(tmp_path, sections=sections)
    assert getattr(out, "reason_code", "") == "report_empty" and "No PDF was made" in str(out)
    assert list(Path(tmp_path).rglob("*.pdf")) == []


def test_m6_a_report_with_any_content_is_still_made(tmp_path):
    """World where it fails: the empty rule too wide — a report of a summary only, or of one short section, is
    refused."""
    assert "SUCCESS" in str(_pdf(tmp_path / "a", sections=[{"heading": "", "body": "x"}]))
    assert "SUCCESS" in str(_pdf(tmp_path / "b", sections=[{"heading": "Findings", "body": ""}],
                                 summary="Load rose at 10:02."))
    assert "SUCCESS" in str(_pdf(tmp_path / "c", sections="Load rose."))


def test_m6_an_empty_source_file_is_named(tmp_path):
    """World where it fails: an empty source file was skipped without a word — "SUCCESS" for a report that
    lacks the part the file was to fill."""
    (tmp_path / "e.md").write_text("  \n")
    (tmp_path / "f.md").write_text("# Findings\n\nLoad rose.\n")
    out = _pdf(tmp_path, sections=[{"heading": "Intro", "body": "x"}], source_files=["e.md", "f.md"])
    assert str(out).startswith("PARTIAL") and "skipped: ['e.md (empty)']" in str(out)
    only = _pdf(tmp_path, sections=None, source_files=["e.md"])
    assert "SYSTEM ERROR" in str(only) and "e.md (empty)" in str(only)


@pytest.mark.parametrize("cell, value", [
    ("0,125", None), ("0,250", None), ("-0,500", None), ("00,125", None), ("0,125,000", None), ("0,12", None),
    ("12,5", None), ("1,23", None), ("1,2345", None), ("1.234,5", None),
    ("1,234", 1234.0), ("12,345", 12345.0), ("123,456", 123456.0), ("1,234,567", 1234567.0), ("-1,500", -1500.0),
    ("+2,000.5", 2000.5), ("0.125", 0.125), ("125", 125.0), ("1500", 1500.0), ("50%", 50.0), ("1e3", 1000.0)])
def test_m7_a_decimal_comma_is_never_read_as_thousands(cell, value):
    """World where it fails (rep.py part 4): "0,125" in a tab, pipe or JSON file was read as 125 — a thousand
    times the value, drawn without a word. A grouped number does not start with a zero; the real ones still read."""
    from ghost_agent.tools.report_charts import to_number
    assert to_number(cell) == value


@pytest.mark.parametrize("name, text", [
    ("a.tsv", "time\tawait\n10:00\t0,125\n10:01\t0,250\n10:02\t1,500\n"),
    ("c.txt", "time|await\n10:00|0,125\n10:01|2,500\n"),
    ("e.json", json.dumps([{"time": "10:00", "await": "0,125"}, {"time": "10:01", "await": "3,250"}]))])
def test_m7_a_column_of_decimal_commas_is_refused_with_the_cell_shown(tmp_path, name, text):
    """World where it fails: the chart is drawn with min 125 and max 1,500 for a column whose values are below
    two."""
    from ghost_agent.tools import report_charts as RC
    (tmp_path / name).write_text(text)
    with pytest.raises(RC.ChartError) as e:
        RC.build_chart({"data": name, "x": "time", "y": "await"}, lambda p: (tmp_path / p).read_bytes())
    assert "'0,125'" in str(e.value) and "decimal sign" in str(e.value)


def test_m7_a_semicolon_file_and_real_thousands_are_read_as_before(tmp_path):
    """World where it fails: the narrower rule breaks what worked — the ';' file's decimal comma, a quoted
    "1,234" in a comma file."""
    from ghost_agent.tools import report_charts as RC
    (tmp_path / "d.csv").write_text("time;await\n10:00;0,125\n10:01;2,500\n")
    (tmp_path / "g.csv").write_text('time,ops\n10:00,"1,234"\n10:01,"12,500"\n')
    read = lambda p: (tmp_path / p).read_bytes()                 # noqa: E731
    assert "min 0.125" in RC.build_chart({"data": "d.csv", "x": "time", "y": "await"}, read)["facts"][0]
    assert "max 12,500" in RC.build_chart({"data": "g.csv", "x": "time", "y": "ops"}, read)["facts"][0]


class _Printer:
    """A sandbox that prints nothing: the render fails after its job folder was made."""

    def __init__(self, root):
        self.host_workspace = str(root)

    def execute(self, cmd, timeout=0, quiet=True):
        return "[REPORT_ERR] no printer here", 1


@pytest.mark.parametrize("call", ["report", "chart"])
def test_m9_the_job_folder_of_a_print_that_was_killed_is_removed_by_the_next_one(tmp_path, call):
    """World where it fails (delta m9): the process is killed during a print — the `finally` never runs and
    `.ghost_report_<id>` (the whole report as HTML, with its pictures) stays in the workspace for good."""
    from ghost_agent.tools import report_layout as L
    old = time.time() - 2 * 3600
    stale = [tmp_path / ".ghost_report_0123456789ab", tmp_path / ".ghost_chart_ba9876543210"]
    kept = [tmp_path / ".ghost_report_aaaaaaaaaaaa",            # a print that is running now
            tmp_path / ".ghost_report_notes",                   # not this module's name shape
            tmp_path / "ghost_report_0123456789ab", tmp_path / ".ghost_versions"]
    for d in stale + kept:
        d.mkdir()
        (d / "job.json").write_text("{}")
    for d in stale + kept[1:]:
        os.utime(d, (old, old))
    (tmp_path / ".ghost_chart_0123456789ab").write_text("a FILE of that name, old")
    os.utime(tmp_path / ".ghost_chart_0123456789ab", (old, old))
    with pytest.raises(L.SandboxRenderError):
        if call == "report":
            L.render_in_sandbox(L.Report(), _Printer(tmp_path))
        else:
            L.draw_png_in_sandbox({}, _Printer(tmp_path))
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == sorted([d.name for d in kept] + [".ghost_chart_0123456789ab"]), left
