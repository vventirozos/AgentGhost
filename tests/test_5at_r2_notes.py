"""§5AT round 2, slice `notes`: the defects found INSIDE round 1's fixes of the project scratchpad, the workspace
load and the owner's rules at create.

The scratchpad is checked against a model that knows nothing of how the pad works: a dict of notes per scope
(free chat and each project), plus the model's own copy of what was last STORED for each project. The rules of
the model are the product's promises:

  * a move of the pad (a switch, a request of another conversation, a restart, a stop in the middle of anything)
    changes no note of any scope;
  * every snapshot that is stored for a project is exactly that project's notes at that moment;
  * a write changes the scope it is made in and no other, whatever keys the others have (r3, R3-N1);
  * a forget names every note that holds the word, with the place it lives in, and changes none (r3, R3-N3);
  * a stop at any moment leaves every scope as it was before the call it stopped, or as the call made it.
"""
import asyncio
import io
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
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
from tests.test_4yv_forget_words import _forget, w as words  # noqa: F401 — a fixture: the stores of a forget

NAME = "Zafeiriou"                      # an invented name some notes carry, for the forget


class Kill(BaseException):
    """The process stops here (not an Exception: nothing in the product may catch it)."""


class World:
    """One project store, one scratchpad file, and the model the pad is checked against."""

    def __init__(self, tmp_path, max_entries=50, projects=("Kos trip", "Invoices of Markos", "Thesis of Elena")):
        self.dir = Path(tmp_path)
        self.max_entries = max_entries
        self.store = ProjectStore(self.dir / "mem", self.dir / "sandbox")
        self.pids = [self.store.create_project(t) for t in projects]
        self.notes = {None: {}, **{p: {} for p in self.pids}}    # THE model: the notes of each scope
        self.model = self.notes                                  # (the name round 1's tests use)
        self.saved = {p: {} for p in self.pids}                  # the model's copy of each last stored snapshot
        self.focus = {}                                          # conversation -> its project
        self.violations = []
        self.read_fails = self.write_fails = False
        self._countdown = None
        self._tok = None
        self.conv = self.cur = None
        self.sp = None
        real_log, real_list = self.store.log_event, self.store.list_events

        def log_event(*a, **k):
            if len(a) > 2 and a[2] == "scratchpad_snapshot":
                if self.write_fails:
                    raise RuntimeError("database is locked")
                self._tick()
                keys = dict(a[3]["keys"])
                if keys != self.notes[a[0]]:
                    self.violations.append(f"a snapshot of {a[0]} was stored as {keys}; its notes are "
                                           f"{self.notes[a[0]]}")
                out = real_log(*a, **k)
                self.saved[a[0]] = keys
                return out
            return real_log(*a, **k)

        def list_events(*a, **k):
            if k.get("event_type") == "scratchpad_snapshot" and self.read_fails:
                raise RuntimeError("database is locked")
            return real_list(*a, **k)
        self.store.log_event, self.store.list_events = log_event, list_events
        self.boot()

    # -- the process

    def _tick(self):
        if self._countdown is not None:
            self._countdown -= 1
            if self._countdown <= 0:
                self._countdown = None
                raise Kill()

    def kill_after(self, commits: int):
        """The process is killed at the ``commits``-th commit from now (the pad's file or a stored snapshot)."""
        self._countdown = commits

    def disk(self, sql="SELECT key, value, namespace FROM scratchpad"):
        c = sqlite3.connect(self.dir / "mem" / "scratchpad.db")
        try:
            return c.execute(sql).fetchall()
        finally:
            c.close()

    def boot(self):
        """The process starts: a new pad object over the same file, a context that knows no project yet."""
        if self._tok is not None:
            RS.reset(self._tok)
            self._tok = None
        self._countdown = None
        self.read_fails = self.write_fails = False
        self.sp = Scratchpad(max_entries=self.max_entries, persist_path=self.dir / "mem" / "scratchpad.db")
        real_commit = self.sp._commit

        def commit(ops):
            self._tick()
            return real_commit(ops)
        self.sp._commit = commit
        self.ctx = SimpleNamespace(scratchpad=self.sp, project_store=self.store, current_project_id=None,
                                   job_registry=None, workspace_model=None, activity_log=None,
                                   conversation_key=None)
        self.conv = self.cur = None

    # -- requests and switches

    def request(self, conv):
        """A request of conversation ``conv`` starts (the one before it, of any conversation, has ended)."""
        if self._tok is not None:
            RS.reset(self._tok)
        sc = RS.RequestScope(conversation_key=conv, origin=RS.ORIGIN_OWNER, persist=True, context=self.ctx)
        self._tok = RS.install(sc)
        self.conv = conv
        self.cur = self.focus.get(conv)
        got = P.begin_request_focus(self.ctx)
        assert got == self.focus.get(conv), (conv, got, self.focus.get(conv))

    def switch(self, to):
        """Inside the running request (or outside any): switch to project ``to`` / leave to free chat."""
        if self.conv is not None:
            self.focus[self.conv] = to
        self.cur = to
        P._set_current(self.ctx, to)

    def go(self, scope, by_request=False):
        """The pad moves to ``scope``: a switch / leave, or the start of a request of the conversation whose
        focus is ``scope``."""
        if by_request:
            conv = f"conv-{scope or 'free'}"
            (self.store.set_focus(conv, scope) if scope else self.store.clear_focus(conv))
            self.focus[conv] = scope
            self.request(conv)
        else:
            self.switch(scope)

    def snapshots_fail(self, fail: bool):
        self.write_fails = fail

    # -- the model's reading of one call

    def _own(self, scope):
        """The keys of project ``scope`` a call inside it can reach: all of its notes when the pad holds them
        whole, else (its stored notes could not be read yet) the ones written since."""
        return set(self.notes[scope]) if self.sp.is_loaded(scope) else set(self.held(scope))

    def _whose(self, key):
        if self.cur and key in self._own(self.cur):
            return self.cur
        return None if key in self.notes[None] else "-"

    def _drop(self, scope, key):
        if scope is None or self.sp.is_loaded(scope) or key not in self.saved[scope]:
            self.notes[scope].pop(key, None)
        else:
            self.notes[scope][key] = self.saved[scope][key]       # the stored note of that key is back

    def tool(self, **kw):
        return str(asyncio.run(tool_scratchpad(scratchpad=self.sp, **kw)))

    def set(self, key, value):
        out = self.tool(action="set", key=key, value=value)
        if not out.startswith("Error"):
            self.notes[self.cur][key] = value                    # the scope the owner is in, never another one
            hides = self.cur is not None and key in self.notes[None]
            assert out.endswith(f"(this project's note; free chat has its own '{key}', unchanged)") is hides, out
        return out

    def delete(self, key):
        whose = self._whose(key)
        if whose != "-":
            loaded = whose is None or self.sp.is_loaded(whose)
        out = self.tool(action="delete", key=key)
        if whose == "-":
            assert out.startswith("Error"), (key, out)
            return False
        assert out.startswith("Deleted"), (key, whose, out)
        if loaded or key not in self.saved[whose]:
            self.notes[whose].pop(key, None)
        else:
            self.notes[whose][key] = self.saved[whose][key]
        return True

    def clear(self):
        """The scratchpad tool's `clear`: the active scope's notes."""
        cur = self.cur
        mine = list(self.notes[None]) if cur is None else list(self._own(cur))
        loaded = cur is None or self.sp.is_loaded(cur)
        out = self.tool(action="clear")
        if cur is not None:                                      # what the listing still shows is named
            left = [ln.split(":")[0] for ln in self.tool(action="list").split("\n") if ":" in ln]
            assert ("still shown here: " in out) is bool(left) and all(k in out for k in left), (out, left)
        for k in mine:
            if loaded or k not in self.saved[cur]:
                self.notes[cur].pop(k, None)
            else:
                self.notes[cur][k] = self.saved[cur][k]

    def forget(self, word=NAME):
        """The forget names every note that holds the word — the ones in view by key, the others with their place
        — and removes none (`check` compares the notes)."""
        from ghost_agent.tools.forget_said import Matcher, forget_said
        out = "\n".join(asyncio.run(forget_said(Matcher(word), word, scratchpad=self.sp, project_store=self.store,
                                                sure=True)))
        assert "removed" not in out and "could not be" not in out, out
        first = re.search(r"Scratchpad: (\d+) note\(s\) of mine name it — kept: ([^\n]*)\. The scratchpad tool", out)
        rest = re.search(r"Scratchpad: (\d+) note\(s\) that are not in view here name it — kept: ([^\n]*)\. To del", out)
        shown = set(re.findall(r"'(\w+)'", first[2])) if first else set()
        titles = {self.store.get_project(p)["title"]: p for p in self.pids}
        away = {(titles[t] if t else None, k)
                for k, t in re.findall(r"'(\w+)' \((?:project '([^']+)'|free chat)\)", rest[2] if rest else "")}
        assert (int(first[1]) if first else 0) == len(shown) and (int(rest[1]) if rest else 0) == len(away), out
        in_view = {(self.sp.namespace_of(k), k) for k in shown}
        assert not in_view & away
        assert in_view | away == {(scope, k) for scope, notes in self.notes.items() for k, v in notes.items()
                                  if word in f"{k} {v}"}, (out, self.notes)
        assert all(scope in (None, self.cur) for scope, _k in in_view)
        self.named = (sorted(k for _s, k in in_view), sorted(away, key=str))
        return out

    def delete_what_was_named(self):
        """What the owner does after a forget, by the answer's own words: a note in view by its key, the others
        in the place that was named. Every note that held the word is gone."""
        if self.cur and not self.sp.is_loaded(self.cur):
            self.go(self.cur, True)                              # its stored notes can be read now: another view
            self.forget()
        shown, away = self.named
        scopes = {k: self.sp.namespace_of(k) for k in shown}
        for k in shown:
            assert self.delete(k), k
            assert k not in self.notes[scopes[k]]
        for scope, k in away:
            self.go(scope, True)
            assert self.delete(k), (scope, k)
            assert k not in self.notes[scope], (scope, k)
        assert not any(NAME in str(n) for n in self.notes.values()), self.notes

    def load(self, free: dict, per_project: dict):
        """A workspace load whose archive holds these free-chat notes and these notes per project."""
        import ghost_agent.api.routes as R
        session = {"scratchpad": {k: {"value": v, "namespace": None} for k, v in free.items()},
                   "scratchpad_hidden": [{"key": k, "value": v, "namespace": p}
                                         for p, notes in per_project.items() for k, v in notes.items()]}
        takes = [p for p in per_project if not self.notes[p] and not self.saved[p] and per_project[p]]
        skipped = sorted(p for p in per_project if p not in takes and per_project[p])
        before = dict(self.notes[None])
        for p in takes:
            self.notes[p] = dict(per_project[p])
        try:
            done = R._restore_scratchpad_for_load(self.ctx, self.sp, session)
        except Kill:
            for p in takes:
                self.notes[p] = dict(self.saved[p])
            self._half_loaded = (before, dict(free))
            raise
        assert sorted(x["project"] for x in done["skipped_projects"]) == skipped, (done, skipped)
        got = self.held(None)
        # free chat is the archive's now; only a pad that is full may leave some out, and it says how many
        assert got == free or (self.max_entries < 10 and got.items() <= free.items()), (got, free)
        self.notes[None] = got
        assert done["restored"] == len(got) and done["given"] == len(free), done
        return done

    def a_day_passes(self):
        """25 hours: free-chat notes are past their lifetime, a project's notes have none."""
        for k in list(self.sp._timestamps):
            self.sp._timestamps[k] -= 90000
        for pk, (v, at) in list(self.sp._parked.items()):
            self.sp._parked[pk] = (v, at - 90000)
        self.notes[None].clear()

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
        """The notes of ``scope`` as the product defines them (`tools.projects._hydrate_scratchpad`)."""
        if scope is None or self.sp.is_loaded(scope):
            return self.held(scope)
        fails, self.read_fails = self.read_fails, False
        try:
            return {**self.stored(scope), **self.held(scope)}
        finally:
            self.read_fails = fails

    def visible(self, key):
        """What a reader of the model-facing view sees under ``key``."""
        return None if self.sp.is_foreign(key) else self.sp.get(key, renew=False)

    def check(self, where="", view=True):
        assert self.violations == [], f"{where}: {self.violations}"
        # what the record "the owner emptied it" means: the pad holds the project whole, and holds no note of it
        for p in self.sp._emptied:
            assert self.sp.is_loaded(p) and self.held(p) == {}, (where, p, self.held(p))
        for scope in self.notes:
            assert self.truth(scope) == self.notes[scope], (
                f"{where}: notes of {scope or 'free chat'} are {self.truth(scope)}, the model says "
                f"{self.notes[scope]} (pad on {self.cur or 'free chat'})")
        if view and (self.cur is None or self.sp.is_loaded(self.cur)):
            # the one value a reader sees under a key: the active scope's note, else the free-chat note
            for k in set(self.notes[self.cur]) | set(self.notes[None]):
                want = self.notes[self.cur].get(k, self.notes[None].get(k))
                assert self.visible(k) == want, (where, k, self.visible(k), want)
            listed = self.tool(action="list")
            for p in self.pids:
                if p != self.cur:
                    for k, v in self.held(p).items():
                        if self.notes[self.cur].get(k, self.notes[None].get(k)) != v:
                            assert f"{k}: {v}" not in listed.split("\n"), (
                                where, f"the note {k!r} of project {p} is shown while the pad is on {self.cur}")

    def visit_everything(self, where=""):
        """Enter every scope, with a store that works: what the owner would find there."""
        self.read_fails = self.write_fails = False
        for scope in [None] + self.pids:
            self.go(scope, True)
            assert self.sp.is_loaded(scope) or scope is None
            assert self.held(scope) == self.notes[scope], (where, scope, self.held(scope), self.notes[scope])


KEYS = ["plan", "todo", "status", "next_step", "budget", "contact"]
CONVS = ["c1", "c2", "c3"]


def _random_walk(tmp_path, seed, steps, max_entries, view, seen=None, old=None):
    rnd = random.Random(seed)
    w = World(tmp_path, max_entries=max_entries)
    scopes = [None] + w.pids
    seen = seen if seen is not None else set()
    trail = []

    def step(i):
        r = rnd.random()
        if r < 0.30:
            k, v = rnd.choice(KEYS), f"v{i}" + (f" {NAME}" if rnd.random() < 0.15 else "")
            trail.append(f"set {k}={v} in {w.cur}")
            w.set(k, v)
        elif r < 0.42:
            k = rnd.choice(KEYS)
            trail.append(f"delete {k} in {w.cur}")
            w.delete(k)
        elif r < 0.60:
            conv = rnd.choice(CONVS)
            w.read_fails, w.write_fails = rnd.random() < 0.2, rnd.random() < 0.25
            trail.append(f"request of {conv} (focus {w.focus.get(conv)}) read_fails={w.read_fails} "
                         f"write_fails={w.write_fails}")
            w.request(conv)
            if w.cur and not w.sp.is_loaded(w.cur):
                seen.add("a project whose stored notes could not be read")
        elif r < 0.74:
            to = rnd.choice(scopes)
            w.read_fails, w.write_fails = rnd.random() < 0.2, rnd.random() < 0.25
            trail.append(f"switch to {to} inside the request of {w.conv} read_fails={w.read_fails} "
                         f"write_fails={w.write_fails}")
            w.switch(to)
        elif r < 0.81:
            trail.append("RESTART")
            if w.cur:
                seen.add("restart inside a project")
            w.boot()
        elif r < 0.86:
            trail.append("forget")
            if any(NAME in str(e["value"]) and e["hidden"] for e in w.sp.all_notes()):
                seen.add("forget of a hidden note")
            w.forget()
            if rnd.random() < 0.5:
                trail.append("and delete what it named, where it lives")
                w.delete_what_was_named()
        elif r < 0.91:
            free = {k: f"archive {i}" for k in rnd.sample(KEYS, 2)}
            per = {p: {f"arch_{j}": f"archive {i}" for j in range(rnd.randint(0, 2))} for p in w.pids}
            trail.append(f"workspace load free={sorted(free)} projects={ {p: sorted(n) for p, n in per.items()} }")
            done = w.load(free, per)
            if done["project_notes_restored"]:
                seen.add("archive notes restored for a project without notes")
            if done["skipped_projects"]:
                seen.add("archive notes skipped")
        elif r < 0.95:
            trail.append(f"clear in {w.cur}")
            w.clear()
        else:
            trail.append("a day passes")
            w.a_day_passes()
        w.read_fails = w.write_fails = False

    for i in range(steps):
        if old is not None and rnd.random() < 0.06:
            trail.append("ROLLBACK, calls of the old code, REDEPLOY")
            _live_under_the_old_code(w, old, rnd, i, trail, seen)
            w.check(where=f"seed {seed} step {i}: " + " | ".join(trail[-14:]), view=view)
        if rnd.random() < 0.07:
            n = rnd.randint(1, 6)
            trail.append(f"KILL at commit {n} of the next step")
            w.kill_after(n)
        try:
            step(i)
            if w._countdown is None and trail and trail[-2:-1] and trail[-2].startswith("KILL"):
                seen.add("a stop inside an operation")
            w._countdown = None
        except Kill:
            seen.add("a stop inside an operation")
            half = getattr(w, "_half_loaded", None)
            w._half_loaded = None
            w.boot()
            if half:
                # the load's change of free chat is ONE step: the notes of before, or the archive's
                got = w.held(None)                               # (a pad that is full leaves some of them out)
                assert got in half or (max_entries < 10 and got.items() <= half[1].items()), (got, half)
                w.notes[None] = w.held(None)
            # any other call: stopped at a commit it had not made. A set / delete / clear / forget is one commit,
            # so it did not happen; a move of the pad changes no note. The check below demands exactly that.
        if w.sp._parked:
            seen.add("hidden notes")
        if any(n for (n, _k) in w.sp._parked):
            seen.add("hidden project notes")
        if any(not n for (n, _k) in w.sp._parked):
            seen.add("hidden free-chat notes")
        if any(p != w.cur and w.held(p) for p in w.pids):
            seen.add("another project's notes wait in the pad")
        w.check(where=f"seed {seed} step {i}: " + " | ".join(trail[-8:]), view=view)
        if i % 40 == 39:
            w.visit_everything(where=f"seed {seed} step {i}")
            w.check(where=f"seed {seed} step {i} after the visits", view=view)
    w.visit_everything(where=f"seed {seed} at the end")
    return w


World._half_loaded = None


def _live_under_the_old_code(w, old, rnd, i, trail, seen):
    """The process runs the version before §5AT for a while (its own pad and its own project layer, over the same
    files), then this one starts again. What the notes are after that, exactly:

      * all the old code left — its rows over what it stored, per project; its free-chat rows — with its values;
      * plus every free-chat note that was hidden at the rollback, unless the old code wrote one of that key: a
        note deleted under the old code may RETURN, none may vanish;
      * a project's hidden note is taken from that project's stored notes, never from the old hidden row (which
        may be older than what the old code stored). Only one that never could be stored is not there: the
        rollback happens here after a request that could store."""
    OldPad, OldP = old
    w._countdown = None
    w.go(rnd.choice([None] + w.pids), True)                      # a request with a working store
    w.check("before the rollback", view=False)
    hidden = dict(w.sp.parked_in_namespace(None))
    log, lister = w.store.log_event, w.store.list_events
    del w.store.log_event, w.store.list_events                   # the model does not follow the old code's writes
    if w._tok is not None:
        RS.reset(w._tok)
        w._tok = None
    for _life in range(rnd.randint(1, 2)):
        sp = OldPad(max_entries=w.max_entries, persist_path=w.dir / "mem" / "scratchpad.db")
        ctx = SimpleNamespace(scratchpad=sp, project_store=w.store, current_project_id=None, job_registry=None,
                              workspace_model=None, activity_log=None, conversation_key=None)
        for j in range(rnd.randint(1, 5)):
            r, k = rnd.random(), rnd.choice(KEYS)
            if r < 0.5:
                scope = rnd.choice([None] + w.pids)
                trail.append(f"old: request in {scope}")
                conv = f"conv-{scope or 'free'}"
                (w.store.set_focus(conv, scope) if scope else w.store.clear_focus(conv))
                w.focus[conv] = scope
                tok = RS.install(RS.RequestScope(conversation_key=conv, origin=RS.ORIGIN_OWNER, persist=True,
                                                 context=ctx))
                assert OldP.begin_request_focus(ctx) == scope
                RS.reset(tok)
            elif r < 0.8:
                trail.append(f"old: set {k}")
                sp.set(k, f"old code {i}.{j}")
            else:
                trail.append(f"old: delete {k}")
                sp.delete(k)
    if w.disk("SELECT touched FROM scratchpad_state") == [(0,)]:
        # the old code changed no row: nothing at all changed, not even what is not stored yet
        w.store.log_event, w.store.list_events = log, lister
        w.boot()
        return
    rows = [(k, json.loads(v), ns) for k, v, ns in w.disk()]
    free = {k: v for k, v, ns in rows if not ns}
    if set(hidden) - set(free):
        seen.add("a hidden free-chat note over a rollback")
    w.notes[None] = {**hidden, **free}
    for p in w.pids:
        w.saved[p] = w.stored(p)
        w.notes[p] = {**w.saved[p], **{k: v for k, v, ns in rows if ns == p}}
    w.store.log_event, w.store.list_events = log, lister
    w.boot()


@pytest.mark.parametrize("seed", range(16))
def test_the_notes_of_every_scope_follow_the_model(tmp_path, seed):
    """World where it fails: any state in which the pad and a project's stored snapshot disagree and the wrong
    one is believed — an older snapshot loaded over newer notes after a restart (D-M1), notes cleared when their
    snapshot could not be stored (D-M2), a project note written over the free-chat note of the same key (D-M3),
    an EMPTY snapshot stored over a project's notes after a stop between two writes (R2-N1), a snapshot of the
    one note written while the stored ones could not be read (m1), an archive's notes loaded over a project's
    (R2-N2), a note that a forget left in a hidden row (R2-N4). 300 random steps a seed: set / delete / clear /
    requests of three conversations / switches inside a request / restart / a stop at any commit / store reads
    and writes that fail / forget / workspace load / a day passing — after each, every scope holds exactly what
    a dict per scope holds, every stored snapshot was that dict, and every key reads as the active scope's note,
    else the free-chat one."""
    _random_walk(tmp_path, seed, steps=300, max_entries=50, view=True)


@pytest.mark.parametrize("seed", range(100, 110))
def test_the_notes_follow_the_model_in_a_pad_that_is_too_small(tmp_path, seed):
    """World where it fails: a pad of four notes — project notes that do not fit are hidden, not shown; a
    snapshot that records only the shown ones, a restart that forgets the hidden ones or a rewritten-then-deleted
    note that returns from the hidden copy (delta m1) loses or revives notes. Same walk; the per-key view is not
    asserted (what is shown depends on room)."""
    _random_walk(tmp_path, seed, steps=300, max_entries=4, view=False)


def test_the_walk_reaches_the_states_it_is_for(tmp_path):
    """World where it fails: the walk never stops inside an operation, never hides a note, never meets a store
    that cannot be read, never forgets a hidden note — the model test would pass on any code."""
    seen = set()
    for seed in range(6):
        d = tmp_path / str(seed)
        d.mkdir()
        _random_walk(d, seed, steps=300, max_entries=4 if seed % 2 else 50, view=False, seen=seen)
    assert seen == {"a stop inside an operation", "restart inside a project", "hidden notes",
                    "hidden project notes", "hidden free-chat notes", "another project's notes wait in the pad",
                    "a project whose stored notes could not be read", "forget of a hidden note",
                    "archive notes restored for a project without notes", "archive notes skipped"}


# ------------------------------------------------------------------ R2-N1: an empty snapshot is never inferred

def _with_notes(tmp_path, **notes):
    """A world on project A, whose notes are newer in the pad than stored; the other projects are empty."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a, True)
    w.set("todo", "book the ferry")
    w.go(None, True)
    w.go(a, True)
    for k, v in notes.items():
        w.set(k, v)
    return w, a, b


@pytest.mark.parametrize("n", range(1, 9))
def test_n1_a_stop_at_any_commit_of_a_switch_keeps_the_notes(tmp_path, n):
    """World where it fails (the reader's K1): the rows were cleared, the process was killed before "the pad no
    longer holds A" was written; after the restart A was "held and empty", and {} was stored over its notes."""
    w, a, b = _with_notes(tmp_path, contact="Markos")
    want = {"todo": "book the ferry", "contact": "Markos"}
    w.kill_after(n)
    try:
        w.go(b, True)
    except Kill:
        pass
    w.boot()
    for scope in (b, None, a):
        w.go(scope, True)
        w.check(f"kill at commit {n}, then {scope}")
        assert w.stored(a) in ({"todo": "book the ferry"}, want), "never an empty one, never a third state"
    assert w.held(a) == want


def test_n1_a_failed_write_of_the_pads_file_does_not_empty_a_project(tmp_path):
    """World where it fails (K2): A leaves the pad and the file cannot be written; after a restart the record of
    what the pad holds and its rows disagree, and an empty snapshot goes over A's notes."""
    w, a, b = _with_notes(tmp_path)
    w.sp._commit = lambda ops: Scratchpad._commit(SimpleNamespace(
        persist_path=w.dir, _state=w.sp._state, _load_failed=False), ops)       # a folder is no database
    w.go(b, True)
    w.boot()
    w.go(b, True)
    assert w.stored(a) == {"todo": "book the ferry"}
    w.visit_everything()


def test_n1_after_a_failed_write_the_file_is_the_whole_pad_again(tmp_path):
    """World where it fails: the project's stored notes are read into the pad while the disk is full; the next
    write, of ONE note, succeeds and records "A is whole": after a restart A had one note, and its snapshot too."""
    w = World(tmp_path)
    a = w.pids[0]
    w.go(a, True)
    w.set("todo", "book the ferry")
    w.set("contact", "Markos")
    w.go(None, True)
    w.set("contact", "free chat's")
    path = w.sp.persist_path
    w.sp.persist_path = w.dir / "no such folder" / "x.db"
    w.go(a, True)
    w.sp.persist_path = path
    w.set("status", "phase 2")
    w.boot()
    w.go(None, True)
    assert w.stored(a) == {"todo": "book the ferry", "contact": "Markos", "status": "phase 2"}
    w.visit_everything()


def test_n1_a_file_that_could_not_be_read_at_the_start_is_not_written_over(tmp_path, monkeypatch):
    """World where it fails: the file was locked when the process started and at the first write; the "write the
    whole pad" that follows a failed write emptied it of the notes this process never saw."""
    w, a, b = _with_notes(tmp_path)
    path = w.dir / "mem" / "scratchpad.db"
    from ghost_agent.memory import scratchpad as M
    real, calls = sqlite3.connect, []

    def locked(*x, **k):
        calls.append(1)
        if 2 <= len(calls) <= 3:                                   # the table check worked; the read and one write not
            raise sqlite3.OperationalError("database is locked")
        return real(*x, **k)
    monkeypatch.setattr(M.sqlite3, "connect", locked)
    sp = Scratchpad(persist_path=path)
    assert sp.keys() == [] and "lost at the next restart" in sp.set("x", "1")
    sp.set("y", "2")
    assert {k for k, _v, _n in w.disk()} == {"todo", "y"}


def test_n1_an_emptied_project_stays_empty_after_a_restart(tmp_path):
    """World where it fails: the other side — the owner deletes A's last note and the process restarts before the
    switch: the older stored notes came back, though the pad had seen the delete."""
    w, a, b = _with_notes(tmp_path)
    w.delete("todo")
    w.boot()
    w.go(b, True)
    assert w.stored(a) == {}
    w.visit_everything()


def test_n1_notes_stored_for_a_project_by_someone_else_are_not_emptied(tmp_path):
    """World where it fails: the pad visited A while it had no note; another writer stored some; the pad, empty,
    leaves A (or the process restarts there and the model writes one note) and A's notes are replaced."""
    for restart in (False, True):
        d = tmp_path / str(restart)
        d.mkdir()
        w = World(d)
        a = w.pids[0]
        w.go(a, True)
        ProjectStore.log_event(w.store, a, None, "scratchpad_snapshot", {"keys": {"todo": "from elsewhere"}})
        w.saved[a] = w.notes[a] = {"todo": "from elsewhere"}
        if restart:
            w.boot()
            w.go(a, True)
            w.set("status", "phase 1")
        w.go(None, True)
        w.visit_everything()


def test_n1_a_note_written_and_deleted_while_the_stored_ones_were_unreadable_empties_nothing(tmp_path):
    """World where it fails: A's stored notes cannot be read; the model writes one note and deletes it — "the last
    note of A was deleted" is recorded, and {} stored over the notes nobody has read."""
    w = World(tmp_path)
    a = w.pids[0]
    w.go(a, True)
    w.set("contact", "Markos")
    w.go(None, True)
    w.read_fails = True
    w.go(a, True)
    w.set("x", "1")
    w.delete("x")
    w.read_fails = False
    w.go(None, True)
    assert w.stored(a) == {"contact": "Markos"}
    w.visit_everything()


def test_the_owners_clear_empties_the_project_the_pad_is_on(tmp_path):
    """World where it fails: /clear while the pad is on A; at the next visit A's older stored notes are back."""
    w, a, b = _with_notes(tmp_path)
    w.sp.clear()
    w.go(b, True)
    assert w.stored(a) == {}
    w.go(a, True)
    assert w.held(a) == {}


@pytest.mark.parametrize("damage", ["old", "older copy beside a shown one"])
def test_a_hidden_row_that_has_no_place_is_not_taken_over(tmp_path, damage):
    """World where it fails: a free-chat note past its lifetime comes back into view at a restart because it was
    hidden; or a scope holds two notes of one key, and the older one returns after a delete."""
    w = World(tmp_path)
    a = w.pids[0]
    w.go(a, True)
    w.set("plan", "A's")
    w.go(None, True)
    w.set("plan", "free chat's")
    w.go(a, True)
    c = sqlite3.connect(w.dir / "mem" / "scratchpad.db")
    if damage == "old":
        c.execute("UPDATE scratchpad_parked SET parked_at = parked_at - 90000")
        w.notes[None] = {}
    else:
        c.execute("INSERT INTO scratchpad_parked VALUES (?, 'plan', '\"older\"', ?)", (a, 4e9))
    c.commit()
    c.close()
    w.boot()
    assert (a, "plan") not in w.sp._parked or w.sp._parked[(a, "plan")][0] == "A's"
    w.visit_everything()


# -- a rollback to the version before this change, then this version again

MAIN = "d6c59071"                       # the last commit before §5AT: its scratchpad knows no state table
_DRIVER = """
import sys
from types import SimpleNamespace
from pathlib import Path
from ghost_agent.core import request_scope as RS
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.memory.scratchpad import Scratchpad
from ghost_agent.tools import projects as P
assert not hasattr(Scratchpad, "is_loaded"), "this must be the old code"
base = Path(sys.argv[1])
store = ProjectStore(base / "mem", base / "sandbox")
sp = Scratchpad(persist_path=base / "mem" / "scratchpad.db")
ctx = SimpleNamespace(scratchpad=sp, project_store=store, current_project_id=None, job_registry=None,
                      workspace_model=None, activity_log=None, conversation_key=None)
def go(scope):
    conv = f"conv-{scope or 'free'}"
    if scope:
        store.set_focus(conv, scope)
    tok = RS.install(RS.RequestScope(conversation_key=conv, origin=RS.ORIGIN_OWNER, persist=True, context=ctx))
    P.begin_request_focus(ctx)
    RS.reset(tok)
"""


@pytest.fixture(scope="module")
def old_src(tmp_path_factory):
    """The code of ``MAIN``, taken from the repository's own history."""
    root, out = Path(__file__).resolve().parents[1], tmp_path_factory.mktemp("old")
    got = subprocess.run(["git", "-C", str(root), "archive", MAIN, "src/ghost_agent"], capture_output=True)
    if got.returncode:
        pytest.skip(f"no git history here with {MAIN}: the old code cannot be run")
    subprocess.run(["tar", "-x", "-C", str(out)], input=got.stdout, check=True)
    return out / "src"


@pytest.fixture(scope="module")
def old_code(old_src):
    """The old scratchpad and the old project layer, in this process, beside the present ones."""
    import importlib.util
    got = []
    for package, name in (("memory", "scratchpad"), ("tools", "projects")):
        spec = importlib.util.spec_from_file_location(f"ghost_agent.{package}._before_5at_{name}",
                                                      old_src / "ghost_agent" / package / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        got.append(mod)
    pad, projects = got
    assert not hasattr(pad.Scratchpad, "is_loaded") and not hasattr(projects, "_whole_pad")
    yield pad.Scratchpad, projects
    for mod in got:
        sys.modules.pop(mod.__name__, None)


@pytest.mark.parametrize("seed", range(200, 212))
def test_n2_a_rollback_and_a_redeploy_anywhere_in_a_life_lose_no_note(tmp_path, old_code, seed):
    """World where it fails (R3-N2): a free-chat note hidden behind a project's is dropped when this version finds
    that other code wrote the file. The same walk, with stretches of the old code in it; what may differ after one
    is stated in `_live_under_the_old_code`: a note may return, none may vanish."""
    _random_walk(tmp_path, seed, steps=200, max_entries=4 if seed % 3 == 0 else 50, view=seed % 3 != 0, old=old_code)


def test_n2_the_walk_with_rollbacks_meets_the_note_it_is_for(tmp_path, old_code):
    """World where it fails: no rollback in the walk ever happens over a hidden free-chat note."""
    seen = set()
    for seed in (200, 201, 202):
        (tmp_path / str(seed)).mkdir()
        _random_walk(tmp_path / str(seed), seed, steps=120, max_entries=50, view=True, seen=seen, old=old_code)
    assert "a hidden free-chat note over a rollback" in seen


@pytest.mark.parametrize("visit", ["A", "B"])
def test_n2_a_hidden_free_chat_note_survives_a_rollback_with_a_project_visit(tmp_path, old_src, visit):
    """World where it fails (the reader's g.sh): `plan` in A and in free chat, the pad on A; under the old code one
    request in A (or only one in B), then free chat; this version starts again and drops the free-chat `plan` —
    text that existed nowhere else."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a, True)
    w.set("plan", "A's plan")
    w.go(None, True)
    w.set("plan", "free chat's, only here")
    w.go(a, True)
    _under_main(w, old_src, f"go(sys.argv[{2 if visit == 'A' else 3}]); go(None); assert sp.get('plan') is None")
    w.boot()
    w.check("after the redeploy")
    w.go(None, True)
    assert w.tool(action="get", key="plan") == "plan = free chat's, only here"
    w.visit_everything()


def test_n2_a_hidden_free_chat_note_stays_hidden_when_the_project_still_covers_it(tmp_path, old_src):
    """World where it fails: the old code leaves A's `plan` in the pad; the free-chat one is dropped, or shown in
    A over A's own."""
    w = World(tmp_path)
    a = w.pids[0]
    w.set("plan", "free chat's")
    w.go(a, True)
    w.set("plan", "A's plan")
    _under_main(w, old_src, "go(sys.argv[2]); sp.set('x', '1')")
    w.boot()
    w.notes[a]["x"] = "1"
    w.check("after the redeploy")
    w.go(a, True)
    assert w.tool(action="get", key="plan") == "plan = A's plan"
    w.visit_everything()


def _under_main(w, old_src, script):
    env = {**os.environ, "PYTHONPATH": str(old_src), "GHOST_HOME": str(w.dir / "home")}
    r = subprocess.run([sys.executable, "-c", _DRIVER + script, str(w.dir), *w.pids], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]


def test_n1_a_rollback_and_a_redeploy_lose_nothing(tmp_path, old_src):
    """World where it fails (the reader's rb_*.py; R2-N1): the old code moves A out of the pad; this version starts
    again, believes its own old record ("the pad holds A") and stores {} over A's notes. The free-chat `plan`
    hidden at the rollback is back though the old code deleted a later one: the accepted error (m7 is not fixed;
    the rule that dropped it lost notes that existed nowhere else, R3-N2)."""
    w, a, b = _with_notes(tmp_path, contact="Markos")
    w.sp.set("plan", "free plan", namespace=None)
    w.sp.set("plan", "A's plan", namespace=a)
    assert w.sp.parked_in_namespace(None) == {"plan": "free plan"}
    _under_main(w, old_src, """
A, B = sys.argv[2:4]
go(A); sp.set("todo", "written under the old code"); sp.delete("contact")
go(None); sp.set("plan", "rewritten"); sp.delete("plan"); sp.set("shopping", "milk")
go(B); sp.set("todo", "B's, under the old code")
""")
    w.boot()
    w.notes = {None: {"shopping": "milk", "plan": "free plan"}, a: {"todo": "written under the old code", "plan": "A's plan"},
               b: {"todo": "B's, under the old code"}, w.pids[2]: {}}
    w.check("after the redeploy")
    w.visit_everything()


def test_n1_an_emptiness_recorded_before_a_rollback_is_not_believed_after_it(tmp_path, old_src):
    """World where it fails: the owner emptied A here (recorded, not stored yet); under the old code A's stored
    note is read and another written; this version starts again and stores the emptiness it remembers."""
    w, a, b = _with_notes(tmp_path)
    w.delete("todo")
    assert w.sp.was_emptied(a)
    _under_main(w, old_src, """
go(sys.argv[2]); sp.set("hotel", "Aktis"); go(None)
""")
    w.boot()
    w.go(b, True)
    assert w.stored(a) == {"todo": "book the ferry", "hotel": "Aktis"}


def test_n1_a_hidden_project_note_does_not_go_over_what_the_old_code_stored(tmp_path, old_src):
    """World where it fails: A's `doctor` did not fit and is hidden; under the old code A's note is rewritten and
    stored; this version starts again and merges its old hidden copy over the newer one."""
    w = World(tmp_path, max_entries=2)
    a = w.pids[0]
    w.go(a, True)
    w.set("doctor", "Tuesday")
    w.go(None, True)
    w.set("f0", "x")
    w.set("f1", "y")
    w.go(a, True)
    assert w.sp.parked_in_namespace(a) == {"doctor": "Tuesday"}
    _under_main(w, old_src, """
go(sys.argv[2]); sp.set("doctor", "moved to Friday"); go(None)
""")
    w.boot()
    w.notes[a] = w.saved[a] = {"doctor": "moved to Friday"}
    w.check("after the redeploy", view=False)
    w.visit_everything()


@pytest.mark.parametrize("call", ["sp.set('new', '1')", "sp.set('todo', '1')", "sp.get('todo')", "sp.delete('todo')"])
def test_n1_every_write_of_the_old_code_marks_the_file(tmp_path, old_src, call):
    """World where it fails: one kind of write of the old code leaves no trace, and this version believes its own
    record of a file that is not the one it left."""
    w, a, b = _with_notes(tmp_path)
    assert w.disk("SELECT touched FROM scratchpad_state") == [(0,)]
    _under_main(w, old_src, "")
    assert w.disk("SELECT touched FROM scratchpad_state") == [(0,)]          # a start that changed nothing
    _under_main(w, old_src, call)
    assert w.disk("SELECT touched FROM scratchpad_state") == [(1,)]
    w.boot()
    assert w.sp.loaded_namespaces() == set()


def test_n1_a_plain_upgrade_and_a_plain_rollback(tmp_path, old_src):
    """World where it fails: the first start on the old version's file, or the old version's start on this one's,
    loses A's latest notes or free chat's."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    _under_main(w, old_src, """
go(None); sp.set("shopping", "milk")
go(sys.argv[2]); sp.set("todo", "v1"); go(None); go(sys.argv[2]); sp.set("todo", "v2")
""")
    w.boot()
    w.notes[None], w.notes[a] = {"shopping": "milk"}, {"todo": "v2"}
    w.check("after the upgrade")
    w.go(a, True)
    w.set("status", "phase 3")
    _under_main(w, old_src, """
assert dict(sp._data) == {"shopping": "milk", "todo": "v2", "status": "phase 3"}, dict(sp._data)
go(sys.argv[2])                          # (the old code loads A's stored notes over the newer ones: D-M1, its own)
assert set(sp._data) == {"shopping", "todo", "status"}, dict(sp._data)
""")


# ------------------------------------------------------------------ R2-N2, m6: a workspace load

def _app(tmp_path, monkeypatch, manager=None):
    import ghost_agent.api.routes as R
    from tests.test_5at_notes import _load_app
    monkeypatch.setattr(R, "_turns_in_flight", lambda a: 0)
    c, sb, store, sp = _load_app(tmp_path, manager)
    ctx = SimpleNamespace(scratchpad=sp, project_store=store, current_project_id=None, job_registry=None,
                          workspace_model=None, activity_log=None, conversation_key=None)
    return c, sb, store, sp, ctx


def _post(c, scratchpad=None, hidden=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("session.json", json.dumps({"chat_history": [], "scratchpad": scratchpad or {},
                                               **({"scratchpad_hidden": hidden} if hidden else {})}))
        z.writestr("sandbox/hello.txt", "from the archive")
    return c.post("/api/workspace/load", headers={"X-Ghost-Key": "k"},
                  files={"file": ("ws.zip", buf.getvalue(), "application/zip")})


@pytest.mark.parametrize("pad_on_a", [False, True])
def test_n2_a_load_never_puts_an_archives_notes_over_a_projects_newer_ones(tmp_path, monkeypatch, pad_on_a):
    """World where it fails (the reader's l1.py): the archive holds A's notes of the save. A is parked in its
    snapshot at the load: its old notes went into the pad and at the next move over the newer stored ones
    (R2-N2); or A is in the pad: a note deleted since the save came back beside its newer ones (m6)."""
    c, sb, store, sp, ctx = _app(tmp_path, monkeypatch)
    a, b, gone = store.create_project("Kos trip"), store.create_project("Invoices of Markos"), "0123456789ab"
    P._set_current(ctx, a)
    sp.set("todo", "NEW: ferry on the 14th")
    if not pad_on_a:
        P._set_current(ctx, None)
    note = lambda v, ns: {"value": v, "namespace": ns}             # noqa: E731
    sp.take_stored(gone, {"g0": "a note of a project that is gone"})
    r = _post(c, {"todo": note("OLD: ferry on the 12th", a), "draft": note("OLD, deleted since", a),
                  "shopping": note("eggs", None), "b1": note("B's only notes", b), "g1": note("x", gone)},
              hidden=[{"key": "todo", "value": "free todo", "namespace": None},
                      {"key": "b2", "value": "B's hidden one", "namespace": b}])
    j = r.json()
    assert r.status_code == 200 and j["status"] == "success", j
    skipped = {x["project"]: x["reason"] for x in j["scratchpad"]["skipped_projects"]}
    assert skipped == {a: "the project has notes of its own", gone: "no such project now"}
    assert a in j["note"] and gone in j["note"] and j["scratchpad"]["project_notes_restored"] == 2
    assert gone not in sp.loaded_namespaces()
    if pad_on_a:
        assert sp.get("todo") == "NEW: ferry on the 14th"           # the project's own note is the one shown
    for scope, want in ((b, {"b1": "B's only notes", "b2": "B's hidden one"}), (a, {"todo": "NEW: ferry on the 14th"}),
                        (None, {"shopping": "eggs", "todo": "free todo"})):
        P._set_current(ctx, scope)
        assert {k: sp.get(k) for k in sp.keys_in_namespace(scope)} == want, scope


def test_n2_a_store_that_cannot_be_read_skips_and_says_so(tmp_path, monkeypatch):
    """World where it fails: "could not be read" taken as "has no notes": the archive's notes are stored over the
    project's."""
    c, sb, store, sp, ctx = _app(tmp_path, monkeypatch)
    a = store.create_project("Kos trip")
    real = store.list_events
    store.list_events = lambda *x, **k: (_ for _ in ()).throw(RuntimeError("database is locked"))
    j = _post(c, {"todo": {"value": "OLD", "namespace": a}}).json()
    store.list_events = real
    assert j["scratchpad"]["skipped_projects"] == [
        {"project": a, "notes": 1, "reason": "the project store could not be read or written"}]
    P._set_current(ctx, a)
    assert sp.keys() == []


def test_n2_an_archives_notes_survive_a_stop_when_the_pad_said_emptied(tmp_path):
    """World where it fails: the pad still records "the owner emptied A" while the archive's notes are stored for
    it; a stop there, and the next request stores the emptiness over them."""
    w, a, b = _with_notes(tmp_path)
    w.delete("todo")
    P._snapshot_scratchpad(w.ctx, a)                               # A's emptiness is stored; the pad stays on it
    import ghost_agent.api.routes as R
    real = w.store.log_event

    def log_then_die(*x, **k):
        w.notes[a] = {"arch": "of the archive"}
        real(*x, **k)
        raise Kill()
    w.store.log_event = log_then_die
    with pytest.raises(Kill):
        R._restore_scratchpad_for_load(w.ctx, w.sp, {"scratchpad": {"arch": {"value": "of the archive",
                                                                             "namespace": a}}})
    w.store.log_event = real
    w.boot()
    w.go(b, True)
    w.visit_everything()


def test_the_loads_pad_work_runs_off_the_event_loop(tmp_path, monkeypatch):
    """World where it fails: the store reads and the pad's commits of a load run on the event loop — a locked
    database stops every other request for seconds (test_4gi's exemptions said "no IO")."""
    c, sb, store, sp, ctx = _app(tmp_path, monkeypatch)
    a = store.create_project("Kos trip")
    on_loop = []

    def seen(real):
        def f(*x, **k):
            try:
                asyncio.get_running_loop()
                on_loop.append(real.__name__)
            except RuntimeError:
                on_loop.append(None)
            return real(*x, **k)
        return f
    sp._commit, store.list_events, store.log_event = seen(sp._commit), seen(store.list_events), seen(store.log_event)
    assert _post(c, {"x": "1", "t": {"value": "2", "namespace": a}}).json()["status"] == "success"
    assert len(on_loop) >= 3 and set(on_loop) == {None}


# ------------------------------------------------------------------ R2-N3: live work, through the real supervisors

@pytest.mark.parametrize("label, container, alive, row, job, refused", [
    ("no container, an old row", None, (), {}, None, False),
    ("a stopped container, an old row", "exited", (4242,), {}, None, False),
    ("a stopped container, a row recorded dead", "exited", (), {"dead_since": 1.0}, None, False),
    ("a stopped container, a job recorded running", "exited", (), None, "running", False),
    ("running, the service is dead", "running", (), {}, None, False),
    ("running, recorded dead and unreadable now", "running", None, {"dead_since": 1.0}, None, False),
    ("running, recorded dead and alive", "running", (4242,), {"dead_since": 1.0}, None, True),
    ("running, recorded dead and dead", "running", (), {"dead_since": 1.0}, None, False),
    ("running, nothing", "running", (), None, None, False),
    ("running, a finished job", "running", (), None, "done", False),
    ("running, the service is alive", "running", (4242,), {}, None, True),
    ("running, the service cannot be read", "running", None, {}, None, True),
    ("running, a job runs", "running", (), None, "running", True),
])
def test_n3_only_work_alive_in_a_running_container_refuses_a_load(tmp_path, monkeypatch, label, container, alive,
                                                                  row, job, refused):
    """World where it fails (the reader's h1.py): the container is stopped — nothing runs in it — and one old
    service row, even one recorded dead, refused every load (409) until the owner edited the registry by hand.
    Real `ServiceSupervisor` and `SandboxJobSupervisor`; only docker is a stub."""
    from tests.test_4xd_x2_services_jobs import SB, _row, _write_reg
    root = Path(tmp_path).resolve() / "sandbox"
    mgr = SB(root, container=container is not None, alive=alive or ())
    if container:
        mgr.container.status = container
    if alive is None:                                              # every exec in the sandbox fails (Tor egress down)
        def down(*x, **k):
            raise RuntimeError("sandbox exec refused")
        mgr.execute = down
    root_made = root.exists() and not root.rmdir()                 # `_load_app` makes it
    c, sb, store, sp, ctx = _app(tmp_path, monkeypatch, mgr)
    assert root_made and sb == root
    if row is not None:
        _write_reg(sb, {"web": _row("web", token="w" * 32, **row)})
    if job:
        (sb / ".jobs").mkdir()
        (sb / ".jobs" / "registry.json").write_text(json.dumps({"job-0a1b2c3d": {
            "id": "job-0a1b2c3d", "command": "sleep 60", "pid": 77, "state": job, "promoted_at": 1.0,
            "started_at": 1.0, "deadline_at": 9e9, "container_id": "x"}}))
        from ghost_agent.sandbox.jobs import get_job_supervisor
        assert [e["state"] for e in get_job_supervisor(mgr).list_entries()] == [job], "the row must be a valid one"
    (sb / "report.txt").write_text("the owner's file")
    sp.set("free_note", "kept when refused")
    r = _post(c)
    if refused:
        assert r.status_code == 409 and "Nothing was changed" in r.json()["error"], (label, r.json())
        assert (sb / "report.txt").exists() and sp.get("free_note") and not (sb / "hello.txt").exists()
    else:
        assert r.status_code == 200 and (sb / "hello.txt").exists(), (label, r.json())


# ------------------------------------------------------------------ R2-N4, R3-N3: forget names every note, deletes none

def test_n4_a_forget_names_a_hidden_note_and_the_place_it_lives_in(tmp_path):
    """World where it fails (d1, d2): the name is in a free-chat note hidden behind the project's note of the same
    key — "nothing found", and it came back into view after the project was left. Or (R3-N3) the forget deletes
    the whole note, a trip plan with a booking number, because it names someone."""
    for project_too in (False, True):
        d = tmp_path / str(project_too)
        d.mkdir()
        w = World(d)
        a = w.pids[0]
        w.go(a, True)
        w.set("contact", f"{NAME} office, room 4" if project_too else "ferry office")
        w.go(None, True)
        w.set("contact", f"Dr {NAME} at the Kos clinic, booking 8841")
        w.set("shopping", "eggs")
        w.go(a, True)
        out = w.forget()
        assert ("1 note(s) of mine name it — kept: 'contact'. The scratchpad tool deletes them." in out) is project_too
        assert "1 note(s) that are not in view here name it — kept: 'contact' (free chat). To delete one" in out
        w.check("after the forget")
        w.delete_what_was_named()
        w.boot()
        w.visit_everything()


def test_n4_a_forget_names_a_project_note_that_did_not_fit_and_one_of_a_project_not_in_the_pad(tmp_path):
    """World where it fails (d3): the pad is full, the project's note with the name was never shown — it came into
    view as soon as there was room. And (d4) a project the pad is not on: its notes are in its stored snapshot
    only. Each is named with its project, and is deleted there."""
    w = World(tmp_path, max_entries=3)
    a, b = w.pids[:2]
    w.go(b, True)
    w.set("payer", f"{NAME} pays")
    w.go(a, True)
    w.set("doctor", f"{NAME}, Tuesday")
    w.set("a2", "x")
    w.go(None, True)
    for i in range(3):
        w.set(f"f{i}", "free")
    w.go(a, True)
    assert "doctor" in w.sp.parked_in_namespace(a)
    out = w.forget()
    assert "'doctor' (project 'Kos trip')" in out and "'payer' (project 'Invoices of Markos')" in out
    w.delete_what_was_named()
    w.visit_everything()


def test_n4_the_runtimes_own_keys_are_not_named_as_hidden_notes(tmp_path):
    """World where it fails: an older snapshot or an archive holds a `proj::` or a turn-checkpoint key with the
    word in it; the owner is told to delete it, and the scratchpad tool refuses."""
    w = World(tmp_path)
    a = w.pids[0]
    ProjectStore.log_event(w.store, a, None, "scratchpad_snapshot",
                           {"keys": {f"proj::x::{NAME}": "1", "_checkpoint_t15": f"about {NAME}"}})
    w.sp.park("__marker__", NAME, None)
    w.sp.park("_swarm_task_id::x", NAME, a)
    assert w.forget() == ""


def test_n4_a_store_that_cannot_be_read_still_names_what_the_pad_holds(tmp_path):
    """World where it fails: the project store is locked and the whole answer about the notes is lost with it."""
    from ghost_agent.tools.forget_said import Matcher, forget_said
    w = World(tmp_path)
    a = w.pids[0]
    w.set("contact", f"Dr {NAME}")
    w.go(a, True)
    w.set("contact", f"{NAME} office")
    w.store.list_projects = lambda *x, **k: (_ for _ in ()).throw(RuntimeError("database is locked"))
    out = "\n".join(asyncio.run(forget_said(Matcher(NAME), NAME, scratchpad=w.sp, project_store=w.store)))
    assert "kept: 'contact'. The" in out and "'contact' (free chat)" in out and "⚠️ Scratchpad" in out


def test_n4_the_forget_tool_reaches_the_projects_notes(tmp_path, words):
    """World where it fails: the tool does not hand the project store to the forget — the notes of a project the
    pad is not on are not named, and a hidden one carries an id where its project's title belongs."""
    w = World(tmp_path)
    w.go(w.pids[0], True)
    w.set("contact", f"{NAME} office")
    w.go(None, True)
    words.pad = w.sp
    out = _forget(words, NAME, project_store=w.store)
    assert "'contact' (project 'Kos trip')" in out, out


# ------------------------------------------------------------------ the minors

def test_m1_notes_written_while_the_stored_ones_could_not_be_read_are_merged(tmp_path):
    """World where it fails (r1.py): the store is locked when A's request starts; the model writes one note; the
    next request is B's — A's snapshot became that one note. Merged now, the pad's value first per key."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(a, True)
    w.set("contact", "Markos")
    w.set("status", "phase 1")
    w.go(None, True)
    w.read_fails = True
    w.go(a, True)
    w.set("status", "phase 2")
    w.set("hotel", "Aktis")
    w.go(b, True)                                                  # still unreadable: nothing may be stored
    assert w.saved[a] == {"contact": "Markos", "status": "phase 1"}
    w.read_fails = False
    w.go(None, True)
    assert w.stored(a) == {"contact": "Markos", "status": "phase 2", "hotel": "Aktis"}
    w.visit_everything()


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("a_day", [False, True])
def test_r3n1_each_project_has_its_own_note_of_a_key_free_chat_has_too(tmp_path, restart, a_day):
    """World where it fails (the reader's a.sh and g.sh): free chat has a `todo`; every project that sets `todo`
    wrote THAT note, so B replaced A's list and free chat's; and the project's text lived 24 hours."""
    w = World(tmp_path)
    a, b = w.pids[:2]

    def pause():
        if restart:
            w.boot()
        if a_day:
            w.disk()                                             # (the file exists; its ages are moved below)
            c = sqlite3.connect(w.dir / "mem" / "scratchpad.db")
            c.execute("UPDATE scratchpad SET accessed_at = accessed_at - 90000")
            c.execute("UPDATE scratchpad_parked SET parked_at = parked_at - 90000")
            c.commit()
            c.close()
            w.a_day_passes()
    note = "(this project's note; free chat has its own 'todo', unchanged)"
    w.set("todo", "FREE: buy stamps")
    w.go(a, True)
    assert w.tool(action="get", key="todo") == "todo = FREE: buy stamps"          # read in a project: shown
    assert w.set("todo", "A: book ferry") == f"Stored: todo = A: book ferry {note}"
    pause()
    w.go(b, True)
    if a_day:
        w.go(None, True)
        w.set("todo", "FREE: buy stamps")
        w.go(b, True)
    assert w.tool(action="get", key="todo") == "todo = FREE: buy stamps"
    assert w.set("todo", "B: send invoice 7") == f"Stored: todo = B: send invoice 7 {note}"
    w.check()
    pause()
    for scope, want in ((a, "A: book ferry"), (b, "B: send invoice 7"), (None, None if a_day else "FREE: buy stamps")):
        w.go(scope, True)
        got = w.tool(action="get", key="todo")
        assert got == (f"todo = {want}" if want else "Error: 'todo' not found."), scope
    w.check()


def test_r3n1_the_answer_does_not_name_a_free_chat_note_that_has_expired(tmp_path):
    """World where it fails: the hidden free-chat note is past its 24 hours; "free chat has its own" is untrue."""
    w = World(tmp_path)
    w.set("todo", "FREE")
    w.go(w.pids[0], True)
    w.set("todo", "A")
    w.sp._parked[("", "todo")] = ("FREE", w.sp._parked[("", "todo")][1] - 90000)
    assert w.tool(action="set", key="todo", value="A2") == "Stored: todo = A2"


def test_r3n1_clear_in_a_project_clears_the_projects_notes_and_says_what_is_still_shown(tmp_path):
    """World where it fails: the project's `todo` was free chat's note, so `clear` left it; or the clear uncovers
    free chat's `todo` and the answer says nothing of it."""
    w = World(tmp_path)
    a = w.pids[0]
    w.set("todo", "FREE")
    w.go(a, True)
    w.set("todo", "A")
    w.set("hotel", "Aktis")
    w.sp.set("_session_count", "the runtime's", namespace=None)    # a system key is no free-chat note
    out = w.tool(action="clear")
    assert "Cleared 2 note(s)" in out and "The free-chat notes were kept too and are still shown here: todo." in out
    assert w.tool(action="list") == "todo: FREE"
    w.sp._timestamps["todo"] -= 90000                            # past its lifetime: not in the listing either
    assert "still shown" not in w.tool(action="clear") and w.tool(action="list") == "Scratchpad is empty."
    w.go(None, True)
    assert w.stored(a) == {} and "still shown" not in w.tool(action="clear")


def test_m2_a_key_the_project_has_out_of_view_is_the_projects(tmp_path):
    """World where it fails: the project's own `plan` is hidden at the moment of the write (free chat's is shown):
    the write changed free chat's, and the project kept its old one."""
    sp = Scratchpad(persist_path=tmp_path / "s.db")
    sp.set("plan", "free chat's", namespace=None)
    sp.park("plan", "A's, old", "aaaaaaaaaaaa")
    sp.active_namespace = "aaaaaaaaaaaa"
    sp.set("plan", "A's, new")
    assert sorted((n["value"], n["namespace"]) for n in sp.all_notes()) == [
        ("A's, new", "aaaaaaaaaaaa"), ("free chat's", None)]


def test_m3_the_delete_says_which_note_is_shown_now(tmp_path):
    """World where it fails: "Deleted 'contact'." — and the next listing shows a `contact`, never explained."""
    w = World(tmp_path)
    a = w.pids[0]
    w.go(a, True)
    w.set("contact", "ferry office")
    w.go(None, True)
    w.set("contact", "Elena")
    w.go(a, True)
    out = w.tool(action="delete", key="contact")
    assert "the free-chat note" in out and "contact = Elena" in out
    assert w.tool(action="delete", key="contact") == "Deleted 'contact'."
    assert "not found" in w.tool(action="delete", key="contact")


def test_m4_a_slot_the_model_freed_is_the_models(tmp_path):
    """World where it fails: the pad is full and hides a note; "delete f0, then set new" — the hidden note took
    the slot at the delete and the set was refused again. It is shown at the next request, if there is room."""
    w = World(tmp_path, max_entries=3)
    a = w.pids[0]
    w.go(a, True)
    w.set("a1", "one")
    w.go(None, True)
    for i in range(3):
        w.set(f"f{i}", "free")
    w.go(a, True)
    assert w.set("new", "x").startswith("Error")
    w.delete("f0")
    assert w.set("new", "x").startswith("Stored")
    w.delete("f1")
    w.go(a, True)
    assert w.sp.get("a1") == "one"
    w.visit_everything()


def test_m5_free_chat_hides_another_projects_waiting_notes_and_tries_again(tmp_path):
    """World where it fails: A's snapshot could not be stored; its notes were shown in free chat, and no later
    free-chat request tried again."""
    w, a, b = _with_notes(tmp_path, contact="Markos")
    w.snapshots_fail(True)
    w.go(None, True)
    w.set("shopping", "eggs")
    assert w.tool(action="list") == "shopping: eggs"
    assert "not found" in w.tool(action="get", key="contact") and "not found" in w.tool(action="delete", key="contact")
    w.check()
    w.go(None, True)
    assert w.held(a) == {"todo": "book the ferry", "contact": "Markos"}
    w.snapshots_fail(False)
    w.go(None, True)                                               # the same conversation, no switch
    assert w.held(a) == {} and w.stored(a) == {"todo": "book the ferry", "contact": "Markos"}


def test_m5_the_free_chat_note_is_shown_also_while_the_projects_cannot_be_read(tmp_path):
    """World where it fails: B's notes wait in the pad (their snapshot failed) and B's `plan` stands over free
    chat's; A is entered and its stored notes cannot be read: free chat's `plan` was not shown in A."""
    w = World(tmp_path)
    a, b = w.pids[:2]
    w.go(b, True)
    w.set("plan", "B's")
    w.go(None, True)
    w.set("plan", "free chat's")
    w.go(b, True)
    w.write_fails = w.read_fails = True
    w.go(a, True)
    assert w.held(b) == {"plan": "B's"} and not w.sp.is_loaded(a)
    assert w.tool(action="get", key="plan") == "plan = free chat's"
    w.visit_everything()


def test_a_free_chat_note_is_in_view_right_after_a_restart(tmp_path):
    """World where it fails: the process stops while the pad is on A, whose `plan` hides free chat's; until the
    first request a reader of the pad sees A's note as hidden and free chat's not at all."""
    w = World(tmp_path)
    a = w.pids[0]
    w.go(a, True)
    w.set("plan", "A's")
    w.go(None, True)
    w.set("plan", "free chat's")
    w.go(a, True)
    w.boot()
    assert w.visible("plan") == "free chat's"
    w.check()
