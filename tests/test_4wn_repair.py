"""§4WN — the live repair script (scripts/repair_4wn_live.py). Fictional data:
Elena, "Kaledonias 83, Kalopetres 10101"."""
import importlib.util
import sqlite3
from pathlib import Path

from ghost_agent.memory.episodes import EpisodicMemory
from ghost_agent.memory.profile import ProfileMemory
from ghost_agent.memory.recall_rules import owner_index

_SPEC = importlib.util.spec_from_file_location(
    "repair_4wn_live", Path(__file__).resolve().parents[1] / "scripts" / "repair_4wn_live.py")
repair = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(repair)


def _world(tmp_path):
    pm = ProfileMemory(tmp_path)
    pm.update("root", "name", "Elena")
    pm.update("root", "address", "Kaledonias 83, Kalopetres 10101")
    em = EpisodicMemory(tmp_path)
    return pm, em


def _raw_insert(em, trigger, outcome, args="{}", result="ok"):
    """An episode written BEFORE the writer masked hidden values (no profile)."""
    em.record_episode(trigger=trigger, context="", outcome=outcome, success=True,
                      actions=[{"tool": "file_system", "args": {}, "result": result}])
    with sqlite3.connect(em.db_path) as c:
        eid = c.execute("SELECT max(id) FROM episodes").fetchone()[0]
        c.execute("UPDATE episode_actions SET tool_args = ? WHERE episode_id = ?", (args, eid))
    return eid


def test_old_rows_holding_a_hidden_value_are_found_field_by_field(tmp_path):
    """world: 4 live episodes held the home address verbatim in their outcome
    (written before the C7 mask); the dry run names ids and fields only."""
    pm, em = _world(tmp_path)
    a = _raw_insert(em, "print my label", "Done: Elena, Kaledonias 83, Kalopetres 10101")
    b = _raw_insert(em, "what time is it", "It is noon.")
    _raw_insert(em, "write the letter", "ok", args='{"content": "Kaledonias 83"}')
    eps, acts = repair.hidden_value_rows(em.db_path, owner_index(pm).scrub_hidden)
    assert [i for i, _ch in eps] == [a] and set(eps[0][1]) == {"outcome"}
    assert b not in [i for i, _ in eps]
    assert len(acts) == 1 and "Kaledonias" not in acts[0][1]


def test_only_the_listed_probe_openings_are_probes(tmp_path):
    """world: four diagnostic probes from before the probe wall held ~185 usage
    credits each and would be evicted last; an owner's own sandbox request is no probe."""
    _pm, em = _world(tmp_path)
    p = _raw_insert(em, "In the sandbox, run: cat /tmp/nope_zzz_verify.txt — retry once if it fails", "no such file")
    o = _raw_insert(em, "In the sandbox, run my kedros build script", "built")
    assert repair.probe_episodes(em.db_path) == [p]
    assert o not in repair.probe_episodes(em.db_path)


def test_r3_the_dry_run_leaves_the_database_file_untouched(tmp_path, monkeypatch, capsys):
    """r3 world: the dry run opened the episode store, which MIGRATES it (ADD COLUMN)
    — a write beside the running agent, without the writer lock."""
    import hashlib
    mem = tmp_path / "system" / "memory"
    mem.mkdir(parents=True)
    pm = ProfileMemory(mem)
    pm.update("root", "name", "Elena")
    with sqlite3.connect(mem / "episodic_memory.db") as c:   # an old store: no `topic` column
        c.execute("CREATE TABLE episodes (id INTEGER PRIMARY KEY, trigger TEXT, context TEXT, outcome TEXT)")
        c.execute("CREATE TABLE episode_actions (episode_id INTEGER, tool_args TEXT, result TEXT)")
        c.execute("INSERT INTO episodes VALUES (1, 'hello', '', 'hi')")
    before = hashlib.md5((mem / "episodic_memory.db").read_bytes()).hexdigest()
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    assert repair.main([]) == 0
    assert hashlib.md5((mem / "episodic_memory.db").read_bytes()).hexdigest() == before
    assert "(dry run)" in capsys.readouterr().out


def test_r3_stored_arguments_are_masked_value_by_value():
    """r3 world: the repair ran the mask over stored JSON, where an escaped newline
    before the street defeats the patterns."""
    import json
    scrub = lambda s: s.replace("Kaledonias 83", "[home address]")   # noqa: E731
    stored = json.dumps({"content": "Elena\nKaledonias 83\nKalopetres"})
    assert "Kaledonias" not in repair._scrub_args(stored, scrub)
    assert repair._scrub_args('{"path": "a.txt"}', scrub) == '{"path": "a.txt"}'


def test_r9_a_wrong_home_writes_nothing(tmp_path, monkeypatch):
    """r9 world: with a wrong GHOST_HOME the ProfileMemory constructor wrote a default
    profile there, even on a dry run."""
    import pytest
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    with pytest.raises(SystemExit):
        repair.main([])
    assert not any(tmp_path.rglob("*")), list(tmp_path.rglob("*"))


def test_battery_the_repair_masks_the_lesson_and_escaped_text(tmp_path):
    """P6 + P5: an old row holding the address in its LESSON, and one holding it after a
    literal JSON escape ("…\\nKaledonias 83"), are both found by the repair."""
    pm, em = _world(tmp_path)
    a = _raw_insert(em, "post the parcel", "done")
    b = _raw_insert(em, "print it", "ok")
    with sqlite3.connect(em.db_path) as c:
        c.execute("UPDATE episodes SET lesson = ? WHERE id = ?", ("use Kaledonias 83, Kalopetres 10101", a))
        c.execute("UPDATE episodes SET outcome = ? WHERE id = ?", ('{"to": "Elena\\nKaledonias 83"}', b))
    from ghost_agent.memory.episodes import _with_escapes
    eps, _acts = repair.hidden_value_rows(em.db_path, _with_escapes(owner_index(pm).scrub_hidden))
    found = dict(eps)
    assert "lesson" in found.get(a, ()), eps
    assert "outcome" in found.get(b, ()), eps


def test_battery_stored_arguments_need_the_per_value_mask():
    """P3: masked as plain JSON text, an escaped newline before the street ("\\nKaledonias")
    defeats a word-boundary pattern — the repair masks each value."""
    import json
    import re
    rx = re.compile(r"(?<!\w)Kaledonias 83")
    scrub = lambda s: rx.sub("[home address]", s)   # noqa: E731
    stored = json.dumps({"content": "Elena\nKaledonias 83\nKalopetres"})
    assert "Kaledonias" not in repair._scrub_args(stored, scrub)


def test_battery_the_dry_run_finds_an_address_after_a_literal_escape(tmp_path, monkeypatch, capsys):
    """P5: main() must mask through the decoded view — "Elena\\nKaledonias 83" stored as
    text (a JSON escape copied into an outcome) is missed by the plain patterns."""
    mem = tmp_path / "system" / "memory"
    mem.mkdir(parents=True)
    pm = ProfileMemory(mem)
    pm.update("root", "name", "Elena")
    pm.update("root", "address", "Kaledonias 83, Kalopetres 10101")
    em = EpisodicMemory(mem)
    eid = _raw_insert(em, "print it", "ok")
    with sqlite3.connect(em.db_path) as c:
        c.execute("UPDATE episodes SET outcome = ? WHERE id = ?", ('{"to": "Elena\\nKaledonias 83"}', eid))
    monkeypatch.setenv("GHOST_HOME", str(tmp_path))
    assert repair.main([]) == 0
    assert f"({eid}, ['outcome'])" in capsys.readouterr().out
