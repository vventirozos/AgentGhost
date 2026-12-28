"""§5AT, store slice: the project store's folder, file map, change log and delete.

Every test names the world in which it fails. Nothing here reads source text: each one runs the store (or the
tool) on a real folder and a real database and looks at what is on disk and in the rows afterwards.
"""
import json
import os
import shutil
import sqlite3
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.core import erase_all as EA
from ghost_agent.memory import projects as P
from ghost_agent.memory.projects import ProjectStore
from ghost_agent.memory.scratchpad import Scratchpad
from ghost_agent.tools.projects import tool_manage_projects
from ghost_agent.utils.logging import request_id_context

SECRET = "Markos owes Elena 4000 euro so add a debts page"


@pytest.fixture
def env(tmp_path):
    home = tmp_path / "home"
    mem, sb = home / "system" / "memory", home / "sandbox"
    sb.mkdir(parents=True)
    P._PENDING_CHANGES.clear()
    store = ProjectStore(mem, sandbox_root=sb)
    yield SimpleNamespace(home=home, mem=mem, sb=sb, store=store)
    P._PENDING_CHANGES.clear()


def _ctx(store, tmp_path):
    return SimpleNamespace(project_store=store, scratchpad=Scratchpad(persist_path=tmp_path / "sp.db"),
                           graph_memory=None, contradiction_log=None, current_project_id=None,
                           llm_client=None, args=SimpleNamespace(model="m"))


def _ready(store, pid):
    """The first plan is finished in its own request, so later requests are changes."""
    tok = request_id_context.set("req-plan-" + pid)
    try:
        t = store.add_task(pid, "build")
        store.update_task(t, status="DONE")
    finally:
        request_id_context.reset(tok)
    P.flush_change_log("req-plan-" + pid)
    return t


def _owner_request(store, pid, rid, fn, ask="please change it", reply="done."):
    tok = request_id_context.set(rid)
    try:
        P.note_request_ask(rid, ask)
        P.watch_project(store, pid, write=True, evidence=True)
        fn()
    finally:
        request_id_context.reset(tok)
    return P.flush_change_log(rid, reply)


def _tree(root: Path):
    """Every entry under ``root``: its kind, bytes and permission bits (no link followed)."""
    out = {}
    for dp, dirs, files in os.walk(root):
        for n in dirs + files:
            p = Path(dp) / n
            st = os.lstat(p)
            out[p.relative_to(root).as_posix()] = (
                stat.S_IFMT(st.st_mode), stat.S_IMODE(st.st_mode),
                p.read_bytes() if stat.S_ISREG(st.st_mode) else b"")
    return out


def _trash(home: Path):
    return [p for p in home.rglob("*-deleted-*")]


# --------------------------------------------------------------------------- S-M1: the folder of project X


def _two_projects_a_linked_to_b(env, released=False):
    """B is Elena's thesis (a deliverable, a change, its own map and log). A's folder is then replaced by a
    RELATIVE link to B's, as a program in the sandbox can do (`rm -rf A; ln -s <B> A`)."""
    s, sb = env.store, env.sb
    a, b = s.create_project("A-site", goal="a site"), s.create_project("B-thesis", goal="Elena's thesis")
    tb = s.add_task(b, "write")
    (sb / "projects" / b / "thesis.md").write_text("Elena's thesis")
    (sb / "projects" / b / "notes").mkdir()
    (sb / "projects" / b / "notes" / "kos.txt").write_text("Kefalos, Zia")
    s.register_file_artifact(tb, "thesis.md", "the thesis")
    s.add_change(b, ask="tighten chapter 2", changed=["thesis.md"])
    ta = _ready(s, a)                                           # A's plan is done: its later requests are changes
    s.register_file_artifact(ta, "ghost.txt", "a file A recorded and never wrote")
    if released:
        s.update_project(a, status="RELEASED")
    shutil.rmtree(sb / "projects" / a)
    os.symlink(b, sb / "projects" / a)
    assert (sb / "projects" / a / "thesis.md").read_text() == "Elena's thesis"      # the link works
    return a, b


async def _site_create_version(env, a, tmp_path):
    out = json.loads(await tool_manage_projects(_ctx(env.store, tmp_path), action="create_version",
                                                project_id=a, description="next"))
    fork = env.sb / "projects" / out["project"]["id"]
    assert not (fork / "thesis.md").exists() and not (fork / "notes").exists(), \
        "the fork of A holds B's files"


async def _site_clone(env, a, tmp_path):
    out = json.loads(await tool_manage_projects(_ctx(env.store, tmp_path), action="clone",
                                                project_id=a, title="Copy of A"))
    new = (out.get("project") or {}).get("id") or out.get("new_project_id") or out.get("project_id")
    assert new and new != a
    fork = env.sb / "projects" / new
    assert not (fork / "thesis.md").exists() and not (fork / "notes").exists(), "the copy of A holds B's files"


def _site_request_with_a_write(env, a):
    def _write():                                               # as the sandbox sees it: a write "in A"
        (env.sb / "projects" / a / "thesis.md").write_text("Elena's thesis")    # same bytes: B's tree is unchanged
        P.note_change_write(env.store, a, "page.html")
    _owner_request(env.store, a, "r-linked", _write)


#: every host-side user of "the folder of project A", by name → (call, what it must answer for A; ... = anything)
SITES = {
    "project_folder": (lambda e, a: e.store.project_folder(a), None),
    "module project_folder": (lambda e, a: P.project_folder(e.store, a), None),
    "_project_root (the change log's folder diff)": (lambda e, a: P._project_root(e.store, a), None),
    "ensure_workspace": (lambda e, a: e.store.ensure_workspace(a), None),
    "folder_layout": (lambda e, a: P.folder_layout(e.store, a), []),
    "describe_file (writes PROJECT_MAP.md)": (lambda e, a: e.store.describe_file(a, "index.html", "A's page"), ...),
    "render_project_map": (lambda e, a: e.store.render_project_map(a), None),
    "add_change (writes PROJECT_CHANGES.md)": (
        lambda e, a: e.store.add_change(a, ask="A's change", added=["index.html"]), ...),
    "render_changelog": (lambda e, a: e.store.render_changelog(a), None),
    "set_release (writes RELEASE.md)": (lambda e, a: e.store.set_release(a, {"version": 1, "directions": "run"}), ...),
    "render_release_md": (lambda e, a: (e.store.set_release(a, {"version": 1}), e.store.render_release_md(a))[1], None),
    "set_workspace_readonly(True)": (lambda e, a: e.store.set_workspace_readonly(a, True), 0),
    "set_workspace_readonly(False)": (lambda e, a: e.store.set_workspace_readonly(a, False), 0),
    "missing_deliverables": (lambda e, a: e.store.missing_deliverables(a), set()),
    "files_not_on_disk": (lambda e, a: e.store.files_not_on_disk(a, ["ghost.txt", "thesis.md"]), set()),
    "forget_removed_files": (lambda e, a: e.store.forget_removed_files(a, ["ghost.txt"]), 0),
    "a request that writes (snapshot, diff, flush)": (_site_request_with_a_write, ...),
    "delete_project(hard)": (lambda e, a: e.store.delete_project(a, hard=True), True),
}


@pytest.mark.parametrize("site", sorted(SITES))
def test_SM1_no_user_of_a_project_folder_works_in_the_folder_a_link_points_at(env, site):
    """World where it fails: `projects/<A>` is a link to `<B>` and this site resolves it (or `stat`s / walks /
    writes through it) — A's map, change log or RELEASE.md replace B's, B's files are made read-only, B's
    files are reported as A's, or a delete of A moves B's folder to the trash."""
    a, b = _two_projects_a_linked_to_b(env)
    before = _tree(env.sb / "projects" / b)
    call, want = SITES[site]
    got = call(env, a)
    assert _tree(env.sb / "projects" / b) == before, f"{site} changed the folder of ANOTHER project"
    if want is not ...:
        assert got == want, f"{site} answered {got!r} for a project whose folder is a link"
    assert env.store.get_project(b) and env.store.list_deliverables(b) == ["thesis.md"]
    assert not _trash(env.home), f"{site} moved something to the trash"


@pytest.mark.parametrize("site", [_site_create_version, _site_clone])
async def test_SM1_a_copy_of_a_project_never_copies_the_folder_a_link_points_at(env, tmp_path, site):
    """World where it fails: create_version / clone read the parent's recorded folder with `is_dir()` and copy
    from it — a link there hands the files of ANOTHER project to the new one."""
    a, b = _two_projects_a_linked_to_b(env, released=site is _site_create_version)
    before = _tree(env.sb / "projects" / b)
    await site(env, a, tmp_path)
    assert _tree(env.sb / "projects" / b) == before


def test_SM1_delete_of_the_linked_project_takes_the_link_and_nothing_of_the_other(env):
    """World where it fails: hard delete resolves `projects/<A>` → B's folder goes to the trash under A's
    name and B keeps its rows with no files; or the link is left behind as a folder nobody owns."""
    a, b = _two_projects_a_linked_to_b(env)
    assert env.store.delete_project(a, hard=True) is True
    assert env.store.get_project(a) is None and env.store.get_project(b)
    assert (env.sb / "projects" / b / "thesis.md").read_text() == "Elena's thesis"
    assert not os.path.lexists(env.sb / "projects" / a), "the link stayed"
    assert env.store.deleted_folder(a) == "none" and not _trash(env.home)


def test_SM1_the_release_check_does_not_count_another_projects_files(env):
    """World where it fails: the release rehearsal asks `is_dir()` of the recorded folder and then looks for
    the deliverables through the link — "all 2 deliverable(s) present", found in another project's folder."""
    from ghost_agent.tools.projects import _deliverables_check
    a, b = _two_projects_a_linked_to_b(env)
    t = env.store.add_task(a, "write")
    env.store.register_file_artifact(t, "thesis.md", "A says it wrote this")     # it exists — in B
    (env.sb / "projects" / b / "ghost.txt").write_text("in B too")              # so does A's other deliverable
    ok, checks = _deliverables_check(env.store, a)
    assert ok is False and "does not exist" in " ".join(checks)
    ok_b, checks_b = _deliverables_check(env.store, b)                           # B itself is fine
    assert ok_b is True, checks_b


def test_SM1_a_row_that_records_another_place_has_no_folder(env, tmp_path):
    """World where it fails: a row whose `workspace_dir` is not `projects/<its id>` (a path somebody stored)
    is used as the project's folder — the store makes folders, writes its map and its log there."""
    s = env.store
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "keep.txt").write_text("k")
    a = s.create_project("Custom", workspace_dir=str(other))
    assert s.ensure_workspace(a) is None
    assert s.describe_file(a, "x.py", "x") and s.add_change(a, ask="q", added=["x.py"])
    assert s.render_project_map(a) is None and s.render_changelog(a) is None
    assert s.set_workspace_readonly(a, True) == 0
    (env.sb / "projects" / a).mkdir(parents=True)               # a folder at the id's place the row does not name
    (env.sb / "projects" / a / "whose.txt").write_text("?")
    assert s.delete_project(a, hard=True) is True
    assert sorted(p.name for p in other.iterdir()) == ["keep.txt"] and s.deleted_folder(a) == "none"
    assert (env.sb / "projects" / a / "whose.txt").is_file() and not _trash(env.home)
    # a recorded place INSIDE the sandbox that is not projects/<id>: the owner's notes are not made read-only
    notes = env.sb / "notes"
    notes.mkdir()
    (notes / "n.txt").write_text("owner notes")
    b = s.create_project("Notes", workspace_dir=str(notes))
    assert s.set_workspace_readonly(b, True) == 0
    (notes / "n.txt").write_text("still writable")
    assert s.describe_file(b, "n.txt", "x") and sorted(p.name for p in notes.iterdir()) == ["n.txt"]


def test_SM1_what_project_folder_answers(env, tmp_path):
    """World where it fails: the one function accepts a link, an id that is not one plain name, a `projects`
    folder that is itself a link, or a row that records some other place — or refuses an ordinary project."""
    s, sb = env.store, env.sb
    a = s.create_project("A")
    assert s.project_folder(a) == sb / "projects" / a                           # an ordinary folder
    assert s.project_folder(a.upper()) == sb / "projects" / a                   # an id the model re-cased
    shutil.rmtree(sb / "projects" / a)
    assert s.project_folder(a) == sb / "projects" / a                           # not there yet: still its place
    (sb / "notes").mkdir()
    for bad in ("", " ", ".", "..", "../notes", "a/b", "notes/..", "/etc", "x" * 65, "a b", "a\x00b"):
        assert s.project_folder(bad) is None, bad
    assert s.project_folder(a, recorded=str(sb / "projects" / a)) == sb / "projects" / a
    assert s.project_folder(a, recorded=str(tmp_path / "elsewhere")) is None    # the row names another place
    assert s.project_folder(a, recorded=str(sb / "notes")) is None
    (sb / "projects" / a).write_text("a file, not a folder")
    assert s.project_folder(a) is None
    os.remove(sb / "projects" / a)
    os.symlink(sb / "notes", sb / "projects" / a)                               # an ABSOLUTE link inside the sandbox
    assert s.project_folder(a) is None
    os.remove(sb / "projects" / a)
    shutil.rmtree(sb / "projects")
    (tmp_path / "host").mkdir()
    os.symlink(tmp_path / "host", sb / "projects")                              # `projects` itself swapped
    assert s.project_folder(a) is None
    assert ProjectStore(tmp_path / "m2").project_folder(a) is None              # a store with no sandbox root


def test_SM1_an_ordinary_project_still_gets_its_files_and_its_trash(env):
    """World where it fails: the new rule refuses real folders too — no map, no change log, no layout, and a
    delete that leaves the folder behind."""
    s, sb = env.store, env.sb
    a = s.create_project("A")
    ws = sb / "projects" / a
    (ws / "index.html").write_text("x")
    assert s.ensure_workspace(a) == ws
    assert s.describe_file(a, "index.html", "the page") and "the page" in (ws / "PROJECT_MAP.md").read_text()
    assert s.add_change(a, ask="q", added=["index.html"]) and (ws / "PROJECT_CHANGES.md").is_file()
    assert "index.html" in P.folder_layout(s, a) and P._project_root(s, a) == ws
    assert s.set_workspace_readonly(a, True) > 0 and s.set_workspace_readonly(a, False) > 0
    assert s.files_not_on_disk(a, ["index.html", "gone.txt"]) == {"gone.txt"}
    assert s.delete_project(a, hard=True) is True
    assert s.deleted_folder(a) == "trash" and not ws.exists()
    assert [p for t in _trash(env.home) for p in t.rglob("index.html")]


# --------------------------------------------------------------------------- minors 5, 6, 7: the delete


@pytest.mark.parametrize("bad", ["", " ", "../notes", "..", ".", "notes/../../notes", "ABSENT000000", "abcdef012345"])
def test_m5_delete_acts_only_on_a_project_the_store_knows(env, bad):
    """World where it fails: `delete_project("")` takes `projects/` itself for the folder and "../notes" the
    owner's `notes/`; an id that was never a project has its folder moved to the trash too."""
    s, sb = env.store, env.sb
    a = s.create_project("A")
    (sb / "projects" / a / "a.txt").write_text("A")
    (sb / "notes").mkdir()
    (sb / "notes" / "n.txt").write_text("owner notes")
    (sb / "projects" / "abcdef012345").mkdir()                  # a folder no project row and no tombstone names
    (sb / "projects" / "abcdef012345" / "keep.txt").write_text("k")
    assert s.delete_project(bad, hard=True) is False
    assert (sb / "projects" / a / "a.txt").read_text() == "A" and (sb / "notes" / "n.txt").is_file()
    assert (sb / "projects" / "abcdef012345" / "keep.txt").is_file()
    assert s.get_project(a) and not _trash(env.home)


def test_m6_a_delete_killed_before_the_folder_went_is_named_at_the_next_start_and_left(env):
    """§5AT r2 (R2-S1) changed what this pins: round 1 moved the folder to the trash at the next start, which
    also took a folder the operator had put back (tests/test_5at_r2_store.py). World where it fails: the
    start moves or removes the folder, or does not find it at all."""
    s, sb = env.store, env.sb
    a, keep = s.create_project("A"), s.create_project("Keep")
    (sb / "projects" / a / "f.txt").write_text("x")
    (sb / "projects" / keep / "k.txt").write_text("k")
    (sb / "projects" / "0123456789ab").mkdir()                  # never a project: not the store's to name
    s._remove_project_folder = lambda *a_, **k: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        s.delete_project(a, hard=True)
    assert (sb / "projects" / a / "f.txt").exists() and s.get_project(a) is None
    s2 = ProjectStore(env.mem, sandbox_root=sb)
    P.recover_pending_changes(s2)                               # what main.py calls once at start
    assert (sb / "projects" / a / "f.txt").read_text() == "x" and not _trash(env.home)
    assert (sb / "projects" / keep / "k.txt").exists() and (sb / "projects" / "0123456789ab").is_dir()
    assert s2.finish_deleted_folders() == [a]                   # found, said, left
    with sqlite3.connect(env.mem / "projects.db") as c:         # a deleted-record for an id that has a project
        c.execute("insert into deleted_projects(id, title, created_at, deleted_at) values (?, 'x', 1, 2)", (keep,))
    assert s2.finish_deleted_folders() == [a] and (sb / "projects" / keep / "k.txt").exists()


def test_m7_a_folder_that_could_be_neither_moved_nor_removed_is_not_called_removed(env, monkeypatch):
    """World where it fails: the trash move fails, the removal fails too, and the note still says "removed"
    — the owner is told the folder is gone (not recoverable) while every file is still on disk."""
    from ghost_agent.utils import host_paths as HP
    s, sb = env.store, env.sb
    a, b = s.create_project("A"), s.create_project("B")
    (sb / "projects" / a / "f.txt").write_text("x")
    (sb / "projects" / b / "f.txt").write_text("x")
    monkeypatch.setattr(s, "_trash_workspace", lambda *a_, **k: None)
    real = HP.rmtree_under
    monkeypatch.setattr(HP, "rmtree_under", lambda *a_, **k: (_ for _ in ()).throw(PermissionError("no")))
    assert s.delete_project(a, hard=True) is True
    assert (sb / "projects" / a / "f.txt").exists() and s.deleted_folder(a) == "kept"
    monkeypatch.setattr(HP, "rmtree_under", real)               # the removal works: "removed", and it is gone
    assert s.delete_project(b, hard=True) is True
    assert not (sb / "projects" / b).exists() and s.deleted_folder(b) == "removed"


async def test_m7_the_delete_reply_says_the_folder_is_still_there(env, tmp_path, monkeypatch):
    """World where it fails: the tool has no wording for "kept" and falls to "it had no workspace folder"."""
    from ghost_agent.utils import host_paths as HP
    s, sb = env.store, env.sb
    a = s.create_project("Kos trip")
    (sb / "projects" / a / "f.txt").write_text("x")
    monkeypatch.setattr(s, "_trash_workspace", lambda *a_, **k: None)
    monkeypatch.setattr(HP, "rmtree_under", lambda *a_, **k: (_ for _ in ()).throw(PermissionError("no")))
    out = json.loads(await tool_manage_projects(_ctx(s, tmp_path), action="delete", project_id=a))
    note = json.dumps(out)
    assert out.get("deleted") is True and (sb / "projects" / a / "f.txt").exists()
    assert "still on disk" in note and f"projects/{a}" in note
    assert "had no workspace folder" not in note and "was removed (not recoverable)" not in note


# --------------------------------------------------------------------------- S-M2: the request text


def _streamed_change(env, pid, rid="r1", name="debts.html"):
    ws = env.sb / "projects" / pid

    def _write():
        (ws / name).write_text("x")
        P.note_change_write(env.store, pid, name)
    return _owner_request(env.store, pid, rid, _write, ask=SECRET, reply="")     # streamed: no reply yet


def test_SM2_the_file_map_row_of_an_added_file_never_quotes_the_request(env):
    """World where it fails: a streamed reply has no summary at the flush, so the row is built from the ask —
    "added in change #1: <what the owner typed>" in the database, in PROJECT_MAP.md and in every briefing."""
    s = env.store
    a = s.create_project("Budget", goal="household budget")
    _ready(s, a)
    assert _streamed_change(env, a) == 1
    row = s.get_file_manifest(a)["debts.html"]
    assert row["desc"] == "added in change #1" and row["role"] == P.ADDED_ROLE
    assert "Markos" not in (env.sb / "projects" / a / "PROJECT_MAP.md").read_text()
    assert "Markos" not in json.dumps(s.get_project(a)["metadata"])
    assert P.set_change_summary("r1", "Added the debts page.") == 1              # the reply is whole now
    assert s.get_file_manifest(a)["debts.html"]["desc"] == "added in change #1: Added the debts page."
    assert "Added the debts page." in (env.sb / "projects" / a / "PROJECT_MAP.md").read_text()


def test_SM2_a_reply_that_is_there_at_the_flush_describes_the_row_and_a_described_row_is_left_alone(env):
    """World where it fails: the fix drops the summary too (rows say only a number), or the late summary
    writes over a description somebody gave the file in between."""
    s = env.store
    a = s.create_project("Budget")
    ws = env.sb / "projects" / a
    _ready(s, a)

    def _write():
        (ws / "one.html").write_text("x")
        P.note_change_write(s, a, "one.html")
    _owner_request(s, a, "r1", _write, ask=SECRET, reply="Added page one.")
    assert s.get_file_manifest(a)["one.html"]["desc"] == "added in change #1: Added page one."
    _streamed_change(env, a, rid="r2", name="two.html")
    s.describe_file(a, "two.html", "the second page, written by hand", role="page")
    P.set_change_summary("r2", "Added page two.")
    assert s.get_file_manifest(a)["two.html"]["desc"] == "the second page, written by hand"
    assert s.get_file_manifest(a)["one.html"]["desc"] == "added in change #1: Added page one."   # another change's row
    assert not [d for d in (r["desc"] for r in s.get_file_manifest(a).values()) if "Markos" in d]


def _legacy_rows(env):
    """Rows as the code before §5AT left them: the request text after the change number."""
    s = env.store
    a = s.create_project("Budget")
    ws = env.sb / "projects" / a
    s.describe_file(a, "debts.html", f"added in change #1: {SECRET}", role="added")
    s.describe_file(a, "late.html", f"added in change #2: {SECRET}", role="added")
    s.describe_file(a, "hand.html", "added in change #3: a description somebody typed", role="page")
    s.describe_file(a, "plain.md", "the plan", role="")
    assert SECRET in (ws / "PROJECT_MAP.md").read_text()
    return a, ws


def test_SM2_erase_clears_the_request_text_the_file_map_already_holds(env):
    """World where it fails: erase empties `project_changes.ask` and removes PROJECT_CHANGES.md, and the same
    sentence stays in `projects.metadata_json` and in PROJECT_MAP.md (rows written before the fix)."""
    a, ws = _legacy_rows(env)
    own = env.sb / "projects" / env.store.create_project("Own") / "PROJECT_MAP.md"
    own_text = "# Elena's own map\n- `x` [added] — added in change #9: her own words\n"
    own.write_text(own_text)
    s2_meta = lambda: json.loads(sqlite3.connect(env.mem / "projects.db").execute(  # noqa: E731
        "select metadata_json from projects where id = ?", (a,)).fetchone()[0])["file_manifest"]
    del env.store
    import gc
    gc.collect()
    EA._strip_projects(env.mem / "projects.db")
    EA._strip_project_maps(env.home)                            # §5AT r2 (R2-S7): the maps are a step of their own
    EA._remove_change_logs(env.home)
    rows = s2_meta()
    assert rows["debts.html"]["desc"] == "added in change #1" and rows["late.html"]["desc"] == "added in change #2"
    assert rows["hand.html"]["desc"] == "added in change #3: a description somebody typed"   # not the log's row
    assert rows["plain.md"]["desc"] == "the plan"
    text = (ws / "PROJECT_MAP.md").read_text()
    assert "Markos" not in text and "- `debts.html` [added] — added in change #1\n" in text
    assert "a description somebody typed" in text and "the plan" in text
    assert own.read_text() == own_text, "a PROJECT_MAP.md that is not the agent's was rewritten"
    assert "Markos" not in (env.mem / "projects.db").read_bytes().decode("utf-8", "replace")


def test_SM2_a_later_start_of_erase_leaves_rows_written_since(env):
    """World where it fails: the `until` of a later start is ignored for the file map — what the agent wrote
    about files after the erase began loses its text."""
    a, _ws = _legacy_rows(env)
    cut = time.time()
    time.sleep(0.02)
    env.store.describe_file(a, "new.html", "added in change #7: Added the new page.", role="added")
    del env.store
    EA._strip_projects(env.mem / "projects.db", until=cut)
    rows = json.loads(sqlite3.connect(env.mem / "projects.db").execute(
        "select metadata_json from projects where id = ?", (a,)).fetchone()[0])["file_manifest"]
    assert rows["debts.html"]["desc"] == "added in change #1"
    assert rows["new.html"]["desc"] == "added in change #7: Added the new page."


def test_SM2_a_deleted_project_keeps_its_title_and_goal_only_while_its_folder_is_in_the_trash(env):
    """World where it fails: `deleted_projects` keeps the title and the goal (the owner's words) of every
    project ever deleted, for good."""
    s = env.store
    old, new = s.create_project("Debts of Markos", goal=SECRET), s.create_project("Kos trip plan", goal="ferries")
    s.delete_project(old, hard=True)
    with sqlite3.connect(env.mem / "projects.db") as c:
        c.execute("update deleted_projects set deleted_at = ? where id = ?",
                  (time.time() - (s.TOMBSTONE_TEXT_KEEP_DAYS + 1) * 86400, old))
    s.delete_project(new, hard=True)                           # any later delete (or a start) empties the old ones
    rows = {r[0]: (r[1], r[2]) for r in sqlite3.connect(env.mem / "projects.db").execute(
        "select id, title, goal from deleted_projects")}
    assert rows[old] == ("", "") and rows[new] == ("Kos trip plan", "ferries")
    assert s._was_deleted(old)                                 # the fact of the delete stays
    assert (s.find_deleted_similar("Kos trip plan") or {}).get("id") == new


# --------------------------------------------------------------------------- minor 1: the owner's own map


def test_m1_a_project_map_that_is_not_the_agents_is_kept_before_the_map_is_written(env):
    """World where it fails: the project's own PROJECT_MAP.md (Elena's map of the island) is replaced by the
    agent's file map with no copy anywhere."""
    s = env.store
    a = s.create_project("Kos trip")
    ws = env.sb / "projects" / a
    (ws / "PROJECT_MAP.md").write_text("# Elena's own map of the island\nKefalos, Zia, Mastichari\n")
    assert s.describe_file(a, "plan.md", "the plan")
    assert (ws / "PROJECT_MAP.md").read_text().startswith(P.MAP_FILE_HEADER)
    assert "Kefalos, Zia, Mastichari" in (ws / P.MAP_FOREIGN_NAME).read_text()
    kept = (ws / P.MAP_FOREIGN_NAME).read_text()
    assert s.describe_file(a, "ferry.md", "the ferries")       # the agent's own map: nothing more kept aside
    assert (ws / P.MAP_FOREIGN_NAME).read_text() == kept
    (ws / "PROJECT_MAP.md").write_text("second text of her own\n")
    s.render_project_map(a)
    both = (ws / P.MAP_FOREIGN_NAME).read_text()
    assert "Kefalos" in both and "second text of her own" in both, "a second foreign map replaced the first"


def test_m1_the_agents_own_map_makes_no_copy(env):
    """World where it fails: every render copies the agent's own map aside (the kept file grows for ever)."""
    s = env.store
    a = s.create_project("Kos trip")
    for i in range(3):
        s.describe_file(a, f"f{i}.md", "x")
    assert not (env.sb / "projects" / a / P.MAP_FOREIGN_NAME).exists()


# --------------------------------------------------------------------------- minors 2, 3, 8: the change log


def test_m2_a_file_dated_in_the_future_does_not_keep_its_change_undeployed_for_ever(env):
    """World where it fails: the entry takes the file's future time as its own, and a whole-folder deploy made
    afterwards is "before" it — the log says NOT deployed, the briefing says BEHIND, while it is live."""
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    _ready(s, a)

    def _write():
        (ws / "index.html").write_text("x")
        os.utime(ws / "index.html", (time.time() + 7200, time.time() + 7200))
    _owner_request(s, a, "r1", _write)
    entry = s.list_changes(a, kind="change")[0]
    assert entry["ts"] <= time.time() + 1 and not entry["deployed"]
    s.record_deploy(a, url="http://example.org", files=None)
    assert s.list_changes(a, kind="change")[0]["deployed"]
    assert "BEHIND" not in P.live_line(s, a)


def test_m3_an_entry_whose_write_failed_is_written_at_the_next_flush(env):
    """World where it fails: the failed entry is put back under its own request, which never flushes again —
    it waits an hour (the age cutoff) or for a restart while the log says "retried at the next flush"."""
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    _ready(s, a)
    real, calls = s.add_change, {"n": 0}

    def flaky(*a_, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(*a_, **k)
    s.add_change = flaky

    def _write():
        (ws / "x.txt").write_text("x")
        P.note_change_write(s, a, "x.txt")
    assert _owner_request(s, a, "r1", _write) == 0 and not s.list_changes(a, kind="change")
    assert _owner_request(s, a, "r2", lambda: None) == 1        # another request ends: the kept entry is written
    got = s.list_changes(a, kind="change")
    assert [c["added"] for c in got] == [["x.txt"]] and got[0]["req_id"] == "r1"
    assert not P._PENDING_CHANGES


def test_m3_a_running_request_is_not_flushed_by_another_ones_end(env):
    """World where it fails: the retry rule takes every pending entry — a request still running has its entry
    written (and closed) by somebody else's flush."""
    s = env.store
    a = s.create_project("Site")
    ws = env.sb / "projects" / a
    _ready(s, a)
    tok = request_id_context.set("running")
    P.watch_project(s, a, write=True, evidence=True)
    (ws / "y.txt").write_text("y")
    P.note_change_write(s, a, "y.txt")
    request_id_context.reset(tok)
    assert P.flush_change_log("other", "done.") == 0 and "running" in P._PENDING_CHANGES
    assert P.flush_change_log("running", "done.") == 1


def test_m8_two_store_objects_never_give_two_changes_the_same_number(env):
    """World where it fails: the number is `MAX(num)+1` read outside the write lock — two processes (two store
    objects on one database) read the same maximum and both write it."""
    s = env.store
    a = s.create_project("C")
    stores = [ProjectStore(env.mem, sandbox_root=env.sb) for _ in range(3)]
    errs = []

    def work(st, tag):
        for i in range(40):
            try:
                st.add_change(a, ask=f"{tag}{i}", changed=["f"], render=False)
            except Exception as e:  # noqa: BLE001
                errs.append(repr(e))
    threads = [threading.Thread(target=work, args=(st, str(n))) for n, st in enumerate(stores)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    nums = [c["num"] for c in s.list_changes(a, kind="change")]
    assert not errs and len(nums) == 120 and sorted(nums) == list(range(1, 121))


# --------------------------------------------------------------------------- minors 10, 12: the file map


def test_m10_one_file_has_one_row_whatever_the_case_it_is_described_with(env):
    """World where it fails: the map is keyed by the exact spelling — `readme.md` beside the row README.md
    makes a second row for the one file on disk."""
    s = env.store
    a = s.create_project("A")
    ws = env.sb / "projects" / a
    (ws / "README.md").write_text("x")
    (ws / "docs").mkdir()
    (ws / "docs" / "Guide.md").write_text("g")
    s.describe_file(a, "README.md", "readme")
    s.describe_file(a, "readme.md", "the readme again")
    s.describe_file(a, "docs/guide.md", "the guide")
    s.describe_file(a, "docs/GUIDE.MD", "the guide, again")
    mf = s.get_file_manifest(a)
    assert sorted(mf) == ["README.md", "docs/guide.md"] or sorted(mf) == ["README.md", "docs/Guide.md"]
    assert mf["README.md"]["desc"] == "the readme again"
    s.describe_file(a, "docs/Guide.md", "spelled as the folder has it")
    assert sorted(s.get_file_manifest(a)) == ["README.md", "docs/Guide.md"]      # the folder's spelling wins
    os.rename(ws / "README.md", ws / "tmp.md")
    os.rename(ws / "tmp.md", ws / "Readme.md")                 # renamed on disk: the stale spelling's row goes
    s.describe_file(a, "Readme.md", "renamed")
    assert sorted(k for k in s.get_file_manifest(a) if k.lower() == "readme.md") == ["Readme.md"]


def test_m10_rows_that_differ_in_more_than_case_stay_apart(env):
    """World where it fails: the case rule folds different files together."""
    s = env.store
    a = s.create_project("A")
    for name in ("a.py", "b.py", "docs/a.py", "A.txt"):
        s.describe_file(a, name, name)
    assert sorted(s.get_file_manifest(a)) == ["A.txt", "a.py", "b.py", "docs/a.py"]


def test_m12_the_cap_of_the_file_map_never_pushes_out_a_deliverable(env):
    """World where it fails: the 61st description evicts the oldest row whatever it is — the project's first
    deliverables lose their descriptions (the map then says "no description yet" for the entry point)."""
    s = env.store
    a = s.create_project("App")
    ws = env.sb / "projects" / a
    t = s.add_task(a, "build")
    for name in ("main.py", "db.py"):
        (ws / name).write_text("x")
        s.register_file_artifact(t, name, f"deliverable {name}")
    s.describe_file(a, "first_note.md", "the oldest row that is not a deliverable")
    for i in range(s.MANIFEST_MAX_FILES + 10):
        s.describe_file(a, f"m{i}.py", "x")
    mf = s.get_file_manifest(a)
    assert mf["main.py"]["desc"] == "deliverable main.py" and mf["db.py"]["desc"] == "deliverable db.py"
    assert len(mf) == s.MANIFEST_MAX_FILES and "first_note.md" not in mf       # still bounded, oldest others go
    assert f"m{s.MANIFEST_MAX_FILES + 9}.py" in mf


# --------------------------------------------------------------------------- minor 13: create_version


async def _released(env, tmp_path):
    s = env.store
    a = s.create_project("Shop")
    ws = env.sb / "projects" / a
    t = s.add_task(a, "build")
    (ws / "app.py").write_text("print(1)")
    (ws / "docs").mkdir()
    (ws / "docs" / "PROJECT_MAP.md").write_text("a file of the project that happens to have this name")
    s.register_file_artifact(t, "app.py", "the app")
    s.add_change(a, ask="make the basket blue for Kosmas", changed=["app.py"])
    (ws / P.MAP_FOREIGN_NAME).write_text("kept from an earlier map")
    s.update_task(t, status="DONE")
    s.update_project(a, status="RELEASED")
    assert "basket blue" in (ws / "PROJECT_CHANGES.md").read_text()
    return a, ws


async def test_m13_a_new_version_does_not_start_with_its_parents_change_log(env, tmp_path):
    """World where it fails: the copy takes PROJECT_CHANGES.md and PROJECT_MAP.md with the other files — the
    new version's change log lists the parent's numbered changes as its own."""
    a, _ws = await _released(env, tmp_path)
    out = json.loads(await tool_manage_projects(_ctx(env.store, tmp_path), action="create_version",
                                                project_id=a, description="next"))
    fork = env.sb / "projects" / out["project"]["id"]
    assert (fork / "app.py").read_text() == "print(1)"
    assert not (fork / "PROJECT_CHANGES.md").exists() or "basket blue" not in (fork / "PROJECT_CHANGES.md").read_text()
    assert not (fork / P.MAP_FOREIGN_NAME).exists()
    assert (fork / "PROJECT_MAP.md").read_text().startswith(f"{P.MAP_FILE_HEADER}Shop v2")   # its own map
    assert (fork / "docs" / "PROJECT_MAP.md").is_file(), "a project file below the top was left out by name"
    assert env.store.list_changes(out["project"]["id"]) == []


async def test_m13_a_copy_that_fails_is_said_and_is_not_handed_back_as_the_version(env, tmp_path, monkeypatch):
    """World where it fails: the copy stops half way, the half-copied project stays ACTIVE, and the next
    create_version answers "a development fork already exists" with it."""
    from ghost_agent.tools import file_system as FS
    a, _ws = await _released(env, tmp_path)
    real = FS.copytree_nofollow

    def half(src, dest, root, **kw):
        Path(dest).mkdir(parents=True, exist_ok=True)
        (Path(dest) / "app.py").write_text("pri")              # half a file
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(FS, "copytree_nofollow", half)
    res = await tool_manage_projects(_ctx(env.store, tmp_path), action="create_version", project_id=a,
                                     description="next")
    assert "could not be copied" in res and "No space left" in res
    kids = env.store.list_children(a)
    assert [k["status"] for k in kids] == ["ARCHIVED"]
    assert (env.sb / "projects" / kids[0]["id"] / "app.py").exists()            # kept, never deleted
    monkeypatch.setattr(FS, "copytree_nofollow", real)
    out = json.loads(await tool_manage_projects(_ctx(env.store, tmp_path), action="create_version",
                                                project_id=a, description="next"))
    assert not out.get("existing_fork") and out["project"]["id"] != kids[0]["id"]
    assert (env.sb / "projects" / out["project"]["id"] / "app.py").read_text() == "print(1)"


# --------------------------------------------------------------------------- minor 15: the migration


_OLD_SCHEMA = """
CREATE TABLE projects (id TEXT PRIMARY KEY, title TEXT NOT NULL, kind TEXT NOT NULL, goal TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'ACTIVE', workspace_dir TEXT, metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE tasks (id TEXT PRIMARY KEY, project_id TEXT NOT NULL, parent_id TEXT, description TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'PENDING', dependency_type TEXT NOT NULL DEFAULT 'ALL',
  alternatives_json TEXT NOT NULL DEFAULT '[]', postconditions_json TEXT NOT NULL DEFAULT '[]',
  result_summary TEXT NOT NULL DEFAULT '', failure_reason TEXT NOT NULL DEFAULT '',
  revision_count INTEGER NOT NULL DEFAULT 0, actual_tool_used TEXT, estimated_cost REAL NOT NULL DEFAULT 0.0,
  actual_cost REAL NOT NULL DEFAULT 0.0, depth INTEGER NOT NULL DEFAULT 0, position INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, updated_at REAL NOT NULL,
  FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE);
INSERT INTO projects VALUES ('aaaaaaaaaaaa','Old','GENERAL','g','ACTIVE',NULL,'{}',1,1);
"""


def test_m15_columns_that_could_not_be_added_at_start_are_added_before_the_next_task(tmp_path, monkeypatch):
    """World where it fails: the database was busy when the store started, the new task columns were not
    added, nothing tries again — and every `add_task` fails ("no column named kind") until a restart."""
    mem = tmp_path / "m"
    mem.mkdir()
    c = sqlite3.connect(mem / "projects.db")
    c.executescript(_OLD_SCHEMA)
    c.commit()
    c.close()
    real = ProjectStore._migrate
    monkeypatch.setattr(ProjectStore, "_migrate", lambda self, conn: None)      # the start that could not migrate
    s = ProjectStore(mem)
    cols = {r[1] for r in sqlite3.connect(mem / "projects.db").execute("PRAGMA table_info(tasks)")}
    assert "kind" not in cols
    monkeypatch.setattr(ProjectStore, "_migrate", real)
    t = s.add_task("aaaaaaaaaaaa", "ask Markos for the dates", kind="")
    assert s.get_task(t)["description"] == "ask Markos for the dates"
    cols = {r[1] for r in sqlite3.connect(mem / "projects.db").execute("PRAGMA table_info(tasks)")}
    assert {"kind", "wait_on", "depends_on_json"} <= cols


# --------------------------------------------------------------------------- the seam for the sweeps


def test_a_file_a_sweep_removed_stops_being_listed(env):
    """World where it fails: a clean-up moves a described file out of the folder and the file map, the map on
    disk and the briefing go on naming it (only a removal the change log saw was hidden)."""
    s = env.store
    a = s.create_project("App")
    ws = env.sb / "projects" / a
    t = s.add_task(a, "build")
    for name in ("main.py", "Shot.PNG", "still_here.txt", "scratch/run.log"):
        (ws / name).parent.mkdir(exist_ok=True)
        (ws / name).write_text("x")
    s.register_file_artifact(t, "main.py", "the entry point")
    s.describe_file(a, "Shot.PNG", "a screenshot")
    s.describe_file(a, "still_here.txt", "notes")
    s.describe_file(a, "scratch/run.log", "a log")
    for name in ("main.py", "Shot.PNG", "scratch/run.log"):    # what the sweep moved to the trash
        os.remove(ws / name)
    n = s.forget_removed_files(a, ["shot.png", f"projects/{a}/scratch/run.log", "main.py", "still_here.txt",
                                   "never_described.tmp"])
    assert n == 2
    shown = s.present_file_manifest(a)
    assert sorted(shown) == ["main.py", "still_here.txt"]      # a deliverable's row stays; a file still there stays
    text = (ws / "PROJECT_MAP.md").read_text()
    assert "Shot.PNG" not in text and "run.log" not in text and "still_here.txt" in text
    assert s.forget_removed_files(a, []) == 0 and s.forget_removed_files("nope", ["x"]) == 0


def test_a_removal_the_change_log_saw_still_leaves_the_file_map(env):
    """World where it fails: the change log's own removal path (now the same method) stops dropping the row."""
    s = env.store
    a = s.create_project("App")
    ws = env.sb / "projects" / a
    _ready(s, a)
    (ws / "util.py").write_text("v1")
    s.describe_file(a, "util.py", "helpers")

    def _remove():
        os.remove(ws / "util.py")
        P.note_change_write(s, a, "util.py")
    assert _owner_request(s, a, "r1", _remove) == 1
    assert "util.py" not in s.get_file_manifest(a)
    assert "util.py" not in (ws / "PROJECT_MAP.md").read_text()
