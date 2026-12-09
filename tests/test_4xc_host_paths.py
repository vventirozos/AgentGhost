"""§4XC C1 — the sandbox boundary is the OUTER root, and a project folder the
container swapped for a symbolic link is never followed.

Reproduced before the fix: with `<root>/projects/<id>` replaced by a link to a
directory outside the sandbox, `file_system` read a host file
(`--- victim.txt CONTENTS --- SECRET-HOST`) and wrote `planted.txt` next to it,
because containment was checked against the RESOLVED scoped dir.

Every world below FAILS on the old code (checked by reverting
`_get_safe_path_inner` step 2b, `_edit_roots` and `project_scoped_sandbox`).
"""
import ast
import asyncio
import os
import types
from pathlib import Path

import pytest

from ghost_agent.tools import file_system as fs
from ghost_agent.utils import host_paths as hp

PID = "abcdef012345"
SECRET = "SECRET-HOST-FILE"


def _world(tmp_path, shape):
    """root/projects/<PID> is a link that leaves the sandbox (`scoped`), or
    root/projects itself is (`projects`)."""
    root = tmp_path / "sandbox"
    outside = tmp_path / "outside"
    root.mkdir()
    if shape == "scoped":
        outside.mkdir()
        (root / "projects").mkdir()
        os.symlink("../../outside", root / "projects" / PID)
        victim_dir = outside
    else:                                         # projects/ itself is the link
        (outside / PID).mkdir(parents=True)
        os.symlink("../outside", root / "projects")
        victim_dir = outside / PID
    (victim_dir / "victim.txt").write_text(SECRET)
    return root, root / "projects" / PID, victim_dir


def _snapshot(d: Path):
    return {f.name: f.read_bytes() for f in d.iterdir()}


#: (operation, extra kwargs) — every file_system operation that names a path
OPS = [
    ("read", {}),
    ("read_chunked", {}),
    ("inspect", {}),
    ("write", {"content": "owned"}),
    ("append", {"content": "owned"}),
    ("edit", {"old_string": SECRET, "new_string": "owned"}),
    ("replace", {"content": SECRET, "replace_with": "owned"}),
    ("copy", {"destination": "copy.txt"}),
    ("rename", {"destination": "moved.txt"}),
    ("delete", {}),
]


@pytest.mark.parametrize("shape", ["scoped", "projects"])
@pytest.mark.parametrize("op,extra", OPS, ids=[o for o, _ in OPS])
def test_no_file_system_operation_reaches_through_a_planted_project_link(tmp_path, shape, op, extra):
    root, scoped, victim_dir = _world(tmp_path, shape)
    before = _snapshot(victim_dir)
    res = asyncio.run(fs.tool_file_system(operation=op, sandbox_dir=scoped,
                                          path="victim.txt", **extra))
    if op not in ("edit", "replace"):          # those echo the caller's own old_string in a refusal
        assert SECRET not in str(res), (op, str(res)[:300])
    assert _snapshot(victim_dir) == before, (op, str(res)[:300])


@pytest.mark.parametrize("shape", ["scoped", "projects"])
def test_listing_through_a_planted_project_link_shows_no_host_file(tmp_path, shape):
    root, scoped, victim_dir = _world(tmp_path, shape)
    res = asyncio.run(fs.tool_file_system(operation="list_files", sandbox_dir=scoped, path="."))
    assert "victim.txt" not in str(res), str(res)[:300]


@pytest.mark.parametrize("shape", ["scoped", "projects"])
def test_the_scope_chokepoint_removes_the_link_and_never_its_target(tmp_path, shape):
    root, scoped, victim_dir = _world(tmp_path, shape)
    ctx = types.SimpleNamespace(sandbox_dir=str(root), current_project_id=PID)
    sub, _ = fs.project_scoped_sandbox(ctx)
    assert not os.path.islink(root / "projects") and not os.path.islink(sub)
    assert sub.is_dir()
    assert (victim_dir / "victim.txt").read_text() == SECRET          # the target survived
    # and the scope now works on a real folder inside the sandbox
    res = asyncio.run(fs.tool_write_file("ok.txt", "fine", sub))
    assert str(res).startswith("SUCCESS"), res
    assert (root / "projects" / PID / "ok.txt").read_text() == "fine"
    assert "ok.txt" not in os.listdir(victim_dir)


def test_a_link_inside_the_sandbox_is_refused_too(tmp_path):
    """A scoped folder linked to ANOTHER folder inside the sandbox is not an
    escape, but file operations would land in another project — refused."""
    root = tmp_path / "sandbox"
    (root / "projects" / "ffffffffffff").mkdir(parents=True)
    (root / "projects" / "ffffffffffff" / "other.txt").write_text("other project")
    os.symlink("ffffffffffff", root / "projects" / PID)
    res = asyncio.run(fs.tool_write_file("x.txt", "y", root / "projects" / PID))
    assert "symbolic link" in str(res)
    assert sorted(os.listdir(root / "projects" / "ffffffffffff")) == ["other.txt"]


def test_ordinary_scoped_and_root_work_is_unchanged(tmp_path):
    root = tmp_path / "sandbox"
    sub = root / "projects" / PID
    sub.mkdir(parents=True)
    (root / "rootfile.txt").write_text("at root")
    assert str(asyncio.run(fs.tool_write_file("a/b.txt", "deep", sub))).startswith("SUCCESS")
    assert (sub / "a" / "b.txt").read_text() == "deep"
    # a /workspace/<root file> reference from a project still reaches the root
    assert "at root" in str(asyncio.run(fs.tool_read_file("/workspace/rootfile.txt", sub)))
    assert "deep" in str(asyncio.run(fs.tool_read_file("a/b.txt", sub)))


def test_parent_swapped_refuses_when_it_cannot_resolve(tmp_path):
    """Fail closed: a link loop made `resolve()` raise and the check passed."""
    root = tmp_path / "sandbox"
    root.mkdir()
    os.symlink("loop", root / "loop")
    assert fs._parent_swapped(root, root / "loop" / "f.txt") is not None


# ── the class (R1) ─────────────────────────────────────────────────────────
_SRC = Path(fs.__file__).resolve().parents[1]


def _containment_roots_in_file_system():
    """Every function in file_system.py that builds the list of containment
    roots for an edit/write recheck must get it from `_edit_roots`, and
    `_edit_roots` must derive it from `host_paths.sandbox_boundary` only."""
    tree = ast.parse((_SRC / "tools" / "file_system.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_edit_roots")
    calls = {getattr(c.func, "id", getattr(c.func, "attr", "")) for c in ast.walk(fn) if isinstance(c, ast.Call)}
    resolves = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "resolve"]
    return calls, resolves


def test_edit_roots_is_the_outer_boundary_only():
    calls, resolves = _containment_roots_in_file_system()
    assert "sandbox_boundary" in calls
    assert not resolves, "a .resolve() in _edit_roots re-introduces the resolved scoped dir"


def _containers(fn):
    """(container_name, node) for every containment test in ``fn``:
    `x.is_relative_to(C)`, `x.relative_to(C)`, `C in x.parents`,
    `C not in x.parents`."""
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") in ("is_relative_to", "relative_to") and n.args:
            a = n.args[0]
            if isinstance(a, ast.Name):
                out.append(a.id)
        if isinstance(n, ast.Compare) and any(isinstance(o, (ast.In, ast.NotIn)) for o in n.ops):
            if (any(isinstance(x, ast.Attribute) and x.attr == "parents" for x in n.comparators)
                    and isinstance(n.left, ast.Name)):
                out.append(n.left.id)
    return out


def _assigned_from(fn):
    """name -> source text of the expression last assigned to it in ``fn``."""
    out = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = ast.unparse(n.value)
    return out


_OUTER = ("sandbox_dir", "host_workspace", "sandbox_boundary", "outer_root", "_outer_root")


def _scope_consumers_without_guard(src_root: Path):
    """Functions anywhere in src whose containment test uses as its CONTAINER
    a value taken from `project_scoped_sandbox(...)` — the C1 shape: once the
    container swaps `projects/<id>` for a link to `/`, every host path is
    "inside" the resolved scoped dir — unless the same function also contains
    the path against the OUTER root (a name assigned from the sandbox root /
    `host_paths.sandbox_boundary`). Must stay empty."""
    bad = []
    for p in sorted(src_root.rglob("*.py")):
        tree = ast.parse(p.read_text(errors="ignore"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            assigned = _assigned_from(fn)
            conts = _containers(fn)
            scoped = [c for c in conts if "project_scoped_sandbox(" in assigned.get(c, "")
                      or "_pss(" in assigned.get(c, "")]
            if not scoped:
                continue
            outer = [c for c in conts if c not in scoped
                     and any(k in assigned.get(c, "") for k in _OUTER)]
            if not outer:
                bad.append(f"{p.relative_to(src_root)}:{fn.name}")
    return bad


def test_no_scope_consumer_contains_against_the_scoped_dir_itself():
    assert _scope_consumers_without_guard(_SRC) == []


def test_the_scope_enumeration_fires(tmp_path):
    (tmp_path / "m.py").write_text(
        "from x import project_scoped_sandbox\n"
        "def f(ctx, p):\n"
        "    sd = project_scoped_sandbox(ctx)[0].resolve()\n"
        "    return p.resolve().is_relative_to(sd)\n"
        "def g(ctx, p):\n"
        "    root = Path(ctx.sandbox_dir).resolve()\n"
        "    sd = project_scoped_sandbox(ctx)[0].resolve()\n"
        "    return root in p.parents and sd in p.parents\n")
    assert _scope_consumers_without_guard(tmp_path) == ["m.py:f"]       # g contains against the outer root too


# ── host_paths units ──────────────────────────────────────────────────────
def test_within_sandbox_is_against_the_outer_root(tmp_path):
    root = tmp_path / "sandbox"
    (root / "projects" / PID).mkdir(parents=True)
    assert hp.within_sandbox(root / "rootfile", root / "projects" / PID)
    assert not hp.within_sandbox(tmp_path / "elsewhere", root / "projects" / PID)
    assert not hp.within_sandbox(tmp_path, root)


def test_scoped_dir_refusal_names_links_and_files(tmp_path):
    root = tmp_path / "sandbox"
    (root / "projects").mkdir(parents=True)
    assert hp.scoped_dir_refusal(root / "projects" / PID) is None          # missing = created on demand
    (root / "projects" / PID).write_text("not a dir")
    assert "not a directory" in hp.scoped_dir_refusal(root / "projects" / PID)
    assert hp.scoped_dir_refusal(root) is None                             # not a project scope


#: a containment test whose container is the `sandbox_dir` a function was
#: GIVEN (which is the scoped project dir in a project turn) must be backed by
#: one of these — they contain against the outer root or refuse a planted
#: scope. `safe_path` is `_get_safe_path` handed to `scaffold`.
_SANDBOX_DIR_GUARDS = {"within_sandbox", "sandbox_boundary", "_edit_roots", "_get_safe_path",
                       "scoped_dir_refusal", "_parent_swapped", "safe_path"}

#: reviewed exceptions — each named with why it cannot reach through a planted
#: project link
_SANDBOX_DIR_EXEMPT = {
    # called only with the UNSCOPED root by /api/download, which contains every
    # candidate against that root with `_is_within`
    "api/routes.py:unique_sandbox_file",
}

#: §4XC — NOT this fix's files; reported to the parent with the exact change.
#: The test fails if one is fixed (remove it here) or a new one appears.
_SANDBOX_DIR_PENDING: set = set()   # §4XC leftovers: forget + the report_pdf hint now guarded


def _sandbox_dir_containments_without_guard(src_root: Path):
    bad = []
    for p in sorted(Path(src_root).rglob("*.py")):
        tree = ast.parse(p.read_text(errors="ignore"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if "sandbox_dir" not in {a.arg for a in fn.args.args + fn.args.kwonlyargs}:
                continue
            assigned = _assigned_from(fn)
            on_sd = [c for c in _containers(fn)
                     if c == "sandbox_dir" or "sandbox_dir" in assigned.get(c, "")
                     or "anchor" in assigned.get(c, "")]
            if not on_sd:
                continue
            calls = {getattr(c.func, "id", getattr(c.func, "attr", ""))
                     for c in ast.walk(fn) if isinstance(c, ast.Call)}
            if not (calls & _SANDBOX_DIR_GUARDS):
                bad.append(f"{p.relative_to(src_root)}:{fn.name}")
    return bad


def test_every_containment_on_a_given_sandbox_dir_is_backed_by_the_outer_root():
    found = set(_sandbox_dir_containments_without_guard(_SRC)) - _SANDBOX_DIR_EXEMPT
    assert found == _SANDBOX_DIR_PENDING


def test_the_sandbox_dir_enumeration_fires_on_the_pre_fix_shape(tmp_path):
    """The shape of `_get_safe_path_inner` before §4XC: containment against
    the resolved anchor (= the scoped dir it was given) and nothing else."""
    (tmp_path / "fs.py").write_text(
        "def _get_safe_path_inner(sandbox_dir, filename):\n"
        "    anchor = sandbox_dir\n"
        "    target = (anchor / filename).resolve()\n"
        "    _sb_resolved = anchor.resolve()\n"
        "    if not target.is_relative_to(_sb_resolved):\n"
        "        raise ValueError('outside')\n"
        "    return target\n")
    assert _sandbox_dir_containments_without_guard(tmp_path) == ["fs.py:_get_safe_path_inner"]
