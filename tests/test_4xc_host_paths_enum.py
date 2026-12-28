"""§4XC r1 — the enumeration behind the check-then-use fix.

Every host operation on a path inside the sandbox goes through
`utils/host_paths` (the pinned walk from the OUTER root, O_NOFOLLOW at every
component, the operation relative to the parent's fd). This test walks the
AST of every module the round touched and lists each PATH-based file
operation outside host_paths: `read_text`, `read_bytes`, `write_text`,
`write_bytes`, `unlink`, `mkdir`, `rename`/`replace`, `chmod`, `open()`,
`shutil.rmtree/copy*/move/copytree`, `os.replace/rename/unlink/remove/
rmdir/makedirs/chmod/open`, `tempfile.mkstemp/NamedTemporaryFile`,
`pymupdf.open` — called, or handed to a thread as a callable
(`to_thread(path.write_bytes, …)`). A call carrying `dir_fd=` /
`src_dir_fd=` is fd-relative and not listed.

Each hit must be on the allow-list below with the reason it is not a
sandbox path (or is already bound to a checked inode). A new by-path call
on a sandbox path fails here, and an entry whose call is gone fails too
(the list never goes stale). `test_the_scan_fires_on_an_injected_call`
shows each shape is caught.
"""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _4xc_enum_sites import OPEN, SITES  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "ghost_agent"

MODULES = [
    "tools/file_system.py", "tools/memory.py", "sandbox/jobs.py", "tools/image_gen.py",
    "tools/scaffold.py", "tools/probe_model.py", "core/isolation.py", "core/page_check.py",
    "tools/runs.py", "tools/browser.py", "tools/screenshot_render.py",
    # §4XC r1b
    "tools/outline.py", "memory/pdf_ingest.py", "memory/audio_ingest.py", "tools/subject_photos.py",
    "memory/youtube_ingest.py",
]

#: §4XC r1b: modules scanned only inside the named functions (core/agent.py is
#: 37k lines; these are the functions that read or write SANDBOX files)
FUNC_SCOPED = {
    "core/agent.py": ("GhostAgent._reach_note_after_write", "GhostAgent._page_check_after_write",
                      "GhostAgent._execute_web_artifact", "GhostAgent.handle_chat"),
}

PATH_METHODS = {"read_text", "read_bytes", "write_text", "write_bytes", "unlink", "rmdir",
                "touch", "mkdir", "rename", "replace", "symlink_to", "chmod", "open"}
MODULE_FUNCS = {("shutil", "rmtree"), ("shutil", "copy"), ("shutil", "copy2"), ("shutil", "copyfile"),
                ("shutil", "copytree"), ("shutil", "move"), ("os", "replace"), ("os", "rename"),
                ("os", "unlink"), ("os", "remove"), ("os", "rmdir"), ("os", "makedirs"), ("os", "chmod"),
                ("os", "open"), ("tempfile", "mkstemp"), ("tempfile", "NamedTemporaryFile"),
                ("pymupdf", "open"), ("fitz", "open"), ("os", "walk")}     # §4XC r1b: a by-path walk followed a swapped folder
FD_KW = {"dir_fd", "src_dir_fd", "dst_dir_fd"}
_NOT_PATHS = {"os", "shutil", "tempfile", "pymupdf", "fitz", "io", "codecs", "re"}


#: §4XC r2: by-path shapes that are bare calls (not methods): a response that
#: re-opens the path, a PDF writer that writes by path
NAME_FUNCS = {"open", "FileResponse"}
#: §4XC r2: method shapes beyond PATH_METHODS — pymupdf writes by path
WRITER_ATTRS = {("pymupdf", "DocumentWriter"), ("fitz", "DocumentWriter")}
#: §4XC r2 D (MAJOR-3): a by-path LISTING returned HOST names (a folder swapped for a link mid-walk) into the
#: prompt / DB; os.fwalk (MAJOR-2) opens sub-folders without O_NOFOLLOW|O_NONBLOCK. Listings by fd are fine.
LISTING_FUNCS = {("os", "listdir"), ("os", "scandir"), ("os", "fwalk"), ("glob", "glob"), ("glob", "iglob"),
                 ("_glob", "glob"), ("_glob", "iglob")}
LISTING_METHODS = {"iterdir", "glob", "rglob"}
#: §4XC E (MINOR-2): a by-path STAT follows a link: a host file's size/mtime (or mere existence) reached the
#: prompt ("last written 2017-…"). `os.path.*` and `os.stat` / `Path.stat()`; an fd or follow_symlinks=False
#: is not by path. (`Path.exists/is_file/is_dir` — 350+ calls — are not in the vocabulary: stated in the report.)
STAT_PATH_FUNCS = {"getsize", "getmtime", "exists", "isdir", "isfile"}
#: §4XC r2 D (MAJOR-1): `read_capped_verified(realpath(p))` re-resolves at the moment of use — the check is void
_RESOLVERS = {"realpath", "resolve", "abspath_resolved"}


def _is_fd_arg(node) -> bool:
    """`os.listdir(dfd)` / `os.scandir(fd)`: a listing through an fd, not a path."""
    return isinstance(node, ast.Name) and ("fd" in node.id.lower())


def _op(func, nargs):
    if isinstance(func, ast.Name) and func.id in NAME_FUNCS:
        return func.id
    if not isinstance(func, ast.Attribute):
        return None
    v = func.value
    if isinstance(v, ast.Name) and (v.id, func.attr) in WRITER_ATTRS:
        return f"{v.id}.{func.attr}"
    if func.attr == "save" and nargs and nargs >= 1:
        return ".save"                                   # doc.save(path) / img.save(path): a by-path write
    if isinstance(v, ast.Name) and (v.id, func.attr) in MODULE_FUNCS:
        return f"{v.id}.{func.attr}"
    if isinstance(v, ast.Name) and (v.id, func.attr) in LISTING_FUNCS:
        return f"{v.id}.{func.attr} (listing)"
    if (isinstance(v, ast.Attribute) and v.attr == "path" and isinstance(v.value, ast.Name)
            and v.value.id == "os" and func.attr in STAT_PATH_FUNCS):
        return f"os.path.{func.attr} (stat)"
    if isinstance(v, ast.Name) and v.id == "os" and func.attr == "stat":
        return "os.stat (stat)"
    if func.attr == "stat" and nargs == 0 and not (isinstance(v, ast.Name) and v.id in _NOT_PATHS):
        return ".stat (stat)"
    if (isinstance(v, ast.Name) and v.id in _NOT_PATHS) or isinstance(v, ast.Constant):
        return None
    if func.attr in LISTING_METHODS and nargs is not None:
        return "." + func.attr + " (listing)"
    if func.attr in PATH_METHODS:
        if func.attr in ("replace", "rename") and nargs not in (1, None):
            return None                                  # str.replace(old, new)
        return "." + func.attr
    return None


def scan(source) -> set:
    """``{(function, op)}`` for every path-based operation in ``source`` (text, or an ``ast`` tree)."""
    found = set()

    class V(ast.NodeVisitor):
        def __init__(self):
            self.stack = []

        def _scope(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

        def visit_Call(self, node):
            where = ".".join(self.stack) or "<module>"
            op = _op(node.func, len(node.args))
            kws = {k.arg for k in node.keywords}
            if op == ".save" and not node.args:
                op = None
            if op and op.endswith("(listing)") and node.args and _is_fd_arg(node.args[0]):
                op = None                                # a listing through an fd
            if op and op.endswith("(stat)") and ("follow_symlinks" in kws or (node.args and _is_fd_arg(node.args[0]))):
                op = None                                # an lstat / an fstat
            fn = node.func
            fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fname == "read_capped_verified" and node.args and isinstance(node.args[0], ast.Call):
                inner = node.args[0].func
                iname = inner.id if isinstance(inner, ast.Name) else getattr(inner, "attr", "")
                if iname in _RESOLVERS:
                    found.add((where, "read_capped_verified (resolved at use)"))
            if op and op.endswith("chmod") and "follow_symlinks" not in kws:
                op += " (follows links)"                 # §4XC r2: os.chmod / Path.chmod follow a link
            if op and not (kws & FD_KW):
                found.add((where, op))
            for a in node.args:                          # to_thread(path.write_bytes, data)
                if isinstance(a, ast.Attribute):
                    ref = _op(a, None)
                    if ref and ref.endswith("(stat)") and (kws & (FD_KW | {"follow_symlinks"})):
                        ref = None                       # _retry(os.stat, name, dir_fd=…): an lstat by fd
                    if ref:
                        found.add((where, ref + " (as a callable)"))
            self.generic_visit(node)

    V().visit(source if isinstance(source, ast.AST) else ast.parse(source))
    return found


# (module, function, op) -> why it is not a by-path operation on a sandbox entry
ALLOWED = {
    # --- core/isolation.py: forks live in the HOST temp dir, never in the sandbox
    ("core/isolation.py", "_chmod_writable", "os.chmod (follows links)"):
        "the fork copy in the host temp dir (agent-made, copied without links)",
    ("core/isolation.py", "_fork_memory_dir", ".mkdir"): "a fork-local memory dir under the fork temp dir",
    ("core/isolation.py", "_fork_owner_is_alive", ".read_text"): "the fork's owner stamp, host temp dir",
    ("core/isolation.py", "_remove_workspace", "shutil.rmtree"): "deletes a fork in the host temp dir",
    ("core/isolation.py", "_write_owner_stamp", ".write_text"): "the fork's owner stamp, host temp dir",
    ("core/isolation.py", "sweep_fork_workspaces", "shutil.rmtree"): "tmpghost-fork-* in the host temp dir",
    ("core/isolation.py", "sweep_own_forks", ".read_text"): "fork owner stamp, host temp dir",
    ("core/isolation.py", "sweep_own_forks", "shutil.rmtree"): "own forks in the host temp dir",
    # --- sandbox/jobs.py
    ("sandbox/jobs.py", "SandboxJobSupervisor._save", ".mkdir"):
        "`.jobs` is ONE component under the trusted workspace root; mkdir never follows a link at its leaf",
    ("sandbox/jobs.py", "SandboxJobSupervisor._write_script", ".mkdir"): "same `.jobs` mkdir",
    ("sandbox/jobs.py", "SandboxJobSupervisor._save_launches", ".mkdir"): "launch ledger: beside the workspace, not in it",
    ("sandbox/jobs.py", "SandboxJobSupervisor._save_launches", "os.replace"): "launch ledger: outside the sandbox",
    ("sandbox/jobs.py", "SandboxJobSupervisor._set_inflight", ".mkdir"): "foreground-run notes: outside the sandbox",
    ("sandbox/jobs.py", "SandboxJobSupervisor._set_inflight", "os.replace"): "foreground-run notes: outside the sandbox",
    ("sandbox/jobs.py", "SandboxJobSupervisor._save_nonces", ".mkdir"): "nonce store: outside the sandbox",
    ("sandbox/jobs.py", "SandboxJobSupervisor._save_nonces", "os.replace"): "nonce store: outside the sandbox",
    # --- tools/browser.py
    ("tools/browser.py", "_runner_script", ".read_text"): "the agent's own browser_runner.py source",
    ("tools/screenshot_render.py", "analyze_screenshot_render", ".open"): "PIL Image.open on in-memory bytes",
    # --- tools/file_system.py
    ("tools/file_system.py", "_commit_replace._once", "os.replace"):
        "no caller left in this module (the pinned `_commit_replace_at` replaced it); kept for importers",
    ("tools/file_system.py", "_node_check_source", "tempfile.NamedTemporaryFile"): "a host temp file of the agent's own",
    ("tools/file_system.py", "_node_check_source", "os.unlink"): "that same host temp file",
    ("tools/file_system.py", "_open_dir_nofollow", "os.open"): "the O_NOFOLLOW primitive (dir_fd passed through **kw)",
    ("tools/file_system.py", "_read_regular_nofollow", "os.open (as a callable)"):
        "bound to the inode `_inode_write_refusal` proved is inside the outer root (fd canonical path)",
    ("tools/file_system.py", "_read_text_guarded", "os.open (as a callable)"):
        "re-open checked against the guard-cleared (st_dev, st_ino)",
    ("tools/file_system.py", "_write_edit_nofollow", "os.open (as a callable)"):
        "write bound to the guard-cleared identity stamp (dev/ino/size/mtime/ctime)",
    ("tools/file_system.py", "_replace_text_impl._inode_check", "os.open (as a callable)"):
        "the guard's own open: its fd's canonical path is checked against the outer root",
    ("tools/file_system.py", "_replace_text_impl._streaming_replace", "os.open"):
        "source re-open bound to the guard-cleared (st_dev, st_ino); staging is dir_fd-relative",
    ("tools/file_system.py", "_replace_text_impl._streaming_replace", "open"): "open() on an fd already verified",
    ("tools/file_system.py", "_syntax_feedback._private_copy", "open"): "a private host temp copy (mkdtemp)",
    ("tools/file_system.py", "copytree_nofollow", "os.makedirs"):
        "no dest_root: only the fork/memory copies whose destination is a host temp dir",
    ("tools/file_system.py", "copytree_nofollow", "os.open"):
        "the two top opens: pinned from the root when one is given, else a trusted host path",
    ("tools/file_system.py", "read_bytes_nofollow", "os.open"): "leaf O_NOFOLLOW primitive (dir_fd form used for the sandbox)",
    ("tools/file_system.py", "read_bytes_nofollow_fd", "os.open"): "leaf O_NOFOLLOW primitive",
    ("tools/file_system.py", "read_text_nofollow", "os.open"): "leaf O_NOFOLLOW primitive",
    ("tools/file_system.py", "write_text_nofollow", "os.open"): "leaf O_NOFOLLOW primitive",
    ("tools/file_system.py", "write_text_nofollow_in_dir", "os.open"): "opens the dir O_NOFOLLOW, then dir_fd-relative",
    ("tools/file_system.py", "tool_list_files._build_map", "os.open"): "opens the RESOLVED outer root itself",
    ("tools/file_system.py", "tool_read_document_chunked._extract_chunk", "pymupdf.open"):
        "pymupdf.open(stream=…) on bytes read through the pinned walk",
    # --- tools/image_gen.py
    ("tools/image_gen.py", "_png_transparent_share", ".open"): "PIL Image.open on in-memory bytes",
    # --- tools/memory.py
    ("tools/memory.py", "_removed_profile_fields", ".read_text"): "the owner profile in GHOST_HOME",
    ("tools/memory.py", "tool_knowledge_base._wipe", ".unlink"): "the KB dump in GHOST_HOME",
    ("tools/memory.py", "tool_knowledge_base._wipe", ".write_text"): "KB catalogue in GHOST_HOME",
    ("tools/memory.py", "tool_knowledge_base._wipe", "open"): "KB dump in GHOST_HOME",
    ("tools/memory.py", "tool_knowledge_base._wipe", "os.replace"): "KB catalogue in GHOST_HOME",
    # --- §4XC r1b: os.walk joins the scan. (§4XC r2 D: the four "names only" walks of r1b — _basename_match,
    # _missing_file_message, tool_gain_knowledge._resolve_file, tool_unified_forget — were NOT harmless: a
    # folder swapped mid-walk put HOST names in the prompt. All four now list through
    # host_paths.walk_in_sandbox and left this table.)
    ("core/isolation.py", "_chmod_writable", "os.walk"): "the fork copy in the host temp dir",
    ("core/isolation.py", "_clear_immutable_tree", "os.walk"): "the fork copy in the host temp dir",
    ("core/isolation.py", "_measure_source", "os.walk"):
        "sizes only (lstat), the copy itself is copytree_nofollow from pinned fds",
    # --- §4XC r1b modules
    ("tools/outline.py", "build_symbol_index", ".open"):
        "`_os.open(root)` only when no sandbox_dir is given (a host-side caller's own tree); "
        "the `symbols` tool passes sandbox_dir → open_scope_dir from the outer root",
    ("memory/pdf_ingest.py", "iter_pdf_chunks", "pymupdf.open"):
        "the PATH branch is for host-side callers; the sandbox ingest passes bytes read through the pinned walk",
    ("memory/audio_ingest.py", "extract_window_wav", ".read_bytes"): "ffmpeg's output WAV in a private host temp dir",
    ("tools/subject_photos.py", "_open_photo", ".open"): "PIL Image.open on in-memory bytes",
    ("tools/subject_photos.py", "crop_first_panel", ".open"): "PIL Image.open on in-memory bytes",
    ("memory/youtube_ingest.py", "ensure_pot_server", ".mkdir"): "the POT helper's log folder (operator path)",
    ("memory/youtube_ingest.py", "ensure_pot_server", "open"): "the POT helper's log file (operator path)",
}


import functools


#: §4XC r2: the scan covers EVERY module of src/ghost_agent (round 1 scanned only the modules it touched,
#: and the sites it never reached — the cleanup, the PDF writer, the routes — were where the defects were).
#: MODULES / FUNC_SCOPED above stay as the round-1 record; host_paths itself is the chokepoint.
_EXEMPT_MODULES = {"utils/host_paths.py"}


@functools.lru_cache(maxsize=None)
def _found():
    out = set()
    for f in sorted(SRC.rglob("*.py")):
        m = f.relative_to(SRC).as_posix()
        if m in _EXEMPT_MODULES:
            continue
        for fn, op in scan(ast.parse(f.read_text(encoding="utf-8"))):
            out.add((m, fn, op))
    return frozenset(out)


def _accounted():
    return set(ALLOWED) | set(SITES) | set(OPEN)


def test_every_path_based_operation_in_the_source_is_accounted_for():
    unexpected = sorted(_found() - _accounted())
    assert not unexpected, (
        "a by-path file operation outside host_paths — route it through the pinned walk "
        "(host_paths.pinned_parent / read_capped(root=) / write_into_sandbox / unlink_under …) "
        f"or list it in tests/_4xc_enum_sites.py with a reason: {unexpected}")


def test_the_allow_list_is_not_stale():
    stale = sorted(_accounted() - _found())
    assert not stale, f"listed calls that no longer exist — drop them: {stale}"


def test_every_allowance_has_a_reason():
    for table in (ALLOWED, SITES, OPEN):
        assert all(isinstance(r, str) and len(r) > 10 for r in table.values())
    assert all(r.startswith("OPEN") for r in OPEN.values())
    assert not (set(ALLOWED) | set(SITES)) & set(OPEN)


def test_the_r2_sites_are_converted_not_listed():
    """The reviewer's round-2 sites: none of them may come back as a by-path call (C1 cleanup, C2 PDF,
    M1 task files, M4 parts line, M5 routes, the status prune)."""
    found = _found()
    for m, fn in [("core/workspace_cleanup.py", "sweep_project_workspace"),
                  ("core/workspace_cleanup.py", "tidy_project_workspace"),
                  ("core/workspace_cleanup.py", "_named_by_project"),
                  ("core/workspace_cleanup.py", "_referenced_media"),
                  ("tools/report_pdf.py", "_sections_from_files"),
                  ("tools/projects.py", "_files_for_task"),
                  ("core/task_state.py", "_open_part_line"),
                  ("api/routes.py", "download_file"), ("api/routes.py", "upload_file"),
                  ("api/routes.py", "upload_file._write_file"),
                  ("tools/execute.py", "_prune_status_dir"), ("tools/execute.py", "read_status_file"),
                  ("memory/projects.py", "ProjectStore._chmod_tree"),
                  ("core/project_research.py", "backfill_legacy_brief_shas"),
                  # stage C: the 62 sites the list still held OPEN
                  ("api/routes.py", "load_workspace"), ("api/routes.py", "_restore_file_member"),
                  ("api/routes.py", "_restore_dir_metadata"), ("api/routes.py", "_add_owner_access"),
                  ("api/routes.py", "_unfreeze_tree"), ("api/routes.py", "_mkdir_unfreezing"),
                  ("core/agent.py", "_read_bounded"), ("core/agent.py", "_read_doc_for_check"),
                  ("core/code_claims.py", "_host_text"), ("core/dream.py", "Dreamer._backfill_file_manifests"),
                  ("core/experiment_gate.py", "_holds"), ("core/experiment_gate.py", "_named_text_files"),
                  ("core/experiment_gate.py", "_read"), ("core/experiment_gate.py", "quarantine"),
                  ("core/project_concepts.py", "_read_requirements"), ("core/task_deliverable.py", "_read_head"),
                  ("core/verifier.py", "Verifier._call_llm_vision"), ("core/verifier.py", "Verifier._tool_look_at"),
                  ("core/write_continuation.py", "_canonical_result"),
                  ("core/write_continuation.py", "_in_progress_note"),
                  ("core/write_continuation.py", "continue_cut_write"),
                  ("memory/projects.py", "ProjectStore.create_project"),
                  ("memory/projects.py", "ProjectStore.ensure_workspace"),
                  ("memory/projects.py", "ProjectStore.render_changelog"),
                  ("memory/projects.py", "ProjectStore.render_project_map"),
                  ("memory/projects.py", "ProjectStore.render_release_md"),
                  ("sandbox/services.py", "ServiceSupervisor._kill_service"),
                  ("sandbox/services.py", "ServiceSupervisor._save"),
                  ("sandbox/services.py", "ServiceSupervisor._start_impl"),
                  ("tools/acquired_skills.py", "tool_create_skill"),
                  ("tools/browser_support.py", "_overwrite_refusal"),
                  ("tools/browser_support.py", "_runner_first_url"),
                  ("tools/execute.py", "tool_execute"),
                  ("tools/file_versions.py", "_prune"), ("tools/file_versions.py", "keep_previous"),
                  ("tools/file_versions.py", "restore_version"), ("tools/file_versions.py", "sweep")]:
        assert not {h for h in found if h[0] == m and h[1] == fn}, (m, fn)
    from _4xc_enum_sites import OPEN as _open
    assert not _open, f"stage C: the OPEN list must end empty: {sorted(_open)}"


def test_the_scan_flags_the_round_1_versions_of_the_r2_sites():
    """Each defect shape round 2 fixed, as the round-1 code spelled it, is caught by the scan."""
    old = {
        "C1 delete": "def sweep(fpath):\n    fpath.unlink()\n",
        "C1 trash": "import shutil\ndef trash(fpath, dest):\n    shutil.move(str(fpath), str(dest))\n",
        "C1 rmdir": "def prune(d):\n    d.rmdir()\n",
        "C1 walk": "import os\ndef walk(root):\n    os.walk(root, topdown=True, followlinks=False)\n",
        "C2 writer": "import pymupdf\ndef render(out_path):\n    pymupdf.DocumentWriter(str(out_path))\n",
        "C2 read": "def src(fp):\n    fp.read_text(encoding='utf-8')\n",
        "C2 save": "def save(doc, path):\n    doc.save(path)\n",
        "M1 read": "def files(p):\n    p.read_text(encoding='utf-8', errors='replace')\n",
        "M4 open": "def part(path):\n    open(path, 'rb')\n",
        "M5 download": "def dl(file_path):\n    return FileResponse(path=str(file_path))\n",
        "M5 upload": "def up(file_path):\n    open(file_path, 'wb')\n",
        "chmod path": "def ro(p, m):\n    p.chmod(m)\n",
        "chmod os": "import os\ndef ro(p, m):\n    os.chmod(p, m)\n",
        "prune": "import os\ndef prune(e):\n    os.unlink(e.path)\n",
    }
    for what, src in old.items():
        assert scan(src), what
    assert ("dl", "FileResponse") in scan(old["M5 download"])
    assert ("render", "pymupdf.DocumentWriter") in scan(old["C2 writer"])
    assert ("ro", ".chmod (follows links)") in scan(old["chmod path"])
    assert ("ro", "os.chmod (follows links)") in scan(old["chmod os"])
    # the fixed spellings are not flagged
    assert not scan("import os\ndef ro(n, m, d):\n    os.chmod(n, m, dir_fd=d, follow_symlinks=False)\n")
    assert not scan("def save(img, buf):\n    img.save()\n")


def test_the_function_scoped_scan_fires_inside_an_agent_sandbox_function():
    """§4XC r1b: an injected by-path read inside a scoped core/agent function is caught; one outside them is not
    this test's business."""
    tree = ast.parse((SRC / "core/agent.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_reach_note_after_write")
    fn.body.insert(0, ast.parse("Path('x').read_text()").body[0])      # injected through the tree
    assert ("GhostAgent._reach_note_after_write", ".read_text") in scan(tree)
    assert ("_injected", "os.walk") in scan("import os\ndef _injected(p):\n    os.walk(p)\n")


def test_the_scan_fires_on_an_injected_call():
    """Each shape the class took, injected into a copy of file_system.py."""
    def _with(extra: str):
        tree = ast.parse((SRC / "tools/file_system.py").read_text(encoding="utf-8"))
        tree.body.extend(ast.parse(extra).body)                          # injected through the tree
        return tree
    shapes = {
        "path.read_text()": ".read_text",
        "path.write_bytes(b'x')": ".write_bytes",
        "path.unlink()": ".unlink",
        "path.parent.mkdir(parents=True)": ".mkdir",
        "path.replace(other)": ".replace",
        "shutil.rmtree(path)": "shutil.rmtree",
        "shutil.copy2(path, other)": "shutil.copy2",
        "os.replace(tmp, path)": "os.replace",
        "open(path, 'rb')": "open",
        "pymupdf.open(path)": "pymupdf.open",
        "tempfile.mkstemp(dir=str(path.parent))": "tempfile.mkstemp",
    }
    for stmt, op in shapes.items():
        src = _with(f"def _injected(path, other, tmp):\n    {stmt}\n")
        hit = {(fn, o) for fn, o in scan(src)} - {(fn, o) for (m, fn, o) in ALLOWED if m == "tools/file_system.py"}
        assert ("_injected", op) in hit, stmt
    src = _with("async def _injected(path):\n    await asyncio.to_thread(path.write_bytes, b'x')\n")
    assert ("_injected", ".write_bytes (as a callable)") in scan(src)
    # fd-relative forms are not by-path
    src = _with("def _injected(dfd):\n    os.unlink('x', dir_fd=dfd)\n    os.replace('a', 'b', src_dir_fd=dfd, dst_dir_fd=dfd)\n")
    assert not {h for h in scan(src) if h[0] == "_injected"}
    # str.replace is not Path.replace
    assert not {h for h in scan("def _injected(s):\n    s.replace('a', 'b')\n")}
