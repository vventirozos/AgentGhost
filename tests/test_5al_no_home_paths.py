"""§5AL: no file in the tree names one person's home folder.

The tree is published and runs on other people's hosts. A path that starts with a real home folder is right on one
computer only: on a second host the agent told its owner to run a script that was not there (§5AK), and the web
interface followed a log that did not exist. Code takes such a path from `~`, from its own place in the checkout, or
from a setting; launchd templates carry the placeholders __HOME__ and __USER__.

Examples in comments, docs and test data use one of the made-up names below. A new name fails this test: either it
is a real one, or it belongs in the list.
"""
import importlib.util
import plistlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_home_paths", ROOT / "scripts" / "check_home_paths.py")
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)
_hits = checker.hits


def test_no_file_names_a_real_home_folder():
    bad = checker.scan(ROOT)
    assert not bad, f"{len(bad)} paths under a home folder that is not a placeholder: {bad[:40]}"


def test_a_tree_with_a_real_home_folder_is_reported_and_one_without_is_clean(tmp_path):
    """The scan itself, on a small tree with no git folder (as a copied tree has): what it reads and what it skips."""
    name = "mar" + "kos"
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text('LOG = "/Users/x/Data/AI/Logs/a.log"  # an example\n')
    (tmp_path / "README.md").write_text("see ~/Data/AI\n")
    assert checker.scan(tmp_path) == []
    (tmp_path / "src" / "bad.py").write_text(f'LOG = "/Users/{name}/Data/AI/Logs/a.log"\n')
    (tmp_path / "NOTES.md").write_text(f"ran in /home/{name}/bin\n")
    (tmp_path / "src" / "pic.bin").write_bytes(b"\xff\xfe/Users/" + name.encode() + b"\x00\xff")      # not text
    (tmp_path / ".git").write_text(f"gitdir: /Users/{name}/Data/AI/Agent/.git/worktrees/w\n")     # a worktree's link
    (tmp_path / "src" / ".env").write_text(f"KEY_FILE=/Users/{name}/.key\n")                      # private, unpublished
    assert sorted(checker.scan(tmp_path)) == [f"NOTES.md: /home/{name}", f"src/bad.py: /Users/{name}"]
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_home_paths.py")], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and "no path under a real home folder" in run.stdout, run.stdout[-800:]


def test_the_check_itself_sees_a_real_name_and_passes_a_placeholder():
    name = "mar" + "kos"                                    # built here, so this file passes its own check
    assert _hits(f'X = "/Users/{name}/Data/AI/bin/remote.sh"') == ["/Users/" + name]
    assert _hits(f"cd /home/{name}") == ["/home/" + name] and _hits(f"/Users/{name}") == ["/Users/" + name]
    # the forms a first version missed: a dotted name, the end of a sentence, JSON and Windows separators, dashes
    assert _hits(f"/Users/{name}.k/Data") == [f"/Users/{name}.k"] and _hits(f"see /home/{name}. Then") == ["/home/" + name]
    assert _hits("\\/Users\\/" + name) == ["\\/Users\\/" + name] and _hits("C:\\Users\\" + name) == ["\\Users\\" + name]
    assert _hits(f"/tmp/-Users-{name}-Data-AI/x") == [f"-Users-{name}-"]
    assert _hits("see /Users/x/notes and /home/user/.cache, or /Users/<name>/ and /Users/…/x, or /Users/x.") == []
    assert _hits("the folder /Users/ itself, /Users/Shared/x, and a page at example.org/users/7") == []


def test_launchd_templates_carry_placeholders_not_a_user(tmp_path):
    """launchd expands neither `~` nor $HOME, so a template cannot derive the path: it must say what to fill in."""
    problems, templates = checker.launchd_templates(ROOT)
    assert problems == [] and templates >= 3
    # and the check sees a filled-in file, by its values: a comment that names the placeholders does not excuse it
    name = "mar" + "kos"
    job = {"Label": "com.local.x", "UserName": name, "ProgramArguments": ["/bin/bash", f"/Users/{name}/run.sh"],
           "EnvironmentVariables": {"HOME": f"/Users/{name}"}}
    (tmp_path / "interface").mkdir()
    (tmp_path / "interface" / "x.plist").write_bytes(plistlib.dumps(job) + b"<!-- __HOME__ __USER__ -->\n")
    (tmp_path / "interface" / "ok.plist").write_bytes(plistlib.dumps(
        {"Label": "com.local.y", "UserName": "__USER__", "ProgramArguments": ["__HOME__/run.sh", "/usr/bin/true"]}))
    problems, templates = checker.launchd_templates(tmp_path)
    assert sorted(problems) == sorted([f"interface/x.plist: /Users/{name}/run.sh", f"interface/x.plist: /Users/{name}",
                                       f"interface/x.plist: UserName {name}"]) and templates == 1
