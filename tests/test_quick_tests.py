"""§5AY: the everyday test run (`scripts/quick_tests.py`) picks the test files that run what was changed."""
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import quick_tests as Q  # noqa: E402
import run_suite as R  # noqa: E402

OLD = '''"""Ferries."""
import os
LIMIT = 3


class Boat:
    seats = 10

    def load(self, n):
        """Take people."""
        return n <= self.seats


def sail(n):
    # go
    return n > LIMIT
'''


@pytest.mark.parametrize("a, b, functions, names", [
    ("# go", "# go now", set(), set()),
    ("Take people.", "Take everyone.", set(), set()),
    ("n <= self.seats", "n < self.seats", {"Boat.load"}, set()),
    ("n > LIMIT", "n >= LIMIT", {"sail"}, set()),
    ("LIMIT = 3", "LIMIT = 4", set(), {"LIMIT"}),
    ("seats = 10", "seats = 12", set(), {"seats"}),
    ("import os", "import sys as os", set(), {"os"}),
    ("def sail(n)", "def sail(n, m=0)", {"sail"}, set()),
    ("def sail(n)", "def go(n)", {"sail", "go"}, set()),
])
def test_what_changed_is_read_from_the_code(a, b, functions, names):
    """World where it fails: a comment runs hundreds of tests, or a changed limit runs none."""
    assert OLD.count(a) == 1 and Q.changed_parts(OLD, OLD.replace(a, b)) == (functions, names)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A small project with a recorded run: `sail` is run by one test file, `Boat.load` by all three."""
    def git(*a):
        subprocess.run(["git", "-c", "user.name=Elena", "-c", "user.email=elena@example.org", *a], cwd=tmp_path, check=True, capture_output=True)
    for p, t in {"src/ferry.py": OLD, "interface/static/dash/ui.js": "let a", "tests/test_a.py": "", "tests/test_b.py": "", "tests/test_c.py": "# opens /dash"}.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text(t)
    for a in (("init", "-q"), ("add", "."), ("commit", "-qm", "x")):
        git(*a)
    load, sail = "src/ferry.py::Boat.load", "src/ferry.py::sail"
    (tmp_path / "map").mkdir()
    (tmp_path / "map" / "gw0-1.json").write_text(json.dumps({"tests/test_a.py": [load], "tests/test_b.py": [load, sail]}))
    (tmp_path / "map" / "gw1-1.json").write_text(json.dumps({"tests/test_c.py": [load]}))
    (tmp_path / ".git" / "info" / "exclude").write_text("map\n.suite*\n")
    for m in (Q, R):
        monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(R, "MAP", tmp_path / ".suite_map.json.gz")
    monkeypatch.setattr(R, "TIMES", tmp_path / ".suite_file_times.json")
    R.TIMES.write_text(json.dumps({"tests/test_a.py": 1, "tests/test_b.py": 1, "tests/test_c.py": 1}))
    R._save_map(tmp_path / "map", whole=True)
    return tmp_path


def run(monkeypatch, capsys, *args, rc=0):
    ran = []

    def fake(cmd, limit):
        assert limit >= 120
        ran.append([c for c in cmd if str(c).startswith("tests/")])
        return rc
    monkeypatch.setattr(Q, "run_tests", fake)
    monkeypatch.setattr(sys, "argv", ["quick_tests.py", "--since", "HEAD", *args])
    code = Q.main()
    return code, (ran[0] if ran else []), capsys.readouterr().out


@pytest.mark.parametrize("path, a, b, want", [
    ("src/ferry.py", "n > LIMIT", "n >= LIMIT", ["tests/test_b.py"]),
    ("src/ferry.py", "LIMIT = 3", "LIMIT = 4", ["tests/test_b.py"]),
    ("src/ferry.py", "n <= self.seats", "n < self.seats", ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"]),
    ("src/ferry.py", "# go", "# go now", []),
    ("interface/static/dash/ui.js", "let a", "let b", ["tests/test_c.py"]),
    ("tests/test_a.py", "", "x = 1", ["tests/test_a.py"]),
])
def test_a_change_runs_the_tests_that_use_it(repo, monkeypatch, capsys, path, a, b, want):
    """World where it fails: the tests of the changed code are not among those that run."""
    p = repo / path
    p.write_text(p.read_text().replace(a, b, 1) if a else b)
    assert run(monkeypatch, capsys)[1] == want


def test_the_tests_failure_is_its_failure_and_a_list_runs_nothing(repo, monkeypatch, capsys):
    """World where it fails: a red quick run looks green."""
    assert run(monkeypatch, capsys) == (0, [], run(monkeypatch, capsys)[2])                  # nothing changed
    (repo / "tests" / "test_new.py").write_text("")                                           # not in git yet
    assert run(monkeypatch, capsys, rc=1)[:2] == (1, ["tests/test_new.py"])
    assert run(monkeypatch, capsys, "--list")[1] == []


def test_what_does_not_fit_is_said_and_the_rare_user_comes_first(repo, monkeypatch, capsys):
    """World where it fails: it runs for ten minutes, or leaves tests out without a word."""
    R.TIMES.write_text(json.dumps({"tests/test_a.py": 300, "tests/test_b.py": 300, "tests/test_c.py": 300}))
    p = repo / "src/ferry.py"
    p.write_text(p.read_text().replace("n <= self", "n < self").replace("n > LIMIT", "n >= LIMIT"))
    _, ran, out = run(monkeypatch, capsys, "--minutes", "1")
    assert ran == ["tests/test_b.py"] and "LEFT OUT for time: 2 related" in out


def test_a_changed_slow_test_file_does_not_push_the_others_out(repo, monkeypatch, capsys):
    """World where it fails (12-28): an edited voice test took the whole time and the changed code went untested."""
    R.TIMES.write_text(json.dumps({"tests/test_a.py": 9000, "tests/test_b.py": 1, "tests/test_c.py": 1}))
    (repo / "tests/test_a.py").write_text("x = 1")
    p = repo / "src/ferry.py"
    p.write_text(p.read_text().replace("n > LIMIT", "n >= LIMIT"))
    assert run(monkeypatch, capsys)[1] == ["tests/test_a.py", "tests/test_b.py"]


def test_a_new_files_imports_relate_it_to_nothing(repo, monkeypatch, capsys):
    """World where it fails (12-28): a new file that imports json made 1,400 test files related."""
    (repo / "src" / "harbor.py").write_text("import json\nPIER = 4\ndef moor():\n    return PIER\n")
    (repo / "tests" / "test_b.py").write_text("import json")
    (repo / "tests" / "test_c.py").write_text("PIER = json = 2")
    assert run(monkeypatch, capsys, "--list")[2].count("tests/test_") == 2                    # the two edited here


def test_among_equals_the_test_about_the_file_comes_first(repo, monkeypatch, capsys):
    """World where it fails: whichever is quickest wins over the test of the changed module."""
    sail, load = "src/ferry.py::sail", "src/ferry.py::Boat.load"
    ran = {"tests/test_a.py": [sail, *(f"src/x.py::f{i}" for i in range(50))], "tests/test_b.py": [sail, load]}
    (repo / "src/ferry.py").write_text(OLD.replace("n > LIMIT", "n >= LIMIT"))
    weight, _ = Q.score(["src/ferry.py"], "HEAD", ran, {"tests/test_a.py": "", "tests/test_b.py": ""})
    assert weight["tests/test_b.py"] > weight["tests/test_a.py"]


def test_a_run_that_hangs_is_stopped_with_its_workers_and_is_a_failure(tmp_path, monkeypatch, capsys):
    """World where it fails (12-28): a change made a test loop; the quick run waited, and a stopped run left its workers going."""
    monkeypatch.setattr(Q, "ROOT", tmp_path)
    worker = "import os, time; open('pid', 'w').write(str(os.getpid())); time.sleep(60)"
    code = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {worker!r}])"
    assert Q.run_tests([sys.executable, "-c", code], limit=2) == 1 and "a test hangs" in capsys.readouterr().out
    pid = int((tmp_path / "pid").read_text())
    for _ in range(100):
        if subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()[:1] in ("", "Z"):
            break
        time.sleep(0.05)
    else:
        pytest.fail("its worker is still running")
    assert Q.run_tests([sys.executable, "-c", "raise SystemExit(3)"], limit=20) == 3


def test_a_change_every_test_shares_asks_for_the_full_run(repo, monkeypatch, capsys):
    """World where it fails: a changed conftest looks tested after a handful of files."""
    (repo / "tests" / "conftest.py").write_text("x = 1")
    assert "NEEDS THE FULL RUN: tests/conftest.py" in run(monkeypatch, capsys)[2]


def test_a_part_renews_only_its_own_record(repo):
    """World where it fails: after one quick run every other test is forgotten."""
    def kept():
        d = json.loads(gzip.decompress(R.MAP.read_bytes()))
        return {t: [d["functions"][i] for i in ids] for t, ids in d["tests"].items()}
    before = kept()
    notes = repo / "notes"
    notes.mkdir()
    (notes / "gw0-2.json").write_text(json.dumps({"tests/test_a.py": ["src/ferry.py::sail"]}))
    R._save_map(notes, whole=False)
    assert kept() == {**before, "tests/test_a.py": ["src/ferry.py::sail"]}
    R.MAP.unlink()
    R._save_map(notes, whole=False)
    assert not R.MAP.exists()                       # a part alone would read as "nothing else runs this"


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="Python 3.12+")
def test_the_recorder_notes_each_files_own_functions(tmp_path):
    """World where it fails: only the first test file to call a function is noted for it."""
    for n in "ab":
        (tmp_path / f"test_{n}.py").write_text(
            "import sys\nsys.path.insert(0, %r)\nimport quick_tests as Q\ndef test_x():\n    Q.pick({}, {}, 1)\n%s" % (
                str(ROOT / "scripts"), "    Q.parts('x = 1')\n" if n == "b" else ""))
    env = {**__import__("os").environ, "GHOST_SUITE_MAP": str(tmp_path / "m"), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "tests.suite_map_plugin", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
                           str(tmp_path)], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    ran = json.loads(next((tmp_path / "m").glob("*.json")).read_text())
    assert ran["test_a.py"] == ["scripts/quick_tests.py::pick"]
    assert {"scripts/quick_tests.py::parts", "scripts/quick_tests.py::pick"} <= set(ran["test_b.py"])
