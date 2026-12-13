"""§4XO repeat run (req d5e1ad51): `check_page.py http://localhost:8100` ran the script's fallback suite and the reply
said "all suites pass". The run's result now says the argument was none of the script's names."""
import pytest

from ghost_agent.tools.run_args import unknown_suite_note as N

DISPATCH = '''import sys
BASE = "localhost:8100"
def run(feature):
    if feature == "all":
        return 0
    if feature == "sky":
        return 0
    elif "terrain" == feature:
        return 0
    if feature in ("player", 'trees'):
        return 0
    return 0
if __name__ == "__main__":
    feature = sys.argv[1] if len(sys.argv) > 1 else "noise"
    sys.exit(run(feature))
'''


@pytest.fixture
def ws(tmp_path):
    p = tmp_path / "projects" / "p1" / "tests"
    p.mkdir(parents=True)
    (p / "check_page.py").write_text(DISPATCH)
    (p / "plain.py").write_text("import sys\npath = sys.argv[1]\nprint(open(path).read())\n")
    (p / "one.py").write_text("import sys\nmode = sys.argv[1]\nif mode == 'x':\n    pass\n")
    return tmp_path


def test_an_argument_the_script_does_not_know_is_noted(ws):
    proj = ws / "projects" / "p1"
    note = N("python3 tests/check_page.py http://localhost:8100", proj, ws)
    assert "[RUN NOTE] tests/check_page.py" in note and "'http://localhost:8100' is none of them" in note
    assert "all, sky, terrain, player, trees —" in note
    # from the root, through a cd, behind env and timeout, with flags
    assert N("cd /workspace/projects/p1 && timeout 300 python3 tests/check_page.py terain | tail", ws, ws)
    assert N("cd projects/p1 && FOO=1 python3 -u tests/check_page.py x", ws, ws)


@pytest.mark.parametrize("cmd", ["python3 tests/check_page.py all localhost:8100",
                                 "python3 tests/check_page.py terrain", "python3 tests/check_page.py trees",
                                 "python3 tests/check_page.py noise", "python3 tests/check_page.py",
                                 "python3 tests/check_page.py --help", "python3 tests/plain.py data.txt",
                                 "python3 tests/one.py y", "python3 /workspace/../etc/x.py all",
                                 "node tests/check_page.py zzz", "cd /tmp && python3 tests/check_page.py zzz"])
def test_a_known_name_or_an_unreadable_script_notes_nothing(ws, cmd):
    assert N(cmd, ws / "projects" / "p1", ws) == ""


@pytest.mark.asyncio
async def test_the_execute_result_carries_the_note(ws, monkeypatch):
    from ghost_agent.tools import execute as ex
    from ghost_agent.utils import provenance as prov

    async def impl(*a, **k):
        return "--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\nPASS: noise\n"
    monkeypatch.setattr(ex, "_tool_execute_impl", impl)
    monkeypatch.setattr(prov, "run_root", lambda sd, wd: str(ws / "projects" / "p1"))
    monkeypatch.setattr(prov, "workspace_root", lambda sd: str(ws))
    res = await ex.tool_execute(command="python3 tests/check_page.py http://localhost:8100", sandbox_dir=ws,
                                container_workdir="/workspace/projects/p1")
    assert "PASS: noise" in str(res) and "[RUN NOTE]" in str(res)


def test_a_script_outside_the_workspace_is_never_read(tmp_path):
    ws = tmp_path / "ws"
    (ws / "projects" / "p1").mkdir(parents=True)
    (tmp_path / "outside.py").write_text(DISPATCH)
    assert N("python3 ../../../outside.py zzz", ws / "projects" / "p1", ws) == ""
    (ws / "inside.py").write_text(DISPATCH)
    assert N("python3 ../../inside.py zzz", ws / "projects" / "p1", ws)        # the same shape inside: noted


@pytest.mark.parametrize("cmd", ["python3 tests/check_page.py 2>&1 | tail -20", "python3 tests/check_page.py > log.txt",
                                 "python3 tests/check_page.py >log.txt 2>&1", "python3 tests/check_page.py $SUITE",
                                 'python3 tests/check_page.py "$1"'])
def test_r1_a_redirect_or_a_variable_is_no_suite_name(ws, cmd):
    assert N(cmd, ws / "projects" / "p1", ws) == ""


def test_r1_a_path_or_url_script_is_not_a_suite_script(ws):
    t = ws / "projects" / "p1"
    (t / "conv.py").write_text('import sys\npath = sys.argv[1] if len(sys.argv) > 1 else "input.csv"\n'
                               'if path == "-":\n    pass\n')
    (t / "url.py").write_text('import sys\nurl = sys.argv[1].rstrip("/")\nif url == "local":\n    pass\n'
                              'if url == "remote":\n    pass\n')
    assert N("python3 conv.py data.csv", t, ws) == "" and N("python3 url.py http://localhost:8100/", t, ws) == ""


def test_r1_case_is_exact_unless_the_script_folds_it(ws):
    t = ws / "projects" / "p1"
    assert N("python3 tests/check_page.py SKY", t, ws)                       # compared exactly: SKY took the fallback
    (t / "fold.py").write_text(DISPATCH.replace("sys.argv[1] if", "sys.argv[1].lower() if"))
    assert N("python3 fold.py SKY", t, ws) == ""


def test_r1_a_later_cd_keeps_the_note_already_found(ws):
    assert N("python3 tests/check_page.py zzz; cd /etc", ws / "projects" / "p1", ws)
