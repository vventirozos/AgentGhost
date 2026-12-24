"""Every request says what it was sent, on one log line (2026-12-24): `bin/ghost.log.parser` shows it as the
request's title. Before, only the memory bus named the message, so a member's request or a probe had none."""
from ghost_agent.core import agent as agent_mod
from ghost_agent.utils.logging import Icons


def test_the_message_is_logged_once_under_its_own_title(monkeypatch):
    seen = []
    monkeypatch.setattr(agent_mod, "pretty_log", lambda title, content=None, **k: seen.append((title, content, k.get("icon"))))
    agent_mod._log_request_text("  when does the ferry to Kos leave ?  ")
    assert seen == [("Request Text", "when does the ferry to Kos leave ?", Icons.REQUEST_TEXT)]


def test_a_message_without_text_logs_nothing_and_a_failing_log_breaks_nothing(monkeypatch):
    seen = []
    monkeypatch.setattr(agent_mod, "pretty_log", lambda *a, **k: seen.append(a))
    for empty in ("", "   ", None):
        agent_mod._log_request_text(empty)
    assert seen == []                                   # a picture alone: no empty title line

    def broken(*a, **k):
        raise RuntimeError("the console is gone")
    monkeypatch.setattr(agent_mod, "pretty_log", broken)
    agent_mod._log_request_text("still answered")       # does not raise


def test_the_icon_is_its_own():
    icons = [v for k, v in vars(Icons).items() if k.isupper()]
    assert icons.count(Icons.REQUEST_TEXT) == 1


def test_the_line_is_written_right_under_the_frame_from_the_message_as_sent():
    """Lower down, three exits answer without a model call (an owner command, a member's bare link, a cancel):
    a call placed after them left those requests without a title."""
    import inspect
    src = inspect.getsource(agent_mod)
    frame = src.index('pretty_log("Request Initialized", special_marker="BEGIN"')
    assert 0 < src.index("_log_request_text(_last_user_text(", frame) - frame < 400
    assert src.count("_log_request_text(_last_user_text(") == 1
    text = agent_mod._last_user_text
    assert text([{"role": "user", "content": "first"}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "the last one"}]) == "the last one"
    assert text([{"role": "user", "content": [{"type": "text", "text": "what is"}, {"type": "image_url", "image_url": {}}, {"type": "text", "text": "this ?"}]}]) == "what is this ?"
    assert text(None) == "" and text([{"role": "system", "content": "s"}, "junk"]) == "" and text([{"role": "user", "content": None}]) == ""


def test_the_words_of_a_message_are_not_read_as_the_agents_own_lines(tmp_path):
    """The line carries what anyone wrote: a reader that looked for "request started" anywhere would count a
    message that holds those words as a request, and the Slack status would end on "request finished"."""
    import importlib.util
    import time
    from pathlib import Path
    from ghost_agent.core import liveness
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "ghost-agent.log").write_text("\n".join([
        f"{now} - GhostStream - INFO - [a1b2c3d4 +0.00s] request started — a1b2c3d4 at 10:00:00 origin=user",
        f"{now} - GhostStream - INFO - [a1b2c3d4 +0.00s] request text — why does the log say request started origin=user twice ?",
        f"{now} - GhostStream - INFO - [a1b2c3d4 +0.01s] request text — did the verifier say CONFIRMED ?",
    ]) + "\n", encoding="utf-8")
    assert liveness._count_user_turns(tmp_path, 24.0)[:2] == (1, 1)
    import inspect
    assert "(?:thinking|drafting|request text) —" in inspect.getsource(liveness)       # the verifier probe skips the message too
    spec = importlib.util.spec_from_file_location("slack_main_scan", Path(__file__).resolve().parent.parent / "interface/externals/slack_bot/main.py")
    src = Path(spec.origin).read_text(encoding="utf-8")
    ns = {}
    start = src.index("_FRAME_TAG_RE = ")
    exec("import re\n_ANSI_RE = re.compile(r'\\x1b\\[[0-9;?]*[A-Za-z]')\nEMOJI_MAP = {'✅': 'done'}\n" + src[start:src.index("\n\n\n", src.index("def scan_log_line"))], ns)
    scan = ns["scan_log_line"]
    assert scan("│  A1  10:00:00  📩  +0.00s  request text              is the request finished ? ✅", "a1b2c3d4", "A1") == ("A1", None)
    assert scan("│  A1  10:00:05  💭  +5.00s  thinking                  the request finished early", "a1b2c3d4", "A1") == ("A1", None)
    assert scan("└─ A1  request finished  +6.0s  10:00:06 ───── · user", "a1b2c3d4", "A1") == (False, ("end",))
    assert scan("2026-12-24 10:00:06 - GhostStream - INFO - [a1b2c3d4 +6.0s] request finished — +6.0s", "a1b2c3d4", "A1") == (False, ("end",))

