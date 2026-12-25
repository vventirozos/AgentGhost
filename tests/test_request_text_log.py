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
    import ast
    from pathlib import Path
    tree = ast.parse(Path(agent_mod.__file__).read_text(encoding="utf-8"))
    blocks = [body for n in ast.walk(tree) for body in (getattr(n, "body", None), getattr(n, "orelse", None))
              if isinstance(body, list)]

    def called(stmt, name):
        v = getattr(stmt, "value", None)
        return isinstance(stmt, ast.Expr) and isinstance(v, ast.Call) and getattr(v.func, "id", "") == name
    lines = [(body, i) for body in blocks for i, s in enumerate(body) if called(s, "_log_request_text")]
    assert len(lines) == 1
    body, i = lines[0]
    assert called(body[i - 1], "pretty_log") and body[i - 1].value.args[0].value == "Request Initialized"
    assert body[i].value.args[0].func.id == "_last_user_text"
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
    probe = next(p for p in liveness.PROBES if p.name == "verifier.outcomes")
    log = tmp_path / "system" / "ghost-agent.log"
    assert not probe.fn(tmp_path).count                                # the verifier probe skips the message too
    log.write_text(log.read_text() + f"{now} - GhostStream - INFO - [a1b2c3d4 +0.02s] verifier — CONFIRMED\n")
    assert probe.fn(tmp_path).count == 1
    spec = importlib.util.spec_from_file_location("slack_main_scan", Path(__file__).resolve().parent.parent / "interface/externals/slack_bot/main.py")
    import ast
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    want = {"_ANSI_RE", "_FRAME_TAG_RE", "_MIRROR_RID_RE", "scan_log_line"}
    parts = [n for n in tree.body if getattr(n, "name", "") in want
             or isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in want]
    ns = {"re": __import__("re"), "EMOJI_MAP": {"✅": "done"}}
    exec(compile(ast.Module(parts, []), "slack", "exec"), ns)
    scan = ns["scan_log_line"]
    assert scan("│  A1  10:00:00  📩  +0.00s  request text              is the request finished ? ✅", "a1b2c3d4", "A1") == ("A1", None)
    assert scan("│  A1  10:00:05  💭  +5.00s  thinking                  the request finished early", "a1b2c3d4", "A1") == ("A1", None)
    assert scan("└─ A1  request finished  +6.0s  10:00:06 ───── · user", "a1b2c3d4", "A1") == (False, ("end",))
    assert scan("2026-12-24 10:00:06 - GhostStream - INFO - [a1b2c3d4 +6.0s] request finished — +6.0s", "a1b2c3d4", "A1") == (False, ("end",))

