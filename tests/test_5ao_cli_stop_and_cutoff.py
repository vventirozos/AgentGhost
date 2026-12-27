"""The CLI's stop names the turn the agent has, says what the answer means,
and a reply whose stream just ends is called cut off.

The CLI (interface/externals/cli/ghost) runs against a fake agent on an
ephemeral 127.0.0.1 port. The fake keeps the agent's contract: a request
marked `X-Ghost-Origin: probe` is registered as `probe-<id>`, every frame
carries `chatcmpl-<registered id>`, and `/api/turn/cancel` answers 200 only
for an id it holds.
"""

import importlib.machinery
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_CLI = (Path(__file__).resolve().parents[1]
            / "interface" / "externals" / "cli" / "ghost")
_CLI_OVERRIDE = os.environ.get("GHOST_CLI_PATH")       # mutation runs: a copy
CLI_PATH = Path(_CLI_OVERRIDE) if _CLI_OVERRIDE else REPO_CLI


def _load():
    loader = importlib.machinery.SourceFileLoader("ghost_cli_5ao", str(CLI_PATH))
    spec = importlib.util.spec_from_file_location("ghost_cli_5ao", CLI_PATH,
                                                  loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


cli = _load()
_THEME = dict(cli.console._theme_stack._entries[0])


class _FakeAgent:
    """One chat route and one cancel route, as the agent answers them."""

    def __init__(self, *, frames_have_id=True, end="done", cancel_status=None,
                 uniquify=False):
        self.frames_have_id = frames_have_id
        self.end = end                    # "done" | "cut" | "error"
        self.cancel_status = cancel_status  # None = the registry decides
        self.uniquify = uniquify          # register the id as "<id>#2"
        self.turns = {}                   # registered id -> {"cancelled": bool}
        self.cancel_bodies = []
        self.keys = []
        self.release = threading.Event()
        agent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"     # chunked, as the agent streams

            def _chunk(self, data):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

            def log_message(self, *a):
                pass

            def _json(self, status, data):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                agent.keys.append(self.headers.get("X-Ghost-Key"))
                self._json(200, {"status": "ok"})

            def do_POST(self):
                agent.keys.append(self.headers.get("X-Ghost-Key"))
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/api/turn/cancel":
                    body = json.loads(raw or b"{}")
                    agent.cancel_bodies.append(body)
                    agent.release.set()       # a stop ends the stream
                    if agent.cancel_status is not None:
                        return self._json(agent.cancel_status, {"error": "no"})
                    turn = agent.turns.get(body.get("request_id"))
                    if turn is None:
                        return self._json(404, {"cancelled": False})
                    turn["cancelled"] = True
                    return self._json(200, {"cancelled": True,
                                            "request_id": body["request_id"]})
                if self.path != "/v1/chat/completions":
                    return self._json(404, {"error": "no route"})
                rid = self.headers.get("X-Request-ID") or ""
                if self.headers.get("X-Ghost-Origin") == "probe":
                    rid = "probe-" + rid
                if agent.uniquify:
                    rid += "#2"
                agent.turns[rid] = {"cancelled": False}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                frame = {"choices": [{"delta": {"content": "The ferry to Kos"}}]}
                if agent.frames_have_id:
                    frame["id"] = "chatcmpl-" + rid
                try:
                    self._chunk(b"data: " + json.dumps(frame).encode() + b"\n\n")
                    if agent.end == "hold":
                        agent.release.wait(5)
                    elif agent.end == "error":
                        self._chunk(b'data: {"error": {"message": "boom"}}\n\n')
                    elif agent.end == "done":
                        self._chunk(b"data: [DONE]\n\n")
                    # "cut": the body ends with no terminal frame
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def agent(request):
    made = []

    def make(**kw):
        made.append(_FakeAgent(**kw))
        return made[-1]

    yield make
    for a in made:
        a.close()


@pytest.fixture
def out(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", cli.Console(
        file=buf, force_terminal=True, width=200, height=30,
        theme=cli.Theme(_THEME), highlight=False))
    monkeypatch.setattr(cli, "HISTORY_FILE",
                        Path(tempfile.mkdtemp()) / "ghost_history")
    return buf


def _plain(buf):
    return " ".join(re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", buf.getvalue()).split())


def _api(url, probe):
    api = cli.GhostAPI(url, "test-key")
    if probe:
        api.http.headers["X-Ghost-Origin"] = "probe"   # what --probe sets
    return api


def _ctrl_c_on_first_text(monkeypatch):
    """Ctrl-C lands as the first reply text is shown."""
    def feed(self, text):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli._StreamPrinter, "feed", feed)


def _repl_stop(monkeypatch, fake, probe):
    g = cli.GhostCLI(_api(fake.url, probe), session_id="s1")
    g.history = [{"role": "user", "content": "when does the ferry leave?"}]
    _ctrl_c_on_first_text(monkeypatch)
    g.stream_reply("a1b2c3d4e5f60718")
    return g


class _CtrlCStdout(io.StringIO):
    """A pipe: the first reply text written is where Ctrl-C lands."""

    def isatty(self):
        return False

    def write(self, text):
        if text.strip():
            raise KeyboardInterrupt
        return super().write(text)


def _one_shot_stop(monkeypatch, capsys, fake, probe):
    monkeypatch.setattr(sys, "stdout", _CtrlCStdout())
    code = cli.one_shot(_api(fake.url, probe), "when does the ferry leave?", None)
    monkeypatch.undo()
    return code, capsys.readouterr().err


# --- (a) the stop names the turn the agent has ---------------------------------

class TestStopNamesTheAgentsTurn:
    @pytest.mark.parametrize("frames_have_id", [True, False])
    def test_a_probe_turn_is_cancelled_from_the_prompt(
            self, monkeypatch, out, agent, frames_have_id):
        fake = agent(end="hold", frames_have_id=frames_have_id)
        _repl_stop(monkeypatch, fake, probe=True)
        assert fake.turns == {"probe-a1b2c3d4e5f60718": {"cancelled": True}}
        assert "agent turn cancelled" in _plain(out)
        assert "already finished" not in _plain(out)

    @pytest.mark.parametrize("frames_have_id", [True, False])
    def test_a_probe_turn_is_cancelled_in_one_shot_mode(
            self, monkeypatch, capsys, agent, frames_have_id):
        fake = agent(end="hold", frames_have_id=frames_have_id)
        code, err = _one_shot_stop(monkeypatch, capsys, fake, probe=True)
        assert code == 130
        assert [t["cancelled"] for t in fake.turns.values()] == [True]
        assert "agent turn cancelled" in err and "already finished" not in err

    def test_the_id_the_agent_reports_wins_over_the_one_sent(
            self, monkeypatch, out, agent):
        """The registry renamed a reused id: only the frames know the name."""
        fake = agent(end="hold", uniquify=True)
        _repl_stop(monkeypatch, fake, probe=False)
        assert fake.turns == {"a1b2c3d4e5f60718#2": {"cancelled": True}}

    def test_an_ordinary_turn_is_still_cancelled_by_its_own_id(
            self, monkeypatch, out, agent):
        fake = agent(end="hold", frames_have_id=False)
        _repl_stop(monkeypatch, fake, probe=False)
        assert fake.turns == {"a1b2c3d4e5f60718": {"cancelled": True}}

    def test_an_earlier_turns_reported_id_is_never_used_for_the_next(
            self, monkeypatch, out, agent):
        fake = agent(end="hold")
        g = _repl_stop(monkeypatch, fake, probe=True)
        fake.frames_have_id = False
        g.stream_reply("0f0e0d0c0b0a0908")
        assert fake.cancel_bodies[-1]["request_id"] == "probe-0f0e0d0c0b0a0908"

    def test_a_busy_prompt_stop_uses_the_id_the_stream_thread_read(
            self, monkeypatch, out, agent):
        """The stream runs on a copy of the client; the stop is sent by the
        prompt's own object."""
        import copy
        fake = agent(end="hold", uniquify=True)
        g = cli.GhostCLI(_api(fake.url, True), session_id="s1")
        g.history = [{"role": "user", "content": "q"}]
        worker = copy.copy(g)
        _ctrl_c_on_first_text(monkeypatch)
        monkeypatch.setattr(worker, "_abort_turn", lambda *a, **k: None)
        worker.stream_reply("a1b2c3d4e5f60718")
        assert fake.cancel_bodies == []
        g._abort_turn("a1b2c3d4e5f60718")
        assert fake.turns == {"probe-a1b2c3d4e5f60718#2": {"cancelled": True}}


# --- (b) what the answer to a stop means ---------------------------------------

class TestStopVerdict:
    def test_only_a_404_means_the_turn_finished(self, monkeypatch, out, agent):
        fake = agent(end="hold", cancel_status=404)
        _repl_stop(monkeypatch, fake, probe=False)
        assert "aborted (turn already finished)" in _plain(out)

    def test_a_refused_key_is_named(self, monkeypatch, out, agent):
        fake = agent(end="hold", cancel_status=403)
        _repl_stop(monkeypatch, fake, probe=False)
        text = _plain(out)
        assert "refused the key" in text and "NOT cancelled" in text
        assert "already finished" not in text

    @pytest.mark.parametrize("status", [500, 502, 409])
    def test_any_other_answer_leaves_the_turn_possibly_running(
            self, monkeypatch, out, agent, status):
        fake = agent(end="hold", cancel_status=status)
        _repl_stop(monkeypatch, fake, probe=False)
        text = _plain(out)
        assert "did not reach the agent" in text and f"HTTP {status}" in text
        assert "may still be running" in text and "already finished" not in text

    def test_one_shot_404(self, monkeypatch, capsys, agent):
        fake = agent(end="hold", cancel_status=404)
        code, err = _one_shot_stop(monkeypatch, capsys, fake, probe=False)
        assert code == 130 and "turn already finished" in err

    def test_one_shot_refused_key(self, monkeypatch, capsys, agent):
        fake = agent(end="hold", cancel_status=403)
        _code, err = _one_shot_stop(monkeypatch, capsys, fake, probe=False)
        assert "refused the key" in err and "already finished" not in err

    def test_one_shot_other_status(self, monkeypatch, capsys, agent):
        fake = agent(end="hold", cancel_status=500)
        _code, err = _one_shot_stop(monkeypatch, capsys, fake, probe=False)
        assert "did not reach the agent" in err and "may still hold the lock" in err
        assert "already finished" not in err

    def test_one_shot_agent_gone(self, monkeypatch, capsys, agent):
        fake = agent(end="hold")
        real = cli.GhostAPI.cancel_turn

        def gone(self, **k):
            fake.close()                 # the agent goes away before the stop
            return real(self, **k)

        monkeypatch.setattr(cli.GhostAPI, "cancel_turn", gone)
        _code, err = _one_shot_stop(monkeypatch, capsys, fake, probe=False)
        assert "could not reach the agent" in err and "already finished" not in err


# --- (c) a stream that just ends -------------------------------------------------

class TestCutOffReply:
    def _repl(self, fake):
        g = cli.GhostCLI(_api(fake.url, False), session_id="s1")
        g.history = [{"role": "user", "content": "q"}]
        return g, g.stream_reply("a1b2c3d4e5f60718")

    def test_the_prompt_says_a_reply_was_cut_off(self, out, agent):
        g, reply = self._repl(agent(end="cut"))
        assert "The ferry to Kos" in reply          # what arrived is kept
        assert "the reply was cut off" in _plain(out)
        assert g._turn_clean is False

    def test_a_finished_reply_gets_no_such_notice(self, out, agent):
        g, _reply = self._repl(agent(end="done"))
        assert "cut off" not in _plain(out) and g._turn_clean is True

    def test_an_error_frame_is_reported_as_the_error_only(self, out, agent):
        self._repl(agent(end="error"))
        assert "boom" in _plain(out) and "cut off" not in _plain(out)

    def test_a_stopped_turn_is_not_called_cut_off(self, monkeypatch, out, agent):
        _repl_stop(monkeypatch, agent(end="hold"), probe=False)
        assert "cut off" not in _plain(out)

    def _one_shot(self, monkeypatch, capsys, fake):
        buf = io.StringIO()
        monkeypatch.setattr(sys, "stdout", buf)
        code = cli.one_shot(_api(fake.url, False), "q", None)
        monkeypatch.undo()
        return code, buf.getvalue(), capsys.readouterr().err

    def test_one_shot_exits_non_zero_on_a_cut_reply(self, monkeypatch, capsys, agent):
        code, text, err = self._one_shot(monkeypatch, capsys, agent(end="cut"))
        assert code != 0 and "the reply was cut off" in err
        assert "The ferry to Kos" in text

    def test_one_shot_exits_zero_on_a_finished_reply(self, monkeypatch, capsys, agent):
        code, text, err = self._one_shot(monkeypatch, capsys, agent(end="done"))
        assert code == 0 and "cut off" not in err and "The ferry to Kos" in text

    def test_one_shot_error_frame_is_not_also_cut_off(self, monkeypatch, capsys, agent):
        code, _text, err = self._one_shot(monkeypatch, capsys, agent(end="error"))
        assert code == 1 and "boom" in err and "cut off" not in err


# --- (d) --key ------------------------------------------------------------------

class TestKeyFlag:
    def test_help_says_the_flag_shows_in_the_process_list(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["ghost", "--help"])
        with pytest.raises(SystemExit):
            cli.main()
        text = " ".join(capsys.readouterr().out.split())
        key_help = text[text.index("--key KEY"):text.index("one-shot: send TEXT")]
        assert "process list" in key_help and "GHOST_API_KEY" in key_help

    def test_the_flag_still_sets_the_key(self, monkeypatch, out, agent):
        fake = agent()
        monkeypatch.setattr(sys, "argv", ["ghost", "--url", fake.url,
                                          "--key", "flag-key", "--health"])
        assert cli.main() == 0
        assert fake.keys == ["flag-key"]

    def test_without_the_flag_the_default_key_is_sent(self, monkeypatch, out, agent):
        fake = agent()
        monkeypatch.setattr(sys, "argv", ["ghost", "--url", fake.url, "--health"])
        assert cli.main() == 0
        assert fake.keys == [cli.DEFAULT_KEY]


# --- review round 1: a rating names the turn the agent has ---------------------

class TestRatingNamesTheAgentsTurn:
    @pytest.mark.parametrize("probe,want", [(True, "probe-a1b2c3d4e5f60718"), (False, "a1b2c3d4e5f60718")])
    def test_the_turn_kept_for_a_rating_carries_the_agents_id(self, out, agent, probe, want):
        fake = agent(end="done")
        g = cli.GhostCLI(_api(fake.url, probe), session_id="s1")
        g.history = [{"role": "user", "content": "when does the ferry leave?"}]
        reply = g.stream_reply("a1b2c3d4e5f60718")
        g._finish_turn("when does the ferry leave?", "a1b2c3d4e5f60718", reply)
        assert g.turns and g.turns[-1]["req_id"] == want
        assert want in fake.turns

    @pytest.mark.parametrize("probe, want", [(False, "a1b2c3d4e5f60722"), (True, "probe-a1b2c3d4e5f60722")])
    def test_a_rating_names_the_turn_as_the_stop_does_when_the_agent_named_none(self, probe, want):
        """Round 2: with no id in the stream the rating fell back to the id sent, without the probe prefix."""
        g = cli.GhostCLI(_api("http://127.0.0.1:9", probe), session_id="s1")
        g._streamed = {}
        g._finish_turn("when does the ferry leave?", "a1b2c3d4e5f60722", "at nine")
        assert g.turns[-1]["req_id"] == want == cli.stop_id("a1b2c3d4e5f60722", "", probe)


# --- review round 1: a load that came back in part is not "restored" -----------

class TestLoadVerdict:
    def test_a_partial_load_is_said_to_be_partial(self):
        text, style = cli.load_verdict({"status": "partial", "unrestored": [{"path": "a"}], "not_cleared": ["b", "c"]}, 4)
        assert style == "err" and "IN PART" in text and "1 file(s)" in text and "2 old" in text
        assert cli.load_verdict({"unrestored": [{"path": "a"}]}, 0)[1] == "err"       # an older agent: no status

    def test_a_whole_load_is_said_to_be_restored(self):
        assert cli.load_verdict({"status": "success", "unrestored": [], "not_cleared": []}, 4) == (
            "✓ workspace restored (4 chat messages)", "ok")
