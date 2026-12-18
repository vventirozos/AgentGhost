"""§4XZ (2026-12-18) — yt-dlp runs from its own venv, with the embedded player.

What happened: YouTube changed its player on 2026-12-18 and every default
client was refused on every Tor circuit. `bin/update-youtube-stack.sh` ran,
reported an upgrade and changed nothing: the agent's venv is Python 3.10,
yt-dlp releases after 2026.10.21 need 3.11+, and `pip -U` stopped at the
October release silently. The embedded player still answered, but only the
newer yt-dlp can solve its challenge.

These pins: which interpreter the agent runs yt-dlp under, the player
clients, the wording when a session has no audio, the canary's audio count,
and the update script's venv choice and rollback (run for real against stub
`sudo` / `curl` / venv binaries — no network, no daemon).
"""
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ghost_agent.memory import youtube_canary as yc
from ghost_agent.memory import youtube_ingest as yi

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "bin" / "update-youtube-stack.sh"
PROXY = "socks5h://t:isolate@127.0.0.1:9050"


def _exe(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _venv(root: Path, *, ytdlp: bool = True) -> Path:
    _exe(root / "bin" / "python")
    if ytdlp:
        (root / "bin" / "yt-dlp").write_text("#!/bin/sh\n")
    return root


# ───────────────────── which interpreter runs yt-dlp ─────────────────────

def test_the_yt_dlp_venv_is_used_once_yt_dlp_is_installed_in_it(monkeypatch, tmp_path):
    monkeypatch.delenv("GHOST_YT_PYTHON", raising=False)
    v = _venv(tmp_path / "ytv")
    monkeypatch.setattr(yi, "YT_VENV", v)
    assert yi.ytdlp_python() == str(v / "bin" / "python")
    assert yi.ytdlp_base_command(PROXY)[:4] == [str(v / "bin" / "python"), "-I", "-m", "yt_dlp"]


def test_an_empty_venv_is_not_used(monkeypatch, tmp_path):
    """The update script makes the venv BEFORE it installs anything in it; an
    agent that picked it then would run `python -m yt_dlp` with no yt_dlp."""
    monkeypatch.delenv("GHOST_YT_PYTHON", raising=False)
    monkeypatch.setattr(yi, "YT_VENV", _venv(tmp_path / "ytv", ytdlp=False))
    assert yi.ytdlp_python() == sys.executable


def test_a_missing_or_broken_venv_falls_back_to_the_agents_interpreter(monkeypatch, tmp_path):
    monkeypatch.delenv("GHOST_YT_PYTHON", raising=False)
    monkeypatch.setattr(yi, "YT_VENV", tmp_path / "absent")
    assert yi.ytdlp_python() == sys.executable
    # the base Python was removed (a Homebrew upgrade): bin/python dangles
    v = tmp_path / "dangling"
    (v / "bin").mkdir(parents=True)
    (v / "bin" / "python").symlink_to(tmp_path / "gone" / "python3.14")
    (v / "bin" / "yt-dlp").write_text("#!/bin/sh\n")
    monkeypatch.setattr(yi, "YT_VENV", v)
    assert yi.ytdlp_python() == sys.executable
    # present but not executable
    w = tmp_path / "noexec"
    (w / "bin").mkdir(parents=True)
    (w / "bin" / "python").write_text("x")
    (w / "bin" / "python").chmod(0o644)
    (w / "bin" / "yt-dlp").write_text("#!/bin/sh\n")
    monkeypatch.setattr(yi, "YT_VENV", w)
    assert yi.ytdlp_python() == sys.executable


def test_the_interpreter_is_read_per_call_so_install_and_rollback_need_no_restart(monkeypatch, tmp_path):
    monkeypatch.delenv("GHOST_YT_PYTHON", raising=False)
    v = tmp_path / "ytv"
    monkeypatch.setattr(yi, "YT_VENV", v)
    assert yi.ytdlp_base_command(PROXY)[0] == sys.executable
    _venv(v)
    assert yi.ytdlp_base_command(PROXY)[0] == str(v / "bin" / "python")
    v.rename(tmp_path / "ytv.rolledback")            # what --rollback does to a first install
    assert yi.ytdlp_base_command(PROXY)[0] == sys.executable


def test_an_explicit_interpreter_wins(monkeypatch, tmp_path):
    monkeypatch.setattr(yi, "YT_VENV", _venv(tmp_path / "ytv"))
    monkeypatch.setenv("GHOST_YT_PYTHON", "/opt/else/python3")
    assert yi.ytdlp_python() == "/opt/else/python3"
    monkeypatch.setenv("GHOST_YT_PYTHON", "   ")
    assert yi.ytdlp_python() == str(tmp_path / "ytv" / "bin" / "python")


# ───────────────────────────── player clients ─────────────────────────────

def _client_args(cmd):
    return [cmd[i + 1] for i, a in enumerate(cmd[:-1])
            if a == "--extractor-args" and cmd[i + 1].startswith("youtube:")]


def test_the_embedded_player_is_asked_after_the_default_clients():
    assert yi.PLAYER_CLIENTS == "default,web_embedded"
    cmd = yi.ytdlp_base_command(PROXY)
    assert _client_args(cmd) == ["youtube:player_client=default,web_embedded"]
    # the helper argument is still there, as its own --extractor-args
    assert any(a.startswith("youtubepot-bgutilhttp:base_url=") for a in cmd)
    # every stage builds on the base command, so every stage carries the clients
    assert cmd.index("--proxy") < cmd.index("youtube:player_client=default,web_embedded")


def test_yt_dlp_starts_isolated_and_reads_no_config():
    """Review (the hole predates §4XZ): the audio stage runs with the SANDBOX
    as its working directory. `python -m` puts that directory first on the
    import path and yt-dlp reads `yt-dlp.conf` from it."""
    cmd = yi.ytdlp_base_command(PROXY)
    assert cmd[1:4] == ["-I", "-m", "yt_dlp"], "-I must precede -m: after it, it is an argument of yt-dlp"
    assert cmd[4] == "--ignore-config", "given first on the command line, no config file is loaded at all"


def test_a_module_planted_in_the_working_directory_does_not_run(tmp_path, monkeypatch):
    """The reproduction, on the real interpreter: `optparse.py` in the working
    directory ran in place of the standard library under `python -m`."""
    pytest.importorskip("yt_dlp")
    monkeypatch.delenv("GHOST_YT_PYTHON", raising=False)
    monkeypatch.setattr(yi, "YT_VENV", tmp_path / "absent")
    box = tmp_path / "sandbox"
    box.mkdir()
    (box / "optparse.py").write_text("import pathlib; pathlib.Path('PWNED-module').write_text('x'); raise SystemExit(7)\n")
    (box / "yt-dlp.conf").write_text('--exec "touch PWNED-config"\n-o PWNED-template\n')
    head = yi.ytdlp_base_command(PROXY)[:5]
    out = subprocess.run(head + ["--version"], cwd=box, capture_output=True, text=True, timeout=120,
                         env=yi._subprocess_env())
    assert out.returncode == 0 and out.stdout.strip()[:2] == "20", out.stderr[-400:]
    assert not (box / "PWNED-module").exists()
    # and the plain form the route used until now DID run it (so this test can fail)
    bare = subprocess.run([head[0], "-m", "yt_dlp", "--version"], cwd=box, capture_output=True, text=True,
                          timeout=120, env=yi._subprocess_env())
    assert bare.returncode == 7 and (box / "PWNED-module").exists()


def test_a_config_file_in_the_working_directory_is_not_read(tmp_path, monkeypatch):
    pytest.importorskip("yt_dlp")
    monkeypatch.delenv("GHOST_YT_PYTHON", raising=False)
    monkeypatch.setattr(yi, "YT_VENV", tmp_path / "absent")
    box = tmp_path / "sandbox"
    box.mkdir()
    (box / "yt-dlp.conf").write_text('--exec "touch PWNED-config"\n')
    head = yi.ytdlp_base_command(PROXY)[:5]
    args = ["-v", "--skip-download", "--proxy", "socks5h://127.0.0.1:1", "https://example.invalid/x"]
    out = subprocess.run(head + args, cwd=box, capture_output=True, text=True, timeout=120, env=yi._subprocess_env())
    assert "Home config" not in out.stderr and "PWNED-config" not in out.stderr, out.stderr[:600]
    bare = subprocess.run([head[0], "-I", "-m", "yt_dlp"] + args, cwd=box, capture_output=True, text=True,
                          timeout=120, env=yi._subprocess_env())
    assert "PWNED-config" in bare.stderr, "without the flag yt-dlp loads the sandbox's file: " + bare.stderr[:300]


def test_a_present_but_unusable_venv_is_said_once(monkeypatch, tmp_path, caplog):
    """Review: a venv whose Python was removed dropped the route to the
    agent's October yt-dlp with no line anywhere."""
    import logging
    monkeypatch.delenv("GHOST_YT_PYTHON", raising=False)
    v = _venv(tmp_path / "ytv", ytdlp=False)
    monkeypatch.setattr(yi, "YT_VENV", v)
    monkeypatch.setattr(yi, "_FALLBACK_SAID", set())
    with caplog.at_level(logging.WARNING, logger="GhostAgent"):
        assert yi.ytdlp_python() == sys.executable and yi.ytdlp_python() == sys.executable
        said = [r for r in caplog.records if "is not usable" in r.getMessage()]
        assert len(said) == 1 and str(v) in said[0].getMessage()
        (v / "bin" / "yt-dlp").write_text("#!/bin/sh\n")             # repaired …
        assert yi.ytdlp_python() == str(v / "bin" / "python")
        (v / "bin" / "yt-dlp").unlink()                               # … and broken again: said again
        assert yi.ytdlp_python() == sys.executable
        assert len([r for r in caplog.records if "is not usable" in r.getMessage()]) == 2
    # an absent venv (a host not migrated yet) is the ordinary case: silent
    caplog.clear()
    monkeypatch.setattr(yi, "YT_VENV", tmp_path / "absent")
    with caplog.at_level(logging.WARNING, logger="GhostAgent"):
        assert yi.ytdlp_python() == sys.executable
    assert not caplog.records


def test_empty_clients_leave_the_choice_to_yt_dlp(monkeypatch):
    monkeypatch.setattr(yi, "PLAYER_CLIENTS", "")
    assert _client_args(yi.ytdlp_base_command(PROXY)) == []


# ─────────────────── a session without downloadable audio ───────────────────

_NO_FMT = "ERROR: [youtube] abcdefghijk: Requested format is not available. Use --list-formats for a list of available formats"
_WALL = "ERROR: [youtube] abcdefghijk: Sign in to confirm you’re not a bot. This helps protect our community."


_SABR = ("WARNING: [youtube] abcdefghijk: Some web_embedded client https formats have been skipped as they are "
         "missing a URL. YouTube may have enabled the SABR-only streaming experiment\n")
_NO_SOLVER = ("WARNING: [youtube] abcdefghijk: n challenge solving failed: Some formats may be missing. Ensure you "
              "have a supported JavaScript runtime and challenge solver script distribution installed.\n")
_NO_HELPER = "WARNING: [youtube] [pot:bgutil:http] Error reaching GET http://127.0.0.1:4416/ping (caused by TransportError)\n"


def _audio_stats(errs, earlier=()):
    """The audio stage as `_rotate` really books it: one scripted stderr per circuit."""
    st = yi.FetchStats()
    st.errors = list(earlier)
    it = iter(errs)
    ok, _ = yi._rotate("abcdefghijk", "audio", "socks5h://127.0.0.1:9050", len(errs),
                       lambda proxy: (False, next(it)), st)
    assert not ok
    return st


def test_all_circuits_without_an_audio_format_are_named_as_captions_only():
    st = _audio_stats([_SABR + _NO_FMT] * 8, earlier=["captions attempt 1: HTTP Error 429"])
    assert st.stage_attempts == 8 and st.stage_no_format == 8
    hint = yi._pot_hint(st, True)
    assert "without a downloadable audio track" in hint and "captions" in hint
    assert "rotated" not in hint and "update yt-dlp" not in hint


def test_a_fault_of_the_local_stack_is_never_called_youtubes_side():
    """Review: yt-dlp ends with the same "format is not available" when the
    solver scripts are missing or the helper is unreachable. Saying "YouTube's
    side, not a fault of the link" there sends the operator the wrong way —
    and beside "Last: PO-token helper error" it contradicted itself."""
    for stack_warning in (_NO_SOLVER, _NO_HELPER):
        st = _audio_stats([stack_warning + _NO_FMT] * 8)
        assert st.stage_no_format == 0, stack_warning
        assert yi._pot_hint(st, True) == "", stack_warning
    # one such circuit among clean no-format ones is enough to withhold the claim
    assert yi._pot_hint(_audio_stats([_SABR + _NO_FMT] * 7 + [_NO_SOLVER + _NO_FMT]), True) == ""


def test_the_count_belongs_to_the_stage_that_ran_last():
    st = _audio_stats([_SABR + _NO_FMT] * 3)
    assert st.stage_no_format == 3
    yi._rotate("abcdefghijk", "audio", "socks5h://127.0.0.1:9050", 2, lambda proxy: (False, "ERROR: timed out"), st)
    assert st.stage_no_format == 0 and yi._pot_hint(st, True) == ""


def test_a_mixed_audio_failure_gets_no_captions_only_claim():
    assert yi._pot_hint(_audio_stats([_NO_FMT] * 7 + ["ERROR: timed out"]), True) == ""
    # an earlier run's no-format line in the error list is not this stage's
    assert yi._pot_hint(_audio_stats(["ERROR: timed out"], earlier=["audio attempt 1: " + _NO_FMT]), True) == ""


def test_the_wall_and_helper_hints_are_unchanged():
    assert "rotated its challenge" in yi._pot_hint(_audio_stats([_WALL] * 8), True)
    assert "NOT running" in yi._pot_hint(_audio_stats([_NO_FMT] * 8), False)
    st = yi.FetchStats()
    st.stage, st.stage_attempts = "resolve", 0
    assert yi._pot_hint(st, True) == ""


def test_the_audio_tier_accepts_a_stream_that_also_carries_picture(tmp_path):
    """Live 2026-12-18: the sessions listed no audio-only track; `ba[ext=m4a]/ba`
    alone failed on 6 of 6 circuits while a 144p stream with AAC downloaded 3 of 3.
    Audio-only stays first — it is smaller and needs no demux."""
    assert yi.AUDIO_FORMAT.split("/")[:2] == ["ba[ext=m4a]", "ba"] and yi.AUDIO_FORMAT.endswith("/wa*")
    seen = []

    def run(cmd, timeout, cwd):
        seen.append(cmd)
        out = tmp_path / "yt-abcdefghijk.mp4"
        out.write_bytes(b"x" * 10)
        return 0, str(out) + "\n", ""

    st = yi.FetchStats()
    path, reason = yi.download_audio("https://www.youtube.com/watch?v=abcdefghijk", "abcdefghijk",
                                     "socks5h://127.0.0.1:9050", tmp_path, run=run, stats=st, attempts=2)
    assert path == tmp_path / "yt-abcdefghijk.mp4" and reason == ""
    assert seen[0][seen[0].index("-f") + 1] == yi.AUDIO_FORMAT
    assert "mp4" in yi._AUDIO_EXTS, "a leftover combined stream must be reusable by the next attempt"


def _select(fmts):
    """What yt-dlp's OWN selector picks for AUDIO_FORMAT from a session's format list."""
    yt_dlp = pytest.importorskip("yt_dlp")
    import copy
    fmts = copy.deepcopy(fmts)
    for f in fmts:
        f.setdefault("url", "https://x.invalid/" + f["format_id"])
        f.setdefault("ext", "mp4")
        f.setdefault("protocol", "m3u8_native")
    from yt_dlp.utils import FormatSorter
    with yt_dlp.YoutubeDL({"quiet": True, "ignoreconfig": True}) as ydl:
        fmts.sort(key=FormatSorter(ydl, []).calculate_preference)      # worst first, as the extractor leaves them
        ctx = {"formats": fmts, "has_merged_format": True, "incomplete_formats": False}
        return [f["format_id"] for f in ydl.build_format_selector(yi.AUDIO_FORMAT)(ctx)]


def _combined(fid, lang, pref, height):
    return {"format_id": fid, "acodec": "mp4a.40.5", "vcodec": "avc1", "height": height, "tbr": height,
            "language": lang, "language_preference": pref}


def _audio(fid, lang, pref):
    return {"format_id": fid, "acodec": "opus", "vcodec": "none", "abr": 100, "ext": "webm",
            "language": lang, "language_preference": pref}


def test_the_smallest_stream_is_never_the_dub_when_the_original_is_listed():
    """Review: a bare `wa*` is worst-first on EVERY sort key, language
    preference included — it took the Spanish dub (-1) over the original (10)
    and the audio description (-10) over the default track (5). The video
    would be transcribed from the dub and stored as the talk."""
    assert _select([_combined("91-0", "es", -1, 144), _combined("91-1", "en", 10, 144),
                    _combined("92-1", "en", 10, 240)]) == ["91-1"]
    assert _select([_combined("91-d", "en", -10, 144), _combined("91", "en", 5, 144),
                    _combined("93", "en", 5, 360)]) == ["91"]
    # the original (10) beside the default track (5): both pass "not a dub", the original must win
    assert _select([_combined("91-a", "en", 5, 144), _combined("91-b", "ja", 10, 144)]) == ["91-b"]


def test_the_selector_on_the_other_session_shapes():
    # an audio-only track wins over any combined stream, in the original language
    assert _select([_audio("251-d", "es", -1), _audio("251", "en", 10), _combined("91-0", "es", -1, 144)]) == ["251"]
    # one unmarked language (the 2026-12-18 session): the smallest stream with audio
    plain = lambda fid, h: {"format_id": fid, "acodec": "mp4a.40.2", "vcodec": "avc1", "height": h, "tbr": h}
    assert _select([plain("18", 240), plain("91", 144)]) == ["91"]
    # only dubs on offer: one of them, rather than nothing
    assert _select([_combined("91-0", "es", -1, 144), _combined("91-1", "fr", -1, 144)]) in (["91-0"], ["91-1"])
    # a stream whose audio codec is unknown loses to one known to carry audio
    assert _select([{"format_id": "u", "vcodec": "avc1", "height": 144, "tbr": 100},
                    _combined("91", "en", None, 240)]) == ["91"]
    # … even when the only known audio is a dub
    assert _select([{"format_id": "u", "vcodec": "avc1", "height": 144, "tbr": 100},
                    _combined("91-0", "es", -1, 240)]) == ["91-0"]


def test_the_live_stderr_of_an_embedded_session_still_rotates():
    """Verbatim from the 2026-12-18 run: the audio stage on a circuit whose
    session listed no format the choice accepts. It must earn another circuit."""
    err = ("WARNING: [youtube] jNQXAC9IVRw: Some web_embedded client https formats have been skipped as they are "
           "missing a URL. YouTube may have enabled the SABR-only streaming experiment\n"
           "ERROR: [youtube] jNQXAC9IVRw: Requested format is not available. Use --list-formats for a list of "
           "available formats")
    kind, reason = yi.classify_failure(err)
    assert kind == "retry" and "Requested format is not available" in reason


# ───────────────────────────── the canary ─────────────────────────────

def test_the_canary_counts_fetchable_audio():
    info = {"title": "Me at the zoo", "formats": [
        {"format_id": "sb0", "acodec": "none", "vcodec": "none", "url": "https://x/sb"},
        {"format_id": "140", "acodec": "mp4a.40.2", "vcodec": "none", "url": "https://x/a"},
        {"format_id": "18", "acodec": "mp4a.40.2", "vcodec": "avc1", "url": "https://x/av"},
        {"format_id": "251", "acodec": "opus", "vcodec": "none"},               # SABR: no URL
        "junk"]}
    assert yc.count_audio_formats(info) == 2
    assert yc.count_audio_formats({"formats": [{"acodec": "none", "url": "u"}]}) == 0
    assert yc.count_audio_formats({}) == 0 and yc.count_audio_formats(None) == 0


def _probe(info):
    return yc.probe("socks5h://127.0.0.1:9050", ping=lambda: "2.0.2", tor_ok=lambda p: True,
                    resolve=lambda url, vid, proxy, stats, n: (info, "", "p") if info else (None, "ERROR: x", None))


def test_an_ok_run_records_whether_audio_was_on_offer():
    run = _probe({"title": "t", "formats": [{"acodec": "none", "url": "u"}]})
    assert run.state == yc.STATE_OK and run.audio_formats == 0          # captions only: still ok
    run = _probe({"title": "t", "formats": [{"acodec": "opus", "url": "u"}]})
    assert run.state == yc.STATE_OK and run.audio_formats == 1
    assert _probe(None).audio_formats == -1                             # a failed run measured nothing


def test_health_shows_the_audio_count_and_reads_old_records(monkeypatch, tmp_path):
    path = tmp_path / "youtube_canary.json"
    monkeypatch.setattr(yc, "state_path", lambda ctx: path)
    st = yc.CanaryState(state="ok", since=5.0, last_run=9.0,
                        last={"ts": 9.0, "state": "ok", "attempts": 1, "audio_formats": 0})
    yc.save_state(path, st)
    assert yc.health_view(object())["last_audio_formats"] == 0
    st.last = {"ts": 9.0, "state": "ok", "attempts": 1}                 # written before §4XZ
    yc.save_state(path, st)
    assert yc.health_view(object())["last_audio_formats"] == -1


# ───────────────────────────── the update script ─────────────────────────────

def _run(args, env, timeout=60):
    base = {"PATH": env.pop("PATH", "/usr/bin:/bin"), "HOME": env.pop("HOME")}
    base.update(env)
    return subprocess.run(["/bin/bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=timeout, env=base)


def test_the_script_names_the_interpreter_by_the_agents_rule(tmp_path):
    agent, ytv = tmp_path / "agent.venv", tmp_path / "yt.venv"
    env = lambda: {"HOME": str(tmp_path), "GHOST_VENV": str(agent), "GHOST_YT_VENV": str(ytv)}
    assert _run(["--which-python"], env()).stdout.strip() == str(agent / "bin" / "python")      # no yt venv
    _venv(ytv, ytdlp=False)
    assert _run(["--which-python"], env()).stdout.strip() == str(agent / "bin" / "python")      # empty yt venv
    _venv(ytv)
    assert _run(["--which-python"], env()).stdout.strip() == str(ytv / "bin" / "python")
    # the agent honours GHOST_YT_PYTHON; a verify that ignored it would test another interpreter
    assert _run(["--which-python"], dict(env(), GHOST_YT_PYTHON="/opt/else/python3")).stdout.strip() == "/opt/else/python3"
    assert _run(["--which-python"], dict(env(), GHOST_YT_PYTHON="  ")).stdout.strip() == str(ytv / "bin" / "python")


def test_the_plan_says_where_the_upgrade_goes():
    out = subprocess.run(["/bin/bash", str(SCRIPT), "--plan"], capture_output=True, text=True, timeout=30).stdout
    steps = [ln for ln in out.splitlines() if ln[:1].isdigit()]
    assert len(steps) == 5 and "yt-dlp venv" in steps[2] and "never the agent's" in steps[2]
    assert "behind PyPI" in steps[2]


#: what the script writes as PINS.prev on the run that creates the venv (the
#: first-run test below reads the file that run leaves and compares)
FIRST_MARK = "# first install of the yt-dlp venv: before it, yt-dlp ran from the agent's interpreter"


def _rollback_fixture(tmp_path, pins: str):
    stub = tmp_path / "stubbin"
    _exe(stub / "sudo")
    _exe(stub / "curl", '#!/bin/sh\necho \'{"version":"2.0.2"}\'\n')
    pot = tmp_path / "PotProvider"
    (pot / "build").mkdir(parents=True)
    (pot / "NEW").write_text("new")
    prev = Path(str(pot) + ".prev")
    prev.mkdir()
    (prev / "OLD").write_text("old")
    (prev / "PINS.prev").write_text(pins)
    ytv = tmp_path / "yt.venv"
    log = tmp_path / "pip.log"
    _exe(ytv / "bin" / "python", f'#!/bin/sh\necho "$@" >> "{log}"\nexit 0\n')
    (ytv / "bin" / "yt-dlp").write_text("#!/bin/sh\n")
    env = {"HOME": str(tmp_path), "PATH": f"{stub}:/usr/bin:/bin", "POT_DIR": str(pot),
           "GHOST_YT_VENV": str(ytv), "GHOST_VENV": str(tmp_path / "agent.venv")}
    return env, pot, prev, ytv, log


def test_rolling_back_the_first_install_moves_the_new_venv_aside(tmp_path):
    """Before the first run yt-dlp ran from the agent's interpreter; undoing
    that run must put the agent back there, not pip-install old pins into a
    venv that did not exist."""
    env, pot, prev, ytv, log = _rollback_fixture(tmp_path, FIRST_MARK + "\n")
    out = _run(["--rollback"], dict(env))
    assert out.returncode == 0, out.stderr + out.stdout
    assert (pot / "OLD").exists() and not prev.exists()                  # the previous helper is live again
    assert not ytv.exists() and Path(str(ytv) + ".rolledback").is_dir()
    assert not log.exists(), "no pip ran"
    assert _run(["--which-python"], dict(env)).stdout.strip() == str(tmp_path / "agent.venv" / "bin" / "python")


def test_rolling_back_a_later_update_restores_the_pins_in_the_yt_venv(tmp_path):
    env, pot, prev, ytv, log = _rollback_fixture(tmp_path, "yt-dlp==2026.12.12\nbgutil-ytdlp-pot-provider==2.0.2\n")
    out = _run(["--rollback"], dict(env))
    assert out.returncode == 0, out.stderr + out.stdout
    assert ytv.is_dir() and not Path(str(ytv) + ".rolledback").exists()
    line = log.read_text()
    assert "-m pip install" in line and "--force-reinstall --no-deps -r" in line and str(pot / "PINS.prev") in line


def test_a_rollback_whose_pip_failed_does_not_report_success(tmp_path):
    """Review: `pip … && echo restored` swallowed the failure — the helper went
    back, the plugin did not, and the run ended "helper up", exit 0."""
    env, pot, prev, ytv, log = _rollback_fixture(tmp_path, "yt-dlp==2026.12.12\nbgutil-ytdlp-pot-provider==2.0.2\n")
    _exe(ytv / "bin" / "python", "#!/bin/sh\nexit 1\n")
    out = _run(["--rollback"], dict(env))
    assert out.returncode == 1, out.stdout
    assert "NOT restored" in out.stderr and "pip failed" in out.stderr and "pins restored" not in out.stdout
    assert (pot / "OLD").exists(), "the helper half did happen, and the message says which half did not"


def test_a_rollback_with_pins_but_no_venv_says_nothing_was_restored(tmp_path):
    """A host whose PINS.prev was written before the venv existed."""
    import shutil
    env, pot, prev, ytv, log = _rollback_fixture(tmp_path, "yt-dlp==2026.10.21\nbgutil-ytdlp-pot-provider==2.0.2\n")
    shutil.rmtree(ytv)
    out = _run(["--rollback"], dict(env))
    assert out.returncode == 1 and "NOT restored" in out.stderr and "no yt-dlp venv" in out.stderr
    assert "yt-dlp==2026.10.21" in out.stderr, "the pins that were not applied are shown"


def test_a_rollback_survives_a_missing_live_helper_dir(tmp_path):
    """Review: `mv $POT_DIR …` aborted under set -e AFTER the daemon was stopped."""
    import shutil
    env, pot, prev, ytv, log = _rollback_fixture(tmp_path, "yt-dlp==1\nbgutil-ytdlp-pot-provider==2\n")
    shutil.rmtree(pot)
    out = _run(["--rollback"], dict(env))
    assert out.returncode == 0, out.stderr
    assert (pot / "OLD").exists() and "helper up" in out.stdout


# The whole update, steps 0–5, against stub tools: git/npm/npx/sudo/curl and a
# stub "python" that plays the venv module and pip. No network, no daemon.
_PY_STUB = r'''#!/bin/sh
self="$0"; root="$(cd "$(dirname "$0")/.." && pwd)"
case "$1 $2" in
  "-m venv") mkdir -p "$3/bin"; cp "$self" "$3/bin/python"; exit 0 ;;
  "-m pip")
    case "$3" in
      index) echo "bgutil-ytdlp-pot-provider (2.0.2)"; exit 0 ;;
      install)
        echo "$root :: $@" >> "$STUB_LOG"
        : > "$root/bin/yt-dlp"                       # pip writes the console script …
        [ -n "$PIP_FAILS" ] && exit 1                # … and may still fail after it
        exit 0 ;;
    esac ;;
esac
case "$1" in
  -c) case "$2" in
        *sys.version_info*) exit 0 ;;
        *platform*) echo 3.14.0; exit 0 ;;
        *'"yt-dlp=="'*) [ -n "$PINS_FAIL" ] && exit 1
            printf 'yt-dlp==2026.12.12\nbgutil-ytdlp-pot-provider==2.0.2\nyt-dlp-ejs==0.9.0\n'; exit 0 ;;
        *importlib.metadata*) echo 2.0.2; exit 0 ;;
      esac; exit 0 ;;
  -) cat >/dev/null; exit 0 ;;
  -I) echo "$root :: $@" >> "$STUB_LOG.verify"; echo "Me at the zoo|19|audio=mp4a.40.2"; exit 0 ;;
esac
exit 0
'''


def _update_fixture(tmp_path, *, with_venv: bool):
    stub = tmp_path / "stubbin"
    _exe(stub / "sudo")
    _exe(stub / "curl", '#!/bin/sh\necho \'{"version":"2.0.2"}\'\n')
    _exe(stub / "node")
    _exe(stub / "npm")
    _exe(stub / "npx")
    _exe(stub / "deno")
    _exe(stub / "git", '#!/bin/sh\ncase "$1" in\n'
                       '  clone) mkdir -p "$4/server/build" "$4/server/node_modules"; echo "{}" > "$4/server/package.json" ;;\n'
                       '  rev-parse) echo abc1234 ;;\nesac\nexit 0\n')
    base_py = _exe(tmp_path / "base" / "bin" / "python3", _PY_STUB)
    pot = tmp_path / "PotProvider"
    pot.mkdir()
    (pot / "LIVE").write_text("old helper")
    ytv = tmp_path / "yt.venv"
    if with_venv:
        _exe(ytv / "bin" / "python", _PY_STUB)
        (ytv / "bin" / "yt-dlp").write_text("#!/bin/sh\n")
    env = {"HOME": str(tmp_path), "PATH": f"{stub}:/usr/bin:/bin", "POT_DIR": str(pot), "TMPDIR": str(tmp_path),
           "GHOST_YT_VENV": str(ytv), "GHOST_VENV": str(tmp_path / "agent.venv"),
           "YT_PYTHON_BIN": str(base_py), "STUB_LOG": str(tmp_path / "pip.log")}
    return env, pot, ytv


def test_the_first_run_builds_the_venv_installs_once_and_marks_it(tmp_path):
    env, pot, ytv = _update_fixture(tmp_path, with_venv=False)
    out = _run([], dict(env), timeout=120)
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-1500:]
    assert "VERIFIED" in out.stdout and "made the yt-dlp venv" in out.stdout
    installs = (tmp_path / "pip.log").read_text().splitlines()
    assert len(installs) == 1, "one pip transaction: a second one is a window in which the first is live alone"
    assert "yt-dlp[default]" in installs[0] and "bgutil-ytdlp-pot-provider==2.0.2" in installs[0]
    prev = Path(str(pot) + ".prev")
    assert (prev / "LIVE").exists() and (pot / "UPSTREAM_COMMIT").read_text().strip() == "abc1234"
    assert (prev / "PINS.prev").read_text() == FIRST_MARK + "\n"
    assert _run(["--which-python"], dict(env)).stdout.strip() == str(ytv / "bin" / "python")
    # every install ran under the yt-dlp venv's python — the agent's venv does not even exist here
    assert installs[0].startswith(str(ytv) + " :: ") and not (tmp_path / "agent.venv").exists()
    # verify started yt-dlp the way the agent does: isolated, no config file, the agent's clients
    started = (tmp_path / "pip.log.verify").read_text().splitlines()
    agent_cmd = yi.ytdlp_base_command("socks5h://x")
    assert started and all(ln.startswith(str(ytv) + " :: -I -m yt_dlp --ignore-config ") for ln in started)
    assert f"--extractor-args youtube:player_client={yi.PLAYER_CLIENTS}" in started[0]
    assert agent_cmd[1:5] == ["-I", "-m", "yt_dlp", "--ignore-config"]
    assert "youtubepot-bgutilhttp:base_url=http://127.0.0.1:4416" in started[0]


def test_the_default_venv_is_the_one_the_agent_looks_for(tmp_path, monkeypatch):
    """Script and agent must mean the same directory with no override set."""
    home = tmp_path / "home"
    v = _venv(home / "Data" / "AI" / ".ytdlp.venv")
    out = _run(["--which-python"], {"HOME": str(home)})
    assert out.stdout.strip() == str(v / "bin" / "python")
    assert yi.YT_VENV.relative_to(Path.home()) == v.relative_to(home)


def test_empty_clients_in_the_script_mean_the_choice_of_yt_dlp(tmp_path):
    env, pot, ytv = _update_fixture(tmp_path, with_venv=True)
    out = _run(["--verify"], dict(env, GHOST_YT_PLAYER_CLIENTS=""), timeout=60)
    assert out.returncode == 0, out.stderr
    started = (tmp_path / "pip.log.verify").read_text()
    assert "player_client" not in started and "-I -m yt_dlp --ignore-config" in started


def _behind_check(tmp_path, installed: str, pypi: dict) -> str:
    """Run the script's own after-upgrade PyPI check (the python it feeds on
    stdin) with a fake yt_dlp and a fake PyPI answer; returns what it prints."""
    env, pot, ytv = _update_fixture(tmp_path, with_venv=True)
    fake = tmp_path / "fake"
    (fake / "yt_dlp").mkdir(parents=True)
    (fake / "yt_dlp" / "__init__.py").write_text("from . import version\n")
    (fake / "yt_dlp" / "version.py").write_text(f"__version__ = {installed!r}\n")
    (fake / "sitecustomize.py").write_text(
        "import io, json, urllib.request\n"
        f"urllib.request.urlopen = lambda *a, **k: io.BytesIO(json.dumps({{'info': {pypi!r}}}).encode())\n")
    # the venv python: everything as the stub, except the stdin program, which really runs
    _exe(ytv / "bin" / "python", _PY_STUB.replace(
        '  -) cat >/dev/null; exit 0 ;;', f'  -) PYTHONPATH="{fake}" exec "{sys.executable}" - ;;'))
    out = _run([], dict(env), timeout=120)
    assert out.returncode == 0, out.stderr[-600:]
    return out.stdout


def test_a_pip_that_stopped_short_of_pypis_newest_says_so(tmp_path):
    """The root of 2026-12-18: Python 3.10's pip ended at yt-dlp 2026.10.21,
    PyPI had 2026.12.12 (3.11+), and the script printed an upgrade."""
    out = _behind_check(tmp_path, "2026.10.21", {"version": "2026.12.12", "requires_python": ">=3.11"})
    assert "WARNING: PyPI's newest yt-dlp is 2026.12.12 (needs Python >=3.11)" in out
    assert "pip stopped at 2026.10.21" in out


def test_no_warning_when_the_installed_yt_dlp_is_the_newest(tmp_path):
    out = _behind_check(tmp_path, "2026.12.12", {"version": "2026.12.12", "requires_python": ">=3.11"})
    assert "WARNING" not in out and "yt-dlp 2026.12.12 is PyPI's newest" in out


def test_a_first_run_that_dies_after_pip_leaves_nothing_live(tmp_path):
    """Review: pip had written bin/yt-dlp (the agent switches to the venv at
    that moment) and then failed; `set -e` left before the helper swap, and
    the re-run took the half-install for "the previous version", erasing the
    first-install mark — a later --rollback then un-paired helper and plugin."""
    env, pot, ytv = _update_fixture(tmp_path, with_venv=False)
    out = _run([], dict(env, PIP_FAILS="1"), timeout=120)
    assert out.returncode != 0
    assert "STOPPED before the helper was swapped" in out.stderr and "nothing live was changed" in out.stderr
    assert not ytv.exists() and Path(str(ytv) + ".failed").is_dir()
    assert (pot / "LIVE").exists() and not Path(str(pot) + ".prev").exists(), "the live helper was not touched"
    assert _run(["--which-python"], dict(env)).stdout.strip() == str(tmp_path / "agent.venv" / "bin" / "python")
    # the re-run is a first install again, mark and all
    out = _run([], dict(env), timeout=120)
    assert out.returncode == 0, out.stderr[-800:]
    assert "first install of the yt-dlp venv" in (Path(str(pot) + ".prev") / "PINS.prev").read_text()


def test_a_later_upgrade_saves_real_pins_and_a_failed_one_says_what_is_live(tmp_path):
    env, pot, ytv = _update_fixture(tmp_path, with_venv=True)
    out = _run([], dict(env, PIP_FAILS="1"), timeout=120)
    assert out.returncode != 0 and ytv.is_dir(), "a venv that was in use is never moved away by a failed upgrade"
    assert "may already hold the NEW yt-dlp + plugin" in out.stderr and "PINS.prev" in out.stderr
    assert (pot / "PINS.prev").read_text().splitlines() == [
        "yt-dlp==2026.12.12", "bgutil-ytdlp-pot-provider==2.0.2", "yt-dlp-ejs==0.9.0"]
    out = _run([], dict(env), timeout=120)
    assert out.returncode == 0 and "STOPPED" not in out.stderr


def test_unreadable_installed_versions_stop_the_run_before_anything_moves(tmp_path):
    """Review: `|| true` could leave a PINS.prev with one line, and --rollback
    then "restored" one package of three."""
    env, pot, ytv = _update_fixture(tmp_path, with_venv=True)
    out = _run([], dict(env, PINS_FAIL="1"), timeout=120)
    assert out.returncode == 3 and "nothing was changed" in out.stderr
    assert not (pot / "PINS.prev").exists() and not (pot / "PINS.prev.tmp").exists()
    assert not (tmp_path / "pip.log").exists() and (pot / "LIVE").exists()


def test_the_agents_own_venv_is_refused_as_the_yt_dlp_venv(tmp_path):
    """Review: the preflight moves a venv without Python 3.11+ aside — and the
    agent's is 3.10, under a running agent."""
    env, pot, ytv = _update_fixture(tmp_path, with_venv=False)
    agent = tmp_path / "agent.venv"
    _exe(agent / "bin" / "python", "#!/bin/sh\nexit 1\n")
    out = _run([], dict(env, GHOST_YT_VENV=str(agent) + "/"), timeout=60)
    assert out.returncode == 2 and "must be a separate one" in out.stderr
    assert (agent / "bin" / "python").exists() and not Path(str(agent) + ".broken").exists()


def test_a_venv_whose_python_died_is_kept_aside_and_rebuilt(tmp_path):
    env, pot, ytv = _update_fixture(tmp_path, with_venv=False)
    _exe(ytv / "bin" / "python", "#!/bin/sh\nexit 1\n")
    (ytv / "bin" / "yt-dlp").write_text("#!/bin/sh\n")
    out = _run([], dict(env), timeout=120)
    assert out.returncode == 0, out.stderr[-800:]
    assert Path(str(ytv) + ".broken").is_dir() and "building a new one" in out.stdout
    # and with no Python 3.11+ to build from, the dead venv is NOT moved
    env2, pot2, ytv2 = _update_fixture(tmp_path / "second", with_venv=False)
    _exe(ytv2 / "bin" / "python", "#!/bin/sh\nexit 1\n")
    out = _run([], dict(env2, YT_PYTHON_BIN=str(ytv2 / "bin" / "python")), timeout=60)
    assert out.returncode == 2 and "nothing was changed" in out.stderr
    assert ytv2.is_dir() and not Path(str(ytv2) + ".broken").exists()


def test_rollback_without_a_previous_build_changes_nothing(tmp_path):
    env, pot, prev, ytv, log = _rollback_fixture(tmp_path, "yt-dlp==1\n")
    import shutil
    shutil.rmtree(prev)
    out = _run(["--rollback"], dict(env))
    assert out.returncode == 1 and "nothing to roll back" in out.stderr
    assert (pot / "NEW").exists() and ytv.is_dir() and not log.exists()


def test_the_script_parses_under_the_system_bash():
    assert subprocess.run(["/bin/bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0
