import atexit
import itertools
import json
import pytest
import functools
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock

# ⚠ The Hugging Face cache path freezes at huggingface_hub's FIRST import,
# from HOME/HF_HOME as they are then. Many tests point HOME at a temp dir;
# when one of them was first to import it on a worker, every later embedder
# load there looked in an empty temp cache, failed offline 3x and called
# sys.exit(1) — a whole file of VectorMemory tests failed, a different file
# per run (2026-10-27: round5_4gj, then safety_4gj_r4). Pinned here, before
# any test module is imported, to the real cache.
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
# §4VA r1: from the first import of the session, search._direct_fetch dials nothing (see no_search_page_reads)
os.environ["GHOST_SEARCH_NO_NETWORK"] = "1"
# §4ZS: the image texts follow these four; a shell that has the launcher's values (a live replay,
# a deploy shell) must not change what the tests that pin the wording read
for _k in ("GHOST_IMAGE_NODE_MODEL", "GHOST_IMAGE_GENERATE_SECONDS", "GHOST_IMAGE_EDIT_SECONDS",
           "GHOST_IMAGE_TRANSPARENT", "GHOST_IMAGE_NODE_REFERENCES"):
    os.environ.pop(_k, None)
import huggingface_hub.constants  # noqa: E402,F401  (freezes the cache path now)

# ⚠ COLLECTION-TIME live-path isolation. Must run at MODULE level, before
# any test module is imported — an autouse FIXTURE is too late for the two
# ways this project actually reaches live files:
#
#   1. module-level `import` / module-scoped fixtures. Both Slack suites
#      load the bot from a module-scoped fixture, and a function-scoped
#      autouse fixture has not run yet at that point — measured: the
#      module-scope observer saw the LIVE
#      ~/Data/AI/Logs/ghost-slack-reply-index.json while the function-scope
#      one saw "".
#   2. import-time CONSTANT binding, which no env fixture can ever fix
#      (interface/webpush_notify binds _SUBS_FILE at import to the live
#      ~/Data/AI/.ghost_push_subs.json).
#
# History: a test suite truncated the operator's live Slack reply index
# this way on 2026-08-17, destroying label attribution for every older bot
# reply. The per-suite convention that two other files followed correctly
# is the wrong mechanism — it holds until someone writes the next file.
# Setting these here makes the safe default structural for the whole
# session; a test needing a real path still overrides it explicitly.
# The Slack bot treats an EMPTY value as "disabled" and checks for it
# before every read/write. webpush_notify does NOT — it builds a Path from
# the value, and Path("") is ".", so an empty string would make it write
# into the CWD. Those two get a throwaway directory instead of "".
_LIVE_ISOLATION_DIR = tempfile.mkdtemp(prefix="ghost-test-live-isolation-")
# Cleaned on exit — without this every pytest invocation leaked a directory
# (134 of them were already in /var/folders when a review counted).
atexit.register(shutil.rmtree, _LIVE_ISOLATION_DIR, ignore_errors=True)
for _live_var, _live_default in (
        ("GHOST_SLACK_REPLY_INDEX", ""),
        ("GHOST_SLACKBOT_LOG", ""),
        # the Slack bot's maintenance switch (2026-11-01): the operator's live
        # file must never put the suite's bot into maintenance, and a test
        # that turns it on must never put the LIVE bot into it
        ("GHOST_SLACK_MAINTENANCE_FILE",
         os.path.join(_LIVE_ISOLATION_DIR, "slack_maintenance")),
        ("GHOST_PUSH_SUBS_FILE",
         os.path.join(_LIVE_ISOLATION_DIR, "push_subs.json")),
        ("GHOST_VAPID_FILE",
         os.path.join(_LIVE_ISOLATION_DIR, "vapid.json")),
        # The web UI's server-side preferences (face form, 2026-09-05):
        # written by interface/server.py on every face pick — a test that
        # POSTs one must not become the operator's face.
        ("GHOST_UI_PREFS_FILE",
         os.path.join(_LIVE_ISOLATION_DIR, "ui_prefs.json")),
        # §4OM: free-form graph writes are OFF in production (operator "A");
        # the writers' own logic stays pinned by the legacy tests, so the suite
        # turns them on — tests/test_4om_memory.py pins the production default.
        ("GHOST_GRAPH_FREEFORM", "1"),
        # §4ON: auto lessons are retired from prompts in production (operator); the retrieval
        # logic stays pinned by the legacy tests — tests/test_4on_learning_loop.py pins the default.
        ("GHOST_AUTO_LESSONS", "1"),
        # §4SL: both launchers export GHOST_STT_URL (whisper on nova); a suite run
        # from a shell carrying it would send every Gemma-path pin to the real
        # server. tests/test_4sl_whisper_stt.py sets the whisper backend itself.
        ("GHOST_STT_URL", ""),
        ("GHOST_STT_LANGUAGE", ""),
        ("GHOST_STT_WINDOW_S", ""),
        ("GHOST_STT_WINDOW_OVERLAP_S", ""),
        # §4UL: production runs a project task as a full agent turn
        # (core/project_turns.py); the executor/advancer pins keep the build
        # path they were written for — tests/test_4ul_autopilot_turns.py
        # turns it on and pins the default.
        ("GHOST_PROJECT_TASK_TURNS", "0"),
):
    os.environ[_live_var] = _live_default

# Canonical builders (IMPROVEMENTS.md #26). Importable directly
# (`from tests.helpers import make_context`) or via the fixtures below.
from tests.helpers import make_context, make_agent, FakeBgTasks  # noqa: F401  # isort:skip


@pytest.fixture(autouse=True)
def _youtube_canary_boot_is_now():
    """§4VL: the YouTube canary's first probe is due `BOOT_DELAY_S` (10 min) after the PROCESS started. In a
    full serial run (~56 min) every test that drives `_biological_tick` after minute 10 started a REAL probe
    thread, whose "YouTube route DOWN" record could land in that test's ledger before its assert
    (test_gepa_epoch_swap failed so, 2026-11-26; alone it always passed). Each test starts as a fresh boot;
    the canary's own tests set `ctx.boot_monotonic` / `_process_start_monotonic` themselves."""
    import time as _t
    yc = sys.modules.get("ghost_agent.memory.youtube_canary")
    if yc is None:
        yield                     # not imported yet: its start time is set at import, i.e. now
        return
    old = yc._process_start_monotonic
    yc._process_start_monotonic = _t.monotonic()
    try:
        yield
    finally:
        yc._process_start_monotonic = old


@pytest.fixture(autouse=True)
def _level_lookup_gap_is_per_test():
    """§4WB: `GhostAgent._level_lookup_at` (when a look-up of the server's effort level was last started;
    process-wide) must not carry from one test to the next — a test that reaches `_level_lookup` within
    30 s of another's would start none."""
    yield
    ag = sys.modules.get("ghost_agent.core.agent")
    if ag is not None:
        ag.GhostAgent._level_lookup_at = float("-inf")


@pytest.fixture(autouse=True)
def _logging_handlers_are_per_test():
    """Handlers attached to the Ghost loggers must not outlive the test.

    ⚠ `utils.logging.setup_logging` attaches a `_PrettyLogHandler` to every
    logger in `_GHOST_LOGGERS`, which renders stdlib WARNING+ records into
    the pretty **stdout** stream. It is process-global and nothing ever
    removed it, so the FIRST test in a worker that calls `setup_logging`
    (five files do) silently redirected every later test's agent warnings
    into that test's `capsys` buffer.

    Measured 2026-08-24. `test_agent_streaming_circuit_breaker.py` asserts
    that post-`</think>` content is silenced, over the whole capture:

        pytest <a file calling setup_logging> test_agent_streaming_circuit_breaker.py
            -> FAILED: 'Parser emitted system_parse_error. Block content
                        (truncated to 4 KB): Hidden content.'

    The circuit breaker was working. A stdlib `logger.warning` in the
    parser's give-up path dumps the offending block by design, and the
    block legitimately contains the test's own "Hidden content." Solo the
    line went nowhere (with no handler, Python's `lastResort` writes to
    STDERR, which `captured.out` never sees) — 0 occurrences in 12 solo
    runs, and roughly 1 failure in 4 under `-n 8 --dist loadfile`,
    depending on whether a `setup_logging` caller shared the worker.

    Restoring per test is the structural fix, for the same reason the
    event-loop policy is repaired here rather than at 60 call sites: the
    next test that calls `setup_logging` would re-open it.

    Handlers added during the test are removed; only ghost-owned ones and
    `FileHandler`s are CLOSED, so pytest's own `caplog` handler is never
    closed out from under it.
    """
    import logging
    from ghost_agent.utils.logging import _GHOST_LOGGERS
    names = (None,) + tuple(_GHOST_LOGGERS)

    def _get(n):
        return logging.getLogger(n) if n else logging.getLogger()

    saved = {n: (list(_get(n).handlers), _get(n).level, _get(n).propagate)
             for n in names}
    yield
    for n in names:
        lg = _get(n)
        had, lvl, prop = saved[n]
        for extra in [h for h in lg.handlers if h not in had]:
            lg.removeHandler(extra)
            owned = (type(extra).__module__.startswith("ghost_agent")
                     or isinstance(extra, logging.FileHandler))
            if owned:                       # else it may be caplog's
                try:
                    extra.close()
                except Exception:           # noqa: BLE001 — teardown
                    pass
        for missing in [h for h in had if h not in lg.handlers]:
            lg.addHandler(missing)
        lg.setLevel(lvl)
        lg.propagate = prop


@pytest.fixture(autouse=True)
def _no_character_lean(monkeypatch):
    """§4UH: the character scales how hard mood events land (``character.lean``). The mood tests pin
    the events' own sizes, so the lean reads dials at 0 in every test — its code still runs on every
    event (review r1: switching it off hid the path from the whole mood suite). A test of the lean puts
    the real ``character.lean_dials`` back."""
    from ghost_agent.selfhood import character as _character
    monkeypatch.setattr(_character, "lean_dials", lambda home: {d: 0 for d in _character.DIALS})


@pytest.fixture(autouse=True)
def _no_quiet_hours_by_clock(monkeypatch):
    """§4LI: quiet hours read the WALL CLOCK (default 23-07); five
    notification tests failed when the suite ran at night. Off for every
    test — a test of the window sets GHOST_QUIET_HOURS itself."""
    monkeypatch.setenv("GHOST_QUIET_HOURS", "off")


@pytest.fixture(autouse=True)
def _deterministic_log_width(monkeypatch):
    """`pretty_log` wraps at `shutil.get_terminal_size((120, 24)).columns`,
    so any test asserting on a log LINE is asserting on a layout decided
    by the runner's terminal.

    ⚠ MEASURED 2026-08-24 while enabling pytest-xdist. Serial runs see the
    120-column fallback (stdout is a pipe, no tty); an xdist worker sees a
    narrower one, and
    `test_selfhood_late_verdict_backfill.py::test_line_says_corpus_and_diary…`
    failed on `assert "corpus + diary" in out` — while the text WAS
    present, wrapped as `"corpus +\n    diary:"`. Nothing to do with
    parallelism: the test asserted on a wrap position.

    `shutil.get_terminal_size` consults COLUMNS first, so pinning it makes
    wrapping identical under pytest, pytest-xdist, a tty, or CI. No test
    in the suite depends on a particular width (grepped), so this only
    removes a variable. Individual assertions should STILL be
    whitespace-normalised — this stops the class, not the habit.
    """
    monkeypatch.setenv("COLUMNS", "120")
    monkeypatch.setenv("LINES", "24")


@pytest.fixture(autouse=True)
def _event_loop_policy_is_usable():
    """`asyncio.run()` in a SYNC test closes its loop and leaves the policy
    with NO current loop. Anything later calling `asyncio.get_event_loop()`
    then dies with "There is no current event loop in thread 'MainThread'".

    ⚠ THE SUITE HAS BEEN CARRYING THIS, HIDDEN BY THE ALPHABET. Measured
    2026-08-24 while enabling pytest-xdist:

        pytest test_delegation_and_dataflow.py test_auth_rejection_logging.py
            -> 16 failed
        pytest test_auth_rejection_logging.py test_delegation_and_dataflow.py
            -> 73 passed

    `test_auth_rejection_logging.py` starts with 'a', so in serial
    alphabetical order it runs BEFORE every contaminator and the defect is
    invisible. Under `-n 8 --dist loadfile` the file lands on a worker that
    may run a contaminator first, and 17 tests fail — not a parallel bug, a
    latent one that ordering was masking. **60 test files call
    `asyncio.run` inside a sync test**, so this is a property of the suite,
    not of one file.

    Chasing all 60 call sites is the wrong fix: the next one written
    re-opens it. Repairing the policy once, here, is structural — the same
    reasoning `_reset_bg_task_registry` below records for its own leak
    ("rescued only by two INCIDENTAL `clear()` calls in alphabetically-
    earlier files: rename one of those and three suites break at once").

    Repair happens at SETUP only. A running loop is never touched, so
    pytest-asyncio's own per-test loop in `asyncio_mode = auto` is
    unaffected; whatever a test leaves behind is fixed before the next one
    starts.
    """
    import asyncio
    try:
        asyncio.get_running_loop()
        yield                       # a loop is live — do not interfere
        return
    except RuntimeError:
        pass
    try:
        loop = asyncio.get_event_loop_policy().get_event_loop()
        broken = loop.is_closed()
    except RuntimeError:
        broken = True               # no current loop at all
    if broken:
        asyncio.set_event_loop(asyncio.new_event_loop())
    yield


@pytest.fixture(autouse=True)
def _reset_bg_task_registry():
    """`utils.logging._BG_TASKS` is a module-global set that leaks across
    files. A test that patches `spawn_task` with something returning None
    (e.g. `asyncio.run`) used to poison it permanently — the add_done_callback
    raised, so the discard never ran — and every later file that iterates the
    set calling `.done()` / `.cancel()` crashed on the None.

    Three files read that set today and were rescued only by two INCIDENTAL
    `clear()` calls in alphabetically-earlier files: rename one of those, or
    add a test shuffler, and three suites break at once. `spawn_bg` now
    refuses a None task; this makes the isolation structural regardless.
    """
    from ghost_agent.utils import logging as _glog

    def _drain():
        """CANCEL outstanding tasks, then clear.

        ⚠ Clearing alone only stops TRACKING them. A `spawn_bg` task from
        an earlier test keeps running and can still write files, emit log
        lines, and mutate stores DURING a later test — which is exactly
        what a capsys assertion or a record-count assertion then reads.
        Measured 2026-08-24 under pytest-xdist: exactly one failure per
        full run, ALTERNATING between
        `test_notify_promise::test_fire_restores_flag_when_record_write_fails`
        (an extra record) and
        `test_agent_streaming_circuit_breaker::…_and_newlines` (extra
        stdout) — two symptoms, one leak.
        """
        for t in list(_glog._BG_TASKS):
            try:
                if hasattr(t, "cancel") and not t.done():
                    t.cancel()
            except Exception:      # noqa: BLE001 — best effort teardown
                pass
        _glog._BG_TASKS.clear()

    _drain()
    yield
    _drain()


@pytest.fixture(autouse=True)
def _reset_log_collapse():
    """The console repeat-collapse (utils/logging, 2026-08-05) keeps one
    module-global pending-run slot. In production that is the point; in
    tests it leaks across files — an identical pretty_log line emitted by
    an EARLIER test silently swallows a later test's expected console
    output (bit test_thinking_loop_guards on 2026-08-06). Every test
    starts collapse-cold."""
    from ghost_agent.utils import logging as _glog
    _glog._COLLAPSE_STATE = None
    yield
    _glog._COLLAPSE_STATE = None


_GHOST_HOME_COUNTER = itertools.count()


@pytest.fixture(scope="session", autouse=True)
def _released_workspaces_stay_removable(tmp_path_factory):
    """A release sets the user-immutable flag on its workspace (§4KW fourth
    review); clear it under this session's temp tree at the end, or pytest
    can never prune those folders. At the START too, over the earlier runs'
    folders: a SIGKILLed session never reached its own teardown (fifth
    review)."""
    import stat as _stat
    _imm = getattr(_stat, "UF_IMMUTABLE", 0)

    def _clear(top):
        if not (_imm and hasattr(os, "chflags")):
            return
        for root, dirs, files in os.walk(top):
            for name in dirs + files:
                p = os.path.join(root, name)
                try:
                    st = os.lstat(p)
                    if st.st_flags & _imm:
                        os.chflags(p, st.st_flags & ~_imm, follow_symlinks=False)
                except OSError:
                    pass
    # A folder whose flags were cleared carries this marker: the teardown
    # writes it after its own walk, and the start writes it after walking an
    # earlier run that never reached teardown. Without it every session start
    # walked EVERY retained run again — ~1M entries, 34 s before the first
    # test, alone or under xdist (measured 2026-12-14). A SIGKILLed run has no
    # marker, so it is still walked, once.
    _mark = ".immutable_flags_cleared"

    def _clear_marked(top):
        if os.path.exists(os.path.join(top, _mark)):
            return
        for e in os.scandir(top):
            try:
                st = e.stat(follow_symlinks=False)
                if _imm and st.st_flags & _imm:
                    os.chflags(e.path, st.st_flags & ~_imm, follow_symlinks=False)
            except OSError:
                pass
            if e.is_dir(follow_symlinks=False) and not os.path.exists(os.path.join(e.path, _mark)):
                _clear(e.path)
        _write_mark(top)

    def _write_mark(top):
        try:
            with open(os.path.join(top, _mark), "w"):
                pass
        except OSError:
            pass

    base = tmp_path_factory.getbasetemp()
    # the per-user root (`pytest-of-<user>`), above a worker's `popen-gwN`
    _user_root = next((a for a in base.parents if a.name.startswith("pytest-of-")), None)
    _this_run = next((a for a in [base, *base.parents] if a.parent == _user_root), None)
    # the earlier runs' folders are shared by every xdist worker: ONE worker
    # walks them (each walk is ~10 s over ~290k entries — twelve of them at
    # once was a measurable share of the suite's start, 2026-10-10)
    if os.environ.get("PYTEST_XDIST_WORKER", "gw0") == "gw0" and _imm and hasattr(os, "chflags"):
        for sib in (_user_root.iterdir() if _user_root is not None else []):
            if sib != _this_run and sib.name.startswith("pytest-") and not sib.is_symlink() and sib.is_dir():
                _clear_marked(str(sib))
    yield
    _clear(base)
    _write_mark(str(base))


@pytest.fixture(scope="session")
def _ghost_home_base(tmp_path_factory):
    return tmp_path_factory.mktemp("isolated_ghost_homes")


@pytest.fixture(autouse=True)
def _isolate_ghost_home(_ghost_home_base):
    """Tests must never resolve the operator's live GHOST_HOME.

    The developer shell exports GHOST_HOME for the live agent, and modules
    like core/counterfactual and core/journal_challenges persist under it —
    a test run with the env inherited silently wrote 112 synthetic
    challenges into the LIVE replay ledger (2026-07-20) and then replayed
    from it in unrelated tests. Tests that need a home set one explicitly
    (monkeypatch.setenv runs after this).

    §4BF 1c (R5 review): SETENV to a throwaway tmp home instead of
    delenv. Deleting the var made every module fall back to its
    DOCUMENTED DEFAULT — which is a real path in the user's $HOME
    (~/ghost_llamacpp): a fixture-less test that touches such a module
    would read or WRITE the user's home (the 08-08 journal_stash under
    ~/ghost_llamacpp is standing evidence of this pattern from a prior
    module). A tmp home makes the fallback inert by construction.

    O(1) per test (R6 review): `tmp_path_factory.mktemp` scans the whole
    basetemp per call — O(n²) over the run, measured at ~44s of the full
    suite's wall time by 13k tests. One session base + a counter child
    keeps the isolation at constant cost.

    ⚠ ISOLATED WITH A PRIVATE PATCHER, NOT THE SHARED `monkeypatch`.
    `monkeypatch` is ONE instance per test, shared by every fixture and
    the test body, so a body-level `monkeypatch.undo()` pops THIS
    fixture's patch too. Measured 2026-08-24:

        GHOST_HOME during test : .../isolated_ghost_homes0/0
        GHOST_HOME after undo(): ~/Data/AI/Data

    — the live store, for the remainder of the test. Four tests call
    `undo()` in their body today; the guard above exists precisely
    because a test once wrote into the operator's live ledger. A guard
    with a bypass any test can trip by accident is the pattern
    `guard-a-proxy-not-the-thing` names. A private `pytest.MonkeyPatch`
    cannot be reached by the test's stack, and ordering is unchanged: a
    test's own `monkeypatch.setenv` still applies later, so it still
    wins.
    """
    d = _ghost_home_base / str(next(_GHOST_HOME_COUNTER))
    d.mkdir()
    mp = pytest.MonkeyPatch()
    mp.setenv("GHOST_HOME", str(d))
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _isolate_live_side_files():
    """The same lesson as `_isolate_ghost_home`, for paths that do NOT live
    under GHOST_HOME — so isolating the home was never enough.

    2026-08-17: `tests/test_slack_bot_shadow_ban.py` imported the Slack bot
    without setting `GHOST_SLACK_REPLY_INDEX`, so `REPLY_INDEX_PATH`
    resolved to the operator's live
    `~/Data/AI/Logs/ghost-slack-reply-index.json`. The bot loads that file
    only inside `main()`, so under pytest the in-memory index starts EMPTY
    and the first `register_reply` TRUNCATED the live file to the test's
    fixtures — destroying the reply→request mapping for every bot reply
    older than that run, and with it the ability to label those turns.
    Unreconstructible: the bot logs no channel:ts. The same file also set
    `GHOST_SLACK_LOG_FILE`, a name nothing reads, so a RotatingFileHandler
    attached to the live operator audit log.

    Two other suites DID isolate these correctly, which is exactly why a
    per-file convention is the wrong mechanism: it holds until someone
    writes the next file. This makes the safe default structural — a test
    that needs a real path still sets one explicitly (monkeypatch.setenv
    runs after autouse fixtures).

    Empty string is the documented "disabled" value for both: the bot
    checks `if not REPLY_INDEX_PATH` before every read and write.

    ⚠ PRIVATE PATCHER, FOR UNIFORMITY WITH `_isolate_ghost_home` — but
    for THESE two vars it is defense-in-depth, not the load-bearing
    layer. The module-level loop at the top of this file already assigns
    both process-wide at import time, outside monkeypatch entirely, so a
    test-body `monkeypatch.undo()` cannot reach them. Verified 2026-08-24
    by mutation: putting this fixture back on the shared stack does NOT
    make `test_conftest_isolation_survives_undo.py` fail. GHOST_HOME has
    no such import-time layer, which is why it was the one genuinely
    exposed. Recorded so nobody later reads a passing pin as evidence
    this fixture is what holds the line.

    The original reasoning follows; it still applies to the shared-stack
    hazard in general.

    ⚠ ISOLATED WITH A PRIVATE PATCHER, NOT THE SHARED `monkeypatch`.
    `monkeypatch` is ONE instance per test, shared by every fixture and
    the test body, so a body-level `monkeypatch.undo()` pops THIS
    fixture's patch too. Measured 2026-08-24:

        GHOST_HOME during test : .../isolated_ghost_homes0/0
        GHOST_HOME after undo(): ~/Data/AI/Data

    — the live store, for the remainder of the test. Four tests call
    `undo()` in their body today; the guard above exists precisely
    because a test once wrote into the operator's live ledger. A guard
    with a bypass any test can trip by accident is the pattern
    `guard-a-proxy-not-the-thing` names. A private `pytest.MonkeyPatch`
    cannot be reached by the test's stack, and ordering is unchanged: a
    test's own `monkeypatch.setenv` still applies later, so it still
    wins.
    """
    mp = pytest.MonkeyPatch()
    for var in ("GHOST_SLACK_REPLY_INDEX", "GHOST_SLACKBOT_LOG"):
        mp.setenv(var, "")
    yield
    mp.undo()


@pytest.fixture
def mock_llm():
    client = MagicMock()
    client.chat_completion = AsyncMock(return_value={
        "choices": [{"message": {"content": "Test Response", "tool_calls": []}}]
    })
    return client


@pytest.fixture
def agent_context():
    """Canonical GhostContext mock — see tests/helpers.make_context."""
    return make_context()


@pytest.fixture
def built_agent(agent_context):
    """A real GhostAgent over the canonical context — see helpers.make_agent."""
    return make_agent(agent_context)


@pytest.fixture(autouse=True)
def clear_onion_process_state():
    """Reset the dark-web engine breaker and the dead-onion memo.

    Both are module-global by design — an engine measured down should
    STAY skipped across searches within a process, and a dead hidden
    service should not be re-dialled. That is exactly what makes them
    leak between tests: two tests in test_darkweb_search.py failed on
    first run because earlier tests in the same file had driven `torch`
    to its failure threshold, so the breaker skipped it and their
    "only torch returns anything" premise silently stopped holding.
    Same hermeticity argument as `clear_search_cache` below."""
    def _clear():
        try:
            from ghost_agent.tools import darkweb_search as _dw
            _dw._ENGINE_BREAKER.clear()
        except Exception:
            pass
        try:
            from ghost_agent.tools import browser as _br
            _br._DEAD_ONIONS.clear()
            # R2 M5: _ONION_STRIKES too — the fixture reset 2 of the 4
            # globals this feature owns, so a leftover strike from one
            # test could ban a host on the FIRST failure in the next.
            _br._ONION_STRIKES.clear()
        except Exception:
            pass
    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def no_search_page_reads(monkeypatch):
    """§4UN-read: web_search opens the top result pages for a specific-fact
    query — over the real fetcher. Tests that drive web_search with scripted
    engine rows must not dial out, so the reads are off unless a test turns
    them on (tests/test_4un_web_read.py does, with a fake fetcher)."""
    monkeypatch.setenv("GHOST_SEARCH_READ_PAGES", "0")
    # §4VA: the Brave onion and Wikipedia are fetched by search.py itself (not
    # through ddgs, which the suites mock) — over the real transport. They are
    # switched off here (the operator's own switch) and the transport refuses
    # outright, so no test can dial out; tests/test_4va_search_engines.py
    # turns them on with a scripted transport.
    # §4ZW: Startpage and 4get are fetched the same way (table kind "direct"):
    # switched off with them. A test of the bench's arithmetic that needs more
    # than the three ddgs engines sets the variable itself (nothing is dialled
    # either way: the transport refuses).
    monkeypatch.setenv("GHOST_SEARCH_ENGINES_OFF", "brave_onion,wikipedia,startpage,fourget")
    # r1: the refusal lives INSIDE `search._direct_fetch`, keyed on this variable — so it holds for
    # both import paths the suites use and for a module first imported in the middle of a test
    # (a patch of the function object depended on what had been imported when the fixture ran)
    monkeypatch.setenv("GHOST_SEARCH_NO_NETWORK", "1")
    yield


@pytest.fixture(autouse=True)
def no_internet_from_the_http_libraries(monkeypatch):
    """§5BB: a test never leaves this computer. ddgs and curl_cffi do not use Python's sockets, so the guard sits on
    their request methods; a test's own local server stays reachable. Before, a deep-research test asked the real
    search engines on every run (its stub patched a name the code no longer reads) and failed when they gave nothing."""
    from urllib.parse import urlsplit

    def _local(url) -> bool:
        return (urlsplit(str(url)).hostname or "") in ("127.0.0.1", "localhost", "::1")
    try:
        from ddgs import http_client as _h
        _real = _h.HttpClient.request

        def _ddgs(self, method, url, *a, **k):
            if not _local(url):
                raise RuntimeError(f"a test tried to reach the internet: {url}")
            return _real(self, method, url, *a, **k)
        monkeypatch.setattr(_h.HttpClient, "request", _ddgs)
    except ImportError:
        pass
    try:
        import curl_cffi.requests as _c
        for _cls in (_c.AsyncSession, _c.Session):
            def _req(self, method, url, *a, _real=_cls.request, **k):
                if not _local(url):
                    raise RuntimeError(f"a test tried to reach the internet: {url}")
                return _real(self, method, url, *a, **k)
            monkeypatch.setattr(_cls, "request", _req)
    except ImportError:
        pass
    yield


@pytest.fixture(autouse=True)
def clear_search_cache():
    """Reset the in-process web-search TTL cache between tests.

    `ghost_agent.tools.search` memoises successful searches keyed on the
    normalised query so the model's repeated near-identical queries in a
    single turn don't re-pay the Tor round trip. That cache is
    module-global, so without this reset a successful search in one test
    could satisfy a later test that mocks DDGS for a *different* outcome
    under the same query string. Clearing it per-test keeps each test
    hermetic."""
    try:
        from ghost_agent.tools import search as _search
        _search._SEARCH_CACHE.clear()
    except Exception:
        pass
    yield
    try:
        from ghost_agent.tools import search as _search
        _search._SEARCH_CACHE.clear()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def inject_global_stream_adapter(monkeypatch):
    """Injects a `stream_chat_completion` adapter on MagicMock LLM clients so
    tests that only stub `chat_completion` still work when the agent tries
    to stream.

    Real LLM clients are NEVER overwritten — we only replace
    `stream_chat_completion` when the attribute is missing OR is itself a
    `MagicMock` / `AsyncMock`. The wrap is one-shot per test (monkeypatch
    auto-reverts), so a re-entrant guard is unnecessary.
    """
    from ghost_agent.core.agent import GhostAgent
    original_init = GhostAgent.__init__

    def wrapped_init(self, context, *args, **kwargs):
        original_init(self, context, *args, **kwargs)

        async def mock_stream_chat_completion(*a, **kw):
            import json
            try:
                res = await context.llm_client.chat_completion(*a, **kw)
                msg = res.get("choices", [{}])[0].get("message", {})
                delta = dict(msg)
                if "tool_calls" in delta and isinstance(delta["tool_calls"], list):
                    for i, tc in enumerate(delta["tool_calls"]):
                        tc["index"] = i
                chunk = {"choices": [{"delta": delta}]}
                yield f"data: {json.dumps(chunk)}\n".encode('utf-8')
            except Exception as e:
                raise e

        if context and hasattr(context, "llm_client") and context.llm_client is not None:
            if not hasattr(context.llm_client, "stream_chat_completion") or isinstance(context.llm_client.stream_chat_completion, (MagicMock, AsyncMock)):
                context.llm_client.stream_chat_completion = mock_stream_chat_completion

    monkeypatch.setattr(GhostAgent, '__init__', wrapped_init)

@pytest.fixture(autouse=True)
def _isolate_optim_activation_counters():
    """Reset `optim/loader.py`'s three per-PROCESS activation counters
    before every test.

    ⚠ THEY ARE MODULE GLOBALS AND `registry_diagnosis` BRANCHES ON THEM,
    so a value one test file leaves behind selects a different diagnosis
    branch in another. §4DA rounds 14 and 16 each fixed one such test by
    hand — green alone, green under `-n 8 --dist loadfile` (one file per
    worker process), red in a single process behind a neighbour, which is
    how both escaped review. `parallel-suite-order-dependence`: a suite
    whose result depends on file order is a suite bug, and patching the
    victims one at a time leaves the next one armed.

    Reset rather than snapshot-and-restore: nothing in the suite is
    entitled to counts accumulated by an earlier test.
    """
    try:
        from ghost_agent.optim import loader as _L
    except Exception:                                # pragma: no cover
        yield
        return
    for _name in ("_APPLIED_COUNTS", "_FALLBACK_COUNTS", "_REJECTED_COUNTS"):
        _d = getattr(_L, _name, None)
        if isinstance(_d, dict):
            _d.clear()
    yield


# ── Detached job reaper (§4GV, 2026-09-14) ──────────────────────────────────
#
# WHY THIS EXISTS, measured: four `sh -c 'while :; do echo …; sleep 0.2; done'`
# loops were found alive on this machine, reparented to init, the oldest
# SIXTEEN DAYS old, each burning a tenth of a core since. They are sandbox-job
# fixtures: the suite spawns real host processes through a `setsid` shim so
# the job is its own process-group leader, and a test that dies before its
# `_cleanup` — a crash, a timeout, an interrupted run — leaves the group
# orphaned with nothing left that knows it exists. §4GQ taught `_cleanup` to
# sweep EVERY registry row rather than only the running ones; that stops new
# leaks from tests that finish, and can reach nothing that escaped before it.
#
# ⚠ PROVENANCE, NOT PATTERN. The obvious sweep — kill anything whose command
# line looks like a busy loop — is the "guard the thing, not a proxy" trap
# with a process table for a blast radius. This reaps ONLY pids the shim
# itself recorded, and only when the live process still carries the argv that
# was recorded with it: pid reuse is otherwise a licence to kill a stranger.
# ⚠ ONE REGISTRY PER SESSION PROCESS, named by its OWNER's pid (§4GZ).
# A single shared file looked simpler and was a cross-worker kill switch:
# `tests/test_sandbox_job_promotion.py` writes rows for jobs that are STILL
# RUNNING, and under `-n 6 --dist loadfile` that file runs in one worker while
# another worker finishes, reaps every row it can see — killing the first
# worker's live jobs mid-test — and unlinks the file, destroying the rows for
# anything it could not kill. Measured: the registry carries 4 live rows
# within 4 seconds of that file starting.
JOB_REGISTRY = (Path(tempfile.gettempdir())
                / f"ghost-test-detached-jobs-{os.getpid()}.jsonl")
#: Every session's registry, this one included. The start-of-run sweep needs
#: to see the files a CRASHED earlier run left behind, which carry a
#: different owner pid.
JOB_REGISTRY_GLOB = "ghost-test-detached-jobs-*.jsonl"


def _owner_pid(path) -> int:
    """The pid in a registry filename, or 0 when it does not carry one."""
    try:
        return int(str(Path(path).stem).rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return 0


def _owner_is_alive(path) -> bool:
    """Is the session process that owns this registry still running?

    ⚠ The exact question, not a proxy for it. The obvious substitute — "is
    the file older than N minutes" — is wrong in both directions: a live
    worker that has not spawned a job for N minutes looks abandoned, and two
    runs back to back look live. Pid reuse can only make this answer YES for
    a dead owner, which merely DELAYS a sweep; it can never turn a live
    worker's jobs into kill targets. (Row-level argv identity still guards
    every individual kill.)"""
    pid = _owner_pid(path)
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:                  # EPERM: alive, owned by someone else
        return True


def _live_command(pid: int) -> str:
    """The live process's argv as one string, or "" when it is gone."""
    try:
        out = subprocess.run(["ps", "-o", "command=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10)
    except Exception:  # noqa: BLE001
        return ""
    return (out.stdout or "").strip()


def _same_process(recorded_argv, live_cmd: str) -> bool:
    """Is the process now at that pid the one the shim recorded?

    `ps` prints the argv space-joined and unquoted, so compare against the
    recorded argv normalised the same way. Two factors (the pid AND the
    command) is what makes a reuse collision implausible rather than merely
    unlikely."""
    if not live_cmd or not recorded_argv:
        return False
    def _norm(t):
        return " ".join(str(t).replace("'", "").replace('"', "").split())
    return _norm(" ".join(recorded_argv)) == _norm(live_cmd)


def reap_detached_jobs(registry: Path = None) -> int:
    """Kill the process GROUPS this suite's shim recorded and still owns.

    Returns how many groups were signalled. Never raises: a reaper that
    breaks a test run is worse than the leak it cleans up.
    """
    registry = Path(registry or JOB_REGISTRY)
    try:
        rows = [json.loads(line) for line in
                registry.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return 0
    killed = 0
    for row in rows:
        try:
            pid, pgid = int(row["pid"]), int(row["pgid"])
        except (KeyError, TypeError, ValueError):
            continue
        if not _same_process(row.get("argv"), _live_command(pid)):
            continue                       # gone, or someone else's pid now
        try:
            if os.getpgid(pid) == pgid:    # still its own group leader
                os.killpg(pgid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
            killed += 1
        except OSError:
            continue
    try:
        registry.unlink()
    except OSError:
        pass
    return killed


def reap_abandoned_registries() -> int:
    """Reap every registry whose owning session process is gone.

    This is the "inherited stray" half: the four sixteen-day-old loops were
    left by runs that died, and their rows live in files nobody will ever
    open again. A registry whose owner is STILL ALIVE belongs to a sibling
    worker running right now and is never touched — its jobs are that
    worker's to finish with."""
    killed = 0
    try:
        candidates = list(Path(tempfile.gettempdir()).glob(JOB_REGISTRY_GLOB))
    except OSError:
        return 0
    for path in candidates:
        if path == JOB_REGISTRY or _owner_is_alive(path):
            continue
        killed += reap_detached_jobs(path)
    return killed


@pytest.fixture(scope="session", autouse=True)
def _reap_detached_sandbox_jobs():
    """Reap at BOTH ends of the session: at the start because the leak that
    motivated this had already happened (and no run since would have noticed),
    at the end because this run's own crash is the next one.

    ⚠ What makes this safe under `-n 6` is the OWNER GUARD, not the timing.
    Both ends sweep abandoned registries (a dead owner's rows are fair game
    whenever they are noticed — a run that outlives a crashed sibling should
    clean up after it) and this session's own. Neither end ever touches a
    registry whose owning process is still alive: that is a sibling worker
    mid-run, and the single shared file that had no such guard was measured
    killing its live jobs. A §4GZ mutant that moved the abandoned sweep into
    teardown survived the battery for exactly this reason — it was a safe
    variant, not a defect, so it was adopted rather than pinned against."""
    os.environ["GHOST_TEST_JOB_REGISTRY"] = str(JOB_REGISTRY)
    before = reap_abandoned_registries() + reap_detached_jobs(JOB_REGISTRY)
    if before:
        print(f"\n[conftest] reaped {before} detached job group(s) left by an "
              f"earlier run")
    yield
    after = reap_abandoned_registries() + reap_detached_jobs(JOB_REGISTRY)
    if after:
        print(f"\n[conftest] reaped {after} detached job group(s) from this run")


@pytest.fixture(scope="session", autouse=True)
def _no_mock_path_residue():
    """Session safety net: fail loudly if any test splattered a mock-derived
    directory tree into the repo root.

    `Path(MagicMock().memory_dir)` silently yields a real relative path like
    `MagicMock/mock.memory_dir/<id>`; a subsequent `.mkdir()` then creates it
    under the CWD. Production code now rejects mock base dirs (see
    AcquiredSkillManager), but this catches any new offender immediately
    instead of letting junk accumulate unnoticed across runs."""
    repo_root = Path(__file__).resolve().parent.parent
    leaks = ("MagicMock", "Mock")
    for name in leaks:
        shutil.rmtree(repo_root / name, ignore_errors=True)
    yield
    stragglers = [repo_root / name for name in leaks if (repo_root / name).exists()]
    for p in stragglers:
        shutil.rmtree(p, ignore_errors=True)
    assert not stragglers, (
        f"A test created mock-derived path residue: {stragglers}. A bare "
        "MagicMock was used where a real directory path was expected (its "
        "`__fspath__` stringifies to a real relative path). Use tmp_path / "
        "temp_dirs instead."
    )


@pytest.fixture
def temp_dirs():
    base = Path(tempfile.mkdtemp())
    sandbox = base / "sandbox"
    memory = base / "memory"
    sandbox.mkdir()
    memory.mkdir()
    yield {"base": base, "sandbox": sandbox, "memory": memory}
    shutil.rmtree(base)

@pytest.fixture
def mock_context(temp_dirs, mock_llm):
    context = MagicMock()
    context.sandbox_dir = temp_dirs["sandbox"]
    context.memory_dir = temp_dirs["memory"]
    context.llm_client = mock_llm
    context.args = MagicMock()
    context.args.anonymous = True
    context.args.max_context = 32768
    context.args.smart_memory = 0.0 # Prevent comparison error
    context.args.verbose = False
    context.args.temperature = 0.1
    
    # Mock return values as strings to prevent TypeErrors in string manipulation
    context.profile_memory = MagicMock()
    context.profile_memory.get_context_string.return_value = "User Profile Data"
    
    context.scratchpad = MagicMock()
    context.scratchpad.list_all.return_value = "Scratchpad Data"
    
    return context



# --------------------------------------------------------------------------
# Streaming HTTP response mock (2026-07-26: helper_fetch_url_content and the
# darkweb/download fetchers stream the body and stop at a byte cap instead of
# reading resp.text/`.get()` in one shot). A single factory keeps the ~half
# dozen fetch tests consistent with that interface.
# --------------------------------------------------------------------------
def make_streaming_resp(status=200, body="", content_type="text/html",
                        content_length=None, encoding="utf-8"):
    """MagicMock HTTP response usable by ALL fetch paths:
    * curl_cffi AsyncSession: awaited get(stream=True) → resp.aiter_content()
      (async), quit_now.set() + await resp.aclose(). The real object's SYNC
      iter_content() returns unawaited asyncio Queue.get() coroutines — async
      callers must never touch it (that exact miswiring broke every live
      fetch on 2026-07-28 while this mock's sync iter_content kept tests
      green).
    * httpx:  client.stream(...) async-ctx → resp.aiter_bytes() (async)
    The SYNC iter_content is a TRIPWIRE, not a working drain: no async fetch
    path may ever call it — and since §4GM (2026-09-14) there is no sync
    curl_cffi path left to build a response for: the darkweb onion fetch
    moved to AsyncSession because the sync streaming path aborts the process
    inside libcurl. A bytes-returning sync mock here is what kept the suite
    green through the 2026-07-28 breakage.
    """
    from unittest.mock import MagicMock, AsyncMock
    raw = body.encode(encoding) if isinstance(body, str) else body
    headers = {"content-type": content_type}
    if content_length is not None:
        headers["content-length"] = str(content_length)

    resp = MagicMock()
    resp.status_code = status
    resp.headers = headers
    resp.encoding = encoding
    resp.text = body
    resp.iter_content = MagicMock(side_effect=AssertionError(
        "sync iter_content() called on a streaming-response mock — on a real "
        "AsyncSession response this returns unawaited Queue.get() coroutines; "
        "async fetch paths must drain via aiter_content()/aiter_bytes()"))
    resp.close = MagicMock()

    async def _aiter():
        yield raw
    resp.aiter_bytes = MagicMock(side_effect=_aiter)

    async def _aiter_content():
        yield raw
    resp.aiter_content = MagicMock(side_effect=_aiter_content)
    resp.aclose = AsyncMock()
    resp.quit_now = MagicMock()
    return resp


def make_httpx_stream_client(resps):
    """An httpx.AsyncClient() mock whose .stream(...) yields the given resp(s)
    as async context managers, in order. `resps` may be one resp or a list."""
    from unittest.mock import MagicMock, AsyncMock
    if not isinstance(resps, (list, tuple)):
        resps = [resps]
    seq = list(resps)

    def _stream(*_a, **_k):
        resp = seq.pop(0) if len(seq) > 1 else seq[0]
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=resp)
        cm.__aexit__ = AsyncMock(return_value=False)
        return cm

    client = AsyncMock()
    client.stream = MagicMock(side_effect=_stream)
    return client


# (§4KW: a first fix, `_restore_reloaded_modules`, undid `importlib.reload`;
# the battery showed `_StateIsolation` below already restores every global a
# reload rebinds, classes included — removed as redundant. The reload pins in
# tests/test_4kw_announced_work_and_outcome.py hold the general mechanism.)


# ── §4KW: what one test changes, the next test must not inherit ─────────────
# Measured with a per-file leak detector over the full suite (2026-10-02):
# test files left behind env vars (`GHOST_VERIFY_TWO_STAGE=1`, a stale
# `GHOST_HOME`, `GHOST_API_KEY`) and replaced module globals
# (`core.agent.request_id_context = MagicMock()`, `utils.logging._MIRROR_LOGGER`
# bound to a test's tmp file, module singletons, `tools.tasks`
# hooks) for every later file on the same xdist worker — which made results
# depend on how `--dist loadfile` happened to pack the files (the 7
# claim-binding failures were one such case; `test_logging_stream_fixes`
# failed once the same way). Per-file conventions ("pair every set with a
# restore") held until the next file; this restores both, after EVERY test,
# outermost (a hookwrapper around setup+call+teardown):
#   * os.environ — back to what it was before the test's setup;
#   * every loaded `ghost_agent` / `src.ghost_agent` module global that
#     existed before the test and was REBOUND during it.
# Not restored: attributes a test ADDS, mutation inside an object (a dict's
# contents), and state outside these modules.
import sys
import types as _types


def _ghost_module_globals():
    snap = {}
    for name, mod in list(sys.modules.items()):
        if not isinstance(mod, _types.ModuleType):
            continue
        if not (name == "ghost_agent" or name.startswith("ghost_agent.")
                or name == "src.ghost_agent" or name.startswith("src.ghost_agent.")):
            continue
        try:
            snap[name] = (mod, dict(vars(mod)))
        except TypeError:
            continue
    return snap


import collections as _collections

_CONTAINER_TYPES = (dict, list, set, _collections.deque)


def _container_contents(v):
    """Shallow contents, compared by IDENTITY of the members (never `==` on
    test objects: a MagicMock or a numpy array compares strangely)."""
    if isinstance(v, dict):
        return list(v.items())
    return list(v)


def _same_contents(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == 2 == len(y):
            if x[0] is not y[0] and x[0] != y[0]:
                return False
            if x[1] is not y[1]:
                return False
        elif x is not y:
            return False
    return True


def _restore_contents(v, contents):
    if isinstance(v, dict):
        v.clear()
        v.update(contents)
    elif isinstance(v, list):
        v[:] = contents
    else:                                  # set / deque
        v.clear()
        (v.update if isinstance(v, set) else v.extend)(contents)


#: Containers that hold or record LIVE state outside the module — restoring
#: their contents would make the module disagree with the world it tracks:
#:   * search._ddgs_patch_state — a one-time patch applied to the ddgs LIBRARY
#:     (restored → "patch NOT applied" warnings: the library stays patched);
#:   * routes._STORE_INFLIGHT —
#:     references that keep running asyncio tasks alive.
_LIVE_STATE_CONTAINERS = frozenset({
    "tools.search._ddgs_patch_state",
    "core.project_advancer._project_locks",
    "api.routes._STORE_INFLIGHT", "utils.logging._BG_TASKS",
})
#: Module globals (rebinding) that record live outside state: the egress
#: guard's `_INSTALLED` / `_ORIGINALS` — the real socket methods while the
#: guard has PATCHED the socket class (restored → KeyError on connect, and a
#: later install captures the guarded functions as "originals"). `_ORIGINALS`
#: is rebound by install(), never mutated, so the contents list need not name it.
_LIVE_STATE_GLOBALS = frozenset({
    "utils.egress_guard._INSTALLED", "utils.egress_guard._ORIGINALS",
})


def _ghost_containers(mods):
    """id → (container, shallow contents) for every module-level dict / list
    / set / deque of the given module snapshot (§4KW open item: 44 such
    containers carried one file's entries into the next — the search result
    cache, notify rate-limit timestamps, the experiment-registry cache, the
    optim loader's epochs/pins)."""
    out = {}
    # runs twice per test over ~16k globals: the type test first, the name
    # built only for a container (2.0 → 1.2 ms a call, 2026-12-14)
    for _name, (_mod, ns) in mods.items():
        _short = None
        for attr, v in ns.items():
            if not isinstance(v, _CONTAINER_TYPES) or attr.startswith("__"):
                continue
            if _short is None:
                _short = _name.split("ghost_agent.", 1)[-1]
            if f"{_short}.{attr}" in _LIVE_STATE_CONTAINERS:
                continue
            try:
                out[id(v)] = (v, _container_contents(v))
            except Exception:  # noqa: BLE001 — a container that cannot be read is skipped
                continue
    return out


# The baseline a test is restored to. Session/module/class-scoped fixtures
# legitimately set env vars and globals for MANY tests (the detached-job
# registry fixture sets GHOST_TEST_JOB_REGISTRY for the session): what they
# set during setup is folded into the baseline, and what their finalizers
# restore is folded back, so only the TEST's own changes are undone.
_BASELINE = {"env": None, "mods": None, "conts": None}


def _state_now():
    env = dict(os.environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    mods = _ghost_module_globals()
    return env, mods, _ghost_containers(mods)


def _fold_diff(before):
    """Fold into the current test's baseline exactly what changed between
    ``before`` and now — the effect of one wider-scoped fixture's setup or
    teardown — and nothing else."""
    env, mods, conts = _BASELINE["env"], _BASELINE["mods"], _BASELINE["conts"]
    if env is None:
        return
    env_b, mods_b, conts_b = before
    env_a, mods_a, conts_a = _state_now()
    for key, (v, now_contents) in conts_a.items():
        was = conts_b.get(key)
        try:
            changed = was is None or not _same_contents(was[1], now_contents)
        except Exception:  # noqa: BLE001 — a member whose `!=` raises: treat as changed
            changed = True
        if changed:
            conts[key] = (v, now_contents)
    for k in set(env_b) | set(env_a):
        if env_b.get(k, _MISSING) != env_a.get(k, _MISSING):
            if k in env_a:
                env[k] = env_a[k]
            else:
                env.pop(k, None)
    for name, (mod, ns_a) in mods_a.items():
        ns_b = mods_b.get(name, (mod, {}))[1]
        base = mods.get(name)
        if base is None:
            mods[name] = (mod, dict(ns_a))           # a module this fixture imported
            continue
        for attr, val in ns_a.items():
            if ns_b.get(attr, _MISSING) is not val:
                base[1][attr] = val


class _StateIsolation:
    """Registered as a GLOBAL plugin (`pytest_configure` below): a hook
    defined at module level in this conftest is not called for session-
    scoped fixtures — their node is the Session, which sits above tests/ —
    so their setup could not be folded into the baseline."""

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        before = _state_now() if fixturedef.scope != "function" else None
        yield
        if before is not None:
            _fold_diff(before)
            # Finalizers run LIFO: one added NOW runs before the fixture's
            # own teardown, so it records the state the teardown starts from.
            fixturedef.addfinalizer(
                lambda fd=fixturedef: self._pre_fin.__setitem__(id(fd), _state_now()))

    def pytest_fixture_post_finalizer(self, fixturedef, request):
        if fixturedef.scope != "function":
            before = self._pre_fin.pop(id(fixturedef), None)
            if before is not None:
                # Fold ONLY what this teardown changed — not the whole state:
                # it runs inside the LAST test's protocol, and folding
                # everything kept that test's own leaks (review §4KW: every
                # last test of a TestCase class or a module with a wider-
                # scoped fixture — 37 files — leaked again).
                _fold_diff(before)

    def __init__(self):
        self._pre_fin = {}

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        _BASELINE["env"], _BASELINE["mods"], _BASELINE["conts"] = _state_now()
        try:
            yield
        finally:
            env_before, mods_before, conts_before = (
                _BASELINE["env"], _BASELINE["mods"], _BASELINE["conts"])
            _BASELINE["env"] = _BASELINE["mods"] = _BASELINE["conts"] = None
            for k in list(os.environ):
                if k not in env_before and k != "PYTEST_CURRENT_TEST":
                    del os.environ[k]
            for k, v in env_before.items():
                if os.environ.get(k) != v:
                    os.environ[k] = v
            # identity first: almost every global is unchanged, and the
            # name test only matters for one that was rebound (~16k globals
            # per test: 2.2 → 0.5 ms, 2026-12-14)
            for _name, (mod, before) in mods_before.items():
                ns = vars(mod)
                _get = ns.get
                for attr, val in before.items():
                    if _get(attr, _MISSING) is val:
                        continue
                    if attr.startswith("__") or \
                            f"{_name.split('ghost_agent.', 1)[-1]}.{attr}" in _LIVE_STATE_GLOBALS:
                        continue
                    ns[attr] = val
            # contents of module-level containers, restored IN PLACE (other
            # modules hold references to the same object)
            for _key, (v, contents) in conts_before.items():
                try:
                    if not _same_contents(_container_contents(v), contents):
                        _restore_contents(v, contents)
                except Exception:  # noqa: BLE001
                    continue


def pytest_configure(config):
    if not config.pluginmanager.has_plugin("ghost-state-isolation"):
        config.pluginmanager.register(_StateIsolation(), "ghost-state-isolation")


_MISSING = object()


@pytest.fixture(autouse=True)
def _legacy_confirm_tests_say_yes(monkeypatch):
    """§4MB: a preview is confirmed only by the USER's own "yes", recorded by
    `handle_chat` for every real request (`utils.provenance.note_user_message`).
    Tests that drive a confirm WITHOUT `handle_chat` record nothing; for those
    the user is taken to have said "yes". A test that records a message —
    every §4MB pin does — gets exactly that message."""
    from ghost_agent.utils import provenance as _prov
    real = _prov.user_message

    def _user_message(req_id=None):
        rid = _prov._lineage(_prov._rid(req_id))[-1]
        with _prov._LOCK:
            recorded = rid in _prov._USER
        return real(req_id) if recorded else "yes"
    monkeypatch.setattr(_prov, "user_message", _user_message)
    yield
    _prov._reset_for_tests()


@pytest.fixture(autouse=True)
def _legacy_browser_sentinel(monkeypatch):
    """§4PC: live browser calls carry a per-call nonce in the sentinel frame
    (`[BROWSER_OK:<nonce>]`), so a page can never forge the frame. The
    suite's runner FAKES predate that and emit the bare frame; with an empty
    nonce the parser accepts it. Tests of the nonce itself set one explicitly."""
    try:
        import ghost_agent.tools.browser as _B
        monkeypatch.setattr(_B, "_new_nonce", lambda: "")
    except Exception:  # noqa: BLE001 — a test run that never imports the tool
        pass


@pytest.fixture(autouse=True)
def _labs_host_id_memo():
    """§4SX review 11-05: `tools.labs._LAST_HOST_ID` remembers the labs host's id for the `unknown_lab` wording — a
    module global, so one test's host id must not decide another's text."""
    import sys as _sys
    _L = _sys.modules.get("ghost_agent.tools.labs")
    if _L is not None:
        _L._LAST_HOST_ID.clear()
    yield
    _L = _sys.modules.get("ghost_agent.tools.labs")
    if _L is not None:
        _L._LAST_HOST_ID.clear()


# ── xdist scheduling: one group per file, a few files split ─────────────────
# `scripts/run_suite.py` runs `--dist loadgroup`. Every test is marked with
# its FILE as the group, which is exactly `--dist loadfile` (a file's tests on
# one worker: module fixtures and in-file order assumptions keep working),
# except for the files below, whose tests are dealt round-robin into N groups
# so one file stops bounding the wall time. A file belongs here only when its
# tests share no module state: function-scoped fixtures, no module globals
# written by one test and read by another, no order dependence.
#   test_interface_bargein_page.py — ~495 s when green (58 tests at ~8.8 s,
#   real-time fake-mic audio), alone longer than every other worker's share
#   (2026-12-14). Each test has its own backend on port 0 and its own
#   Chromium (the mic WAV is a launch flag); module level holds constants.
#   test_4xn_character.py — ~260 s alone, CPU in selfhood/character.py (each
#   simulated close re-reads every day so far). Every test builds its own home
#   under tmp_path; the autouse `_fresh` clears `character._MEMO`; module-level
#   names are read-only tables; its patches go through monkeypatch.
_SPLIT_FILES = {"test_interface_bargein_page.py": 10, "test_4xn_character.py": 4}


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # Longest file first, when the runner names its per-file times
    # (GHOST_SUITE_ORDER = .suite_file_times.json). The runner passes `tests/`
    # rather than the 1,400 file names: each named file made pytest build the
    # `tests` directory node again, 2M nodes, ~55 s per worker before the
    # first test (2026-12-14). The sort is stable: a file's own order holds.
    order = os.environ.get("GHOST_SUITE_ORDER")
    if order:
        try:
            with open(order) as fh:
                times = json.load(fh)
        except (OSError, ValueError):
            times = None
        if isinstance(times, dict):
            items.sort(key=lambda it: -times.get(it.nodeid.split("::", 1)[0], float("inf")))
    # on an xdist worker `dist` reads "no"; xdist leaves `loadgroup` set
    if not (getattr(config.option, "loadgroup", False)
            or getattr(config.option, "dist", "no") == "loadgroup"):
        return
    dealt = {}
    for item in items:
        if any(True for _ in item.iter_markers("xdist_group")):
            continue
        name = item.path.name
        rel = item.nodeid.split("::", 1)[0]
        n = _SPLIT_FILES.get(name)
        if n:
            i = dealt.get(name, 0)
            dealt[name] = i + 1
            group = f"{rel}#{i % n}"
        else:
            group = rel
        item.add_marker(pytest.mark.xdist_group(group))


# ── page tests: the scene runs, its pixels are not painted (2026-12-28) ────
# Headless Chromium paints WebGL on the CPU: ONE page kept ~11 cores busy (190 CPU seconds for a 17 s test), so page tests
# slowed every worker of the suite. The scene's own code, shaders and clock still run; only the draw calls do nothing. A
# test that looks at the picture itself says so: @pytest.mark.painted.
_NO_PAINT = """for (const C of [self.WebGLRenderingContext, self.WebGL2RenderingContext]) if (C)
  for (const n of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced', 'drawRangeElements'])
    if (C.prototype[n]) C.prototype[n] = function () {};"""
_paint = {"on": False}


def _skip_painting():
    api = sys.modules.get("playwright.sync_api")
    if api is None or getattr(api.Browser, "_ghost_no_paint", False):
        return
    for name in ("new_context", "new_page"):
        def wrap(real):
            @functools.wraps(real)
            def opened(self, *a, **k):
                out = real(self, *a, **k)
                if not _paint["on"]:
                    out.add_init_script(_NO_PAINT)
                return out
            return opened
        setattr(api.Browser, name, wrap(getattr(api.Browser, name)))
    api.Browser._ghost_no_paint = True


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _paint["on"] = item.get_closest_marker("painted") is not None
    _skip_painting()


@pytest.fixture(autouse=True)
def _model_server_not_down():
    """§5AZ: autopilot's "the model server does not answer" is the process's — one test's outage is not the next one's."""
    import sys
    m = sys.modules.get("ghost_agent.core.project_advancer")
    if m is not None:
        m._SERVER_DOWN["until"] = 0.0
    yield
