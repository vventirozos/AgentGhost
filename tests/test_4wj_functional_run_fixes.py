"""§4WJ (2026-12-05), from the live functional run of unusual requests:

(1) a document a TEST request (probe, bench, replay) adds to the knowledge
    base is temporary — only the user's own conversation may delete from the
    store, so a probe's ingest stayed in the owner's library for good;
(2) a probe keeps its OWN memory of sites that refused it — its strikes were
    dropped (so they never ban a host for the owner), and a probe told
    nothing dialled one refusing site for 15 minutes.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from ghost_agent.memory import temp_documents as TD
from ghost_agent.tools import host_memo as H
from ghost_agent.tools import memory as M
from ghost_agent.utils.logging import request_id_context, request_origin_context, ORIGIN_PROBE


class Store:
    """A knowledge base over a tmp dir: the calls a text ingest and the registry use."""
    def __init__(self, tmp: Path, docs=()):
        self.outlines_file = tmp / "document_outlines.json"
        self.library = list(docs)
        self.deleted = []

    def get_library(self):
        return list(self.library)

    def get_document_outline(self, f):
        return {}

    def ingest_document(self, filename, chunks):
        return True, "ok"

    def _update_library_index(self, filename, op):
        if op == "add" and filename not in self.library:
            self.library.append(filename)

    def delete_document_by_name(self, f):
        self.deleted.append(f)
        self.library.remove(f)
        return True, "Deleted"


class _As:
    """Run the body as request `rid` (and, optionally, with the probe origin header)."""
    def __init__(self, rid, origin=None):
        self.rid, self.origin = rid, origin

    def __enter__(self):
        self.t1 = request_id_context.set(self.rid)
        self.t2 = request_origin_context.set(self.origin) if self.origin else None

    def __exit__(self, *a):
        if self.t2 is not None:
            request_origin_context.reset(self.t2)
        request_id_context.reset(self.t1)


def _doc(tmp_path, name="manual.md"):
    (tmp_path / name).write_text("# Pump manual\n\nThe pump must be primed for 43 seconds before the valve opens.\n" * 3)
    return name


async def _ingest(tmp_path, ms, name):
    return str(await M.tool_knowledge_base(action="ingest_document", filename=name, sandbox_dir=tmp_path,
                                           memory_system=ms))


# ── (1) a test request's document is temporary ─────────────────────────────

@pytest.mark.parametrize("rid,origin,temporary", [
    ("probe-4wj-a", None, True),
    ("a1b2c3d4", ORIGIN_PROBE, True),            # the header alone makes it a probe
    ("bench-4wj-a", None, True),
    ("replay-4wj-a", None, True),
    ("a1b2c3d4", None, False),                   # the owner's own request
    ("sched-4wj-a", None, False),                # the owner's scheduled task
    ("job-4wj-a", None, False),
])
async def test_only_a_test_requests_document_is_temporary(tmp_path, rid, origin, temporary):
    ms = Store(tmp_path, ["owners.pdf"])
    name = _doc(tmp_path)
    before = time.time()
    with _As(rid, origin):
        out = await _ingest(tmp_path, ms, name)
    assert name in ms.library and "SUCCESS" in out
    entry = TD.get(ms, name)
    if temporary:
        assert entry and before + 86400 * M.TEST_DOC_DAYS - 5 <= entry["expires_at"] <= time.time() + 86400 * M.TEST_DOC_DAYS + 5
        assert f"Temporary: '{name}' was added by a test request" in out
    else:
        assert entry is None and "Temporary" not in out
    assert TD.get(ms, "owners.pdf") is None      # a document that was there is never touched


async def test_the_sweep_removes_it_after_a_day_and_not_before(tmp_path):
    ms = Store(tmp_path, ["owners.pdf"])
    name = _doc(tmp_path)
    with _As("probe-4wj-b"):
        await _ingest(tmp_path, ms, name)
    exp = TD.get(ms, name)["expires_at"]
    assert TD.sweep(ms, now=exp - 60)["removed"] == [] and name in ms.library
    assert TD.sweep(ms, now=exp + 60)["removed"] == [name]
    assert ms.library == ["owners.pdf"]


async def test_a_document_already_in_the_library_is_not_made_temporary(tmp_path):
    name = _doc(tmp_path)
    ms = Store(tmp_path, [name])                 # the owner ingested it earlier
    with _As("probe-4wj-c"):
        out = await _ingest(tmp_path, ms, name)
    assert out.startswith("Skipped") and TD.get(ms, name) is None and "Temporary" not in out


async def test_a_failed_ingest_marks_nothing(tmp_path):
    ms = Store(tmp_path)
    ms.ingest_document = lambda f, c: (False, "embedding down")
    name = _doc(tmp_path)
    with _As("probe-4wj-d"):
        out = await _ingest(tmp_path, ms, name)
    assert "Embedding Error" in out and TD._load(ms) == {} and "Temporary" not in out


async def test_a_document_another_request_added_meanwhile_is_not_taken(tmp_path, monkeypatch):
    """The mark is for what THIS call ingested: a name the library gained during
    the call but the call's result does not name belongs to someone else."""
    ms = Store(tmp_path)

    async def gain(filename, sandbox_dir, memory_system, **kw):
        memory_system.library += ["owners-new.pdf", "mine.md"]
        return "SUCCESS: Ingested 'mine.md'."
    monkeypatch.setattr(M, "tool_gain_knowledge", gain)
    with _As("probe-4wj-e"):
        out = str(await M.tool_knowledge_base(action="ingest_document", filename="mine.md", sandbox_dir=tmp_path,
                                              memory_system=ms))
    assert TD.is_temporary(ms, "mine.md") and TD.get(ms, "owners-new.pdf") is None
    assert "owners-new.pdf" not in out


def test_a_kept_document_stays_kept(tmp_path):
    ms = Store(tmp_path, ["kept.md"])
    TD.keep(ms, "kept.md")
    with _As("probe-4wj-f"):
        assert M._test_ingest_retention(ms, set(), "SUCCESS: Ingested 'kept.md'.") == ""
    assert TD.get(ms, "kept.md").get("kept_at") and not TD.is_temporary(ms, "kept.md")


def test_an_unreadable_library_marks_nothing(tmp_path):
    ms = Store(tmp_path, ["x.md"])
    with _As("probe-4wj-g"):
        assert M._test_ingest_retention(ms, None, "SUCCESS: Ingested 'x.md'.") == ""     # unread before the call
        ms.get_library = lambda: (_ for _ in ()).throw(OSError("catalogue unreadable"))
        assert M._test_ingest_retention(ms, set(), "SUCCESS: Ingested 'x.md'.") == ""    # unread after it
    assert TD._load(ms) == {}


@pytest.mark.parametrize("result", [
    "Skipped: 'x.md' is already in KB. If the file has CHANGED since, forget it first.",
    "Embedding Error: ingest failed for 'x.md' — nothing was kept; a retry ingests it from scratch.",
    "Ingest Error: 'x.md' could not be read",
    "Error: File 'x.md' not found.",
])
def test_a_skip_or_a_failure_never_marks_even_when_the_library_read_empty_before(tmp_path, result):
    """r1: the real store's `get_library` answers [] on a read error, so "what
    the library gained" can hold the owner's own document; only a SUCCESS marks."""
    ms = Store(tmp_path, ["x.md"])
    with _As("probe-4wj-g2"):
        assert M._test_ingest_retention(ms, set(), result) == ""
    assert TD._load(ms) == {}


@pytest.mark.parametrize("head", [
    "SUCCESS: Ingested 'x.md'.",
    "SUCCESS (PARTIAL): Ingested the first 5 MB of 'x.md' — the rest was not read.",
    "SUCCESS: Ingested 'x.md' — 3 pages, 2 sections, 9 chunks. Ask questions with knowledge_base(action='query', filename='x.md', question='...').",
])
def test_every_success_head_marks(tmp_path, head):
    ms = Store(tmp_path, ["x.md"])
    with _As("probe-4wj-g3"):
        assert "Temporary: 'x.md'" in M._test_ingest_retention(ms, set(), head)
    assert TD.get(ms, "x.md")["reason"] == M.TEST_DOC_REASON


def test_the_real_audio_success_message_names_the_document():
    from types import SimpleNamespace as NS
    stats = NS(duration_s=12.0, windows=1, chunks=2, skipped_windows=0, truncated_windows=0, language="en")
    msg = M._audio_success_message("talks/clip.wav", stats, [(0.0, 5.0, "the box is turquoise")], [])
    assert "'talks/clip.wav'" in msg and msg.startswith("SUCCESS")


def test_a_video_transcript_keeps_its_own_seven_days_and_gets_one_note(tmp_path):
    """r1: the YouTube route marks its transcript itself (7 days); the test mark
    must not shorten it or add a second, contradicting note."""
    yt = "yt-abc.captions.en"
    ms = Store(tmp_path, [yt])
    exp = TD.mark(ms, yt, reason="video transcript", now=time.time(), days=7)
    with _As("probe-4wj-g4"):
        assert M._test_ingest_retention(ms, set(), f"SUCCESS: Ingested '{yt}'.\nTemporary: '{yt}' is kept only until …") == ""
    assert TD.get(ms, yt)["expires_at"] == exp and TD.get(ms, yt)["reason"] == "video transcript"


@pytest.mark.parametrize("owner_rid", ["a1b2c3d4", "job-4wj-o"])
async def test_the_owners_ingest_of_the_same_name_takes_the_document_over(tmp_path, owner_rid):
    """r1 MAJOR: a probe ingested manual.md (1 day); the owner then ingested the
    same name, read "Skipped: already in KB", and the sweep removed the
    document the owner relied on."""
    ms = Store(tmp_path)
    name = _doc(tmp_path)
    with _As("probe-4wj-i"):
        await _ingest(tmp_path, ms, name)
    exp = TD.get(ms, name)["expires_at"]
    with _As(owner_rid):
        out = await _ingest(tmp_path, ms, name)
    assert out.startswith("Skipped") and f"'{name}' had been added by a test request" in out and "it stays now" in out
    assert TD.get(ms, name) is None
    assert TD.sweep(ms, now=exp + 60)["removed"] == [] and name in ms.library


@pytest.mark.parametrize("rid", ["probe-4wj-k", "bench-4wj-k", "sub-ptask-9", "sub-job-7", "sim-1", "sched-4wj-k"])
async def test_no_other_kind_of_request_takes_it_over_or_renews_it(tmp_path, rid):
    """r2: a probe's own sub-turn (sub-…) dropped the record and made the test's document permanent."""
    ms = Store(tmp_path)
    name = _doc(tmp_path)
    with _As("probe-4wj-j"):
        await _ingest(tmp_path, ms, name)
    exp = TD.get(ms, name)["expires_at"]
    with _As(rid):
        out = await _ingest(tmp_path, ms, name)
    assert "Note:" not in out and "Temporary" not in out and TD.get(ms, name)["expires_at"] == exp


async def test_the_owners_ingest_leaves_other_temporary_documents_alone(tmp_path):
    """Only a record a TEST left is dropped: a video transcript's stays."""
    name = _doc(tmp_path)
    ms = Store(tmp_path, [name])
    exp = TD.mark(ms, name, reason="video transcript", days=7)
    with _As("a1b2c3d4"):
        out = await _ingest(tmp_path, ms, name)
    assert "Note:" not in out and TD.get(ms, name)["expires_at"] == exp


def test_a_read_only_replay_store_writes_no_registry(tmp_path):
    from ghost_agent.memory.readonly import ReadOnlyVectorMemory
    ms = ReadOnlyVectorMemory.__new__(ReadOnlyVectorMemory)
    ms.outlines_file = tmp_path / "document_outlines.json"
    ms.get_library = lambda: ["x.md"]
    with _As("replay-4wj-h"):
        assert M._test_ingest_retention(ms, set(), "SUCCESS: Ingested 'x.md'.") == ""
    assert not (tmp_path / TD.REGISTRY_FILENAME).exists()


# ── (2) a probe's own memory of refusing sites ─────────────────────────────

BLOCK = "blocked: HTTP 429 — access refused"


@pytest.fixture(autouse=True)
def _clean_memo():
    H._HOST_FAILS.clear()
    H._PROBE_HOST_FAILS.clear()
    yield
    H._HOST_FAILS.clear()
    H._PROBE_HOST_FAILS.clear()


@pytest.mark.parametrize("rid,origin", [("probe-4wj-1", None), ("0a1b2c3d", ORIGIN_PROBE)])
def test_a_probe_is_told_about_the_site_that_refused_it_and_nobody_else_is(rid, origin):
    with _As(rid, origin):
        assert H._dead_host_notice("https://walled.example/b") is None
        H._mark_host_failed("https://walled.example/a", BLOCK)
        note = H._dead_host_notice("https://walled.example/b")
        assert note and "walled.example failed 1 times" in note and "DIFFERENT source" in note
        assert "\x00" not in note and rid not in note
        assert H._dead_host_notice("https://other.example/") is None
    with _As("a1b2c3d4"):                                             # the owner
        assert H._dead_host_notice("https://walled.example/b") is None
    with _As("probe-4wj-2"):                                          # another probe
        assert H._dead_host_notice("https://walled.example/b") is None
    assert not H._HOST_FAILS                                          # the owner's memo got nothing at all


def test_a_probe_still_sees_what_the_owner_learned():
    with _As("a1b2c3d4"):
        H._mark_host_failed("https://walled.example/a", BLOCK)
    with _As("probe-4wj-3"):
        assert H._dead_host_notice("https://walled.example/b")


def test_a_probes_timeouts_need_two_strikes_like_the_owners():
    with _As("probe-4wj-4"):
        H._mark_host_failed("https://slow.example/a", "Page.goto: Timeout 30000ms exceeded")
        assert H._dead_host_notice("https://slow.example/b") is None
        H._mark_host_failed("https://slow.example/a", "Page.goto: Timeout 30000ms exceeded")
        assert "slow.example failed 2 times" in H._dead_host_notice("https://slow.example/b")
    with _As("a1b2c3d4"):
        assert H._dead_host_notice("https://slow.example/b") is None


def test_a_clean_load_clears_the_probes_own_record():
    with _As("probe-4wj-5"):
        H._mark_host_failed("https://walled.example/a", BLOCK)
        H._mark_host_ok("https://walled.example/a")
        assert H._dead_host_notice("https://walled.example/b") is None
    assert not H._HOST_FAILS and not H._PROBE_HOST_FAILS


def test_anyones_clean_load_clears_every_probes_record_of_that_site():
    with _As("probe-4wj-5a"):
        H._mark_host_failed("https://walled.example/a", BLOCK)
        H._mark_host_failed("https://other.example/a", BLOCK)
    with _As("a1b2c3d4"):
        H._mark_host_ok("https://walled.example/x")
    with _As("probe-4wj-5a"):
        assert H._dead_host_notice("https://walled.example/b") is None
        assert H._dead_host_notice("https://other.example/b")          # another site's record stays


def test_probe_records_never_push_an_owners_record_out():
    """r1: probe keys shared the owner's 512 slots — 520 probe strikes after
    one owner ban and the owner dialled the banned site again."""
    with _As("a1b2c3d4"):
        H._mark_host_failed("https://walled.example/a", BLOCK)
    for i in range(H._PROBE_FAILS_CAP + 600):
        with _As(f"probe-4wj-cap{i}"):
            H._mark_host_failed(f"https://h{i}.example/", BLOCK)
    assert len(H._PROBE_HOST_FAILS) <= H._PROBE_FAILS_CAP and list(H._HOST_FAILS) == ["walled.example"]
    with _As("a1b2c3d4"):
        assert H._dead_host_notice("https://walled.example/b")
    with _As(f"probe-4wj-cap{H._PROBE_FAILS_CAP + 599}"):               # the newest probe record survived the cap
        assert H._dead_host_notice(f"https://h{H._PROBE_FAILS_CAP + 599}.example/x")


def test_a_probes_record_is_short_lived_because_a_probe_id_can_come_back(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(H.time, "monotonic", lambda: clock[0])
    with _As("probe-adv-p1"):
        H._mark_host_failed("https://walled.example/a", BLOCK)
        clock[0] += H._PROBE_FAIL_TTL - 1
        assert H._dead_host_notice("https://walled.example/b")
        clock[0] += 2
        assert H._dead_host_notice("https://walled.example/b") is None
    with _As("a1b2c3d4"):                                              # the owner's keeps its six hours
        H._mark_host_failed("https://walled.example/a", BLOCK)
        clock[0] += H._PROBE_FAIL_TTL + 60
        assert H._dead_host_notice("https://walled.example/b")


def test_a_probes_socks_strikes_follow_the_owners_rule():
    """Two SOCKS failures with no clean load between them could be Tor, not the host."""
    socks = "Page.goto: net::ERR_SOCKS_CONNECTION_FAILED at https://gone.example/"
    with _As("probe-4wj-s"):
        H._mark_host_failed("https://gone.example/", socks)
        H._mark_host_failed("https://gone.example/", socks)
        assert H._dead_host_notice("https://gone.example/x") is None
        H._mark_host_ok("https://fine.example/")                       # Tor works
        H._mark_host_failed("https://gone.example/", socks)
        assert H._dead_host_notice("https://gone.example/x")


async def test_the_browser_tool_stops_a_probes_second_fetch_of_a_refusing_site(tmp_path):
    """The live case (probe-0c5f0023): five fetches of one site answering 429.
    Through the real tool: the second call is answered from the memo, the
    sandbox is not asked again, and an owner's call still goes out."""
    from tests.test_4ln_browser import _stub
    from ghost_agent.tools import browser as B
    page = {"status": 429, "url": "https://walled.example/forms/post", "title": "Too Many Requests",
            "text": "429 Too Many Requests", "length": 21}
    stub = _stub(page)
    with _As("probe-4wj-b1"):
        first = str(await B.tool_browser(sandbox_dir=tmp_path, sandbox_manager=stub, operation="navigate",
                                         url="https://walled.example/forms/post"))
        n = len(stub.cmds)
        second = str(await B.tool_browser(sandbox_dir=tmp_path, sandbox_manager=stub, operation="navigate",
                                          url="https://walled.example/other"))
    assert "BLOCKED (HTTP 429" in first and n >= 1
    assert len(stub.cmds) == n and "walled.example failed 1 times" in second and "DIFFERENT source" in second
    with _As("a1b2c3d4"):
        await B.tool_browser(sandbox_dir=tmp_path, sandbox_manager=stub, operation="navigate",
                             url="https://walled.example/other")
    assert len(stub.cmds) > n


@pytest.mark.parametrize("url", ["https://a\x00b.example/x", "https://a b.example/"])
def test_a_host_with_a_control_character_is_no_host(url):
    """r2: a NUL in the host sent an owner's record into the probe map, where request "a" read it as b.example's."""
    with _As("a1b2c3d4"):
        H._mark_host_failed(url, BLOCK)
    assert not H._HOST_FAILS and not H._PROBE_HOST_FAILS


def test_the_switch_still_turns_the_memo_off_for_a_probe(monkeypatch):
    monkeypatch.setenv("GHOST_DEAD_HOST_MEMO", "0")
    with _As("probe-4wj-6"):
        H._mark_host_failed("https://walled.example/a", BLOCK)
        assert not H._HOST_FAILS and H._dead_host_notice("https://walled.example/b") is None


def test_a_page_level_failure_is_no_strike_for_a_probe_either():
    with _As("probe-4wj-7"):
        H._mark_host_failed("https://walled.example/a", "blocked: HTTP 404 — not found")
        assert not H._HOST_FAILS


# ── battery round 1 survivors ──────────────────────────────────────────────

def test_a_document_that_was_there_is_not_marked_even_by_a_success_that_names_it(tmp_path):
    """FAILS IF only the registry is asked: a route that re-ingests in place (a
    success naming a document the library already held) would mark the owner's document."""
    ms = Store(tmp_path, ["x.md"])
    with _As("probe-4wj-s1"):
        assert M._test_ingest_retention(ms, {"x.md"}, "SUCCESS: Ingested 'x.md'.") == ""
    assert TD._load(ms) == {}


def test_no_note_says_temporary_when_the_mark_was_not_recorded(tmp_path, monkeypatch, caplog):
    """A registry that could not be saved (`mark` → None): the document is NOT
    temporary, the result must not tell the model it is, and the unmarked one
    does not cost the next document its note (or a second warning in the log)."""
    ms = Store(tmp_path, ["a.md", "b.md"])
    real = TD.mark
    monkeypatch.setattr(TD, "mark", lambda m, name, **k: None if name == "a.md" else real(m, name, **k))
    with _As("probe-4wj-s2"), caplog.at_level("WARNING", logger="GhostAgent"):
        out = M._test_ingest_retention(ms, set(), "SUCCESS: Ingested 'a.md' and 'b.md'.")
    assert "'a.md'" not in out and "Temporary: 'b.md'" in out
    assert "retention not recorded" not in caplog.text
