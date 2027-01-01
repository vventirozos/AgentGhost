"""§5BH — dead loops in the short reports, what is not configured is not claimed, limits of growing files, the
experiment gate and the cut-off label."""
import asyncio
import json
import os
import time
from types import SimpleNamespace

import pytest

from ghost_agent.core import autonomous_activity as AA
from ghost_agent.core import episode_facts as EF
from ghost_agent.core import experiment_gate as G
from ghost_agent.core import learning_health as LH
from ghost_agent.core import prune_overrides as PO
from ghost_agent.core import self_knowledge as SK
from ghost_agent.tools import introspect as I
from ghost_agent.utils.json_store import sweep_corrupt_copies


# ── a dead loop is in the short reports ──

def _home(tmp_path, hours_silent):
    system = tmp_path / "system"
    (system / "memory").mkdir(parents=True)
    now = time.time()
    rows = [{"ts": now - 3600, "phase": "scheduled_task", "summary": "weather sent", "severity": "info", "meta": {}},
            {"ts": now - hours_silent * 3600, "phase": "maintenance", "summary": "snapshot taken", "severity": "info",
             "meta": {}}]
    (system / "autonomous_activity.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    AA.record_attempt(system / "autonomous_activity.jsonl", "maintenance", AA.ATTEMPT_FAILED)
    I._LEARNING_CACHE.clear()
    return SimpleNamespace(memory_dir=system / "memory", args=None)


@pytest.mark.parametrize("hours,dead", [(30, True), (1, False)])
def test_a_dead_loop_leads_the_overview_and_stands_in_the_brief(tmp_path, monkeypatch, hours, dead):
    """Fails where maintenance (with the daily backup) had been silent for 30 hours and "how are things" said that
    there was no warning; a healthy loop must not be reported."""
    ctx = _home(tmp_path, hours)
    out = asyncio.run(I._overview_learning(ctx))
    said = [ln for ln in out.split("\n") if "silent" in ln and "maintenance" in ln]
    assert bool(said) is dead
    if dead:
        assert out.split("\n")[1] == said[0]                     # before every other warning
    brief, _k, _t = I._brief_view(I._learning_report_cached(ctx.memory_dir, None)[0])
    assert ("silent for" in brief and "maintenance" in brief.split("silent for")[1].split("\n")[0]) is dead if dead \
        else "PERIODIC loop(s) silent" not in brief


def test_a_dead_loop_comes_before_the_other_warnings(tmp_path, monkeypatch):
    """Fails where the overview keeps the first few warnings in the order of the report and the dead loop is cut off."""
    report = "\n".join([f"⚠ small thing {i}" for i in range(20)] + ["  ⚠⚠ 1 PERIODIC loop(s) silent for 24h: maintenance"])
    monkeypatch.setattr(I, "_learning_report_cached", lambda *a, **k: (report, 0))
    out = asyncio.run(I._overview_learning(SimpleNamespace(memory_dir=tmp_path, args=None))).split("\n")
    assert "maintenance" in out[1] and "small thing 0" in out[2]


# ── what is not configured ──

def _settings(monkeypatch, tmp_path, labs, portfolio, images, speech, tone):
    key = tmp_path / "key"
    key.write_text("k" * 40)
    key.chmod(0o600)
    from ghost_agent.tools import portfolio as P
    monkeypatch.setattr(P, "portfolio_configured", lambda: portfolio)
    monkeypatch.setenv("GHOST_STT_URL", "http://127.0.0.1:1" if speech else "")
    monkeypatch.delenv("GHOST_AUDIO_NODE_URL", raising=False)
    return SimpleNamespace(memory_dir=tmp_path, llm_client=SimpleNamespace(
        upstream_url="http://127.0.0.1:6", worker_clients=[{"url": "http://127.0.0.1:2"}] if tone else []), args=SimpleNamespace(
        labs_host="127.0.0.1:3" if labs else "", labs_key_file=str(key),
        image_gen_nodes="http://127.0.0.1:4|m" if images else None))


def test_what_a_host_has_no_setting_for_is_said(tmp_path, monkeypatch):
    """Fails where a second installation described labs and small computers its owner does not have."""
    none = SK.not_configured_here(_settings(monkeypatch, tmp_path, 0, 0, 0, 0, 0))
    assert none.startswith("NOT CONFIGURED") and all(
        x in none for x in ("lab machines", "drawing pictures", "speech to text", "portfolio", "tone reading"))
    one = SK.not_configured_here(_settings(monkeypatch, tmp_path, 0, 1, 1, 1, 1))
    assert "lab machines" in one and "pictures" not in one.split(". The text")[0]


def test_the_older_name_of_the_speech_setting_counts(tmp_path, monkeypatch):
    """Fails where a host that sets only GHOST_AUDIO_NODE_URL is told that it has no speech to text."""
    ctx = _settings(monkeypatch, tmp_path, 1, 1, 1, 0, 1)
    assert "speech to text" in SK.not_configured_here(ctx)
    monkeypatch.setenv("GHOST_AUDIO_NODE_URL", "http://127.0.0.1:5")
    assert SK.not_configured_here(ctx) == ""


def test_one_missing_service_denies_nothing_else(tmp_path, monkeypatch):
    """Fails where a host without the portfolio was told that none of the computers in its manual exist."""
    line = SK.not_configured_here(_settings(monkeypatch, tmp_path, 1, 0, 1, 1, 1))
    assert "portfolio" in line and "lab machines" not in line and "Everything else in it stands" in line


def test_a_host_with_everything_hears_nothing(tmp_path, monkeypatch):
    """Fails where the installation the pages were written on was told that its own computers are not there."""
    assert SK.not_configured_here(_settings(monkeypatch, tmp_path, 1, 1, 1, 1, 1)) == ""
    assert SK.not_configured_here(SimpleNamespace()) == ""


@pytest.mark.parametrize("section", ["", "labs"])
def test_the_manual_says_it_before_its_pages(tmp_path, monkeypatch, section):
    """Fails where the line exists and the manual the model reads does not carry it."""
    ctx = _settings(monkeypatch, tmp_path, 0, 1, 1, 1, 1)
    monkeypatch.setattr(SK, "system_dir_from_memory_dir", lambda d: tmp_path)
    monkeypatch.setattr(SK, "manual_overview", lambda d, **k: "My manual (v1).\nLabs on fox.")
    monkeypatch.setattr(SK, "manual_section", lambda d, s: "My manual (v1).\nLabs on fox.")

    async def unknown(_c):
        return ""
    monkeypatch.setattr(I, "running_model", unknown)
    lines = str(asyncio.run(I._render_self_knowledge("manual", ctx, section=section))).split("\n")
    assert lines[0] == "My manual (v1)." and "lab machines" in lines[1] and lines[2] == "Labs on fox."
    from ghost_agent.core import project_advancer as PA
    assert "NOT CONFIGURED" in PA._self_manual_for_prompt(ctx)


# ── limits ──

def test_the_ledger_is_cut_from_the_front_and_nobody_loses_a_notice(tmp_path):
    """Fails where the ledger grew for ever, or was cut and the clients' positions pointed past its end (their
    waiting notices were then never delivered)."""
    log = AA.ActivityLog(tmp_path / "autonomous_activity.jsonl")
    for i in range(200):
        log.record("job", f"job {i} done " + "x" * 80, severity="notify")
        if i == 189:
            digest = log.current_offset()
        if i == 9:
            slow = log.current_offset()
    AA.save_offset(tmp_path / "activity_digest.json", digest)
    AA.save_consumer_offset(tmp_path / "notify_consumers.json", "web", digest)
    AA.save_consumer_offset(tmp_path / "notify_consumers.json", "slow", slow)
    size = log.current_offset()
    files = [tmp_path / n for n in ("activity_digest.json", "activity_digest.json.bak", "notify_consumers.json",
                                    "notify_consumers.json.bak")]
    assert AA.trim_ledger(log.path, *files, max_bytes=size) == 0 and log.current_offset() == size
    cut = AA.trim_ledger(log.path, *files, max_bytes=size - 1, keep_bytes=size // 2)
    assert 0 < cut and log.current_offset() == size - cut <= size // 2
    for pos in (AA.load_offset(files[0]), AA.load_consumer_offset(files[2], "web"), json.loads(files[3].read_text())["web"]):
        assert [r.summary.split(" done")[0] for r in log.read_since(pos)[0]] == [f"job {i}" for i in range(190, 200)]
    first = log.read_since(AA.load_consumer_offset(files[2], "slow"))[0][0]
    assert AA.load_consumer_offset(files[2], "slow") == 0 and first.summary.startswith("job ")


def test_only_old_copies_of_the_same_damaged_store_are_deleted(tmp_path):
    """Fails where a store that breaks at every start fills the disk with copies, or where the newest copy, another
    store's copy or a file of the owner is deleted."""
    names = [f"skills_registry.json.corrupt-2026122{i}T101010000000-77" for i in range(8)]
    other = ["user_profile.corrupt-1790000000.json", "state.json.corrupt-1790000000", "notes.corrupt-draft.txt"]
    for k, n in enumerate(names + other):
        (tmp_path / n).write_text(n)
        os.utime(tmp_path / n, (1_790_000_000 + k, 1_790_000_000 + k))
    assert sweep_corrupt_copies(tmp_path) == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(names[3:] + other)


# ── the experiment gate, the cut-off label, the backup ──

@pytest.mark.parametrize("body,refused", [
    ("# Episode 4\nGuests compare Claude and GPT.\n\n## Transcript\nElena: hello\n", False),
    ("# Notes\nHow Claude did.\n\nModel response: 42\n", True),
    ("# Notes\n\n## Transcript\nThe prompt went to Claude, it said 42.\n", True)])
def test_podcast_notes_are_no_model_experiment(tmp_path, monkeypatch, body, refused):
    """Fails where notes on a podcast about language models could not be handed in."""
    from ghost_agent.memory.projects import ProjectStore
    (tmp_path / "box").mkdir()
    store = ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "box")
    pid = store.create_project("Podcast archive", goal="Podcast archive on technology")
    pid = pid if isinstance(pid, str) else pid["id"]
    from pathlib import Path
    note = Path(store.ensure_workspace(pid)) / "notes" / "ep4.md"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(body)
    why, _moved = G.unrun_experiment_check(store, pid, "Write up episode 4 into notes/ep4.md", files=["notes/ep4.md"],
                                           result_text="wrote notes/ep4.md")
    assert bool(why) is refused


@pytest.mark.parametrize("reply,cut", [
    ("The marker reads \"[⚠ RESPONSE TRUNCATED\" and means that the stream broke.", False),
    ("Half an answer\n\n[⚠ RESPONSE TRUNCATED — upstream aborted the stream mid-answer]", True),
    ("Half an answer\n\n[⚠ RESPONSE TRUNCATED — cancelled by the user mid-answer]\n", True)])
def test_a_reply_that_explains_the_marker_was_not_cut(reply, cut):
    """Fails where an answer about the marker was remembered as an answer that broke off."""
    assert bool(EF.episode_hard_end(SimpleNamespace(), "", reply)) is cut


def test_no_record_can_switch_off_the_job_that_makes_the_backup():
    """Fails where an entry for "dream" in pruned.json silently ended the daily backup."""
    args = SimpleNamespace(no_dream=False, enable_metacog=True)
    assert PO.apply_arg_prunes(args, {"dream": {}, "metacog": {}}) == ["metacog"]
    assert args.no_dream is False
