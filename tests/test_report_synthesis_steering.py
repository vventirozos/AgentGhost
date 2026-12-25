"""Prompt steering for work on large data files — SYSTEM_PROMPT's "SYNTHESIS OVER LARGE DATA FILES" rule.

Companion to the per-batch read budget (tests/test_read_budget_overflow.py). The budget STOPS the overflow by
refusing later whole-file reads; the rule makes the model reach for an `execute` script BEFORE it hits the limit.

§4ZX (2026-12-25): the rule was written for a 131 K window and capped a script's output at "~50 lines" of "key
stats, aggregates, top-N". On four requests to diagnose a database from two hours of monitoring logs the model
quoted that cap, reduced every file to first/max/last per hour and never built a table over time, so no run found
what started first. The window is 1 M tokens now. The rule keeps the ban on whole-file reads of big data and
drops the cap; it asks for columns by header name and for values over time.

These are text pins: they prove each clause is in the prompt, never that it steers the model. That was measured by
replaying the recorded request (`scripts/decision_replay.py`, PROJECT_JOURNAL §4ZX). The tests in the last section
are not text pins: they hold what the rule tells the model about the read tool and about a run's output against
those tools. Review r1: the first draft said "a few hundred lines from one script is fine" while a run showed 24 KB
and cuts the MIDDLE of anything longer — of a table over time, the part where the change may sit. The rule now
states the room there really is (some 600 table lines, 64 KB) and what to do past it.
"""
import os
import re
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from ghost_agent.core.prompts import SYSTEM_PROMPT
from ghost_agent.sandbox.docker import RUN_OUTPUT_VIEW_CHARS, DockerSandbox
from ghost_agent.tools.file_system import ReadBudget, read_byte_budget, tool_read_file

HEAD = "SYNTHESIS OVER LARGE DATA FILES"


def _rule() -> str:
    lines = [l for l in SYSTEM_PROMPT.splitlines() if HEAD in l]
    assert len(lines) == 1, "the rule is one bullet, stated once"
    return lines[0]


def test_rule_is_present_once():
    assert _rule().startswith("- " + HEAD)


def test_rule_covers_diagnosis_not_only_reports():
    # "(reports/summaries)" alone made the model treat a "find the cause" request as a summary to write.
    head = _rule().split(":", 1)[0].lower()
    assert "diagnosis" in head and "analysis" in head and "report" in head


def test_routes_to_execute_and_away_from_whole_file_reads():
    line = _rule()
    low = line.lower()
    assert "`execute` scripts" in line
    assert 'do NOT pull them into context with `file_system(operation="read")`' in line
    # Names the failure it prevents, so the model connects the rule to the refusal it would otherwise hit.
    assert "the read tool refuses a whole-file read that does not fit, alone or together with the other reads" in low
    assert "that refusal is what keeps the context from an overflow" in low
    # Small files are read: the rule is about size, not about the word "data".
    assert "check the sizes first; a few small files you simply read" in low
    assert "too big to read whole" in low
    # The cheaper scan operations stay named.
    assert 'operation="inspect"' in line and 'operation="read_chunked"' in line and 'operation="search"' in line


def test_rule_is_proactive():
    # Act BEFORE the limit, not after the refusal.
    assert "before you hit the read limit, not after" in _rule().lower()


def test_no_small_output_cap():
    # The cap is what the model quoted while it hid the answer from itself.
    line = _rule()
    low = line.lower()
    assert not re.search(r"(?<!\d)50[ -]lines?", low) and "~50" not in line
    assert "keep its printed output" not in low
    assert "only the digest" not in low
    assert "print what the question needs — you have room: a table of some 600 lines from one run is fine" in low
    assert "and you run as many scripts as the question takes" in low
    assert "a digest that leaves out the answer costs more than a long table" in low


def test_columns_are_addressed_by_header_name():
    # Guessed positions gave a figure read from the wrong column, reported as a finding, in request e9ffbe3b.
    low = _rule().lower()
    assert "where a file has a header line, read it first and address columns by name, never by a guessed position" in low


def test_values_over_time_before_totals():
    line = _rule()
    # First of the numbered points: behind a long point about output size it was followed less often (replays, §4ZX).
    assert "In the scripts: (1) when the question is what happened, when or why" in line
    low = line.lower()
    assert "what happened, when or why" in low
    assert "print the values over time (per minute, or per sample) across the WHOLE period before any totals" in line
    # The reason is in the rule: a rule without its reason was obeyed as a format, not as a method.
    assert "first/max/last summary per file hides when each change started and in what order" in low
    # A method, not a conclusion: "the cause is what started first" would be reported as a finding (review r1).
    assert "look first at what started first" in low
    assert "the cause is" not in low


def test_reusable_table_and_honest_ending():
    low = _rule().lower()
    # The script writes it: FILE CREATION one bullet above sends a hand-written .csv to file_system write.
    assert "have the script itself write a table you will use again to a csv" in low
    assert "write from what the scripts printed, and say what they did not show" in low


# ----------------------------------------------------- what the rule says about the tools, held against the tools

def _stated_view_kb() -> tuple:
    rule = _rule()
    lines = re.search(r"you have room: a table of some (\d+) lines from one run is fine", rule)
    kb = re.search(r"A run shows about (\d+) KB of its output", rule)
    assert lines and kb, "the rule states how much of one run's output is shown, in lines and in KB"
    return int(kb.group(1)), int(lines.group(1))


def _run(tmp_path, printed: str) -> str:
    """What the sandbox shows of a run that printed `printed`: the truncate-and-save block every `execute` path
    ends in (`DockerSandbox._execute_impl`), reached here through the buffered call. The tool itself comes in through
    the job supervisor (`execute_promotable`); what it collects is cut by this same block. A run that is still going
    when it is moved to the background is another path, held by its own test below."""
    sb = DockerSandbox.__new__(DockerSandbox)
    sb.host_workspace = tmp_path
    sb.container = MagicMock()
    sb._last_ready_ok = 0.0
    sb._READY_TTL_S = 8.0
    sb.container.exec_run.return_value = MagicMock(output=printed.encode(), exit_code=0)
    with patch.object(sb, "ensure_running"):
        out, code = sb.execute("python3 table.py", spill_large_output=True)
    assert code == 0
    return out


def test_the_rule_states_the_view_a_run_really_gets(tmp_path):
    """The size in the rule is the size a run is shown. If the view grows with the window one day, this fails and
    the sentence is rewritten with it, instead of telling the model about a limit that is gone."""
    kb, lines = _stated_view_kb()
    assert kb * 1024 == RUN_OUTPUT_VIEW_CHARS
    # "some 600 lines of a table": that many ~90-character lines come back whole...
    table = "".join(f"12:{i % 60:02d} " + "x" * 84 + "\n" for i in range(lines))
    assert len(table) <= kb * 1024
    assert _run(tmp_path, table).startswith(table + "\n[Shown whole above")
    # ...and the rule promises no more than it states: one line past the stated size is cut.
    longer = table + "y" * (kb * 1024 - len(table)) + "\nlast line\n"
    out = _run(tmp_path, longer)
    assert out != longer and "truncated" in out


def test_a_longer_output_loses_its_middle_as_the_rule_says(tmp_path):
    """"Cuts the middle out of anything longer (the whole is saved to a file)": a two-hour table by minute, wide
    enough to pass the view, keeps 12:00 and 13:59 and loses the minutes between — which is why the rule says slices."""
    low = _rule().lower()
    assert "cuts the middle out of anything longer (the whole is saved to a file)" in low
    assert "so a longer table goes in slices, an hour or a few columns per script" in low
    rows = [f"{12 + m // 60}:{m % 60:02d} " + "v" * 1000 + "\n" for m in range(120)]
    out = _run(tmp_path, "".join(rows))
    assert out.startswith("12:00 ") and "13:59 " in out
    assert "12:56 " not in out and "13:00 " not in out          # the middle of the period
    # "saved whole to a file": the file is there, complete, and the view names it.
    saved = list((tmp_path / ".ghost_runs").glob("run_*.log"))
    assert len(saved) == 1 and saved[0].read_text() == "".join(rows)
    assert ".ghost_runs/run_" in out
    # A slice of the same table, as the rule advises, comes back whole.
    part = "".join(rows[40:90])                                   # 12:40-13:29, minutes lost above among them
    assert len(part) < RUN_OUTPUT_VIEW_CHARS
    assert _run(tmp_path, part).startswith(part) and "12:56 " in part and "13:00 " in part


def test_a_script_moved_to_the_background_hands_back_what_the_rule_says(monkeypatch):
    """Review r2: the 64 KB view is not what a slow script gets. Still running after `promote_after_s()` it becomes a
    background job, and what lands later is the last `_SANDBOX_RESULT_LINES` lines of its log — of a table printed
    from the top, the END only. The rule states both numbers; this holds them against the code."""
    from ghost_agent.sandbox import jobs
    from ghost_agent.tools import delegate
    m = re.search(r"A script still running after about (\d+) seconds finishes in the background and hands back only "
                  r"its last (\d+) lines: a slow script writes its table to a file and prints a short ending", _rule())
    assert m, "the rule says what a slow script hands back"
    monkeypatch.delenv("GHOST_SANDBOX_JOB_PROMOTE_AFTER_S", raising=False)
    assert float(m.group(1)) == jobs.promote_after_s()
    assert int(m.group(2)) == delegate._SANDBOX_RESULT_LINES
    # The supervisor's own tail, on a 250-line table: the first minutes are not in it.
    sup = jobs.SandboxJobSupervisor.__new__(jobs.SandboxJobSupervisor)
    table = "".join(f"row {i:03d} " + "x" * 60 + "\n" for i in range(250)).encode()
    monkeypatch.setattr(jobs, "_read_bytes_nofollow", lambda path, max_bytes=0, from_start=False: table[-max_bytes:])
    monkeypatch.setattr(sup, "_paths", lambda jid: {"log": "unused"}, raising=False)
    tail = sup.log_tail("job-1", lines=delegate._SANDBOX_RESULT_LINES)
    assert len(tail.splitlines()) == delegate._SANDBOX_RESULT_LINES
    assert "row 249 " in tail and "row 000 " not in tail and "row 100 " not in tail


def _lines(char, total):
    line = char * 80 + "\n"
    return line * (total // len(line) + 1)


async def test_the_read_tool_refuses_what_the_rule_says_it_refuses(tmp_path):
    """"The read tool refuses a whole-file read that does not fit, alone or together with the other reads of the same
    step": true of the tool at the live 1 M window. If the budget is ever removed, this fails and the rule's sentence must go."""
    window = 1_000_000
    cap = read_byte_budget(window)
    # "A few small files you simply read": at 1 M the room for whole reads is far more than the 50 printed lines
    # the old rule allowed — a megabyte of file reads whole.
    assert cap >= 1_000_000
    (tmp_path / "huge.log").write_text(_lines("h", cap + 4096))
    alone = await tool_read_file("huge.log", tmp_path, max_context=window, read_budget=ReadBudget(cap))
    assert alone.startswith("Error:") and "too large" in alone

    (tmp_path / "a.log").write_text(_lines("a", int(cap * 0.6)))
    (tmp_path / "b.log").write_text(_lines("b", int(cap * 0.6)))
    budget = ReadBudget(cap)
    first = await tool_read_file("a.log", tmp_path, max_context=window, read_budget=budget)
    assert "CONTENTS" in first
    second = await tool_read_file("b.log", tmp_path, max_context=window, read_budget=budget)
    assert second.startswith("Error:") and "overflow" in second.lower()


async def test_the_refusal_does_not_bring_the_old_cap_back(tmp_path):
    """The refusal a model meets after one big read is the rule's second voice: it said "print ~50 lines" while
    the rule now says to print what the question needs. One story on both surfaces."""
    window = 1_000_000
    cap = read_byte_budget(window)
    (tmp_path / "a.log").write_text(_lines("a", int(cap * 0.6)))
    (tmp_path / "b.log").write_text(_lines("b", int(cap * 0.6)))
    budget = ReadBudget(cap)
    await tool_read_file("a.log", tmp_path, max_context=window, read_budget=budget)
    second = await tool_read_file("b.log", tmp_path, max_context=window, read_budget=budget)
    assert second.startswith("Error:")
    assert "50 lines" not in second and "~50" not in second
    assert "execute" in second and "print what the question needs" in second
    assert "read_chunked" in second and "search" in second


async def test_the_chunked_read_refusal_tells_the_same_story(tmp_path):
    """`read_chunked` with the batch's budget spent is the same situation as the whole-file refusal above, on another
    operation: one story on both (review r1). It said "an 'execute' digest script"."""
    from ghost_agent.tools.file_system import tool_file_system
    (tmp_path / "big.log").write_text(_lines("z", 50_000))
    spent = ReadBudget(1000)
    spent.charge(1000)
    out = await tool_file_system(sandbox_dir=tmp_path, operation="read_chunked", path="big.log", page=1,
                                 read_budget=spent)
    assert out.startswith("Error:") and "exhausted" in out
    assert "an 'execute' script that prints what the question needs" in out
    assert "digest" not in out and not re.search(r"(?<!\d)50[ -]lines?", out)
    # The conversation already at the ceiling is another situation and keeps its tight wording.
    none_left = await tool_file_system(sandbox_dir=tmp_path, operation="read_chunked", path="big.log", page=1,
                                       read_budget=ReadBudget(0))
    assert none_left.startswith("Error:") and "near the context ceiling" in none_left and "digest" in none_left
