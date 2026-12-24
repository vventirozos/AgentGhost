"""bin/ghost.log.parser (2026-12-23; titles, tabs and reports 2026-12-24): the console log, request by request. The log lines here are made up; each test
names a world in which it would fail."""
import datetime
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "bin" / "ghost.log.parser"


@pytest.fixture(scope="module")
def glp():
    loader = importlib.machinery.SourceFileLoader("ghost_log_parser", str(TOOL))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("ghost_log_parser", loader))
    loader.exec_module(mod)
    return mod


def start(tag, rid, at, origin="user", colour=117):
    return f"\x1b[38;5;{colour}m┌─ \x1b[1m{tag}\x1b[0m\x1b[38;5;{colour}m {rid}\x1b[0m  \x1b[2mrequest started  {at}\x1b[0m \x1b[38;5;{colour}m──────\x1b[0m \x1b[2m·\x1b[0m \x1b[1m{origin}\x1b[0m"


def row(tag, at, title, text, delta="+0.05s", icon="💬", colour=117):
    return f"\x1b[38;5;{colour}m│\x1b[0m  \x1b[38;5;{colour}m{tag}\x1b[0m  \x1b[2m{at}\x1b[0m  {icon}  \x1b[2m{delta}\x1b[0m  \x1b[36m\x1b[1m{title:<24}\x1b[0m  {text}"


def end(tag, at, took="+24.6s", origin="user", colour=117):
    return f"\x1b[38;5;{colour}m└─ \x1b[1m{tag}\x1b[0m  \x1b[2mrequest finished  {took}  {at}\x1b[0m \x1b[38;5;{colour}m─────\x1b[0m \x1b[2m·\x1b[0m \x1b[1m{origin}\x1b[0m"


WRAPPED = " " * 55 + "lighthouse keeper"


def test_two_requests_side_by_side_keep_their_own_lines(glp):
    """A parser that gives a line to the request that started last would hand B's tool call to... B, and A's to B too."""
    reqs = glp.parse([
        start("A1", "a1b2c3d4", "10:00:00", colour=159), start("B2", "slack-b2", "10:00:01", "probe"),
        row("A1", "10:00:02", "llm request", "Turn 1 | Temp 1.00", colour=159),
        row("B2", "10:00:02", "tool call", "web_search · query=ferry times"), WRAPPED,
        row("A1", "10:00:03", "turn outcome", "ok · no tools · 40 chars", colour=159),
        end("A1", "10:00:04", "+4.00s", colour=159), end("B2", "10:00:09", "+ 8.1s", "probe"),
    ])
    a, b = reqs
    assert (a.tag, a.rid, a.origin, a.colour, a.state) == ("A1", "a1b2c3d4", "user", 159, "+4.00s")
    assert [e.title for e in a.events] == ["llm request", "turn outcome"] and a.summary() == "ok · no tools · 40 chars"
    assert (b.origin, b.state, b.colour) == ("probe", "+8.1s", 117)
    assert b.events[0].text == "web_search · query=ferry times lighthouse keeper" and b.tools() == ["web_search"]
    assert (b.events[0].icon, b.events[0].delta, b.events[0].time) == ("💬", "+0.05s", "10:00:02")


def test_a_line_after_the_end_still_belongs_and_a_reused_tag_goes_to_the_newer_request(glp):
    reqs = glp.parse([
        start("A1", "first000", "10:00:00"), end("A1", "10:00:04"), row("A1", "10:00:05", "verifier", "late verdict"),
        start("A1", "second00", "11:00:00"), row("A1", "11:00:01", "llm request", "Turn 1"),
        row("ZZ", "11:00:02", "llm request", "of a request that began before this piece of the log"),
        row("**", "11:00:03", "idle cycle", "the agent's own line"),
    ])
    assert [[e.title for e in r.events] for r in reqs] == [["verifier"], ["llm request"]]
    assert reqs[1].state == "running"


def test_a_restart_marks_what_was_running_as_cut_off(glp):
    reqs = glp.parse([start("A1", "first000", "10:00:00"), "👻 Ghost Agent", start("B2", "second00", "10:05:00"), end("B2", "10:05:03")])
    assert [r.state for r in reqs] == ["cut off", "+24.6s"]


def test_dates_go_back_over_midnight(glp):
    reqs = glp.parse([start("A1", "day1", "23:58:00"), start("B2", "day2", "00:03:00"), start("C3", "day2b", "09:00:00"), start("D4", "day3", "08:00:00")])
    glp.put_dates(reqs, datetime.datetime(2026, 5, 10, 8, 30))
    assert [r.date.day for r in reqs] == [8, 9, 9, 10] and reqs[0].stamp() == "05-08 23:58:00"
    late = glp.parse([start("A1", "yesterday", "23:50:00")])
    glp.put_dates(late, datetime.datetime(2026, 5, 10, 0, 10))
    assert late[0].date.day == 9, "the file changed after midnight, the request began before it"


def big_log(tmp_path, n=300):
    lines = []
    for i in range(n):
        tag, at = f"{i % 256:02X}", f"{(i // 60) % 24:02d}:{i % 60:02d}:00"
        lines += [start(tag, f"req{i:05d}", at, "probe" if i % 5 == 0 else "user"), row(tag, at, "llm request", "Turn 1 | Temp 1.00"),
                  row(tag, at, "thinking", "the ferry leaves at nine " * 12), WRAPPED, end(tag, at)]
    p = tmp_path / "agent.log"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_a_page_reads_only_the_end_of_the_file_and_older_pages_read_further(glp, tmp_path):
    """The point of the tool: a version that parses the whole file passes every other test."""
    p = big_log(tmp_path)
    log = glp.Log(str(p), chunk=8192)
    view = glp.View(log, 50)
    first = view.page(0)
    read_for_one = log.read_bytes
    assert [r.rid for r in first[:2]] == ["req00299", "req00298"] and len(first) == 50
    assert read_for_one < log.size / 3 and log.more
    second = view.page(1)
    assert [r.rid for r in second[:1]] == ["req00249"] and len(second) == 50 and read_for_one < log.read_bytes < log.size
    assert len(view.page(5)) == 50 and view.page(6) == [] and not log.more and not view.has_older(5)
    assert all(len(r.events) == 2 for r in log.requests), "a piece that ends inside a request must not lose its lines"


def test_pieces_cut_inside_a_line_lose_nothing(glp, tmp_path):
    p = big_log(tmp_path, 40)
    whole = glp.parse(p.read_text(encoding="utf-8").split("\n"))
    for chunk in (257, 1000, 4099):
        log = glp.Log(str(p), chunk=chunk)
        log.need(10 ** 9)
        assert [(r.rid, [e.text for e in r.events]) for r in log.requests] == [(r.rid, [e.text for e in r.events]) for r in whole]


def test_a_filter_looks_through_what_the_requests_hold_and_reads_back_for_a_full_page(glp, tmp_path):
    log = glp.Log(str(big_log(tmp_path)), chunk=8192)
    view = glp.View(log, 50)
    view.words = "PROBE"
    page = view.page(0)
    assert len(page) == 50 and all(r.origin == "probe" for r in page) and view.has_older(0)
    assert len(view.page(1)) == 10 and not view.has_older(1)
    view.words = "no such words"
    assert view.page(0) == []


def test_find_reads_back_until_the_request_is_there(glp, tmp_path):
    log = glp.Log(str(big_log(tmp_path)), chunk=8192)
    assert glp.find(log, "req00003").rid == "req00003" and glp.find(log, "nothing") is None


def test_the_request_as_text_fits_the_screen_and_can_leave_the_thinking_out(glp):
    r = glp.parse([start("A1", "a1b2c3d4", "10:00:00"), row("A1", "10:00:01", "thinking", "word " * 60, icon="💭"),
                   row("A1", "10:00:02", "fetch failure", "x" * 300), row("A1", "10:00:03", "tool call", "web_search · q")])[0]
    lines = glp.detail_lines(r, 60)
    assert max(glp.width(t) for _, t in lines) <= 60
    kinds = [k for k, _ in lines]
    assert "dim" in kinds and "bad" in kinds and "call" in kinds
    assert "".join(t.strip() for k, t in lines if k == "bad").count("x") == 300, "a long word is cut into lines, not lost"
    assert "dim" not in [k for k, _ in glp.detail_lines(r, 60, thinking=False)]


def test_no_room_means_no_text(glp):
    """A pane narrower than the tab bar: a cut that still returned "…" wrote into the last column of the line."""
    assert glp.clip("Statistics", 0) == "" and glp.clip("Statistics", -3) == "" and glp.clip("Statistics", 1) == "…"


def test_a_line_reads_as_the_log_writes_it_and_live_can_begin_at_a_line(glp, tmp_path):
    """Time, picture, time since the start, title and text on one line, a long text under its own beginning: a
    title on one line and its text on the next was harder to read than the log itself."""
    e = glp.Event("22:46:44", "👣", "+6.59s", "progress", "I checked the weather for home and found light rain. " * 3)
    lines = glp.log_lines(e, 110)
    assert lines[0].startswith("22:46:44  👣   +6.59s  progress                  I checked the weather")
    assert len(lines) > 1 and all(l.startswith(" " * 46 + "I") or l.startswith(" " * 46) for l in lines[1:]) and max(glp.width(l) for l in lines) <= 110
    assert glp.log_lines(glp.Event("22:46:44", "💬", "+0.10s", "llm request", ""), 110) == ["22:46:44  💬   +0.10s  llm request"]
    narrow = glp.log_lines(e, 60)
    assert narrow[0] == "22:46:44  👣   +6.59s  progress" and narrow[1].startswith("      I checked") and max(glp.width(l) for l in narrow) <= 60
    path = tmp_path / "ghost-agent.log"
    path.write_text(start("A1", "a1b2c3d4", "10:00:00") + "\n" + row("A1", "10:00:01", "llm request", "Turn 1", "+1.00s") + "\n", encoding="utf-8")
    log = glp.Log(str(path))
    log.forward()
    cleared = log.added                                                             # Ctrl-L here
    shown = lambda: [item[2].title if item[2] else item[0] for item in log.requests.stream if item[3] >= log.after(cleared)]
    assert shown() == []
    with open(path, "a", encoding="utf-8") as f:
        f.write(row("A1", "10:00:02", "tool call", "recall", "+2.00s", "🧰") + "\n" + end("A1", "10:00:04", "+4.00s") + "\n")
    assert log.forward() and shown() == ["tool call", "end"]
    assert [k for k, _, _, _ in glp.tail_lines([i for i in log.requests.stream if i[3] >= log.after(cleared)], 100)] == ["switch", "call", "end"]


def test_wide_characters_count_as_two_columns(glp):
    assert glp.width("ab") == 2 and glp.width("💬a") == 3 and glp.width(glp.clip("💬" * 30, 20)) <= 20


def test_the_plain_modes_print_and_the_browser_refuses_without_a_terminal(tmp_path):
    p = big_log(tmp_path, 60)
    env = dict(os.environ, GHOST_LOG=str(p))
    run = lambda *a: subprocess.run([sys.executable, str(TOOL), *a], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=30)
    listed = run("--list", "--page-size", "7")
    assert listed.returncode == 0 and len(listed.stdout.splitlines()) == 7 and "req00059" in listed.stdout.splitlines()[0]
    assert "req00052" in run("--list", "--page-size", "7", "--page", "2").stdout.splitlines()[0]
    shown = run("--show", "req00012")
    assert shown.returncode == 0 and "req00012" in shown.stdout and "lighthouse keeper" in shown.stdout
    assert run("--show", "nothing").returncode == 1
    assert run().returncode == 2 and run("--file", str(tmp_path / "none.log")).returncode == 2


# ----- what a second reader found (12-23) -----

def test_a_line_of_another_colour_is_not_given_to_a_request_with_the_same_tag(glp):
    """Two requests can share a tag. Real log: a request that ended at 12:37 was handed two lines from 14:25."""
    reqs = glp.parse([
        start("CD", "old00000", "12:37:38", colour=117), end("CD", "12:37:49", colour=117),
        row("CD", "14:25:00", "turn queue", "of a request whose first line was never written", colour=203),
        start("CD", "new00000", "15:00:00", colour=159), row("CD", "15:00:01", "llm request", "Turn 1", colour=159),
        row("CD", "15:00:02", "verifier", "a late line of the old one", colour=117), end("CD", "15:00:03", "+3.00s", colour=159),
    ])
    assert [[e.title for e in r.events] for r in reqs] == [["verifier"], ["llm request"]]
    assert [r.state for r in reqs] == ["+24.6s", "+3.00s"], "the second end must not overwrite the first request's time"


def test_two_running_requests_with_one_tag_each_get_their_own_end(glp):
    reqs = glp.parse([start("AA", "one", "10:00:00", colour=117), start("AA", "two", "10:00:01", colour=159),
                      row("AA", "10:00:02", "llm request", "of one", colour=117), end("AA", "10:00:03", "+3.00s", colour=117)])
    assert [(r.state, len(r.events)) for r in reqs] == [("+3.00s", 1), ("running", 0)]


def test_an_end_without_a_time_taken_still_ends_the_request(glp):
    reqs = glp.parse([start("CD", "x", "14:25:40"), "└─ CD  request finished    14:25:48 ─────"])
    assert reqs[0].state == "finished" and reqs[0].ended == "14:25:48"


def test_wrapped_lines_need_their_indent_and_a_line_before_them(glp):
    reqs = glp.parse([start("A1", "x", "10:00:00"), row("A1", "10:00:01", "tool call", "web_search · q"), "    not a wrapped line",
                      row("ZZ", "10:00:02", "llm request", "nobody's"), WRAPPED, "a line without a frame", WRAPPED])
    assert reqs[0].events[0].text == "web_search · q"


def test_lines_without_a_picture_or_a_time_are_split_right(glp):
    assert glp.split_row("+0.05s  llm request               Turn 1") == ("", "+0.05s", "llm request", "Turn 1")
    assert glp.split_row("🌅          main prefix warmup        +5 rows kept") == ("🌅", "", "main prefix warmup", "+5 rows kept")
    assert glp.split_row("📡  + 300s  idle cycle                idle 16m") == ("📡", "+300s", "idle cycle", "idle 16m")
    assert glp.split_row("plain title               text") == ("", "", "plain title", "text")


def test_tools_are_named_once_and_a_repeat_line_is_not_a_tool(glp):
    r = glp.parse([start("A1", "x", "10:00:00"), row("A1", "10:00:01", "tool call", "web_search · q=a"), row("A1", "10:00:02", "tool call", "web_search · q=b"),
                   row("A1", "10:00:03", "tool call", "⤷ repeated ×3"), row("A1", "10:00:04", "tool call", "file_read · path=a.txt")])[0]
    assert r.tools() == ["web_search", "file_read"] and r.count("tool call") == 4


def test_a_start_line_without_a_rule_or_with_an_odd_id_is_still_a_request(glp):
    reqs = glp.parse(["┌─ A1 my id  request started  10:00:00 · sched", "┌─ B2 plain000  request started  10:00:01"])
    assert [(r.rid, r.origin) for r in reqs] == [("my id", "sched"), ("plain000", "")]


def test_a_night_without_requests_is_still_a_night(glp):
    """Only the agent's own lines cross midnight here: counting request starts alone dates the request a day late."""
    reqs = glp.parse([start("A1", "yesterday", "09:00:00"), end("A1", "09:00:05")] +
                     [row("**", f"{h:02d}:00:00", "idle cycle", "idle", icon="📡") for h in list(range(10, 24)) + list(range(0, 10))])
    glp.put_dates(reqs, datetime.datetime(2026, 5, 10, 10, 0))
    assert reqs[0].date.day == 9


def test_lines_a_little_out_of_order_do_not_make_days(glp):
    """A first version counted every line that was later than the next one: the real log got dates in 1916."""
    lines = [start("A1", "x", "10:00:00")]
    for i in range(200):
        lines += [row("A1", "10:05:00", "thinking", "late"), row("A1", "10:01:00", "llm request", "early")]
    reqs = glp.parse(lines + [start("B2", "y", "10:06:00")])
    glp.put_dates(reqs, datetime.datetime(2026, 5, 10, 10, 30))
    assert [r.date.day for r in reqs] == [10, 10]
    close = glp.parse([start("A1", "x", "10:00:30"), start("B2", "y", "10:00:00")])      # two starts that raced
    glp.put_dates(close, datetime.datetime(2026, 5, 10, 10, 30))
    assert [r.date.day for r in close] == [10, 10]


def test_find_takes_the_newest_match_the_tag_or_the_one_from_a_time(glp, tmp_path):
    lines = [start("A1", "probe-aa", "10:00:00"), end("A1", "10:00:01"), start("B2", "probe-aa", "11:06:00"), end("B2", "11:06:01"),
             start("C3", "probe-aa", "12:00:00"), end("C3", "12:00:01")]
    p = tmp_path / "ids.log"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log = glp.Log(str(p))
    assert glp.find(log, "probe-aa").time == "12:00:00" and glp.find(log, "a1").time == "10:00:00"
    assert glp.find(log, "probe-aa", "11:06").time == "11:06:00" and glp.find(log, "probe-aa", "09:") is None


def test_a_log_replaced_between_two_reads_is_read_anew(glp, tmp_path):
    p = big_log(tmp_path, 300)
    log = glp.Log(str(p), chunk=8192)
    glp.View(log, 50).page(0)
    p.write_text("\n".join([start("N1", "afterwards", "10:00:00"), end("N1", "10:00:01")]) + "\n", encoding="utf-8")
    log.need(10 ** 9)
    assert [r.rid for r in log.requests] == ["afterwards"] and log.swapped


def test_far_back_the_pieces_grow(glp, tmp_path):
    """Everything held is parsed again for each piece: with pieces of one size, the way to the oldest page of a large
    log took minutes."""
    log = glp.Log(str(big_log(tmp_path, 300)), chunk=2048)
    reads = 0
    while log.back():
        reads += 1
    assert reads <= 10 and len(log.requests) == 300


def test_the_filter_of_the_command_line_is_used(tmp_path):
    p = big_log(tmp_path, 60)
    out = subprocess.run([sys.executable, str(TOOL), "--file", str(p), "--list", "--filter", "probe"], capture_output=True, text=True, timeout=30).stdout.splitlines()
    assert len(out) == 12 and all(" probe " in line for line in out)


def test_the_message_that_was_sent_is_the_title_of_the_request(glp):
    """A tool that showed only how a request ended would leave the reader to open each one to learn what was asked;
    one that kept the whole line would show the numbers of the memory bus as part of the message."""
    bus = lambda tag, text, **k: row(tag, "10:00:01", "memory bus", text, icon="🧩", **k)
    reqs = glp.parse([
        start("A1", "a1b2c3d4", "10:00:00"), bus("A1", "Hydration ran, injected nothing for: when does the ferry to Kos"),
        " " * 55 + "leave ? | tiers v=- g=0 e=- sess=- x=0 h=0 | injected: nothing | 0 chars",
        row("A1", "10:00:03", "turn outcome", "ok · no tools · 40 chars"), end("A1", "10:00:04"),
        start("B2", "b2b2b2b2", "10:01:00"), bus("B2", "Hydrated context for: a | b, and the lighthouse | tie…"),
        start("C3", "c3c3c3c3", "10:02:00"), bus("C3", "Hydrated context for: a long message that the log cut before its…"),
        start("D4", "probe-d4", "10:03:00", "probe"), row("D4", "10:03:01", "memory bus", "Hydration tiers: 3 survivors"),
        row("D4", "10:03:03", "turn outcome", "ok · no tools · 2 chars"),
        start("E5", "e5e5e5e5", "10:04:00"), bus("E5", "Hydration ran, injected nothing for: " + "word " * 30 + "| tiers v=-"),
    ])
    a, b, c, d, e = reqs
    assert a.asked() == "when does the ferry to Kos leave ?"
    assert b.asked() == "a | b, and the lighthouse"             # the log cut the line inside "| tiers"
    assert c.asked() == "a long message that the log cut before its…"
    assert d.asked() == ""                                      # no line names the message: the row is as it was
    assert glp.row_text(a).endswith("when does the ferry to Kos leave ?  → ok · no tools · 40 chars")
    assert glp.row_text(d).endswith("tools  ok · no tools · 2 chars")
    assert glp.row_text(b).endswith("tools  a | b, and the lighthouse  → memory bus")
    shown = glp.row_text(e).split("tools  ", 1)[1]
    assert shown.startswith("word word") and "…  → " in shown and glp.width(shown.split("  → ")[0]) <= glp.TITLE
    lines = glp.detail_lines(a, 30)
    assert lines[:3] == [("head", "when does the ferry to Kos"), ("head", "leave ?"), ("head", "A1  a1b2c3d4  user  started 10:00:00  +24.6s")]
    assert glp.detail_lines(d, 60)[0][1].startswith("D4  probe-d4")


def test_the_agents_own_line_for_the_message_is_the_title_before_the_memory_bus(glp):
    """A probe hydrates nothing, so only its "request text" line says what was asked; and that line holds the
    message alone, so a pipe in it is no tail to cut."""
    reqs = glp.parse([
        start("A1", "probe-a1", "10:00:00", "probe"), row("A1", "10:00:00", "request text", "ps aux | sort | tiers v=1 of cake", "+0.01s", "📩"),
        start("B2", "b2b2b2b2", "10:01:00"), row("B2", "10:01:00", "request text", "when does the ferry leave ?", "+0.01s", "📩"),
        row("B2", "10:01:01", "memory bus", "Hydrated context for: when does the ferry… | tiers v=-"),
    ])
    assert [r.asked() for r in reqs] == ["ps aux | sort | tiers v=1 of cake", "when does the ferry leave ?"]
    assert glp.row_text(reqs[0]).endswith("tools  ps aux | sort | tiers v=1 of cake  → request text")


def a_day_of_requests(glp):
    """Three requests: one that searched and answered, one whose tool failed, one that the owner stopped."""
    reqs = glp.parse([
        start("A1", "a1b2c3d4", "10:00:00"),
        row("A1", "10:00:00", "reasoning effort", "high — picked for this request", "+0.10s", "🔌"),
        row("A1", "10:00:01", "llm request", "Turn 1 | Temp 1.00", "+1.00s"),
        row("A1", "10:00:03", "thought", "reasoning: 20 tokens / 80 chars | content: 1 tokens / 0 chars | tool args: 9 chars | 2.0s", "+3.00s", "🧠"),
        row("A1", "10:00:03", "tool call", "web_search · query=ferry times", "+3.00s", "🧰"),
        row("A1", "10:00:04", "fetch failure", "example.org: HTTP 403 — gave up", "+4.00s", "🔶"),
        row("A1", "10:00:08", "llm request", "Turn 2 | Temp 1.00", "+8.00s"),
        row("A1", "10:00:10", "thought", "reasoning: 30 tokens / 90 chars | content: 49 tokens / 200 chars | 2.0s", "+10.0s", "🧠"),
        row("A1", "10:00:10", "turn outcome", "ok · tools: web_search · 200 chars", "+10.0s", "✅"),
        row("A1", "10:00:10", "final reply", "The ferry leaves at nine.", "+10.0s", "🤖"), end("A1", "10:00:10", "+10.0s"),
        start("B2", "probe-b2", "10:01:00", "probe"),
        row("B2", "10:01:01", "llm request", "Turn 1 | Temp 1.00", "+1.00s"),
        row("B2", "10:01:02", "tool call", "execute · command=python3 tide.py", "+2.00s", "🧰"),
        row("B2", "10:01:03", "execution fail", "failure 1 — the turn stops at 6 (fatal) -> no such file", "+3.00s", "❌"),
        row("B2", "10:01:03", "tool call", "execute", "+3.00s", "🧰"),
        row("B2", "10:01:04", "execution ok", "exit 0 · high tide 14:20", "+4.00s", "✅"),
        row("B2", "10:01:05", "execution task", "tide.py", "+4.50s", "🐍"),
        row("B2", "10:01:06", "turn outcome", "failed · tools: execute, execute · 12 chars", "+6.00s", "❌"), end("B2", "10:01:06", "+6.00s", "probe"),
        start("C3", "c3c3c3c3", "10:02:00"),
        row("C3", "10:02:01", "turn cancelled", "c3c3c3c3: cancelled by user", "+1.00s", "🛑"), end("C3", "10:02:01", "+1.00s"),
    ])
    glp.put_dates(reqs, datetime.datetime(2026, 12, 24, 10, 5, 0))
    return reqs


def test_a_line_is_an_error_a_stop_or_a_warning_by_the_agents_own_mark(glp):
    """A tool that looked for "cut" in the title called every "execution ok" an error; one that read only titles
    would miss the outcome that says failed."""
    a, b, c = a_day_of_requests(glp)
    assert [(e.title, e.level) for e in a.problems()] == [("fetch failure", "warn")] and a.problems(warnings=False) == []
    assert [(e.title, e.level) for e in b.problems()] == [("execution fail", "error"), ("turn outcome", "error")]
    assert [e.level for e in c.problems()] == ["stop"]
    assert [glp.kind_of(e) for e in b.events if e.title in ("execution ok", "execution task")] == ["good", "title"]
    assert glp.Event("10:00:00", "📌", "", "turn outcome", "CORRECTED ok → failed (late verdict)").level == "error"
    assert glp.Event("10:00:00", "", "", "upstream failed", "503").level == "error"
    assert (a.outcome(), b.outcome(), c.outcome()) == ("ok", "failed", "stopped")
    assert [glp.row_text(r).split(" llm")[0][-4] for r in (a, b, c)] == [" ", "!", "-"]      # the mark after the time taken


def test_model_calls_and_tool_calls_are_measured_from_the_lines(glp):
    """A tool call lasts until the next tool call or model call of its request: one that measured to the request's
    end would give the first of two calls the time of both."""
    a, b, _ = a_day_of_requests(glp)
    assert [(t.n, t.at, t.secs, t.thinking, t.reply, t.tools) for t in a.turns()] == [(1, 1.0, 2.0, 20, 1, ["web_search"]), (2, 8.0, 2.0, 30, 49, [])]
    assert [(c.name, c.args, c.secs, c.status) for c in a.calls()] == [("web_search", "query=ferry times", 5.0, "warning")]
    assert [(c.name, c.secs, c.status, c.result.title) for c in b.calls()] == [("execute", 1.0, "failed", "execution fail"), ("execute", 3.0, "ok", "execution ok")]
    assert glp.where_time_went([a]) == (10.0, 4.0, 5.0, 1.0) and a.effort() == "high"
    assert (glp.dur(0.85), glp.dur(16), glp.dur(331), glp.dur(7620), glp.dur(None)) == ("0.85s", "16.0s", "5m 31s", "2h 07m", "-")
    assert (glp.quantile([3, 1, 2, 10], 0.5), glp.quantile([3, 1, 2, 10], 0.9), glp.quantile([], 0.5)) == (2, 10, None)


def test_each_tab_of_a_request_says_its_part(glp):
    a, b, _ = a_day_of_requests(glp)
    text = lambda r, tab, **k: "\n".join(t for _, t, _ in glp.request_lines(r, tab, 100, **k))
    assert "the model 4.00s (40%) · tools about 5.00s (50%) · the rest 1.00s (10%)" in text(a, "summary")
    assert "2 calls · 50 thinking tokens · 50 reply tokens · 25 tokens a second" in text(a, "summary")
    assert "1 called, 0 failed: web_search" in text(a, "summary") and "0 errors · 0 stops · 1 warnings" in text(a, "summary")
    assert "2 tool calls · 1 failed" in text(b, "tools") and "execute   about 1.00s   failed" in text(b, "tools") and "command=python3 tide.py" in text(b, "tools")
    assert "fetch failure" in text(a, "errors") and "fetch failure" not in text(a, "errors", warnings=False)
    assert "Nothing went wrong" in text(a, "errors", warnings=False)
    assert "The ferry leaves at nine." in text(a, "reply") and "no reply" in text(b, "reply")
    assert glp.detail_lines(a, 100) == [(k, t) for k, t, _ in glp.request_lines(a, "timeline", 100)]
    warned = next(e for e in a.events if e.title == "fetch failure")
    assert any(e is warned for _, _, e in glp.request_lines(a, "errors", 100))      # Enter on an error finds its line


def test_the_reports_count_the_requests_and_say_where_enter_leads(glp):
    reqs = a_day_of_requests(glp)[::-1]                                             # newest first, as the browser holds them
    stats = glp.stats_lines(reqs)
    text = "\n".join(t for _, t, _ in stats)
    assert "how they ended    ok 1 · failed 1 · stopped 1" in text and "1 with an error · 1 with a stop · 1 with a warning" in text
    assert "3 in 2 requests · 1 failed (33%)" in text and "reasoning effort  high 1" in text
    user = next(t for _, t, _ in stats if t.startswith("  user"))
    assert user.split()[:6] == ["user", "2", "67%", "1.00s", "1.00s", "5.50s"]
    only = next(target for _, t, target in stats if t.lstrip().startswith("error") and "execution fail" in t)
    assert only[0] == "only" and [r.rid for r in reqs if only[2](r)] == ["probe-b2"]
    assert [t[1].rid for _, _, t in stats if t and t[0] == "request"] == ["a1b2c3d4", "probe-b2", "c3c3c3c3"]      # the slowest first
    tools = glp.tools_lines(reqs)
    assert [t.split()[:5] for _, t, _ in tools[1:]] == [["execute", "2", "1", "1", "50%"], ["web_search", "1", "1", "0", "5.00s"]]
    assert [r.rid for r in reqs if tools[1][2][2](r)] == ["probe-b2"]
    errors = glp.errors_lines(reqs)
    assert [(t.split()[4], target[1].rid, target[2].title) for _, t, target in errors[1:]] == [
        ("stop", "c3c3c3c3", "turn cancelled"), ("error", "probe-b2", "turn outcome"), ("error", "probe-b2", "execution fail"), ("warn", "a1b2c3d4", "fetch failure")]
    assert len(glp.errors_lines(reqs, warnings=False)) == 4 and "No errors or stops" in glp.errors_lines(reqs[2:], warnings=False)[1][1]
    days = glp.days_lines(reqs)
    assert days[1][1].split()[:6] == ["12-24", "3", "1", "1", "0", "1"] and len(days) == 2
    assert glp.stats_lines([]) == [("text", "No requests.", None)]


def test_a_report_narrows_the_list_and_the_command_line_prints_the_reports(glp, tmp_path):
    lines = []
    for i in range(6):
        lines += [start("A%d" % i, "req0000%d" % i, "10:0%d:00" % i), row("A%d" % i, "10:0%d:01" % i, "tool call", ("execute" if i % 2 else "recall"), icon="🧰"),
                  end("A%d" % i, "10:0%d:02" % i, "+2.00s")]
    path = tmp_path / "ghost-agent.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    view = glp.View(glp.Log(str(path)), 2)
    view.only = ("tool execute", lambda r: "execute" in r.tools())
    assert [r.rid for r in view.page(0)] == ["req00005", "req00003"] and [r.rid for r in view.page(1)] == ["req00001"]
    assert "only tool execute" in view.said()
    run = lambda *args: subprocess.run([sys.executable, str(TOOL), "--file", str(path)] + list(args), capture_output=True, text=True)
    out = run("--stats", "--tools", "--errors", "--days")
    assert out.returncode == 0 and "Statistics: 6 requests" in out.stdout and "how they ended    no outcome 6" in out.stdout
    assert "Tools: 6 requests" in out.stdout and "No errors, stops or warnings" in out.stdout and "Days: 6 requests" in out.stdout
    assert "Tools: 2 requests" in run("--tools", "--last", "2").stdout and "Tools: 3 requests" in run("--tools", "--filter", "recall").stdout
    shown = run("--show", "req00005", "--tab", "all").stdout
    assert all("===== %s =====" % t in shown for t in ("timeline", "summary", "tools", "errors", "reply"))


def test_calls_the_agent_runs_together_share_their_lines_and_their_time(glp):
    """Two call lines in a row are one run: a tool that closed the first at once gave it 0 s and no lines, and the
    last one the failure of whichever call it was."""
    r, = glp.parse([
        start("A1", "a1b2c3d4", "10:00:00"), row("A1", "10:00:01", "llm request", "Turn 1", "+1.00s"),
        row("A1", "10:00:02", "tool call", "deep_research · query=tides", "+2.00s", "🧰"),
        row("A1", "10:00:02", "tool call", "web_search · query=ferry", "+2.00s", "🧰"),
        row("A1", "10:00:05", "execution fail", "failure 1 (unknown) -> no results", "+5.00s", "❌"),
        row("A1", "10:00:06", "tool call", "⤷ repeated ×3", "+6.00s", "🧰"),
        row("A1", "10:00:08", "llm request", "Turn 2", "+8.00s"),
        row("A1", "10:00:09", "tool call", "recall", "+9.00s", "🧰"), row("A1", "10:00:09", "memory recall", "ferry", ""),
        end("A1", "10:00:12", "+12.0s"),
    ])
    assert [(c.name, c.secs, c.status, len(c.group)) for c in r.calls()] == [
        ("deep_research", 6.0, "failed", 2), ("web_search", 6.0, "failed", 2), ("recall", 3.0, "ok", 1)]     # the last: to the request's end
    assert r.failed_calls() == 1 and glp.where_time_went([r])[2] == 9.0
    assert "  3 tools" in glp.row_text(r) and "3 tool calls · 1 failed · about 9.00s" in "\n".join(t for _, t, _ in glp.request_lines(r, "tools", 100))
    assert "these 2 ran together: about 6.00s   failed" in "\n".join(t for _, t, _ in glp.request_lines(r, "tools", 100))
    table = {t.split()[0]: t.split() for _, t, _ in glp.tools_lines([r])[1:]}
    assert table["web_search"][1:5] == ["1", "1", "1", "0"] and table["recall"][1:4] == ["1", "1", "0"]      # together 1, failed 0: not its own


def test_a_message_with_a_pipe_keeps_its_end_and_an_error_past_midnight_its_day(glp):
    asked = lambda text: glp.parse([start("A1", "a1b2c3d4", "10:00:00"), row("A1", "10:00:01", "memory bus", "Hydrated context for: " + text)])[0].asked()
    assert asked("cat a.log | tr…") == "cat a.log | tr…" and asked("why does ls | s…") == "why does ls | s…"
    assert asked("a | tiers of cake | tiers v=- g…") == "a | tiers of cake" and asked("hi | tiers…") == "hi" and asked("hi |…") == "hi"
    reqs = glp.parse([start("A1", "a1b2c3d4", "23:59:50"), row("A1", "00:00:05", "upstream failed", "503", "+15.0s", "❌")])
    glp.put_dates(reqs, datetime.datetime(2026, 12, 24, 0, 1, 0))
    assert glp.errors_lines(reqs)[1][1].split()[:2] == ["12-24", "00:00:05"] and reqs[0].stamp() == "12-23 23:59:50"


def test_the_log_is_read_on_as_it_grows_and_a_running_request_is_found_again(glp, tmp_path):
    """A live view that read the file once would show a request as running for ever; one that took half a line
    would break the line in two."""
    path = tmp_path / "ghost-agent.log"
    first = [start("A1", "a1b2c3d4", "10:00:00"), row("A1", "10:00:01", "llm request", "Turn 1", "+1.00s")]
    path.write_text("\n".join(first) + "\n", encoding="utf-8")
    log = glp.Log(str(path))
    assert log.forward() and [r.state for r in log.requests] == ["running"] and not log.forward()
    was = log.requests[0]
    half = row("A1", "10:00:02", "tool call", "recall · query=the lighthouse keeper", "+2.00s", "🧰")
    with open(path, "a", encoding="utf-8") as f:
        f.write(half[:40])
    assert not log.forward() and len(log.requests[0].events) == 1                  # half a line waits for its end
    with open(path, "a", encoding="utf-8") as f:
        f.write(half[40:] + "\n" + row("**", "10:00:03", "idle cycle", "the agent's own line", icon="📡") + "\n" + end("A1", "10:00:04", "+4.00s") + "\n"
                + start("B2", "b2b2b2b2", "10:00:05") + "\n")
    assert log.forward()
    now = glp.same(log.requests, was)
    assert now is not was and now.state == "+4.00s" and now.events[1].text == "recall · query=the lighthouse keeper"
    assert [r.state for r in log.requests] == ["+4.00s", "running"] and [e.title for e in log.requests.own] == ["idle cycle"]
    assert glp.same(log.requests, glp.Request("ZZ", "nobody00", "09:00:00", "user", 117)) is None
    path.write_text(start("C3", "c3c3c3c3", "11:00:00") + "\n", encoding="utf-8")                # the agent started again: a new, shorter log
    assert log.forward() and [r.rid for r in log.requests] == ["c3c3c3c3"] and log.swapped


def test_the_live_tail_keeps_requests_apart_and_says_what_runs(glp):
    """A plain tail mixes the lines of two requests: here each opens with what was asked, closes with how it ended,
    and a line says whose lines come next when they are mixed."""
    reqs = glp.parse([
        row("**", "09:59:00", "idle cycle", "nothing to do", icon="📡"),
        start("A1", "a1b2c3d4", "10:00:00"), row("A1", "10:00:00", "request text", "when is high tide ?", "+0.01s", "📩"),
        row("A1", "10:00:01", "thinking", "look it up", "+1.00s", "💭"),
        start("B2", "probe-b2", "10:00:02", "probe", colour=159), row("B2", "10:00:02", "request text", "ferry times", "+0.01s", "📩", colour=159),
        row("A1", "10:00:03", "tool call", "web_search · query=tide " + "table " * 30, "+3.00s", "🧰"),
        row("B2", "10:00:04", "execution fail", "failure 1 -> no such file", "+2.00s", "❌", colour=159),
        row("B2", "10:00:05", "turn outcome", "failed · no tools · 3 chars", "+3.00s", "❌", colour=159), end("B2", "10:00:05", "+3.00s", "probe", colour=159),
        "👻 Ghost Agent",
        start("C3", "c3c3c3c3", "10:05:00"),
    ])
    glp.put_dates(reqs, datetime.datetime(2026, 12, 24, 10, 5, 30))
    a, b, c = reqs
    tail = glp.tail_lines(reqs.stream, 100)
    kinds = [k for k, _, _, _ in tail]
    texts = [t for _, t, _, _ in tail]
    assert kinds[0] == "text" and tail[0][2] is None and glp.gutter(None) == "·   " and glp.gutter(a) == "▌A1 "
    assert texts[kinds.index("start")] == "▛ A1  a1b2c3d4 · user · 10:00:00   when is high tide ?" and kinds[kinds.index("start") - 1] == "gap"
    assert not any(e is not None and e.title == "request text" for _, _, _, e in tail)          # the bar says it once
    assert [(t, r.rid) for k, t, r, _ in tail if k == "switch"] == [("┆ A1  when is high tide ?  (goes on)", "a1b2c3d4"), ("┆ B2  ferry times  (goes on)", "probe-b2")]
    assert "▙ B2  finished in 3.00s · failed · no tools · 3 chars" in texts and kinds[texts.index("▙ B2  finished in 3.00s · failed · no tools · 3 chars") + 1] == "gap"
    assert "═══ the agent started again ═══" in texts and kinds[-1] == "start" and "gap" not in (kinds[0], kinds[-1])
    assert not any(kinds[i] == kinds[i + 1] == "gap" for i in range(len(kinds) - 1))
    call = [t for k, t, r, e in tail if e is not None and e.title == "tool call"]
    assert len(call) > 1 and all(glp.width(t) <= 100 for t in texts) and call[1].startswith(" " * 20)      # wrapped under its own text
    assert [k for k, _, _, e in tail if e is not None and e.title in ("thinking", "execution fail")] == ["dim", "bad"]
    assert not any(e is not None and e.title == "thinking" for _, _, _, e in glp.tail_lines(reqs.stream, 100, thinking=False))
    assert [k for k, _, _, _ in glp.tail_lines(reqs.stream, 100, depth=1)] == ["start"] and glp.tail_lines([], 100) == []
    now = datetime.datetime(2026, 12, 24, 10, 5, 30)
    assert glp.status_line(reqs, now) == "● running: C3 c3c3c3c3 (30.0s)"          # A1 was cut off by the restart
    assert glp.status_line(reqs[:2], now) == "○ nothing is running · the last request finished at 10:00:05, 5m 25s ago"
    assert glp.status_line([], now) == "○ nothing is running"


def test_the_dashboard_says_what_runs_now_and_what_finished(glp):
    reqs = a_day_of_requests(glp)
    now = datetime.datetime(2026, 12, 24, 10, 5, 0)
    idle = glp.dash_lines(reqs, now, now - datetime.timedelta(seconds=30))
    assert idle[0][1] == "○ Nothing is running. The last request finished at 10:02:01, 2m 59s ago. · the log was last written 30.0s ago"
    assert [t[1].rid for _, _, t in idle if t] == ["c3c3c3c3", "probe-b2", "a1b2c3d4"]           # finished lately, newest first
    assert "3 requests · ok 1 · failed 1 · stopped 1" in "\n".join(t for _, t, _ in idle)
    more = glp.parse([
        start("D4", "d4d4d4d4", "10:04:00"), row("D4", "10:04:00", "memory bus", "Hydration ran, injected nothing for: when is high tide ? | tiers v=-"),
        row("D4", "10:04:10", "llm request", "Turn 1", "+10.0s"), row("D4", "10:04:20", "tool call", "web_search · query=tide", "+20.0s", "🧰"),
        row("**", "10:04:30", "idle cycle", "nothing to do", icon="📡"),
    ])
    glp.put_dates(more, now)
    live = glp.dash_lines(more, now, now, more.own)
    assert live[0][:2] == ("good", "● 1 request running · the log was last written 0.00s ago")
    kind, text, target = next(row for row in live if row[2])
    assert kind == "req" and target == ("request", more[0], None)
    assert text.split()[:7] == ["10:04:00", "D4", "d4d4d4d4", "user", "60.0s", "40.0s", "1"]     # running for a minute, quiet for 40 s
    assert text.endswith("when is high tide ?  ▸ tool call: web_search · query=tide")
    assert "No request has finished" in "\n".join(t for _, t, _ in live) and "idle cycle  nothing to do" in live[-1][1]
