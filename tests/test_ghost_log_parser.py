"""bin/ghost.log.parser (2026-12-23): the console log, request by request. The log lines here are made up; each test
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
    assert "".join(t.strip() for k, t in lines if k == "text").count("x") == 300, "a long word is cut into lines, not lost"
    assert "dim" not in [k for k, _ in glp.detail_lines(r, 60, thinking=False)]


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
