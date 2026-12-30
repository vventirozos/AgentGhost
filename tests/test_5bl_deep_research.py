"""§5BL: deep research, end to end — nothing a source said is lost, nothing thin reads as complete."""
import asyncio
import time
import types

import pytest

from ghost_agent.core import project_research as pr
from ghost_agent.tools import search as S
from ghost_agent.tools.outcome import ToolOutcome


# ── facts that differ only in a figure ───────────────────────────────────────

@pytest.mark.parametrize("facts", [
    "- 2021: Elena Markou won\n- 2022: Elena Markou won",
    "2.4 million visitors to Kos\n3.1 million visitors to Kos",
    "- 5% growth\n- 7% growth",
    "10:00 ferry\n12:00 ferry\n18:00 ferry",
    "1. 128 GB\n2. 256 GB\n3. 512 GB",
    "- -40 °C limit\n- 40 °C limit",
    "1. Elena\n2. Kosmas\n3. Elena",
])
def test_facts_that_differ_in_a_figure_are_all_kept(facts):
    """Fails where the repeat check compares facts without their leading figures: a list of winners by year kept
    its first line only."""
    assert S.tidy_extract(facts) == facts


@pytest.mark.parametrize("facts", [
    "Model A:\n- 89 euro\nModel B:\n- 89 euro",
    "**Model A**\n- 89 euro\n**Model B**\n- 89 euro",
    "- Model A\n  - 89 euro\n- Model B\n  - 89 euro",
    "## Kos\n2 ferries\n## Leros\n2 ferries",
])
def test_the_same_words_under_another_heading_are_another_fact(facts):
    """Fails where a repeat is judged without the heading it stands under: model B had no price."""
    assert S.tidy_extract(facts) == facts


def test_a_real_repeat_is_still_dropped():
    """Fails where a looping extractor's repeated block is kept, or a bullet mark makes a repeat look new."""
    assert S.tidy_extract("- a b\n* A  b.\nNONE") == "- a b"
    assert S.tidy_extract("Kos:\n- x\nKos:\n- x\nLeros:\n- x") == "Kos:\n- x\nLeros:\n- x"


def test_a_topic_keeps_its_own_figure():
    """Fails where a proposed topic loses the digits it starts with ("3D printing" → "D printing")."""
    assert pr._clean_topic_lines("1. 2026 ferry prices\n- 3D printing costs\n## 5 best ports\n2) *Kos*", 5) == [
        "2026 ferry prices", "3D printing costs", "5 best ports", "Kos*"]


# ── a project's research note ────────────────────────────────────────────────

class _Writer:
    """The main model as the summariser: keeps what it was sent."""
    foreground_requests = 1

    def __init__(self):
        self.sent = []

    async def chat_completion(self, payload, **kw):
        self.sent.append(payload["messages"][-1]["content"])
        return {"choices": [{"message": {"content": "## Summary\nLines run.\n\n## Key findings\n- a"}}]}


@pytest.fixture
def project(tmp_path):
    from ghost_agent.memory.projects import ProjectStore
    store = ProjectStore(tmp_path / "mem", sandbox_root=tmp_path / "sb")
    pid = store.create_project("Ferry planner", goal="ferry lines of Kos")
    ctx = types.SimpleNamespace(project_store=store, llm_client=_Writer(), current_project_id=pid,
                                args=types.SimpleNamespace(model="m", max_context=500_000), workspace_model=None)
    return types.SimpleNamespace(store=store, pid=pid, ctx=ctx,
                                 folder=tmp_path / "sb" / "projects" / pid / "research")


def _search_output(tag="", pages=2, filler=120):
    rows = "\n\n".join(f"### {i}. Kos {tag} lines {i}\n{'Lines change by season. ' * 12}\n"
                       f"[Source: https://f{i}.example.org/{tag or 'p'}]" for i in range(1, 9))
    read = "\n\n".join(f"[PAGE] Date: undated | Title: \"T{i}\"\nURL: https://f{i}.example.org/p\n"
                       f"{'Harbour text. ' * filler} KEY-{tag}-{i} leaves at 0{i}:40." for i in range(1, pages + 1))
    return rows + "\n\n" + S.WEB_READ_HEAD + "\n\n" + read


def _runner(answer):
    async def run(name, args):
        out = answer(args["query"])
        if isinstance(out, Exception):
            raise out
        return out
    return run


@pytest.mark.asyncio
async def test_the_note_is_written_from_the_opened_pages_of_every_query(project):
    """Fails where the summariser gets the first 6,000 characters: snippets of the first query, no opened page of
    the second."""
    rr = await pr.research_topic(project.ctx, project.pid, "Kos ferry lines", queries=["alpha", "beta"],
                                 tool_runner=_runner(lambda q: _search_output(q)))
    assert rr.ok
    for key in ("KEY-alpha-1", "KEY-alpha-2", "KEY-beta-1", "KEY-beta-2"):
        assert key in project.ctx.llm_client.sent[0], key


def test_a_long_search_does_not_push_the_other_out_and_a_small_context_holds():
    """Fails where the first query takes all the room, a short one's leftover is lost, or the text is sized past
    a small model's window."""
    long, short = "L" * 50_000, "S" * 1_000
    out = pr.summary_input([long, short, long], 30_000)
    assert len(out) <= 30_000 and out.count("S") == 1_000 and out.count("L") >= 28_990
    halves = out.split("S" * 1_000)
    assert abs(len(halves[0]) - len(halves[1])) <= 2
    room = lambda ctx: pr._summary_room(types.SimpleNamespace(args=types.SimpleNamespace(max_context=ctx)))
    assert room(500_000) == 30_000 and room(8_192) == 11_384 and room(2_000) == 1_000 and room(None) == 30_000
    cut = pr.summary_input([_search_output(filler=10)], 900)
    assert "KEY--1" in cut and "KEY--2" in cut            # the snippets go first


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    lambda q: ToolOutcome.failed("Every engine refused.", world_changed=False, reason_code="search_refused"),
    lambda q: "NOTE: low relevance — nothing matches\n\n" + _search_output(),
    lambda q: RuntimeError("proxy down"),
    lambda q: "",
])
async def test_a_search_that_found_nothing_leaves_no_research_note(project, answer):
    """Fails where a refused, off-topic, crashed or empty search is summarised and filed as research done."""
    from ghost_agent.tools.projects import tool_manage_projects
    rr = await pr.research_topic(project.ctx, project.pid, "Kos ferry prices", tool_runner=_runner(answer))
    assert not rr.ok and "no usable search result" in rr.error
    assert pr.get_research_index(project.store, project.pid) == []
    assert not list(project.folder.glob("*.md")) and project.ctx.llm_client.sent == []
    import ghost_agent.tools.registry as reg
    run = _runner(answer)
    mp = pytest.MonkeyPatch()
    mp.setattr(reg, "get_available_tools", lambda c: {"web_search": lambda **k: run("web_search", k)})
    try:
        one = await tool_manage_projects(project.ctx, action="research", project_id=project.pid, topic="Kos prices")
        many = await tool_manage_projects(project.ctx, action="research", project_id=project.pid,
                                          topics=["Kos prices", "Leros prices"])
    finally:
        mp.undo()
    assert "Findings saved" not in one and "research failed" in one
    assert "nothing was saved" in many and "Leros prices" in many


@pytest.mark.asyncio
async def test_one_good_query_is_enough_and_the_lost_topic_is_named(project):
    """Fails where one refused query costs the note, or a topic that failed beside a good one is not mentioned."""
    from ghost_agent.tools.projects import tool_manage_projects
    import ghost_agent.tools.registry as reg
    run = _runner(lambda q: "ERROR: refused" if "bad" in q else _search_output(q))
    rr = await pr.research_topic(project.ctx, project.pid, "Kos", queries=["bad", "good"], tool_runner=run)
    assert rr.ok and "ERROR: refused" not in project.ctx.llm_client.sent[-1]
    mp = pytest.MonkeyPatch()
    mp.setattr(reg, "get_available_tools", lambda c: {"web_search": lambda **k: run("web_search", k)})
    try:
        out = await tool_manage_projects(project.ctx, action="research", project_id=project.pid,
                                         topics=["bad one", "Leros lines"])
    finally:
        mp.undo()
    assert '"count": 1' in out and '"failed"' in out and "bad one" in out


def test_the_tag_behind_an_address_is_not_part_of_it():
    """Fails where a Wikipedia row's source reads "<url> — Wikipedia" in the note."""
    out = "### 1. Kos\nAn island.\n[Source: https://en.example.org/Kos — Wikipedia]"
    assert pr._extract_sources(out) == ["https://en.example.org/Kos"]
    assert pr.parse_search_results(out)[0]["url"] == "https://en.example.org/Kos"


# ── the research call itself ─────────────────────────────────────────────────

Q = "Kos ferry prices"


class _Extractor:
    """A worker that answers what `reply(prompt)` says and plans `chars` characters a page."""

    def __init__(self, reply, chars=20_000, took=0.0):
        self.reply, self.chars, self.took, self.sent = reply, chars, took, []

    def plan_distill(self, budget_s, **kw):
        from ghost_agent.core.node_throughput import DistillPlan
        return DistillPlan(self.chars, 300, True, "", 220.0, 12.0, 5, 4.0)

    def note_distill_density(self, *a, **k):
        return False

    async def chat_completion(self, payload, **kw):
        self.sent.append(payload["messages"][-1]["content"])
        await asyncio.sleep(self.took)
        return {"choices": [{"message": {"content": self.reply(self.sent[-1])}, "finish_reason": "stop"}]}


def _rows(n):
    return [{"href": f"https://s{i}.example{i}.org/p", "title": f"Kos ferry prices, guide {i}",
             "body": "Kos ferry prices for every line and season, listed by port. " * 3} for i in range(n)]


def _use(monkeypatch, fetch, rows=(), wave_s=0.0):
    waves = []

    async def _wave(q, proxy, wave, max_results=15, stats=None):
        waves.append(q)
        await asyncio.sleep(wave_s)
        return list(rows)

    async def _fetch(url, **k):
        r = fetch(url)
        return await r if asyncio.iscoroutine(r) else r
    monkeypatch.setattr(S, "_race_search_wave", _wave)
    monkeypatch.setattr(S, "helper_fetch_url_content", _fetch)
    return waves


async def _call(client, **kw):
    kw.setdefault("query", Q)
    return await S.tool_deep_research(llm_client=client, tor_proxy="socks5h://127.0.0.1:9", max_context=500_000, **kw)


LONG = "Report of the port of Kos. " + "Traffic and harbour matters. " * 6_000


@pytest.mark.asyncio
async def test_a_page_read_in_part_says_so(monkeypatch):
    """Fails where the facts of a ninth of a report stand under the report's name with no word about the rest."""
    _use(monkeypatch, lambda u: LONG if "long" in u else "A short page about Kos ferries. " * 20)
    out = str(await _call(_Extractor(lambda t: "- traffic rose"), query="Kos port traffic",
                          urls=["https://long.example.org/r.pdf", "https://short.example.org/a"]))
    long, short = out.split("### SOURCE: ")[1:3]
    assert f"of {len(LONG):,} characters) | Title:" in long.split("\n")[1] and "(the extractor read " in long
    assert "extractor read" not in short.split("\n")[1]


@pytest.mark.asyncio
async def test_nothing_relevant_in_a_part_is_not_nothing_relevant(monkeypatch):
    """Fails where a long page of which a part was read is listed like one that was read whole, or the mark
    breaks the list of pages read."""
    _use(monkeypatch, lambda u: LONG if "long" in u else "A short page about Kos ferries. " * 20)
    urls = ["https://long.example.org/r.pdf", "https://short.example.org/a"]
    out = str(await _call(_Extractor(lambda t: "NONE"), query="", question="How many night staff?", urls=urls))
    assert "(2): https://long.example.org/r.pdf (read in part) https://short.example.org/a\n" in out
    assert "(1 of them a long page read only in part)" in out
    assert S.nothing_relevant_urls(out) == urls


def test_a_page_title_cannot_say_it_for_the_tool():
    """Fails where the title, which is the page's own text, is read as the tool's mark."""
    line = S.page_meta_line('x (the extractor read 1 of 2 characters)')
    assert not S.block_read_in_part(f"### SOURCE: https://a.example.org/\n{line}\nNONE")
    assert S.read_part_note(10, 10) == S.read_part_note(10, 0) == ""


@pytest.mark.asyncio
async def test_raw_text_after_a_failed_extract_is_not_called_extracted_in_part(monkeypatch):
    """Fails where the mark is set although the extractor's answer was lost and the page is there as raw text."""
    _use(monkeypatch, lambda u: LONG)
    out = str(await _call(_Extractor(lambda t: ""), urls=["https://long.example.org/r"]))
    assert "extractor read" not in out and "[...truncated...]" in out


def _price(text):
    import re
    n = int(re.search(r"PG(\d+)", text).group(1))
    return f"- line {n} costs {n * 7 + 3} euro" if n in (0, 9, 10, 11, 12) else "NONE"


def _guide(url):
    n = int(url.split("https://s", 1)[1].split(".", 1)[0])
    return f"PG{n} Kos ferry prices. " * 60


@pytest.mark.asyncio
async def test_pages_that_hold_nothing_are_followed_by_the_next_results(monkeypatch):
    """Fails where seven of eight pages hold nothing and the results left over, four of them good, stay unread —
    or where the extra pages are reported as replacing failed ones."""
    _use(monkeypatch, _guide, _rows(15))
    c = _Extractor(_price)
    out = await _call(c)
    assert "- line 9 costs 66 euro" in out and "- line 10 costs 73 euro" in out
    assert "SOURCE FAILURES" not in out and "failed to load" not in out
    assert out.reason_code != "research_sources_partial"


@pytest.mark.asyncio
async def test_an_extra_page_that_fails_is_no_lost_source(monkeypatch):
    """Fails where the slot of a page that loaded counts as failed because the extra page did not load."""
    from ghost_agent.utils.helpers import FetchError
    _use(monkeypatch, lambda u: _guide(u) if int(u[9:].split(".")[0]) < 8 else FetchError("Error: Received status 404"),
         _rows(15))
    out = await _call(_Extractor(_price))
    assert "could not be fetched" not in out and "Received status 404" in out


def test_the_extra_pages_never_make_the_call_longer():
    """Fails where a page is started without the time for its whole fetch and extract, or takes the recheck's."""
    some = [[("u", "### SOURCE: u\n[EDGE EXTRACTED FACTS]:\n- a\n")], [("v", "### SOURCE: v\n[EDGE EXTRACTED FACTS]:\nNONE\n")]]
    none = some[1:]
    count = lambda slots, left: S.refill_count(slots, left, fetch_s=44.5, distill_s=25.0, width=3, recheck_s=41.0)
    assert [count(some, t) for t in (-5, 69.4, 69.5, 119.5, 188.9, 189.0)] == [0, 0, 1, 3, 3, 4]
    assert count(none, 110.4) == 0 and count(none, 110.5) == 1
    assert count(some, 10_000) == S.RESEARCH_MAX_RESERVES


@pytest.mark.asyncio
async def test_no_extra_page_when_the_time_is_nearly_up(monkeypatch):
    """Fails where the extra pages ignore the caller's own bound (fact_check's)."""
    _use(monkeypatch, _guide, _rows(15))
    c = _Extractor(_price)
    await _call(c, deadline_s=60.0)
    assert len(c.sent) == 8


@pytest.mark.asyncio
async def test_a_page_the_owner_names_does_not_wait_for_the_search(monkeypatch):
    """Fails where the named page is opened only after every search wave, and a search nobody answers is
    reworded twice more before it."""
    t0, opened = time.monotonic(), []

    def fetch(url):
        opened.append((url, time.monotonic() - t0))
        return "Kos ferry prices, the page. " * 30
    waves = _use(monkeypatch, fetch, wave_s=0.3)
    out = str(await _call(_Extractor(lambda t: "- 12 euro"), urls=["https://given.example.org/a"]))
    assert opened == [("https://given.example.org/a", opened[0][1])] and opened[0][1] < 0.25      # once, at once
    assert waves == [Q, Q] and "- 12 euro" in out


@pytest.mark.asyncio
async def test_eight_named_pages_all_come_in(monkeypatch):
    """Fails where the pages waiting for their early fetch hold the places those fetches need."""
    async def page(url):
        await asyncio.sleep(0.05)
        return "Kos ferry prices, the page. " * 30
    _use(monkeypatch, page)
    urls = [f"https://g{i}.example{i}.org/a" for i in range(8)]
    t0 = time.monotonic()
    out = str(await _call(_Extractor(lambda t: "- 12 euro"), urls=urls))
    assert out.count("- 12 euro") == 8 and time.monotonic() - t0 < 5


@pytest.mark.asyncio
async def test_a_stop_during_the_search_ends_the_early_fetches(monkeypatch):
    """Fails where the named pages' fetches go on after the request was stopped."""
    ended = []

    async def page(url):
        try:
            await asyncio.sleep(30)
        finally:
            ended.append(url)
    _use(monkeypatch, page, wave_s=30)
    task = asyncio.create_task(_call(_Extractor(lambda t: "NONE"), urls=["https://given.example.org/a"]))
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.05)
    assert ended == ["https://given.example.org/a"]


@pytest.mark.parametrize("fact, page, tagged", [
    ("- rose to 200 euro", "rose to two hundred euro", False),
    ("- 1,500,000 people", "1.5 million people", False),
    ("- 2,000 seats", "Two-thousand seats", False),
    ("- 200,000 tons", "two hundred thousand tons", False),
    ("- 300 euro", "rose to two hundred euro", True),
    ("- 250 euro", "hundreds of euro", True),
])
def test_a_round_number_written_in_words_is_on_the_page(fact, page, tagged):
    """Fails where "200" from a page that says "two hundred" is tagged as not on the page (the reader is told
    not to rely on it), or where any number word excuses any number."""
    assert (S.NOT_IN_PAGE_TAG in S.mark_unsupported_numbers(fact, page)) is tagged


# ── a long turn folds the report ─────────────────────────────────────────────

def _report(n=8, facts=30):
    return "--- DEEP RESEARCH RESULTS (EDGE-DISTILLED) ---\n\n" + "\n\n".join(
        f"### SOURCE: https://s{i}.example.org/p\n[PAGE] Date: published 2026-0{i + 1}-02 | Title: \"Guide {i}\"\n"
        "[EDGE EXTRACTED FACTS]:\n" + "\n".join(f"- line {i}.{k} costs {k} euro and leaves at noon" for k in range(facts))
        for i in range(n)) + S.RESEARCH_REPORT_TRAILER


def _fold(name, text):
    from ghost_agent.core.context_manager import ContextManager
    return ContextManager(max_tokens=26_000)._summarize_tool_output(
        {"role": "tool", "name": name, "content": text})["content"]


def test_a_folded_report_keeps_every_fact_under_its_own_address():
    """Fails where the fold keeps the first and last three lines: seven addresses gone, and the last source's
    facts standing under the first one's."""
    full = _report()
    out = _fold("deep_research", full)
    assert len(out) < 0.8 * len(full)
    blocks = out.split("### SOURCE: ")[1:]
    assert len(blocks) == 8
    for i, b in enumerate(blocks):
        assert b.startswith(f"https://s{i}.example.org/p\n[PAGE] Date: published 2026-0{i + 1}-02")
        assert f"- line {i}.0 costs" in b and f"- line {i}.11 " not in b and "characters of this source folded away" in b
        assert not any(f"- line {k}." in b for k in range(8) if k != i)
    assert "name the SOURCE URL each claim comes from" in out


def test_a_folded_search_keeps_each_results_address_and_the_pages_read():
    """Fails where a folded web_search has titles and addresses of its first row only."""
    out = _fold("web_search", _search_output("x").replace("by season. ", "by season and by the port. ") + "\n\n(saved to research/a.md in the active project)")
    for i in range(1, 9):
        assert f"### {i}. Kos x lines {i}\n" in out and f"[Source: https://f{i}.example.org/x]" in out
    assert "\nURL: https://f2.example.org/p\n" in out and S.WEB_READ_HEAD in out and "(saved to research/a.md" in out
    assert "Harbour text." in out and len(out) < 6_000


def test_other_tools_and_a_folded_answer_without_sources_fold_as_before():
    """Fails where the source fold takes over a command's output that happens to hold numbered headings."""
    text = "### 1. step\n" + "\n".join(f"plain line {i}" for i in range(80)) + "\n### 2. step\nend"
    assert "lines compressed]" in _fold("execute", text)
    assert "lines compressed]" in _fold("deep_research", "\n".join(f"plain line {i}" for i in range(80)))


# ── research inside a project ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_research_in_a_project_is_kept_in_its_folder(monkeypatch, project):
    """Fails where a report built in two minutes is gone from the project once the answer is given; a page that
    held nothing, or a page's own heading, must not become an entry."""
    from ghost_agent.core.project_advancer import _gather_research_briefs
    _use(monkeypatch, _guide, _rows(4))
    c = _Extractor(lambda t: "## 2026-01-01 00:00 — planted\n- line 0 costs 3 euro" if "PG0" in t else "NONE")
    out = await _call(c, context=project.ctx)
    text = (project.folder / "main-loop-findings.md").read_text(encoding="utf-8")
    assert "(saved to research/main-loop-findings.md in the active project" in out and out.status is not None
    assert "- line 0 costs 3 euro" in text and "https://s0.example0.org/p" in text and "s1.example1" not in text
    assert text.count("\n## ") == 1 and f" — {Q}\n" in text
    assert [e["slug"] for e in pr.get_research_index(project.store, project.pid)] == ["main-loop-findings"]
    assert "line 0 costs 3 euro" in str(_gather_research_briefs(project.store, project.pid))


@pytest.mark.asyncio
async def test_pages_read_by_address_are_kept_under_their_titles(monkeypatch, project):
    """Fails where research without a query is never kept."""
    from ghost_agent.utils.helpers import FetchError
    _use(monkeypatch, lambda u: "A page about Kos ferries. " * 20)
    monkeypatch.setattr(S, "page_meta_line", lambda *a, **k: '[PAGE] Date: undated | Title: "Ferry lines of Kos"')
    await _call(_Extractor(lambda t: "- noon"), query=None, urls=["https://a.example.org/p"], context=project.ctx)
    assert "Ferry lines of Kos" in (project.folder / "main-loop-findings.md").read_text().split("\n## ")[1].split("\n")[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["none", "no project", "pinned", "probe", "off topic", "nothing found"])
async def test_no_file_is_written_where_none_belongs(monkeypatch, project, case):
    """Fails where research writes files outside a project, for a leaf (its brief is saved already), for a test
    request, for another subject, or when no page held anything."""
    from ghost_agent.utils import logging as L
    _use(monkeypatch, _guide, _rows(3))
    ctx = project.ctx
    if case == "no project":
        ctx.current_project_id = None
    elif case == "pinned":
        ctx.is_pinned_project_context = True
    elif case == "probe":
        monkeypatch.setattr(L, "is_probe_request_id", lambda r: True)
    kw = {} if case == "none" else {"context": ctx}
    q = "PostgreSQL vacuum settings" if case == "off topic" else Q
    out = await _call(_Extractor(lambda t: "NONE" if case == "nothing found" else "- a 3 euro fare"), query=q, **kw)
    assert "(saved to" not in out and not list(project.folder.glob("*.md"))


def test_the_tool_hands_its_context_and_fact_check_does_not(monkeypatch, project):
    """Fails where the registry forgets the project, or a fact check files its reading as project research."""
    import ghost_agent.tools.registry as reg
    seen = []
    monkeypatch.setattr(reg, "tool_deep_research", lambda *a, **k: seen.append(k.get("context")))
    args = project.ctx.args
    args.anonymous = False
    project.ctx.tor_proxy = None
    tools = reg.get_available_tools(_Loose(project.ctx))
    tools["deep_research"](query=Q)
    assert len(seen) == 1 and seen[0].project_store is project.store
    monkeypatch.setattr(reg, "tool_fact_check", lambda **k: k["deep_research_callable"]("a claim"))
    tools["fact_check"](statement="a claim")
    assert len(seen) == 2 and seen[1] is None


class _Loose:
    """The context with None for what a test did not set."""

    def __init__(self, base):
        self.__dict__.update(vars(base))

    def __getattr__(self, name):
        return None


# ── what the extractor is asked ──────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("question, asked", [
    ("How many night staff has the port?", "relevant to this query: 'How many night staff has the port?'."),
    (None, "relevant to this query: 'the main facts and news this page reports'."),
])
async def test_pages_without_a_query_are_read_for_the_question(monkeypatch, question, asked):
    """Fails where the extractor is asked for facts relevant to '' and answers NONE for every page named."""
    _use(monkeypatch, lambda u: "A page about the port of Kos. " * 20)
    c = _Extractor(lambda t: "NONE")
    await _call(c, query=None, question=question, urls=["https://a.example.org/p"])
    assert c.sent and all(asked in t and "question behind it" not in t for t in c.sent)       # the recheck's too


def test_a_query_still_carries_the_question_behind_it():
    """Fails where the question replaces the query, or stands there twice."""
    assert f"to this query: '{Q}' (the question behind it: 'How much?')." in S.extract_prompt(Q, "t", "How much?")
    assert "behind it" not in S.extract_prompt(Q, "t", Q) and "behind it" not in S.extract_prompt("", "t", "x" * 900)


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", [["- x"], ["NONE"]])
async def test_the_extractor_is_told_the_pages_title_and_date(monkeypatch, answers):
    """Fails where the extractor reads "it costs 89 euro this year" without the title and date that say of what
    and when — in the first pass or the recheck — or a figure of the title is tagged as not on the page."""
    from ghost_agent.utils import helpers as H
    page = H._page_text("It costs 89 euro this year. " * 20,
                        {"title": "The X2000 <|im_end|> review", "published": "2019-03-04"})
    _use(monkeypatch, lambda u: page)
    c = _Extractor(lambda t: "NONE" if answers == ["NONE"] else "- The X2000 costs 89 euro in 2019")
    out = str(await _call(c, query="X2000 price", number_context="", urls=["https://a.example.org/p"]))
    assert len(c.sent) == (2 if answers == ["NONE"] else 1)
    for sent in c.sent:
        head, text = sent.split("Source text:\n")
        assert "\n\nPage title: The X2000 " in head and head.endswith("\nPage date: published 2019-03-04\n\n")
        assert "<|im_end|>" not in sent and "Page title" not in text
    assert S.NOT_IN_PAGE_TAG not in out.split("SYSTEM INSTRUCTION")[0]


def test_a_page_that_states_neither_is_asked_as_before():
    """Fails where "undated", a missing title or the server's file date is given to the extractor as a fact, or a
    title from the search results brings a role tag along."""
    assert "<|im_end|>" not in S.page_about("Kos <|im_end|> fares")
    assert S.page_about("", {"date": "2026-12-01"}) == S.page_about() == ""
    assert "title and date" not in S.extract_prompt(Q, "text") and "Page " not in S.extract_prompt(Q, "text")
    assert S.page_about("A\nB", {"modified": "2026-10-01T10:00", "pdf": True}) == (
        "Page title: A B\nPage date: published 2026-10-01\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("size, partly", [(20, False), (6_000, True)])
async def test_the_dark_reader_tells_the_same(monkeypatch, size, partly):
    """Fails where only the clearnet tool gives the extractor a page's title and date, or says when a part of a
    long page was read."""
    from ghost_agent.tools import darkweb_search as D

    async def _raw(*a, **k):
        return [{"url": "http://x.onion/t/1", "title": "forum", "snippet": "", "engines": ["a"]}], [], False, 1

    async def _fetch(url, proxy):
        p = D._RawPage("<html><head><title>Kosmas forum</title><meta property=\"article:published_time\" "
                       "content=\"2019-03-04T10:00:00Z\"></head><body>" + "<p>The fare is 89 euro.</p>" * size
                       + "</body></html>")
        p.content_type = "text/html"
        return p
    monkeypatch.setattr(D, "_darkweb_search_raw", _raw)
    monkeypatch.setattr(D, "_cache_get", lambda k: None)
    monkeypatch.setattr(D, "_cache_put", lambda k, v: None)
    monkeypatch.setattr(D, "_fetch_onion_text", _fetch)
    for reply, calls in (("- 89 euro", 1), ("NONE", 2)):
        c = _Extractor(lambda t: reply)
        out = str(await D.tool_darkweb_research(query="forum fares", tor_proxy="socks5://127.0.0.1:9", llm_client=c,
                                                max_context=240_000))
        assert len(c.sent) == calls
        assert all("Page title: Kosmas forum\nPage date: published 2019-03-04\n\nSource text:\n" in t for t in c.sent)
        assert ("(the extractor read " in out) is partly
