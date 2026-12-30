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
