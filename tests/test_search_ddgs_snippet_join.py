"""§4IO — ddgs strips every text() node of a result and joins them with no
separator: "Saturn <b>orbits</b> the Sun" arrives as "Saturnorbitsthe Sun"
(live 2026-09-18: the verifier parsed "29.45years", the user read glued
prose). `tools.search._patch_ddgs_snippet_join` replaces the join at
runtime while the installed library carries the defective idiom.

World where each pin fails: the patch is not applied before the first
engine call; the fixed join still strips nodes or fails to collapse runs;
the guard patches a library that no longer has the idiom (double-fixing an
unknown implementation); the patch is applied twice or raises.
"""
import ast
import inspect
import textwrap

import pytest

from ghost_agent.tools import search as S

DOC = ('<ul><li class="serp-item"><h3><a href="http://x">Saturn <b>facts</b></a></h3>'
       '<div class="text">Saturn <b>orbits</b> the Sun at <b>9.59 AU</b>,\n  with an <b>orbital</b> period of 29.45 years.</div></li></ul>')


@pytest.fixture
def fresh_state(monkeypatch):
    """Each pin starts with the library's ORIGINAL method and an unapplied state."""
    from ddgs.base import BaseSearchEngine
    original = None
    for klass in BaseSearchEngine.__mro__:
        cand = klass.__dict__.get("extract_results")
        # identity is not enough: a `search` module reloaded by another test in this worker
        # leaves a SECOND `_fixed_extract_results` object installed (§4IW suite run, 1 of 6
        # today) — recognise the patch by name and home, not by object
        if cand is not None and not (getattr(cand, "__name__", "") == "_fixed_extract_results"
                                     or str(getattr(cand, "__module__", "")).startswith("ghost_agent")):
            original = cand
            break
    if original is None:                                   # already patched in this process: rebuild the original from source
        pytest.skip("original ddgs method not recoverable in this process")
    monkeypatch.setattr(BaseSearchEngine, "extract_results", original)
    monkeypatch.setitem(S._ddgs_patch_state, "applied", None)
    return original


def test_installed_library_is_a_known_shape_and_the_patch_reads_whole(fresh_state):
    """Pre-9.16 ddgs stripped text() nodes ("Saturnorbitsthe Sun…"); 9.16 keeps them whole but
    still glues titles. Either way the installed library must be recognised (no warning at boot)."""
    from ddgs.engines.yandex import Yandex
    assert S._patch_ddgs_snippet_join() is True
    after = Yandex().extract_results(DOC)[0]
    assert after.body == "Saturn orbits the Sun at 9.59 AU, with an orbital period of 29.45 years."
    assert after.title == "Saturn facts" and after.href == "http://x"
    assert S._patch_ddgs_snippet_join() is True                         # idempotent


def test_guard_leaves_a_library_without_the_idiom_alone(fresh_state, monkeypatch):
    from ddgs.base import BaseSearchEngine

    def _other(self, html_text):                                        # a future release with a different join
        return []
    monkeypatch.setattr(BaseSearchEngine, "extract_results", _other)
    assert S._patch_ddgs_snippet_join() is False
    assert BaseSearchEngine.extract_results is _other                    # untouched


def test_patch_is_applied_before_the_first_engine_call():
    tree = ast.parse(textwrap.dedent(inspect.getsource(S._race_search_wave)))
    calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert "_patch_ddgs_snippet_join" in calls
    src = ast.unparse(tree)
    assert src.index("_patch_ddgs_snippet_join()") < src.index("DDGS(**kwargs)")


def test_fixed_join_collapses_runs_and_keeps_node_boundaries():
    class _Item:
        def __init__(self, parts): self.parts = parts
        def xpath(self, _v): return self.parts

    class _Tree:
        def __init__(self, items): self.items = items
        def xpath(self, _v): return self.items

    class _Res:
        pass

    class _Engine:
        items_xpath = "x"
        elements_xpath = {"body": ".//text()"}
        result_type = _Res
        def pre_process_html(self, h): return h
        def extract_tree(self, h): return _Tree([_Item(["Saturn ", "orbits", "  the\n Sun  "]), _Item(["no", "space"])])

    out = S._fixed_extract_results(_Engine(), "<html/>")
    assert [r.body for r in out] == ["Saturn orbits the Sun", "nospace"]   # the page's whitespace, no more, no less



def test_new_upstream_join_without_strip_is_still_patched(fresh_state, monkeypatch):
    """ddgs 9.16 dropped `.strip()` but still glues every heading into the title: the
    replacement (first_heading_parts) must still go in."""
    from ddgs.base import BaseSearchEngine

    def extract_results(self, html_text):                               # the 9.16 shape, verbatim join
        for item in []:
            data = " ".join("".join(item.xpath(value)).split())        # noqa: F821
            result.__setattr__(key, data)                               # noqa: F821
            results.append(result)                                      # noqa: F821
    monkeypatch.setattr(BaseSearchEngine, "extract_results", extract_results)
    assert S._patch_ddgs_snippet_join() is True
    assert BaseSearchEngine.extract_results is S._fixed_extract_results


def test_join_line_alone_is_not_enough_to_patch(fresh_state, monkeypatch):
    """A release keeping the join line but changing the rest is unknown: left alone."""
    from ddgs.base import BaseSearchEngine

    def extract_results(self, html_text):
        for item in []:
            data = " ".join("".join(item.xpath(value)).split())        # noqa: F821
            yield data
    monkeypatch.setattr(BaseSearchEngine, "extract_results", extract_results)
    assert S._patch_ddgs_snippet_join() is False
    assert BaseSearchEngine.extract_results is extract_results


YAHOO_TWO_HEADINGS = (
    '<div class="relsrch"><div class="compTitle"><h3><a href="http://w">What is the Boiling Point of '
    'Water? - WorldAtlas</a></h3><h3><a href="http://w2">Boiling Point by Altitude</a></h3>'
    '<a href="http://w">l</a></div><div class="compText"><p>Water boils at 100 °C.</p></div></div>')


def test_installed_engine_title_keeps_only_the_first_heading(fresh_state):
    """The reason the patch stays after ddgs 9.16: the real engine still glues every heading."""
    from ddgs.engines.yahoo import Yahoo
    before = Yahoo().extract_results(YAHOO_TWO_HEADINGS)[0]
    assert "WorldAtlasBoiling" in before.title.replace(" ", "")       # the unpatched glue
    assert S._patch_ddgs_snippet_join() is True
    after = Yahoo().extract_results(YAHOO_TWO_HEADINGS)[0]
    assert after.title == "What is the Boiling Point of Water? - WorldAtlas"
    assert after.body == "Water boils at 100 °C."
