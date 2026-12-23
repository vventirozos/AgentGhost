"""§4ZS: the image texts say what the node really is.

The tool description, the system prompt and the tool's results named Qwen-Image-2.1, "about 4 / 6
minutes" and a really transparent background. With the pool on a faster model without transparency
(2026-12-23) the model planned and worded its replies from false text. The launcher now states the
node; with nothing set every text stays as written."""
import importlib

import pytest

from ghost_agent.utils import image_node as N

ENV = ("GHOST_IMAGE_NODE_MODEL", "GHOST_IMAGE_GENERATE_SECONDS", "GHOST_IMAGE_EDIT_SECONDS",
       "GHOST_IMAGE_TRANSPARENT")
OLD = ("one image takes about 4 minutes on the node (about 6 with `subjects`); an edit takes about 6 MINUTES; "
       "A generation takes about 4 MINUTES; the call takes about 6 minutes, about 13 with the second render; "
       "(up to ~20 when the layout check re-renders); model (Qwen-Image-2.1); another take (~4 min), not; (an edit, ~6 min). "
       "set `transparent` to true — the result is a PNG whose background is really transparent; describe only "
       "the subject. true = a PNG with a REALLY transparent background (alpha channel) around the subject — for")


@pytest.fixture
def unset(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_nothing_set_changes_nothing(unset):
    assert N.node_words(OLD) == OLD
    assert (N.model_name(), N.seconds("generate"), N.seconds("edit"), N.transparent()) == (
        "Qwen-Image-2.1", 245.0, 375.0, True)


def test_a_fast_node_without_transparency_is_described_as_it_is(unset):
    unset.setenv("GHOST_IMAGE_NODE_MODEL", "FLUX.2 klein 4B")
    unset.setenv("GHOST_IMAGE_GENERATE_SECONDS", "45")
    unset.setenv("GHOST_IMAGE_EDIT_SECONDS", "90")
    unset.setenv("GHOST_IMAGE_TRANSPARENT", "0")
    out = N.node_words(OLD)
    assert "one image takes under a minute on the node (about a minute and a half with `subjects`)" in out
    assert "an edit takes about a minute and a half;" in out and "A generation takes under a minute;" in out
    assert "the call takes about a minute and a half, about 4 minutes with the second render" in out
    assert "(up to 5 minutes when the layout check re-renders)" in out
    assert "model (FLUX.2 klein 4B)" in out
    assert "another take (under a minute), not; (an edit, about a minute and a half). " in out
    assert "cannot make a transparent background" in out and "comes back opaque and the result says so" in out
    assert "plain" not in out                      # nothing promises what the background will be
    for gone in ("Qwen", "6 minutes", "6 MINUTES", "4 MINUTES", "about 13", "~20", "~4 min", "~6 min", "really transparent",
                 "REALLY transparent"):
        assert gone not in out, gone


@pytest.mark.parametrize("secs,words", [(20, "under a minute"), (49.9, "under a minute"), (50, "about a minute"),
                                        (75, "about a minute"), (76, "about a minute and a half"),
                                        (105, "about a minute and a half"), (106, "about 2 minutes"),
                                        (245, "about 4 minutes"), (375, "about 6 minutes"), (780, "about 13 minutes")])
def test_a_duration_in_words(secs, words):
    assert N.about(secs) == words


@pytest.mark.parametrize("value", ["", "abc", "0", "-5", "4", "99999", "nan", "inf"])
def test_an_unusable_number_keeps_the_default(unset, value):
    unset.setenv("GHOST_IMAGE_EDIT_SECONDS", value)
    unset.setenv("GHOST_IMAGE_GENERATE_SECONDS", value)
    assert (N.seconds("edit"), N.seconds("generate")) == (375.0, 245.0)
    assert N.node_words(OLD) == OLD


def test_each_fact_moves_alone(unset):
    unset.setenv("GHOST_IMAGE_TRANSPARENT", "0")
    out = N.node_words(OLD)
    assert "about 4 minutes" in out and "Qwen-Image-2.1" in out and "really transparent" not in out
    unset.delenv("GHOST_IMAGE_TRANSPARENT")
    unset.setenv("GHOST_IMAGE_NODE_MODEL", "  X-1  ")
    out = N.node_words(OLD)
    assert "model (X-1)" in out and "about 6 minutes" in out and "really transparent" in out
    assert N.node_words("") == "" and N.node_words(None) is None


def _texts(monkeypatch, **env):
    """The system prompt, the tool's schema texts and the tool module, as a boot with `env` builds them."""
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from ghost_agent.core import prompts
    from ghost_agent.tools import image_gen, registry
    importlib.reload(prompts)
    importlib.reload(image_gen)
    from unittest.mock import MagicMock
    ctx = MagicMock()
    ctx.llm_client.image_gen_clients = ["http://n.invalid"]
    fn = next(t for t in registry.get_active_tool_definitions(ctx)
              if t.get("function", {}).get("name") == "image_generation")["function"]
    schema = fn["description"] + " ".join(p.get("description", "") for p in fn["parameters"]["properties"].values())
    return prompts.SYSTEM_PROMPT, schema, image_gen


NOVA = {"GHOST_IMAGE_NODE_MODEL": "FLUX.2 klein 4B", "GHOST_IMAGE_GENERATE_SECONDS": "45",
        "GHOST_IMAGE_EDIT_SECONDS": "90", "GHOST_IMAGE_TRANSPARENT": "0"}


def test_every_text_the_model_reads_follows_the_launcher(monkeypatch):
    try:
        prompt, schema, ig = _texts(monkeypatch, **NOVA)
        for text in (prompt, schema, ig._FACE_FAILED):
            for gone in ("Qwen-Image", "about 6 minutes", "about 6 MINUTES", "about 4 MINUTES", "~4 min", "~6 min"):
                assert gone not in text, gone
            # the one "about 4 minutes" left is the swap's own second render (2 edits + the check), not a new picture
            assert text.count("about 4 minutes") == text.count("about 4 minutes with the second render")
        assert "FLUX.2 klein 4B" in prompt and "FLUX.2 klein 4B" in schema
        assert "one image takes under a minute on the node (about a minute and a half with" in prompt
        assert "A generation takes under a minute (about a minute and a half with" in schema
        assert "transparency wording" not in schema            # r1: the tool adds none for this model
        assert "about a minute and a half, about 4 minutes with the second render" in schema
        assert "REALLY transparent" not in schema and "really transparent" not in schema
        assert schema.count("comes back opaque and the result says so") == 2      # the description and the parameter
        assert "each try takes about a minute and a half" in ig._FACE_FAILED
        assert ig.DEFAULT_RENDER_SECONDS == {"edit": 90.0, "generate": 45.0}
        assert ig.expected_render_seconds({"prompt": "a cat"}) == 45.0     # the first deadline estimate follows
    finally:
        prompt, schema, ig = _texts(monkeypatch)                           # leave the modules as a plain boot has them
    assert "Qwen-Image-2.1" in prompt and "about 4 MINUTES (about 6 with" in schema
    assert "REALLY transparent background" in schema and ig.DEFAULT_RENDER_SECONDS == {"edit": 375.0, "generate": 245.0}
    assert "each try takes about 6 minutes" in ig._FACE_FAILED


# --- review round 1 -----------------------------------------------------------------

@pytest.mark.parametrize("value,real", [("0", False), ("false", False), ("No", False), (" OFF ", False),
                                        ("1", True), ("", True), ("yes", True)])
def test_transparency_off_in_the_usual_spellings(unset, value, real):
    unset.setenv("GHOST_IMAGE_TRANSPARENT", value)
    assert N.transparent() is real


def test_one_number_alone_moves_the_times(unset):
    unset.setenv("GHOST_IMAGE_EDIT_SECONDS", "90")
    out = N.node_words(OLD)
    assert "one image takes about 4 minutes on the node (about a minute and a half with" in out
    unset.delenv("GHOST_IMAGE_EDIT_SECONDS")
    unset.setenv("GHOST_IMAGE_GENERATE_SECONDS", "45")
    out = N.node_words(OLD)
    assert "one image takes under a minute on the node (about 6 minutes with" in out


@pytest.mark.parametrize("secs,words", [(150, "about 3 minutes"), (210, "about 4 minutes"), (270, "about 5 minutes"),
                                        (149, "about 2 minutes")])
def test_half_a_minute_rounds_up(secs, words):
    assert N.about(secs) == words


def test_a_very_fast_node_still_reads_as_a_sentence(unset):
    unset.setenv("GHOST_IMAGE_EDIT_SECONDS", "10")
    assert "(under a minute when the layout check re-renders)" in N.node_words(OLD)
    assert "up to under" not in N.node_words(OLD)


def test_a_long_name_is_cut_and_every_mention_changes(unset):
    unset.setenv("GHOST_IMAGE_NODE_MODEL", "M" * 200)
    assert N.model_name() == "M" * 60
    unset.setenv("GHOST_IMAGE_NODE_MODEL", "K4")
    assert N.node_words("Qwen-Image-2.1 and Qwen-Image-2.1") == "K4 and K4"


def test_an_opaque_result_is_not_called_a_one_off(unset):
    note = "; NOTE: the node returned an OPAQUE image although a transparent background was asked for — tell the user"
    assert N.node_words(note) == note
    unset.setenv("GHOST_IMAGE_TRANSPARENT", "0")
    out = N.node_words(note)
    assert "cannot make a transparent background, and another render will not either" in out and "returned" not in out


def test_holding_the_node_for_minutes_follows_the_node(unset):
    text = "each holds the image node for minutes"
    assert N.node_words(text) == text
    unset.setenv("GHOST_IMAGE_EDIT_SECONDS", "90")
    assert N.node_words(text) == "each holds the image node for about a minute and a half"


SITES = {
    "tools/image_gen.py": ("each try takes about 6 minutes", "Each render from photos takes about 6 minutes",
                           "try takes about 6 minutes).", "occupies the image node for about 6 minutes",
                           "the node returned an OPAQUE image"),
    "core/render_budget.py": ("renders that start from the same picture (each holds the image node for minutes)",
                              "start from no picture (each holds the image node for minutes)"),
    "core/agent.py": ("another; each generation occupies the image node for minutes.",
                      "another attempt. Each generation occupies the image node for minutes.",
                      '"Each generation occupies the image node for minutes."',
                      "which occupies the image node for minutes."),
}


def _strings(node):
    """Every string constant under `node` (plain, joined, or the fixed parts of an f-string)."""
    import ast
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _tree(path):
    import ast
    import pathlib
    import ghost_agent
    return ast.parse((pathlib.Path(ghost_agent.__file__).parent / path).read_text())


def _rewritten(tree):
    """The text of every argument handed to `node_words` / `_node_words` in `tree`."""
    import ast
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("node_words", "_node_words"):
            out.append("".join(_strings(n)))
    return out


@pytest.mark.parametrize("path,phrase", [(p, ph.strip('"')) for p, phs in SITES.items() for ph in phs])
def test_every_fixed_text_about_the_node_goes_through_node_words(path, phrase):
    """Walks the syntax tree: the phrase is inside an argument of a `node_words` call — a site
    unwrapped later fails here."""
    assert any(phrase in text for text in _rewritten(_tree(path))), phrase


def test_no_other_fixed_text_states_the_old_node():
    """The whole package, by syntax tree: a string constant with the 2026-09 wording is either an
    argument of `node_words`, or lives in a text that is rewritten whole (the system prompt, the
    image tool's schema), or in the helper itself."""
    import ast
    import pathlib
    import re
    import ghost_agent
    root = pathlib.Path(ghost_agent.__file__).parent
    pat = re.compile(r"about [46] (minutes|MINUTES)|~[46] min\b|image node for minutes|REALLY transparent"
                     r"|an OPAQUE image although")
    whole = {"utils/image_node.py", "core/prompts.py", "tools/registry.py"}
    loose = []
    for f in sorted(root.rglob("*.py")):
        rel = str(f.relative_to(root))
        if rel in whole:
            continue
        tree = ast.parse(f.read_text())
        doc = {ast.get_docstring(n, clean=False) for n in ast.walk(tree)
               if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        covered = "\x00".join(_rewritten(tree))
        for text in _strings(tree):
            if text in doc:
                continue
            for m in pat.finditer(text):
                if text[max(0, m.start() - 20):m.end() + 20] not in covered and text not in covered:
                    loose.append((rel, m.group(0)))
    assert not loose, loose
