"""What the voice is sent (2026-12-14): text Phonon reads well, in chunks that keep one melody.

Phonon starts a new pitch contour on every request, so one request per sentence sounded flat and left a gap after
each sentence; its normaliser drops em dashes and turns "..." into "."; the web client deleted parentheses. Now:
- dashes, ellipses and parentheses become commas (app.js `_speechProse` == interface.voice.speech_text);
- the reply's first sentence goes alone (audio starts fast), then up to 3 sentences / ~300 characters per chunk,
  never across a paragraph break; ";" and "..." no longer end a sentence;
- the handheld (clockwork speech.py) groups the same way.
The JS runs under node (tests.helpers.eval_js). All text is fictional."""
import ast
import json
import random
import re
import sys
from pathlib import Path

import pytest

from interface import voice
from tests.helpers import eval_js, extract_js_function
# The web client's text, read once by the suite's existing harness fixture: here it is only EXECUTED
# (functions extracted and run under node). No test below asserts on the source text.
from tests.test_4kp_think_split_and_clients import app_js  # noqa: F401  (a pytest fixture)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "interface" / "externals" / "clockwork_ghost"))
import speech  # noqa: E402

_SPEECH_FUNCS = ("_stripSourcesList", "_speechStrip", "_speechProse", "_speechProsePass", "_speechUnits",
                 "_speechTake", "_speechLive", "_speechChunks", "_speechTables", "_speechTableHead", "_speechTableOpen", "_speechInline", "_speechSite",
                 "_speechPower", "_speechCode", "_speechPlain")
FNS = ""


@pytest.fixture(scope="module", autouse=True)
def _speech_js(app_js):  # noqa: F811
    """The speech helpers and their constants, runnable under node."""
    global FNS, APP_FNS
    consts = "".join(m.group(0) + "\n" for m in re.finditer(
        r"^const (?:SPEECH_CHUNK_UNITS|SPEECH_CHUNK_CHARS|SPEECH_TABLE|_SPEECH_\w+) = .*;$", app_js, re.M))
    APP_FNS = {n: extract_js_function(app_js, n) for n in ("stopTTS", "_forgetTurnSpeech", "_openMarkupTail")}
    FNS = consts + "".join(extract_js_function(app_js, n) for n in _SPEECH_FUNCS) + _STREAM


APP_FNS = {}
_STREAM = """
// the live voice path as sendMessage drives it: chunks fed as they stream, then the clean end
function stream(text, sizes) {
    let buf = "", first = false, out = [], i = 0, k = 0;
    while (i < text.length) {
        const n = sizes[k++ % sizes.length];
        buf += text.slice(i, i + n); i += n;
        const r = _speechLive(buf, first);
        out.push(...r.chunks); buf = r.rest; first = r.firstSaid;
    }
    if (buf.trim().length > 0) out.push(..._speechChunks(buf, first));
    return out;
}
"""


def js(expr):
    return eval_js(FNS, expr)


def chunks(text, first_said=False):
    return js(f"_speechChunks({json.dumps(text)}, {json.dumps(first_said)})")


REPLY = ("Sure! The forecast for Kalopetres says rain until Thursday — so the ride is off. Did you want me "
         "to book the garage for the BMW? Honestly, that is great news! The parts arrived early (even Markos was "
         "surprised)... so it is ready by Friday.\n\nBruno needs a walk at six. Elena has the keys.")


def test_the_first_sentence_goes_alone_then_up_to_three_per_chunk_within_a_paragraph():
    assert chunks(REPLY) == [
        "Sure!",
        "The forecast for Kalopetres says rain until Thursday, so the ride is off. Did you want me to book the "
        "garage for the BMW? Honestly, that is great news!",
        "The parts arrived early, even Markos was surprised, so it is ready by Friday.",
        "Bruno needs a walk at six. Elena has the keys.",              # a paragraph break ends a chunk
    ]


def test_after_the_first_chunk_nothing_goes_alone():
    assert chunks("One. Two. Three. Four.", first_said=True) == ["One. Two. Three.", "Four."]


def test_a_chunk_stays_near_300_characters_and_one_longer_sentence_goes_alone():
    s = "Elena walked Bruno along the river past the old mill. "        # 54 characters
    got = chunks("Start. " + s * 7)
    assert got[0] == "Start."
    assert all(len(c) <= 300 for c in got) and len(got) == 4          # 3 + 3 + 1 sentences
    long = "Markos " + "and Kosmas " * 40 + "went home."
    got = chunks("Start. " + long + " Short one.")
    assert got == ["Start.", long, "Short one."]                       # never cut mid-sentence


def test_a_semicolon_and_an_ellipsis_do_not_end_a_sentence():
    got = js(f"_speechUnits({json.dumps('It rained; we stayed in. Well... maybe not. Fine. ')}, false)")
    assert [u["text"] for u in got] == ["It rained; we stayed in.", "Well... maybe not.", "Fine."]


def test_numbers_and_links_do_not_end_a_sentence_and_a_stray_parenthesis_holds_nothing():
    text = json.dumps("It costs 3.5 euros now. See [the docs. here](https://x.test/a.b?q=1. x) next. Sad :( "
                      "but fine. Done. ")
    got = js(f"_speechUnits({text}, false)")
    assert [u["text"] for u in got] == ["It costs 3.5 euros now.", "See [the docs. here](https://x.test/a.b?q=1. x) next.",
                                        "Sad :( but fine.", "Done."]


def test_lines_headings_and_list_items_are_sentences_and_get_a_stop_before_the_next():
    assert chunks("## Plan\n- feed Bruno\n- call Elena\n\n1. First thing.\n2. Second thing.\n") == \
        ["Plan", "feed Bruno. call Elena", "First thing. Second thing."]


@pytest.mark.parametrize("text", [
    "```python\nimport os\nprint(os.getcwd())\n```",
    "```\nonly code. With stops.\n```\n",
    "~~~\nraw. text.\n~~~",
    "<think>Plan it.</think>",
    "",
    "— (…) !!",
])
def test_a_reply_with_nothing_to_say_sends_nothing(text):
    assert chunks(text) == []
    assert js(f"stream({json.dumps(text)}, [1])") == []


def test_code_blocks_are_skipped_and_inline_fence_marks_are_prose():
    assert chunks("Run this.\n```py\nx = 1. y = 2.\n```\nThen check the output.") == \
        ["Run this.", "Then check the output."]
    assert chunks("Use ``` to open a block. Then go on.") == ["Use to open a block.", "Then go on."]
    assert chunks("Before.\n```\ncode with no end. Really.") == ["Before."]


# ── the text Phonon reads ─────────────────────────────────────────────────────────────────────────────────

PROSE = [
    ("Rain until Thursday — so the ride is off.", "Rain until Thursday, so the ride is off."),
    ("Rain until Thursday—so off.", "Rain until Thursday, so off."),
    ("The parts arrived early (even Markos was surprised)... so it is ready.",
     "The parts arrived early, even Markos was surprised, so it is ready."),
    ("Here – there, and 1990–2000 stays a range.", "Here, there, and 1990–2000 stays a range."),
    ("this - that, but 5 - 3 is 2", "this, that, but 5 - 3 is 2"),
    ("And so on...", "And so on."),
    ("Wait… Then we left.", "Wait. Then we left."),
    ("Well... I think so.", "Well, I think so."),
    ("Third? ...", "Third?"),
    ("(aside) first", "aside, first"),
    ("Hello. (Aside.) Next", "Hello. Aside. Next"),
    ("See [the docs](https://x.test/a) now.", "See the docs now."),
    ("![chart](/api/download/c.png) Done.", "Done."),
    ("It costs 1,000 euros; fine.", "It costs 1,000 euros; fine."),
    ("Use `ls` here.", "Use ls here."),
    ("Wait?!", "Wait?!"),
    ("…", ""),
    ("( )", ""),
]


@pytest.mark.parametrize("raw, want", PROSE)
def test_dashes_ellipses_and_brackets_become_the_pause_phonon_says(raw, want):
    assert voice.speech_text(raw) == want
    assert js(f"_speechProse({json.dumps(raw)})") == want


def test_the_web_client_and_the_server_prepare_text_identically_and_twice_changes_nothing():
    rnd = random.Random(20261214)
    parts = ["Elena", " ", "—", "–", " - ", "-", "...", "…", "(", ")", "[", "]", "(x.test)", ",",
             ".", "?", "!", ";", ":", "5", "I", " Then", "`", "\n", "―", "1,000", "e.g."]
    corpus = ["".join(rnd.choice(parts) for _ in range(rnd.randint(1, 14))) for _ in range(300)]
    corpus += [raw for raw, _ in PROSE]
    got = js(f"{json.dumps(corpus)}.map(t => [_speechProse(t), _speechProse(_speechProse(t))])")
    for text, (once, twice) in zip(corpus, got):
        assert once == voice.speech_text(text), repr(text)
        assert twice == once, repr(text)


# ── streaming: however the reply is cut, the same chunks ──────────────────────────────────────────────────

_FRAGMENTS = ["Hello. ", "World? ", "ok ", "`x` ", "```", "```py", "~~~", "\n", "\n\n", "**b** ", "1. ", "- ",
              "[lab. el](http://u.test/a.b) ", "(aside. here) ", "... ", "—", "; ", "Elena went home. ",
              "<think>plan. it</think>", "Sources:\n- https://x.test/a\n", "e.g. ", "3.5 ", "## Head\n", "!"]


def test_the_chunks_do_not_depend_on_how_the_stream_is_cut():
    rnd = random.Random(20261214)
    docs = [REPLY, "Run this.\n```py\nx = 1. y = 2.\n```\nThen check it.\n\nSources:\n- https://x.test/a"]
    docs += ["".join(rnd.choice(_FRAGMENTS) for _ in range(rnd.randint(1, 14))) for _ in range(150)]
    plans = [[100000], [1], [2], [3, 5, 8], [13, 1, 2]]
    got = js(f"{json.dumps(docs)}.map(d => {json.dumps(plans)}.map(p => stream(d, p)))")
    for doc, runs in zip(docs, got):
        assert all(r == runs[0] for r in runs), (doc, runs)
        assert runs[0] == chunks(doc), doc


def test_the_live_path_holds_at_a_sources_list_and_an_open_code_block():
    text = "Elena won the award on Friday.\n\nSources:\n- https://news.example/a\n- https://b.example/x"
    assert js(f"stream({json.dumps(text)}, [1])") == ["Elena won the award on Friday."]
    open_block = json.dumps("Done. Look:\n```py\nprint(1). x")
    r = js(f"_speechLive({open_block}, false)")
    assert r["chunks"] == ["Done."] and "```py" in r["rest"]          # the block's mark is kept until it closes


def test_after_a_stop_the_next_chunk_goes_alone_again():
    """stopTTS resets ttsFirstSaid: speech that resumes starts fast."""
    r = js("_speechLive('One more thing. And another. ', false)")
    assert r["chunks"] == ["One more thing."] and r["firstSaid"] is True


# ── the wiring in app.js: executed here; end to end in tests/test_interface_bargein_page.py ────────────────

def test_a_stop_resets_the_first_chunk_and_keeps_open_reasoning():
    prelude = ("let _ttsGeneration = 0, ttsAudioQueue = [], ttsTextQueue = ['Queued.'], currentAudioSource = null;"
               "let isPlayingTTS = true, isFetchingTTS = true, ttsFirstSaid = true, graced = 0;"
               "let ttsBuffer = 'Said. <think>still open';"
               "function _bargeArmGrace() { graced++; } function _stopTTSAudioPump() {}\n")
    got = eval_js(prelude + APP_FNS["_openMarkupTail"] + APP_FNS["stopTTS"],
                  "(stopTTS(), [ttsFirstSaid, ttsBuffer, ttsTextQueue.length, isFetchingTTS, graced])")
    assert got == [False, "<think>still open", 0, False, 1]


def test_a_forgotten_turn_resets_the_first_chunk():
    prelude = ("let _streamChars = 5, _replayUpTo = 3, _replayHadText = true, _speechCut = true;"
               "let ttsBuffer = 'Half a sen', ttsFirstSaid = true;\n")
    got = eval_js(prelude + APP_FNS["_forgetTurnSpeech"], "(_forgetTurnSpeech(), [ttsFirstSaid, ttsBuffer])")
    assert got == [False, ""]


# ── the handheld ──────────────────────────────────────────────────────────────────────────────────────────

def _hand(text, sizes=(7,)):
    ch = speech.SpeechChunker(group=True)
    out, i, k = [], 0, 0
    while i < len(text):
        n = sizes[k % len(sizes)]
        out += ch.feed(text[i:i + n])
        i, k = i + n, k + 1
    return out + ch.flush()


def test_the_handheld_groups_like_the_web_client():
    assert _hand("Sure! One. Two. Three. Four.\n\nNew paragraph. Its second.") == \
        ["Sure!", "One. Two. Three.", "Four.", "New paragraph. Its second."]
    assert _hand("## Plan\n- feed Bruno\n- call Elena\n") == ["Plan", "feed Bruno. call Elena"]
    assert _hand("Run this.\nFirst step.\n```sh\nmake. all.\n```\nThen check.") == \
        ["Run this.", "First step.", "Then check."]                    # a code block ends a chunk too


def test_the_handheld_keeps_chunks_near_300_characters():
    s = "Elena walked Bruno along the river past the old mill. "
    got = _hand("Start. " + s * 7)
    assert got[0] == "Start." and all(len(c) <= 300 for c in got) and len(got) == 4


def test_the_handheld_starts_each_reply_fast_and_ungrouped_stays_per_sentence():
    ch = speech.SpeechChunker(group=True)
    assert ch.feed("One. Two. ") == ["One."]
    assert ch.flush() == ["Two."]
    assert ch.feed("Next reply. More. ") == ["Next reply."]            # flush reset the first-sentence rule
    plain = speech.SpeechChunker()
    assert plain.feed("One. Two.\n\nThree. ") == ["One.", "Two.", "Three."]


def test_the_handheld_chunks_do_not_depend_on_how_the_stream_is_cut():
    rnd = random.Random(20261214)
    frags = ["Hello. ", "World? ", "ok ", "```", "```py", "\n", "\n\n", "| a | b |", "---|---", "- ", "1. ",
             "[lab. el](http://u.test/a.b) ", "Elena went home. ", "|x| y. ", "... ", "e.g. "]
    for _ in range(1500):
        text = "".join(rnd.choice(frags) for _ in range(rnd.randint(1, 16)))
        whole = _hand(text, (len(text) + 1,))
        assert _hand(text, (1,)) == whole, repr(text)
        sizes = tuple(rnd.choice((1, 2, 3, 5, 8, 13)) for _ in range(7))
        assert _hand(text, sizes) == whole, (repr(text), sizes)


def test_every_chunker_the_handheld_client_makes_groups():
    """Enumerated: every SpeechChunker(...) call in client.py passes group=True (one per turn start,
    one at start-up, one after a retract)."""
    tree = ast.parse((ROOT / "interface" / "externals" / "clockwork_ghost" / "client.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", getattr(n.func, "attr", "")) == "SpeechChunker"]
    assert len(calls) >= 3
    for call in calls:
        group = [k for k in call.keywords if k.arg == "group"]
        assert group and isinstance(group[0].value, ast.Constant) and group[0].value.value is True, ast.dump(call)
