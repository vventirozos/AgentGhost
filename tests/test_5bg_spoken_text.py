"""What the voice says is what the reply shows (2026-12-29, §5BG). One rule set: app.js, copied into the dashboard's
shared.js, bundled into the Mac app. The page itself draws each text; every word and number it shows must be in what is
sent to the voice, in the same order. Left out on purpose: code blocks, the sources list, pictures; a table is announced,
an address is said as its site. All text is fictional."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from interface import voice

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_interface_dash_sessions import STATIC, browser, page  # noqa: E402,F401

APP = STATIC.parent / "externals" / "screen_app"
COMPARE = r"""async (docs) => {
  const m = await import('/static/dash/shared.js?v=5bg'), words = (t) => t.match(/[\p{L}\p{N}]+/gu) || [];
  const BLOCK = 'p,li,br,h1,h2,h3,h4,h5,h6,blockquote,div,hr,ul,ol,details,summary';
  const shown = (md) => { const t = document.createElement('div'); t.innerHTML = m.renderMarkdown(md);
    for (const e of t.querySelectorAll('pre,table,img')) e.replaceWith(' ');
    for (const e of t.querySelectorAll(BLOCK)) { e.before(' '); e.after(' '); }
    return t.textContent.replace(/(?:https?:\/\/|\bwww\.)[^\s]+/g, (u) => u.replace(/^https?:\/\//, '').replace(/^www\./, '').split(/[\/?#]/)[0].replace(/:\d+$/, '')); };
  const live = (md, n) => { let buf = '', first = false; const out = []; for (let i = 0; i < md.length; i += n) { const s = m._speechLive(buf + md.slice(i, i + n), first); buf = s.rest; first = s.firstSaid; out.push(...s.chunks); } return [...out, ...m._speechChunks(buf, first)]; };
  return docs.map((md) => { const chunks = m._speechChunks(md), want = words(shown(md)), said = words(chunks.join(' ')), missing = [], more = []; let at = 0;
    for (const w of said) if (w === want[at]) at++; else more.push(w);
    if (at < want.length) missing.push(...want.slice(at));
    return { md, chunks, missing, more, cut: [1, 2, 7, 31].filter((n) => JSON.stringify(live(md, n)) !== JSON.stringify(chunks)) }; });
}"""
SIGNS = {"less", "than", "more", "at", "most", "least", "times", "to"}


def _faults(page, docs):
    bad = []
    for r in page.evaluate(COMPARE, docs):
        if r["missing"] or r["cut"] or not set(r["more"]) <= SIGNS or any(voice.speech_text(c) != c for c in r["chunks"]):
            bad.append(r)
    return bad


ORDINARY = [
    "Load is < 4 now, and memory is > 80% on Kos.", "If it is <5, restart it. If it is >10, wait.", "Keep it <= 30 and >= 5 all day.",
    "Open backup_2026_12.sql and set max_connections to 200.", "C# and F# are fine, and issue #42 is closed.", "5 * 3 = 15, and 7*6 is 42.",
    "It is 2^3 and a_b_c, not **a_b**.", "Run `rm -rf build_old` first, then `SELECT * FROM t WHERE a < 5`.", "Use `List<int>` or `disk[0]` here.",
    "The `<div>` tag and the `__init__.py` file.", "**Bold.** *Slanted.* ***Both.*** ~~Gone.~~ _Under._ __Strong.__", "Use <b>bold</b><br>and H<sub>2</sub>O.",
    "It costs $1,250.50 (about €1.100,00) at 14:30 on 2026-12-29.", "It was -5 °C, 3–5 days, 12.5 km/h and 99.9%.", "See [the guide](https://example.org/a_(b)) and [`setup.py`](https://example.org/s).",
    "Look at https://www.example.org/docs/page?id=1234&x=abc, or www.example.net. Then go on.", "Mail elena@example.org or <https://example.org/x>.",
    "Click File -> Open, then Settings > Privacy. It rose 5 -> 7.", "Escaped \\*stars\\* and \\_lines\\_, 5 \\* 3.", "AT&amp;T said a &lt; b.",
    "# Title\nText here.\n## Next step\nMore.", "1. First\n2. Second\n   - deeper **one**\n* star\n+ plus", "- [x] done\n- [ ] open", "> quoted line\n> > deeper 80%\n\nAfter.",
    "Either a || b, or `ls | grep 5`. Done.", "He wrote \"<not a tag, 3 words>\" there.", "Sum: 3 < x < 10 and x != 7.", "I <3 this. x<y holds.", "**5 GB** of *20 GB* (25%) used_now.",
    "Wait... `x = a[1] * b[2]` … fine — really.", "Unclosed `tick and **star and _line. Next one.", "~5 minutes, ~/notes.txt, C:\\temp_files\\a.txt.",
]


def test_every_word_and_number_that_is_shown_is_said(page):
    """Fails where a sign takes words with it: "Load is < 4 now, and memory is > 80%" was read as "Load is 80%"; where
    file names melt together ("backup202612.sql"); or where cutting the stream elsewhere changes what is said."""
    assert _faults(page, ORDINARY) == []


WORDS = ["Kos", "disk", "Elena", "backup_2026_12.sql", "max_connections", "80%", "3.5", "14:30", "2026-12-29", "-5", "20 GB", "C#", "#7", "I/O", "v3.12.1", "€1,200",
         "`a_b`", "`x < 5`", "`List<int>`", "`ls -la *.py`", "`f(a, b)[0]`", "**bold word**", "*slanted*", "_under_", "~~gone~~", "<b>tag</b>", "[a link](https://example.org/a_b?c=1)",
         "https://www.example.org/a/b_c", "(an aside)", "\"quoted\"", "naïve", "it's", "e.g.", "AT&T"]
JOINS = [" ", " ", " ", " ", " < ", " > ", " <= ", " * ", " - ", " — ", ", ", "; ", ": ", " -> ", " = ", "... ", ". ", "? ", "! ", " | "]
STARTS = ["", "", "", "- ", "* ", "1. ", "## ", "> "]


def test_random_sentences_lose_no_word_either(page):
    """Fails where one of the signs above swallows a neighbour in a combination nobody wrote down."""
    rnd = random.Random(20261229)
    docs = []
    for _ in range(1500):
        lines = []
        for _ in range(rnd.randint(1, 4)):
            line = rnd.choice(STARTS) + rnd.choice(WORDS)
            for _ in range(rnd.randint(1, 8)):
                line += rnd.choice(JOINS) + rnd.choice(WORDS)
            lines.append(line + rnd.choice([".", "!", "", "?"]))
        docs.append(rnd.choice(["\n", "\n\n"]).join(lines))
    bad = _faults(page, docs)
    assert bad == [], f"{len(bad)} of {len(docs)}: {json.dumps(bad[:4], ensure_ascii=False, indent=1)}"


def _app(text):
    """The Mac app's bundle of the same rules."""
    bundle = subprocess.run([str(APP / "bundle.sh")], capture_output=True, text=True, check=True).stdout
    done = subprocess.run(["node", "-e", bundle + f"\nconsole.log(JSON.stringify(_speechChunks({json.dumps(text)})))"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout)


TABLE = "| Disk | Used |\n|:---|---:|\n| data | 80% |\n| logs | 5% |"


@pytest.mark.parametrize("text, said", [
    ("It is 2 ** 8, not 2**7.", ["It is 2 to the power of 8, not 2 to the power of 7."]), ("Use `x ** 2` for the **2** disks.", ["Use x to the power of 2 for the 2 disks."]),
    ("Here are the disks:\n\n" + TABLE + "\n\nAll fine.", ["Here are the disks:", "The table is on the screen.", "All fine."]),
    ("Disk | Used\n---|---\ndata | 80%", ["The table is on the screen."]),
    ("Load is < 4 now, and memory is > 80% on Kos.", ["Load is less than 4 now, and memory is more than 80% on Kos."]),
    ("See https://www.example.org/docs/page?id=1 now.", ["See example.org now."]),
    ("It is up.\n\n![A red circle](/api/download/circle.png)\n\nSources:\n- https://example.org/a\n", ["It is up."]),
])
def test_what_is_said_instead(page, text, said):
    """Fails where a table is read cell by cell, an address letter by letter, or the Mac app says something else than the page."""
    got = page.evaluate(COMPARE, [text])[0]
    assert got["chunks"] == said and got["cut"] == []
    assert _app(text) == said


def test_a_table_that_is_still_written_is_announced_once_and_the_rest_waits_for_nothing_else(page):
    """Fails where the first row that arrives late is read as a sentence, or where text before a table waits for its end."""
    got = page.evaluate("""async ([before, table]) => { const m = await import('/static/dash/shared.js?v=5bg'); const s = m._speechLive(before + table, false); return s; }""",
                        ["Here are the disks.\n\n", TABLE + "\n| tmp | 1"])
    assert got["chunks"] == ["Here are the disks."] and "tmp" in got["rest"]


def test_tables_among_other_text_do_not_depend_on_how_the_stream_is_cut(page):
    """Fails where a row that has not arrived whole is taken for the text after the table, or the other way round."""
    rnd = random.Random(5)
    parts = ["| a | b |\n|---|---|\n| 1 | 2 |\n", "| a | b |\n", "| 1 | 2 |\n", "x | y\n---|---\n", "\n", "\n\n", "Hello there. ", "- item\n", "`a|b` ok. ", "`un. ",
             "<b>x. y</b> ", "\n\n```\ncode | x\n```\n", "All fine.\n", "# Head\n", "**b. c** ", "https://a.test/c. ", "[l. m](https://x.test/z) "]
    docs = ["".join(rnd.choice(parts) for _ in range(rnd.randint(1, 12))) for _ in range(800)]
    assert [r["md"] for r in page.evaluate(COMPARE, docs) if r["cut"]] == []
