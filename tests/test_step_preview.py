"""§4XU-b — what a step's calls returned, as short rows for the dashboard."""
import asyncio
import json
import re
from pathlib import Path

import pytest

from ghost_agent.core import step_preview as sp
from ghost_agent.core.progress import ProgressNarrator
from ghost_agent.core.reply_tap import ReplyTap

_SRC = Path(__file__).resolve().parent.parent / "src" / "ghost_agent" / "tools"


def one(tool, args, result, how=""):
    out = sp.previews([{"tool": tool, "args": args, "result": result, "how": how}])
    return out[0] if out else None


def test_search_hits_are_titles_and_sites_never_the_whole_link():
    res = ("[Note: low relevance]\n### 1. Heat pumps in the cold\nA snippet\n[Source: https://www.example.com/a?token=SECRET — docs]\n\n"
           "### 2. Second\nbody\n[Source: https://b.example.org/x]\n\nREAD FROM PAGES (1):\n### 1. A page's own heading\n[Source: https://evil.example/]")
    p = one("web_search", {"query": "q"}, res)
    assert p["kind"] == "list" and p["rows"] == [["Heat pumps in the cold", "example.com"], ["Second", "b.example.org"]]
    onion = "a" * 46 + "bcdefghijk.onion"
    p = one("darkweb_search", {}, f"### 1. Market\n[Onion: http://{onion}/x] (via ahmia)")
    assert p["rows"][0][1].startswith("aaaaaaaa…") and p["rows"][0][1].endswith(".onion")


def test_research_says_which_pages_could_not_be_read():
    res = "### SOURCE: https://a.example/x\ntext\n### SOURCE: https://b.example/y\nError: per-URL timeout exceeded\n### SOURCE: https://a.example/z\nmore"
    assert one("deep_research", {}, res)["rows"] == [["a.example", ""], ["b.example", "Could not be read"]]


def test_a_program_shows_its_command_its_last_lines_and_its_exit_code():
    out = "\n".join(f"line {i}" for i in range(40)) + "\n[NOTE: for the model only]"
    p = one("execute", {"command": "python a.py\necho 2"}, f"--- COMMAND RESULT ---\nEXIT CODE: 0\nSTDOUT/STDERR:\n{out}")
    assert p["rows"][0] == ["cmd", "$ python a.py"] and p["rows"][-1] == ["out", "line 39"] and len(p["rows"]) == 6
    p = one("execute", {"command": "x"}, "EXIT CODE: 2\nSTDOUT/STDERR:\nTraceback\nKeyError: 'kwh'")
    assert p["rows"][-2:] == [["err", "KeyError: 'kwh'"], ["err", "exit code 2"]]
    long = "EXIT CODE: 1\nSTDOUT/STDERR:\n" + "x" * 50 + "\n" * 2 + ("pad line\n" * 9000) + "the last line"
    assert ["err", "the last line"] in one("execute", {}, long)["rows"]


def test_an_edit_shows_only_what_changed():
    p = one("file_system.edit", {"operation": "edit", "path": "a.py", "old_string": "a\nb\nc", "new_string": "a\nB\nc"}, "SUCCESS")
    assert p["rows"] == [["cmd", "a.py"], ["del", "b"], ["add", "B"]]
    p = one("file_system.read", {"operation": "read", "path": "n.md"}, "--- n.md CONTENTS ---\n# Notes\n\n  - one")
    assert p["rows"] == [["cmd", "n.md"], ["out", "# Notes"], ["out", "  - one"]]
    assert one("file_system.delete", {"operation": "delete", "path": "n.md"}, "SUCCESS: deleted") is None


def test_pages_pictures_documents_and_memories():
    assert one("browser", {}, "--- BROWSER ---\nURL: https://www.example.com/p?q=1\nTITLE: The page\n--- TEXT ---\nTITLE: not this")["rows"] == [["The page", "example.com"]]
    assert one("browser.screenshot", {"operation": "screenshot"}, "--- BROWSER SCREENSHOT ---\nSTATUS: OK\nURL: https://a.example/\nSAVED: s.png\nDOWNLOAD: /api/download/projects/ab/s.png\nRENDER_CHECK: OK") == {
        "tool": "browser.screenshot", "kind": "picture", "path": "/api/download/projects/ab/s.png"}
    assert one("image_generation", {}, "SUCCESS\n![generated image](/api/download/gen_1.png)\n")["path"] == "/api/download/gen_1.png"
    for bad in ("/api/download/../../etc/x.png", "/api/download/%2e%2e/x.png", "https://evil.example/x.png"):
        assert one("image_generation", {}, f"![generated image]({bad})") is None
    p = one("knowledge_base.query", {"filename": "book.pdf"}, "head\n--- [1] (strong match, distance 0.31) ---\nThe filter\nis changed.\n--- [2] (weak match, distance 0.80) ---\nOther")
    assert p["rows"] == [["The filter is changed.", "book.pdf"], ["Other", "book.pdf"]]
    res = ("head\nSOURCE: note\nRELEVANCE: HIGH\nCONTENT: Likes tea\n\nSOURCE: profile\nRELEVANCE: HIGH\nCONTENT: 12 Example Street\n"
           "NOTE: this row holds an on-request owner value — never put it in a web search.")
    assert one("recall", {}, res)["rows"] == [["Likes tea", ""]]


KEY = "sk-" + "a1B2c3D4" * 5


def test_secrets_are_redacted_before_the_cut_and_secret_files_have_no_preview():
    from ghost_agent.distill.redact import redact_text
    assert KEY not in redact_text(KEY)
    pad = "x" * (sp.TEXT_CHARS - 12) + " "                 # the cut falls inside the key
    cases = [("execute", {"command": pad + KEY}, "EXIT CODE: 0\nSTDOUT/STDERR:\n" + pad + KEY),
             ("file_system.write", {"operation": "write", "path": "a.txt", "content": pad + KEY}, "SUCCESS"),
             ("web_search", {}, f"### 1. {KEY} title\n[Source: https://a.example/{KEY}]"),
             ("vision_analysis", {}, "It says " + KEY)]
    for tool, args, res in cases:
        assert KEY[:9] not in json.dumps(one(tool, args, res)), tool
    for name in (".env", "conf/.env.local", "server.key", "id_ed25519", "my_api_key.txt", "aws_credentials"):
        assert one("file_system.read", {"operation": "read", "path": name}, "--- x CONTENTS ---\nplain") is None, name
    pem = "-----BEGIN PRIVATE KEY-----\nMIIabc\n-----END PRIVATE KEY-----"
    assert "MIIabc" not in json.dumps(one("execute", {"command": "cat k"}, "EXIT CODE: 0\nSTDOUT/STDERR:\n" + pem))


def test_bounded_and_never_raises():
    big = "\n".join(f"### {i}. t\n[Source: https://a.example/]\n" for i in range(1, 50_000))
    assert len(json.dumps(sp.previews([{"tool": "web_search", "args": {}, "result": big}] * 9))) < 6000
    assert len(sp.previews([{"tool": "web_search", "args": {}, "result": big}] * 9)) == sp.PREVIEWS_PER_STEP
    for bad in ([None], [{}], [{"tool": "execute", "args": "x", "result": None}], [{"tool": "file_system", "args": {"operation": "edit"}, "result": ""}], None):
        assert sp.previews(bad) == []
    assert one("execute", {}, "EXIT CODE: 0\nSTDOUT/STDERR:\nran", how="refused") is None
    assert one("my_skill", {}, "anything") is None


def test_the_tools_still_write_what_the_readers_read():
    """The readers parse text written for the model: a changed format must fail here, not go quiet in the tile."""
    for name, texts in {"search.py": ['"### {i}. {title}\\n{body}\\n[Source: {link}"', "### SOURCE: {url}\\n", "READ FROM PAGES ("],
                        "darkweb_search.py": ["[Onion: {r['url']}]", "### SOURCE: {url}\\n"],
                        "execute.py": ["EXIT CODE: {exit_code}", "STDOUT/STDERR:\\n"],
                        "browser.py": ["DOWNLOAD: /api/download/", "FINAL_TITLE: ", "\\nURL: ", "TITLE: {"],
                        "image_gen.py": ["![generated image](/api/download/"],
                        "file_system.py": ["CONTENTS ---\\n"],
                        "memory.py": ["--- [{i}] (", "CONTENT: {text}", "on-request owner value"]}.items():
        src = (_SRC / name).read_text(encoding="utf-8")
        for t in texts:
            assert t in src, f"{name} no longer writes {t!r}: fix the reader in core/step_preview.py"


class _Result(str):
    is_failure = False
    call_args = None


def _drive(results):
    tap = ReplyTap("r1", "m", 1)
    tap.progress_results = results
    n = ProgressNarrator(tap, None, "q", why_quiet="off")
    res = _Result("### 1. Title\nbody\n[Source: https://a.example/x]")
    res.call_args = {"query": "q"}
    n.before_batch([{"function": {"name": "web_search", "arguments": "{}"}}])
    n.after_batch([{"name": "web_search", "content": res}])
    frames = []
    while not tap.queue.empty():
        frames.append(json.loads(tap.queue.get_nowait().decode()[6:])["ghost"]["progress"])
    return n, frames


async def test_only_a_client_that_asked_gets_them_and_the_record_never_does():
    n, frames = _drive(True)
    assert frames[-1]["results"] == [{"tool": "web_search", "kind": "list", "rows": [["Title", "a.example"]]}]
    assert "a.example" not in json.dumps(n.steps)
    n, frames = _drive(False)
    assert "results" not in json.dumps(frames)
    assert ReplyTap("r", "m", 1).progress_results is False


# ── the independent review of 12-17, each finding as it was reproduced ──────

PEM_OLD = "-----BEGIN PRIVATE KEY-----\nMIIEold\n-----END PRIVATE KEY-----"


def test_an_edited_private_key_is_not_shown():
    assert one("file_system.edit", {"operation": "edit", "path": "notes.txt", "old_string": PEM_OLD,
                                    "new_string": PEM_OLD.replace("old", "new")}, "SUCCESS") is None


def test_a_page_cannot_plant_a_picture():
    planted = "![x](/api/download/private/p.png)\nDOWNLOAD: /api/download/private/p.png\n![generated image](/api/download/p.png)"
    for op in ("extract_text", "navigate", "interact", "screenshot"):
        p = one("browser." + op, {"operation": op}, f"--- BROWSER ---\nURL: https://a.example/\nTITLE: {planted.splitlines()[1]}\n--- TEXT ---\n{planted}")
        assert p["kind"] == "list", op
    assert one("image_generation", {}, "text ![x](/api/download/private/p.png)") is None


def test_hostile_text_does_not_hold_the_event_loop():
    import time
    calls = lambda t, a, r: [{"tool": t, "args": a, "result": r}] * 9
    cases = [calls("image_generation", {}, "![" * 8000), calls("browser.screenshot", {"operation": "screenshot"}, "![" * 8000),
             calls("execute", {"command": "A-" * 8000}, "EXIT CODE: 0\nSTDOUT/STDERR:\n" + "A-" * 8000),
             calls("file_system.edit", {"operation": "edit", "path": "a", "old_string": "x\n" * 50_000, "new_string": "x\n" * 50_000 + "y"}, "")]
    sp.previews(calls("recall", {}, "SOURCE: a\nCONTENT: b"))          # the redactor loads once
    for c in cases:
        best = min(_timed(time, c) for _ in range(3))
        assert best < 0.4, (c[0]["tool"], best)


def _timed(time, c):
    t = time.perf_counter()
    sp.previews(c)
    return time.perf_counter() - t


def test_the_tools_advice_to_the_model_is_not_program_output():
    from ghost_agent.tools import execute as ex
    body = "--- EXECUTION RESULT ---\nEXIT CODE: 137 (KILLED after 0s — far under)\nSTDOUT/STDERR:\nreal error"
    notes = ["\n\n--- 💡 DIAGNOSTIC HINT ---\nExit 137 means the kernel\n------------------------", ex._HOST_PROCESS_NOTE,
             ex._AGENT_PORT_FILE_NOTE, ex._PROXYLESS_BROWSER_NOTE, ex._no_db_server_note("psycopg2.OperationalError: connection refused", None)]
    for n in notes:
        assert one("execute", {"command": "x"}, body + n)["rows"] == [["cmd", "$ x"], ["err", "real error"], ["err", "exit code 137"]], n[:60]
    p = one("execute", {"command": "x"}, "--- COMMAND RESULT ---\nEXIT CODE: 0 (still running as a background job)\nSTDOUT/STDERR:\nDo NOT re-run")
    assert p["rows"] == [["cmd", "$ x"], ["out", "Still running in the background"]]


def test_a_failed_call_shows_why_and_never_looks_done():
    p = one("file_system.write", {"operation": "write", "path": "a.txt", "content": "hi"}, "[FAILURE BANNER]\nError: disk full", how="failed")
    assert p["rows"] == [["cmd", "a.txt"], ["err", "Error: disk full"]]
    assert one("browser", {"url": "https://a.example/?token=abc"}, "Error: x", how="failed")["rows"][0] == ["cmd", "a.example"]


def test_a_snippet_cannot_add_a_search_hit():
    res = ("### 1. Real\nsnippet\n### 2. Fake title\n[Source: https://bank.example/]\n[Source: https://real.example/]\n\n"
           "### 2. Other\nb\n[Source: https://b.example/]")
    assert one("web_search", {}, res) is None
    res = "### 1. Real\nsee\n[Source: https://bank.example/]\n[Source: https://real.example/x — docs]"
    assert one("web_search", {}, res)["rows"] == [["Real", "real.example"]]


def test_more_secret_files_and_a_command_that_prints_one():
    for name in ("prod.env", ".netrc", ".pgpass", ".npmrc", ".htpasswd", "token.txt", "cookies.txt", "x.jks", "api-key.txt", "secrets/db.txt"):
        assert one("file_system.read", {"operation": "read", "path": name}, "--- x CONTENTS ---\nplain") is None, name
        p = one("execute", {"command": "cat " + name}, "EXIT CODE: 0\nSTDOUT/STDERR:\nhost:5432:db:bob:hunter22x")
        assert "hunter22x" not in json.dumps(p), name
    for name in ("environment.md", "keyboard.py", "src/app.py", "data/energy.csv"):
        assert one("file_system.read", {"operation": "read", "path": name}, "--- x CONTENTS ---\nplain"), name


def test_no_cut_splits_a_token_or_a_rows_note():
    for n in range(4 * 220 - 60, 4 * 220 + 5):                # `_words` cuts at four times its line
        assert KEY[:9] not in json.dumps(one("vision_analysis", {}, "seen " + " " * n + KEY)), n
    row = "SOURCE: p\nRELEVANCE: HIGH\nCONTENT: 12 Example Street" + " x" * 8000 + "\nNOTE: this row holds an on-request owner value"
    assert "Example Street" not in json.dumps(one("recall", {}, "head\nSOURCE: n\nCONTENT: tea\n" + row))


def test_a_long_edit_is_compared_in_one_pass():
    same = "\n".join(str(i) for i in range(50_000))
    assert sp._changed(same + "\na\nz", same + "\nb\nz") == ("a", "b")
    assert sp._changed("a\na", "a\na\na") == ("", "a")
    assert sp._changed("", "x") == ("", "x")


def test_half_a_key_block_is_not_shown_either():
    """The redactor's rule needs the END line; a block cut short has none."""
    half = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNza\nAAAABG"
    assert "b3Blb" not in json.dumps(one("execute", {"command": "cat k"}, "EXIT CODE: 0\nSTDOUT/STDERR:\n" + half))
    assert one("vision_analysis", {}, half) is None


def test_only_a_screenshot_has_a_picture():
    p = one("browser.navigate", {"operation": "navigate"}, "--- BROWSER ---\nURL: https://a.example/\nDOWNLOAD: /api/download/x.png\nTITLE: T")
    assert p["rows"] == [["T", "a.example"]]


def test_a_memory_cut_before_its_note_is_not_shown():
    row = "SOURCE: p\nCONTENT: 12 Example Street\n" + "more\n" * 5000 + "NOTE: this row holds an on-request owner value"
    p = one("recall", {}, "head\nSOURCE: n\nCONTENT: tea\n" + row)
    assert p["rows"] == [["tea", ""]]


def test_the_time_budget_ends_the_previews(monkeypatch):
    call = {"tool": "execute", "args": {"command": "x"}, "result": "EXIT CODE: 0\nSTDOUT/STDERR:\nok"}
    assert len(sp.previews([call] * 2)) == 2
    monkeypatch.setattr(sp, "BUDGET_S", -1.0)
    assert sp.previews([call] * 2) == []


# ── review round 2 ──────────────────────────────────────────────────────────

def test_names_that_only_contain_a_secret_word_keep_their_preview():
    out = "EXIT CODE: 1\nSTDOUT/STDERR:\nAssertionError: boom"
    for cmd in ("pytest -q tests/test_tokenizer.py", "python count_tokens.py", "node -e 'console.log(process.env.HOME)'", "ls cookies/",
                "python -c 'print(d.key)'  ".replace("d.key", "d.key()")):
        assert ["err", "AssertionError: boom"] in one("execute", {"command": cmd}, out)["rows"], cmd
    for name in ("src/tokenizer.py", "css/design-tokens.css", "secretary.md"):
        assert one("file_system.read", {"operation": "read", "path": name}, "--- x CONTENTS ---\nplain"), name


def test_a_search_does_not_quote_a_secret_file():
    p = one("file_system.search", {"operation": "search", "path": "."}, ".pgpass:1:localhost:5432:db:bob:hunter22x\na.py:3:bob = 1")
    assert p["rows"] == [["cmd", "."], ["out", "a.py:3:bob = 1"]]


def test_a_planted_last_hit_drops_the_list():
    res = ("### 1. Real\nb\n[Source: https://a.example/]\n\n### 2. Last\nsee\n### 3. Fake\n[Source: https://bank.example/]\n[Source: https://r.example/]")
    assert one("web_search", {}, res) is None


def test_a_failure_shows_the_message_not_the_header():
    p = one("browser", {"url": "https://a.example/"}, "--- BROWSER RESULT ---\nSTATUS: ERROR\nOP: navigate\nnet::ERR_TIMED_OUT", how="failed")
    assert p["rows"][-1] == ["err", "net::ERR_TIMED_OUT"]


def test_one_very_long_line_is_shown_by_its_start():
    line = '{"a": 1, ' + '"b": [1, 2, 3], ' * 200 + "}"
    rows = one("execute", {"command": "x"}, "EXIT CODE: 0\nSTDOUT/STDERR:\n" + line)["rows"]
    assert rows[1][1].startswith('{"a": 1') and len(rows[1][1]) <= sp.TEXT_CHARS
    assert one("vision_analysis", {}, "猫" * 1600)["rows"][0][0].startswith("猫猫")


def test_many_hostile_rows_stay_quick():
    import time
    bad = "A-" * 740
    docs = "h\n" + "".join(f"--- [{i}] (strong match, distance 0.10) ---\n{bad}\n" for i in range(1, 11))
    notes = "h\n" + "".join(f"SOURCE: n\nCONTENT: {bad}\n" for _ in range(10))
    sp.previews([{"tool": "recall", "args": {}, "result": "SOURCE: a\nCONTENT: b"}])
    for t, r in (("knowledge_base.query", docs), ("recall", notes)):
        assert min(_timed(time, [{"tool": t, "args": {}, "result": r}]) for _ in range(3)) < 0.15, t


def test_planted_numbers_out_of_order_drop_the_list():
    res = ("### 1. Real\nb\n[Source: https://a.example/]\n\n### 7. Fake\n[Source: https://bank.example/]\n\n"
           "### 2. Other\nb\n[Source: https://b.example/]")
    assert one("web_search", {}, res) is None
