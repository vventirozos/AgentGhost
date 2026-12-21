"""§4YD — the dashboard's own two cubes, Thinking and Progress (operator 12-18: the narrator's sentences "are
getting ignored"; "2 new special boxes, one for progress and one for thinking, that when mouse over it shows
details"), and the step's thinking the agent sends a results client for the first one."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("GHOST_API_KEY", "test-ghost-key")
_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ghost_agent.core import progress as P  # noqa: E402
from ghost_agent.core.progress import ProgressNarrator, thinking_shown  # noqa: E402
from ghost_agent.core.reply_tap import ReplyTap  # noqa: E402

DASH = _ROOT / "interface" / "static" / "dash"
_node = shutil.which("node")
needs_node = pytest.mark.skipif(_node is None, reason="node is not installed")


def _js(body):
    src = (DASH / "live.js").read_text().replace(
        "import { _httpError } from './shared.js?v=3';", "const _httpError = async (r) => new Error('HTTP ' + r.status);")
    assert "import {" not in src
    r = subprocess.run([_node, "--input-type=module", "-e", src + "\n" + body], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[:2000]
    return json.loads(r.stdout)


# ── the agent: a step's thinking, for a client that shows results ──────────────────────────────

class _Result(str):
    is_failure = False
    call_args = None


def _drive(results, reasoning):
    tap = ReplyTap("r1", "m", 1)
    tap.progress_results = results
    n = ProgressNarrator(tap, None, "q", why_quiet="off")
    res = _Result("### 1. Title\nbody\n[Source: https://a.example/x]")
    res.call_args = {"query": "q"}
    n.before_batch([{"function": {"name": "web_search", "arguments": "{}"}}])
    n.after_batch([{"name": "web_search", "content": res}], reasoning, "")
    frames = []
    while not tap.queue.empty():
        frames.append(json.loads(tap.queue.get_nowait().decode()[6:])["ghost"]["progress"])
    return n, frames


async def test_the_done_frame_of_a_results_client_carries_the_thinking_and_nothing_else_does(caplog, capsys, monkeypatch):
    caplog.set_level("DEBUG")
    said = []
    import ghost_agent.utils.logging as GL
    real = GL.pretty_log
    monkeypatch.setattr(GL, "pretty_log", lambda *a, **k: (said.append(repr((a, k))), real(*a, **k))[1])
    n, frames = _drive(True, "The owner wants the zebra-crossing rules. I will search for them.")
    assert [f.get("thinking") for f in frames] == [None, "The owner wants the zebra-crossing rules. I will search for them."]
    assert "zebra" not in json.dumps(n.steps), "the turn record keeps no thinking"
    io = capsys.readouterr()
    assert "zebra" not in caplog.text + "".join(said) + io.out + io.err, "the thinking is never logged, by either logger"
    n, frames = _drive(False, "The owner wants the zebra-crossing rules.")
    assert "thinking" not in json.dumps(frames) and "zebra" not in json.dumps(frames)
    n, frames = _drive(True, "")
    assert "thinking" not in frames[-1] and frames[-1]["summary"]


class _Line:
    """A side model that answers every narrator call with one clean sentence."""
    off_main_only_seen = None

    async def chat_completion(self, *a, **k):
        return {"choices": [{"message": {"content": "I searched the web."}}]}

    def __getattr__(self, name):                    # whatever else the narrator asks of a client
        async def call(*a, **k):
            return {"choices": [{"message": {"content": "I searched the web."}}]}
        return call


async def test_no_other_frame_of_a_step_carries_thinking(monkeypatch):
    """Review: the cut frame, a task turn's inner steps and the sentence frame had no pin."""
    import asyncio
    why = "The owner wants the zebra-crossing rules."
    call = [{"function": {"name": "web_search", "arguments": "{}"}}]

    def frames_of(tap):
        out = []
        while not tap.queue.empty():
            out.append(json.loads(tap.queue.get_nowait().decode()[6:])["ghost"]["progress"])
        return out

    tap = ReplyTap("r1", "m", 1)                    # a step that was cut: the answer began while it ran
    tap.progress_results = True
    n = ProgressNarrator(tap, None, "q", why_quiet="off")
    n.before_batch(call)
    n.close()
    cut = frames_of(tap)
    assert cut[-1].get("cut") is True and "thinking" not in json.dumps(cut)

    tap = ReplyTap("r1", "m", 1)                    # a project task's turn inside a running step
    tap.progress_results = True
    n = ProgressNarrator(tap, None, "q", why_quiet="off")
    n.before_batch([{"function": {"name": "manage_projects", "arguments": "{}"}}])
    inner = P._TaskTurnNarrator(n)
    res = _Result("### 1. Title\nbody\n[Source: https://a.example/x]")
    res.call_args = {"query": "q"}
    inner.before_batch(call)
    inner.after_batch([{"name": "web_search", "content": res}], why, "")
    got = frames_of(tap)
    assert any(f.get("in") for f in got), "the inner step was sent"
    assert "zebra" not in json.dumps(got)

    monkeypatch.setattr(P, "worker_is_off_main", lambda llm: True, raising=False)
    tap = ReplyTap("r1", "m", 1)                    # the sentence frame, written by the side model
    tap.progress_results = True
    n = ProgressNarrator(tap, _Line(), "q")
    n.before_batch(call)
    n.after_batch([{"name": "web_search", "content": res}], why, "")
    for _ in range(100):
        if n._task is None or n._task.done():
            break
        await asyncio.sleep(0.02)
    got = frames_of(tap)
    with_it = [f for f in got if "thinking" in f]
    assert len(with_it) == 1 and with_it[0].get("summary"), "the done frame, once"
    late = [f for f in got if "text" in f or "none" in f]
    assert late and all("thinking" not in f for f in late), got


def test_a_slow_reading_ends_the_thinking_for_the_request(monkeypatch):
    """Review: the redactor took about a second on 6,000 characters of "a-a-a-", on the event loop, every step."""
    import time as real_time
    calls, took = [], {"thought 0": 0.1, "thought 1": 0.3, "thought 2": 0.0}

    class Clock:
        now = 100.0
        time = staticmethod(real_time.time)
        perf_counter = staticmethod(lambda: Clock.now)

    def shown(reasoning):
        calls.append(reasoning)
        Clock.now += took[reasoning]
        return "a thought"
    monkeypatch.setattr(P, "thinking_shown", shown)
    monkeypatch.setattr(P, "time", Clock)
    tap = ReplyTap("r1", "m", 1)
    tap.progress_results = True
    n = ProgressNarrator(tap, None, "q", why_quiet="off")
    res = _Result("ok")
    res.call_args = {}
    for i in range(3):
        n.before_batch([{"function": {"name": "recall", "arguments": "{}"}}])
        n.after_batch([{"name": "recall", "content": res}], f"thought {i}", "")
    assert calls == ["thought 0", "thought 1"], "the third step's thinking is not read after the slow second one"
    frames = []
    while not tap.queue.empty():
        frames.append(json.loads(tap.queue.get_nowait().decode()[6:])["ghost"]["progress"])
    done = [f for f in frames if f.get("summary")]
    assert ["thinking" in f for f in done] == [True, True, False]
    assert P.THINKING_SLOW_S == 0.25
    other = ProgressNarrator(ReplyTap("r2", "m", 1), None, "q", why_quiet="off")       # the next request starts fresh
    other.tap.progress_results = True
    other.before_batch([{"function": {"name": "recall", "arguments": "{}"}}])
    other.after_batch([{"name": "recall", "content": res}], "thought 2", "")
    assert calls[-1] == "thought 2" and len(calls) == 3


def test_a_reading_that_fails_still_sends_the_step(monkeypatch):
    def boom(reasoning):
        raise RuntimeError("redactor")
    monkeypatch.setattr(P, "thinking_shown", boom)
    n, frames = _drive(True, "anything")
    assert frames[-1]["summary"] and "thinking" not in frames[-1] and frames[-1]["results"]


def test_a_password_on_a_command_line_is_masked_as_in_a_shown_result():
    """Review: the same done frame carried `-p[redacted]` in its result and the password in its thinking."""
    for line, secret in (("I will run mysql -u root -pS3cretPw9 app to check.", "S3cretPw9"),
                         ("Then sshpass -p 'S3cretPw9' ssh root@host uptime.", "S3cretPw9"),
                         ("Use curl -u admin:S3cretPw9 https://lab.example/api next.", "S3cretPw9"),
                         ("redis-cli -a S3cretPw9 ping should answer.", "S3cretPw9")):
        assert secret not in thinking_shown(line), line


def test_the_read_window_does_not_start_inside_a_secret():
    """Review: the 6,000 character window cut `sk-ant-…` or `password=…` in two; a long key block after it
    shortened the text and the half was shown."""
    pem = "\n-----BEGIN PRIVATE KEY-----\n" + "\n".join("A" * 64 for _ in range(72)) + "\n-----END PRIVATE KEY-----\n"
    prose = ("so I will read the file next. " * 80).rstrip()
    key = "sk-ant-api03-" + "Zq7" * 15
    tried = 0
    for secret, line in ((key, "the key is " + key), ("hunter22secretVERYLONG", "password=hunter22secretVERYLONG")):
        for inside in range(1, len(line)):
            rest = line[inside:] + pem                           # the window: the line from `inside` on, the key block,
            text = "word " * 300 + line + pem + prose[-(P.THINKING_READ_CHARS - len(rest)):]      # and prose to fill it
            tried += text[-P.THINKING_READ_CHARS:].startswith(line[inside:])
            shown = thinking_shown(text)
            assert secret[-10:] not in shown and shown.endswith("next."), (line[:12], inside, shown[:80])
    assert tried == len("the key is " + key) - 1 + len("password=hunter22secretVERYLONG") - 1, "the window must start inside the line"


def test_where_the_read_window_starts(monkeypatch):
    R, C = P.THINKING_READ_CHARS, P.THINKING_CHARS
    seen = {}
    real = P._redact
    monkeypatch.setattr(P, "_redact", lambda text: (seen.__setitem__("read", text), real(text))[1])
    body = "b" * 20 + " "
    thinking_shown("x" * 50 + ("head alpha beta\nline two here " + body * 400)[:R])
    assert seen["read"].startswith("line two here "), "at the first line break, not the first space, and after it"
    thinking_shown("x" * 50 + ("head alpha beta " + body * 400)[:R])
    assert seen["read"].startswith("alpha beta "), "no line break: after the first space"
    late = "q" * (R - C + 10) + "\n" + "tail " * 290
    thinking_shown("x" * 50 + late[:R])
    assert "q" * 100 in seen["read"][:200], "a break later than the shown part could need is not waited for"
    thinking_shown("short and whole")
    assert seen["read"] == "short and whole"


def test_the_shown_end_of_a_long_thought():
    words = " ".join(f"w{i}" for i in range(1000, 1400))                    # no rule touches these
    giant = "Gh" * 14 + "-" + "hG" * 14                                      # a first word of 57 characters
    shown = thinking_shown("intro " * 300 + giant + " " + words[-(P.THINKING_CHARS - 50):])
    assert shown.startswith("… ") and shown[2:51] == giant[-49:], "49 characters of a first word are kept, not skipped"
    shown = thinking_shown("intro " * 300 + giant + " " + words[-(P.THINKING_CHARS - 20):])
    assert shown.startswith("… ") and "hG" not in shown, "19 characters of one are skipped"
    cmd = thinking_shown("intro " * 1500 + "then mysql -u root -pS3cretPw9 app and done")
    assert cmd.startswith("… ") and "S3cretPw9" not in cmd, "the command rules run on a long thought too"
    assert thinking_shown("a line\n" + "x " * 2000 + "end   ").endswith("x end")


def test_a_line_that_reads_as_credentials_is_hidden_whole():
    """Review 2: `password = "correct horse battery staple"` was shown as `"<REDACTED> horse battery staple"`."""
    shown = thinking_shown('First I check.\ncfg password = "correct horse battery staple" now\nThen I go on.')
    assert shown == "First I check.\n" + P.THINKING_HIDDEN + "\nThen I go on."
    assert "horse" not in thinking_shown('cfg password = "correct horse battery staple" now')
    for plain in ("The header is day,kWh. A short script can sum each week: run it in the sandbox.",
                  'Plan: 1) read the file 2) fix key = row["kWh"] 3) rerun. The token count is fine.',
                  "The secret to a good plan: keep it short.", "Set max_tokens=128000 and temperature: 0.2 for the probe."):
        assert thinking_shown(plain) == plain
    H = P.THINKING_HIDDEN
    # review 3: asked line by line, the rules that need two lines never met
    assert thinking_shown("The file says:\npassword:\n  correct horse battery staple\nI will use it.\n\nNext stays.") == H + "\n\nNext stays."
    assert thinking_shown("Intro stays.\n\napi_key =\n  zebra-lamp-quiet-river") == "Intro stays.\n\n" + H
    assert thinking_shown("ok\n\nAPP_ENV=prod\nAPP_REGION=eu\nAPP_PEPPER=mango-tree-walks\n\nafter") == "ok\n\n" + H + "\n\nafter"
    assert thinking_shown("APP_ENV=prod\n\nAPP_REGION=eu\n\nAPP_PEPPER=mango-tree-walks") == H, "spread over paragraphs: all of it"
    assert thinking_shown("plain thinking\n\nmore plain thinking") == "plain thinking\n\nmore plain thinking"
    from ghost_agent.core import step_preview as SP
    assert SP.reads_sensitive(H) is False
    old = SP._until
    try:
        SP._until = 1.0                                          # the last step's preview budget, long spent
        assert SP._sensitive("an ordinary line") is True and thinking_shown("an ordinary line") == "an ordinary line"
        SP._until = 0.0
        assert SP._sensitive("an ordinary line") is False and SP._sensitive("Authorization: Bearer abcdefghijklmnop") is True
    finally:
        SP._until = old


def test_a_long_thought_the_redactor_shortened_still_says_its_start_is_missing():
    pem = "-----BEGIN PRIVATE KEY-----\n" + "\n".join("A" * 64 for _ in range(60)) + "\n-----END PRIVATE KEY-----"
    text = "word " * 600 + "\n" + pem + "\nand then I stop."
    assert len(text) > P.THINKING_READ_CHARS
    shown = thinking_shown(text)
    assert len(shown) < 1500 and shown.startswith("… ") and shown.endswith("and then I stop.")


def test_thinking_shown_is_the_end_redacted_and_bounded():
    assert thinking_shown("  a  b\t c\n\n\n\nd ") == "a b c\n\nd"
    assert thinking_shown("") == "" and thinking_shown(None) == "" and thinking_shown({"a": 1}) == "" and thinking_shown("   \n ") == ""
    assert P.THINKING_CHARS == 1500 and P.THINKING_READ_CHARS == 6000
    for sep in (" ", "\n"):
        mid_word = 0
        for k in range(1, 11):                                   # the cut lands inside a word for most of these
            long = sep.join(f"w{i}" for i in range(1000, 4000)) + sep + "e" * k
            out = thinking_shown(long)
            assert 1400 < len(out) <= 1502
            assert re.fullmatch(r"… (w\d{4}\s)+e{%d}" % k, out), ("it starts at a whole word", sep, k, out[:20])
            mid_word += long[-1500] != "w"
        assert mid_word >= 8, "the fixture must cut inside a word"
    assert not thinking_shown("x" * P.THINKING_CHARS).startswith("…")
    assert thinking_shown("y" * 5000) == "[long encoded value]", "a result's rule for a long run applies"
    key = "sk-ant-api03-" + "A" * 44
    shown = thinking_shown(f"I found it.\nThe key {key} works for hunter@example.org\nSo I can log in.")
    assert key not in shown and "hunter@example.org" not in shown
    assert shown.startswith("I found it.\n") and shown.endswith("\nSo I can log in.")


def test_a_secret_is_redacted_before_the_clip_can_halve_it():
    key = "sk-ant-api03-" + "B" * 44
    for pad in range(P.THINKING_CHARS - len(key) - 4, P.THINKING_CHARS + 4):
        shown = thinking_shown("start " + key + " " + "z" * pad)
        assert "B" * 8 not in shown, pad


def test_thinking_the_redactor_cannot_read_is_not_shown(monkeypatch):
    monkeypatch.setattr(P, "_redact", lambda text: "")
    assert thinking_shown("anything at all") == ""
    monkeypatch.setattr(P, "_redact", lambda text: "\n " + text + " \n\n")
    assert thinking_shown("what is left is trimmed") == "what is left is trimmed"


# ── the page: what the two cubes show ──────────────────────────────────────────────────────────

@needs_node
def test_a_step_keeps_its_thinking_and_its_summary_beside_its_sentence():
    out = _js("""
const s=[]; mergeStep(s,{seq:1,tools:{recall:1},label:'Running recall…',running:true}); const h1=stepHead(s[0]);
mergeStep(s,{seq:1,tools:{recall:1},summary:'Searched its memory',thinking:'I should look first.'});
mergeStep(s,{seq:1,text:'I looked.'}); mergeStep(s,{seq:1,thinking:''}); mergeStep(s,{seq:1,thinking:{a:1}});
console.log(JSON.stringify({h1,h2:stepHead(s[0]),line:stepLine(s[0]),thinking:s[0].thinking,text:s[0].text,empty:stepHead({})}));""")
    assert out == {"h1": "Running recall…", "h2": "Searched its memory", "line": "I looked.",
                   "thinking": "I should look first.", "text": "I looked.", "empty": "Working"}


@needs_node
def test_the_newest_sentence_is_the_one_that_arrived_last_not_the_last_step():
    out = _js("""
const s=[]; const none=lastSaid(s);
for(const q of [1,2,3]) mergeStep(s,{seq:q,tools:{execute:1},summary:'Ran a command'});
mergeStep(s,{seq:3,text:'three'}); const a=lastSaid(s); mergeStep(s,{seq:1,text:'one, late'}); const b=lastSaid(s);
mergeStep(s,{seq:3,text:'three'}); const replay=lastSaid(s);                 // a replayed frame is not a new arrival
mergeStep(s,{seq:2,none:'busy'}); const c=lastSaid(s);
console.log(JSON.stringify({none,a,b,replay,c,step:saidStep(s).seq}));""")
    assert out == {"none": "", "a": "three", "b": "one, late", "replay": "one, late", "c": "one, late", "step": 1}


@needs_node
def test_thinking_is_lit_only_between_steps_of_a_working_turn():
    out = _js("""
const T={steps:[],answering:false,ended:0,idle:1000,lastThought:0}, r=[];
r.push(mindOf(null), mindOf(T));                                             // nothing; a turn that just began
let s=mergeStep(T.steps,{seq:1,tools:{execute:1},label:'Running',running:true}); r.push(mindOf(T));
mergeStep(T.steps,{seq:1,tools:{execute:1},summary:'Ran a command'}); r.push(mindOf(T));
mergeStep(T.steps,{seq:1,text:'I ran it.'}); r.push(mindOf(T));
mergeStep(T.steps,{seq:2,in:1,task:'t',tools:{execute:1},label:'inner',running:true}); r.push(mindOf(T));     // a task's step runs
mergeStep(T.steps,{seq:2,gone:true}); r.push(mindOf(T));
T.answering=true; r.push(mindOf(T)); T.answering=false; T.ended=5; r.push(mindOf(T));
console.log(JSON.stringify(r));""")
    off = {"thinking": False, "said": "", "steps": 0}
    assert out == [off, {"thinking": True, "said": "", "steps": 0}, {"thinking": False, "said": "", "steps": 1},
                   {"thinking": True, "said": "", "steps": 1}, {"thinking": True, "said": "I ran it.", "steps": 1},
                   {"thinking": False, "said": "I ran it.", "steps": 2}, {"thinking": True, "said": "I ran it.", "steps": 1},
                   off, off]


@needs_node
def test_progress_flashes_once_for_each_sentence_that_arrives_while_the_turn_works():
    """Review 1: a second step given the same words did not flash. Review 2: a sentence that landed while the
    answer was being written flashed when the answer was taken back."""
    out = _js("""
const T={steps:[],answering:false,ended:0}, r=[];
r.push(newlySaid(null), newlySaid(T));
for(const q of [1,2,3]) mergeStep(T.steps,{seq:q,tools:{execute:1},summary:'Ran a command'});
mergeStep(T.steps,{seq:1,text:'I ran it.'}); r.push(newlySaid(T), newlySaid(T));         // once
mergeStep(T.steps,{seq:2,text:'I ran it.'}); r.push(newlySaid(T));                       // the same words, a new arrival
mergeStep(T.steps,{seq:2,text:'I ran it.'}); r.push(newlySaid(T));                       // a replayed frame
T.answering=true; mergeStep(T.steps,{seq:3,text:'Late.'}); r.push(newlySaid(T));         // landed under the answer
T.answering=false; r.push(newlySaid(T));                                                 // the answer was taken back
const N={steps:[],answering:false,ended:0}; r.push(newlySaid(N));                        // the next turn starts clean
mergeStep(N.steps,{seq:1,tools:{x:1},summary:'x'}); mergeStep(N.steps,{seq:1,text:'New.'}); N.ended=5; r.push(newlySaid(N));
console.log(JSON.stringify(r));""")
    assert out == [False, False, True, False, True, False, False, False, False, False]


@needs_node
def test_the_thinking_clock_counts_each_wait_once():
    out = _js("""
const T={steps:[],answering:false,ended:0,idle:1000,lastThought:0}, land=(f,now)=>landStep(T,f,now);
const none=land({seq:9,text:'no such step'},1500);
land({seq:1,tools:{execute:1},label:'Running',running:true},4000);           // thought 3 s before step 1
land({seq:1,tools:{execute:1},summary:'Ran a command'},9000);                // it ran 5 s: not thinking
land({seq:2,in:1,task:'t',tools:{execute:1},summary:'inner'},9500);          // a task's inner step is not a thought
land({seq:3,tools:{recall:1},label:'Running',running:true},11500);           // thought 2 s since the inner step ended
const before=[T.steps.map(s=>s.thought||0),T.idle];
land({seq:1,tools:{execute:1},label:'Running',running:true},20000); land({seq:1,tools:{execute:1},summary:'Ran a command'},20000);   // a replay
const after=[T.steps.map(s=>s.thought||0),T.idle];
land({seq:3,tools:{recall:1},summary:'Recalled'},12000); T.lastThought=700;
const sum=thoughtMs(T), running=thoughtMs(T,13000), idle=T.idle;
land({seq:4,tools:{x:1},label:'Running',running:true},14000); const g=land({seq:4,gone:true},15000);          // a step that ran nothing
const gone=[T.steps.length,T.idle,g.gone];
land({seq:4,tools:{x:1},label:'Running',running:true},30000); land({seq:4,gone:true},31000);                  // read again from the start
const again=[T.steps.length,T.idle];
land({seq:5,tools:{x:1},label:'Running',running:true},33000); const five=T.steps.at(-1).thought;              // 21 s since 12 s: the refused step took none of it
T.gap=true; land({seq:5,tools:{x:1},summary:'x'},40000); land({seq:6,tools:{x:1},label:'Running',running:true},90000);
console.log(JSON.stringify({none,before,after,sum,running,idle,gone,again,five,afterGap:T.steps.at(-1).thought}));""")
    assert out["none"] is None
    assert out["before"] == [[3000, 0, 2000], 9500] and out["after"] == out["before"]
    assert out["sum"] == 5700 and out["running"] == 6700 and out["idle"] == 12000
    assert out["gone"] == [3, 12000, True], "a step that ran nothing gives the wait back"
    assert out["again"] == [3, 12000], "and read again it changes nothing"
    assert out["five"] == 21000
    assert out["afterGap"] == 0, "a step first seen after a lost connection has no time: its start was missed"


def test_the_page_lands_every_frame_through_the_tested_function():
    ui = (DASH / "ui.js").read_text()
    assert "const s=landStep(T,f,Date.now()); if(!s) return;" in ui and "mergeStep(" not in ui and "clockStep(" not in ui
    assert "if(newlySaid(T)) stage.said?.();" in ui and ".flashed" not in ui, "an arriving sentence stirs the cloud"
    assert "T.gap=true; say('Reconnecting',3);" in ui


@needs_node
def test_the_usage_frame_reaches_the_page_and_is_never_reply_text():
    out = _js("""
const enc=new TextEncoder(), frames=[{ghost:{progress:{seq:1,tools:{recall:1},summary:'x',thinking:'t'}}},{choices:[{delta:{content:'Hi'}}]},
  {choices:[],ghost:{usage:{completion_tokens:12,calls:2}}}];
const body=new ReadableStream({start(c){ for(const f of frames) c.enqueue(enc.encode('data: '+JSON.stringify(f)+'\\n\\n')); c.enqueue(enc.encode('data: [DONE]\\n\\n')); c.close(); }});
const got={text:'',usage:null,steps:[]};
const done=await readStream(new Response(body),{progress:f=>got.steps.push(f.thinking),text:t=>{got.text+=t;},usage:u=>{got.usage=u;},retract(){},unparsed(){},error(){}});
const body2=new ReadableStream({start(c){ c.enqueue(enc.encode('data: '+JSON.stringify(frames[2])+'\\n\\ndata: [DONE]\\n\\n')); c.close(); }});
const quiet=await readStream(new Response(body2),{progress(){},text(){ throw new Error('text'); },retract(){},unparsed(){},error(){}});      // a page with no usage handler
console.log(JSON.stringify({done,quiet,...got}));""")
    assert out == {"done": True, "quiet": True, "text": "Hi", "usage": {"completion_tokens": 12, "calls": 2}, "steps": ["t"]}


def _stage_tools():
    """(name, colour) of each cube, in ring order."""
    return re.findall(r"\['([A-Z][\w ]+)','(#[0-9a-f]{6})',", (DASH / "stage.js").read_text())


def _head(name):
    return subprocess.run(["git", "-C", str(_ROOT), "show", f"HEAD:interface/static/dash/{name}"], capture_output=True, text=True).stdout


def test_the_ring_is_the_twelve_tools_again_and_the_mind_has_no_shape():
    """Operator 12-19, after two cubes, a diamond, a hypercube and a ball: "remove the ball altogether, hovering
    over the network shows thinking / progress"."""
    src = (DASH / "stage.js").read_text()
    tools = _stage_tools()
    assert len(tools) == 12 and "Mind" not in [n for n, _ in tools]
    for gone in ("mindShape", "MIND_R", "N_TOOLS", "SLOT", "OctahedronGeometry", "'l mind'", "bulb:"):
        assert gone not in src, gone
    assert "const ang=(75-30*i)*Math.PI/180" in src and "const RX=5.15, RY=3.2, HALF=.41;" in src, "where the cubes stood before"
    assert "row=i<6?i:11-i, top=60+u*.75, y=top+row*(H-top-u*.8)/5;" in src
    assert "atan(p.y,p.x)/6.28318*12.;" in src and "const any=cubes.some(c=>c.target);" in src
    page = (DASH / "index.html").read_text()
    assert ".l.mind" not in page
    live = (DASH / "live.js").read_text()
    assert "'Mind'" not in re.search(r"export const CUBE = \{(.*?)\n\};", live, re.S).group(1), "no tool is the Mind"


@needs_node
def test_the_pointer_on_the_cloud_is_the_mind_only_on_the_stage():
    src = (DASH / "stage.js").read_text()
    decl = re.search(r"\nconst MIND=TOOLS\.length, onCloud=(\(x,y\)=>.*?);\nconst id=(n=>.*?);\n", src)
    out = subprocess.run([_node, "-e", f"""
const TOOLS=[...Array(12).keys()].map(i=>['T'+i]); let reading=false; const W=1500,H=900,CY=390,unit=86;
const MIND=TOOLS.length, onCloud={decl.group(1)}; const id={decl.group(2)};
const r=[MIND,id('Mind'),id('T3'),id('nothing'),onCloud(750,390),onCloud(750+1.69*86,390),onCloud(750+1.71*86,390),onCloud(750,390-1.71*86)];
reading=true; r.push(onCloud(750,390)); console.log(JSON.stringify(r));"""], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr[:1500]
    assert json.loads(out.stdout) == [12, 12, 3, -1, True, True, False, False, False]
    # a cube wins over the cloud behind it; panels and the conversation are not the cloud
    assert ("over=e.target.closest?.('#sessions,#alerts,#chat,.tile,dialog')?-1:pick(); if(over<0&&!e.target.closest?.("
            "'#sessions,#alerts,#chat,.tile,dialog')&&onCloud(e.clientX,e.clientY)) over=MIND;") in src
    assert "name:i=>i===MIND?'Mind':TOOLS[i][0], color:n=>n==='Mind'?INK:TOOLS[id(n)][1]," in src
    assert "cube:i=>i===MIND?coreBox():cubes[i].box, label:i=>i===MIND?noLabel:cubes[i].el," in src, "live 12-19: a card reads its cube's label; the Mind has none"
    assert "if(i<0){ if(reading?plain:Math.hypot(e.clientX-W/2,e.clientY-CY)<1.7*unit) ui.toggle(); return; } ui.clickCube(i); });" in src, "a click on the cloud still changes the view"


def test_the_minds_card_is_for_the_resting_pointer_on_the_stage_only():
    ui = (DASH / "ui.js").read_text()
    assert "const MIND=stage.id('Mind'), own=i=>i>=0&&i===MIND," in ui
    assert "(own(over)?!stage.reading():stage.reading()&&!(turn&&!turn.answering))" in ui
    assert "function peekMind(i){ if(stage.reading()||!ofTurn()||cards.some(c=>c.i===i)) return null;" in ui, "not beside a reply, not before the first question"
    assert "function clickCube(i){ if(own(i)) return;" in ui
    assert "for(const c of [...cards]) if(v?c.mind:c.peek&&!(c.mind&&c.kept)) close(c);" in ui, "the reply view closes it"
    assert "!own(i)&&usedBy(stage.name(i)).length>0" in ui
    for gone in ("lightMind", "saidLeft", "mindLit", "stage.sub", "stage.start(MIND"):
        assert gone not in ui, gone
    assert "[...Array(12).keys()].map(i=>stage.label(i).getBoundingClientRect())" in ui


def test_the_page_without_the_3d_scene_is_as_it_was():
    boot = (DASH / "boot.js").read_text()

    def plain(t):
        return re.sub(r"#[0-9a-f]{6}", "#C", re.sub(r"\?v=\d+", "?v=N", t))
    was = plain(_head("boot.js"))
    assert plain(boot) == was and was, "only the module versions and the colours differ: no Mind without the scene"
    assert "'Mind'" not in boot


def test_the_module_versions_agree():
    boot, stage, page = (DASH / "boot.js").read_text(), (DASH / "stage.js").read_text(), (DASH / "index.html").read_text()
    ui_v = set(re.findall(r"ui\.js\?v=(\d+)", boot + stage))
    live_v = set(re.findall(r"live\.js\?v=(\d+)", (DASH / "ui.js").read_text() + (DASH / "extras.js").read_text()))
    assert len(ui_v) == 1 and len(live_v) == 1, (ui_v, live_v)
    assert re.search(r"boot\.js\?v=\d+", page)
    for name, text in (("ui", boot + stage), ("stage", boot), ("boot", page), ("live", (DASH / "ui.js").read_text())):
        new = int(re.search(name + r"\.js\?v=(\d+)", text).group(1))
        old = re.search(name + r"\.js\?v=(\d+)", _head("boot.js") + _head("stage.js") + _head("index.html") + _head("ui.js"))
        assert old and new >= int(old.group(1)), name
        if (DASH / f"{name}.js").read_text() != _head(f"{name}.js"):          # right after a commit nothing has changed
            assert new > int(old.group(1)), f"{name}.js changed: a browser must not keep the old copy"


def test_no_line_is_written_over_the_cloud():
    """Operator 12-18: "i don't like it in the middle. this interrupts the whole animation"."""
    page = (DASH / "index.html").read_text()
    assert 'id="saying"' not in page and "#saying" not in page
    assert "saying" not in (DASH / "ui.js").read_text()


def test_the_turn_loop_hands_the_steps_thinking_to_the_narrator():
    """Live 12-18: the Thinking card said "not sent". The narrator was given `msg["reasoning_content"]`, which a
    streamed step's message does not have; the thinking stayed inside `_run_internal_turn`. Read from the syntax
    tree: the model call stores it on its state object, and the narrator's call reads it from there."""
    import ast
    from ghost_agent.core import agent as A
    tree = ast.parse((_ROOT / "src/ghost_agent/core/agent.py").read_text())
    fn = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)}
    stores = [n for n in ast.walk(fn["_run_internal_turn"]) if isinstance(n, ast.Assign) and len(n.targets) == 1
              and isinstance(n.targets[0], ast.Attribute) and n.targets[0].attr == "step_reasoning"
              and isinstance(n.targets[0].value, ast.Name) and n.targets[0].value.id == "rs"]
    assert len(stores) == 1 and "reasoning_content" in {x.id for x in ast.walk(stores[0].value) if isinstance(x, ast.Name)}
    finals = [h for n in ast.walk(fn["_run_internal_turn"]) if isinstance(n, ast.Try) for h in n.finalbody]
    assert not any(stores[0] in list(ast.walk(f)) for f in finals), "not in the `finally` repack: the name is unbound on a raise"
    calls = [n for n in ast.walk(fn["handle_chat"]) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "after_batch"]
    assert len(calls) == 1 and len(calls[0].args) == 3
    reads = [g for g in ast.walk(calls[0].args[1]) if isinstance(g, ast.Call) and isinstance(g.func, ast.Name) and g.func.id == "getattr"
             and isinstance(g.args[0], ast.Name) and g.args[0].id == "_its" and isinstance(g.args[1], ast.Constant) and g.args[1].value == "step_reasoning"]
    assert len(reads) == 1, "the narrator is handed what the model call stored"
    rs = A.InternalTurnState()
    rs.step_reasoning = "a thought"                               # a plain attribute is allowed
    assert rs.step_reasoning == "a thought" and "step_reasoning" not in A.InternalTurnState.__dataclass_fields__



@needs_node
def test_a_plain_click_is_not_the_end_of_a_selection():
    out = _js("""
const d={x:100,y:100,sel:false};
console.log(JSON.stringify([plainClick(d,100,100,false), plainClick(d,103,104,false), plainClick(d,106,100,false),      // still, a tremor, a drag
  plainClick(d,100,100,true), plainClick({x:100,y:100,sel:true},100,100,false), plainClick(null,5,5,false), plainClick(null,5,5,true)]));""")
    assert out == [True, True, False, False, False, True, False]


def test_beside_a_reply_a_click_on_empty_space_shows_the_stage_and_text_keeps_its_clicks():
    """Operator 12-19: "clicking on the cloud is going to the reply but the opposite doesn't happen. can it happen
    without losing things like copy paste or clicking something specific?" """
    src = (DASH / "stage.js").read_text()
    assert "addEventListener('pointerdown',e=>{ down={x:e.clientX,y:e.clientY,sel:picked()}; },true);" in src
    assert "const emptyOfLog=t=>t.id==='log'||!!t.classList?.contains('msg');" in src, "the scroller and a message's row: never a paragraph, a link, a chart"
    assert "const t=e.target, plain=plainClick(down,e.clientX,e.clientY,picked());" in src
    assert "if(reading&&plain&&emptyOfLog(t)){ ui.toggle(); return; }" in src
    assert "if(t.closest?.('#sessions,#alerts,#chat,.tile,dialog,.l,button,a,input,textarea,select,summary,[role=button]')) return;" in src, "nothing that is clicked for itself changes the view"
    page = (DASH / "index.html").read_text()
    assert 'id="log"' in page and "#chat>*{pointer-events:auto}" in page, "the conversation's scroller is what a click on a gap lands on"
    assert "h('div','msg bot')" in (DASH / "ui.js").read_text()


@needs_node
def test_a_running_tile_reads_the_clock_not_its_frames():
    """12-21, the operator's screenshot: 92 s on the tile of a render that had run 326 s. The tile added up
    the time its frames were drawn for, .05 s at most each; a slow or hidden page lost the rest."""
    got = _js("""
const T = { steps: [], idle: 1000 }, L = [];
const s = landStep(T, { seq: 1, tools: { image_generation: 1 }, label: 'Running image generation' }, 5000);
L.push(runSecs(s, 5000), runSecs(s, 331400));
landStep(T, { seq: 1, detail: 'still at it' }, 200000);            // a later frame of the step does not restart it
L.push(runSecs(s, 331400));
const t = landStep(T, { seq: 2, in: 1, tools: { browser: 1 } }, 300000);      // a project task's step has a start too
L.push(runSecs(t, 310000), runSecs(s, 4000), runSecs(null, 9));
console.log(JSON.stringify(L));
""")
    assert got == [0, 326, 326, 10, 0, 0]
    ui = (DASH / "ui.js").read_text()
    assert "runSecs(c.since,Date.now())" in ui and "c.since=s;" in ui and "c.t+=" not in ui


def test_every_tool_box_has_its_own_colour_and_both_lists_agree():
    """12-21 operator: one colour per box, once round the wheel. boot.js draws the tiles when the scene cannot start."""
    import colorsys
    import re
    stage, boot = (DASH / "stage.js").read_text(), (DASH / "boot.js").read_text()
    tools = re.findall(r"\['([A-Z][^']+)','(#[0-9a-f]{6})','", stage)
    assert len(tools) == 12 and len({c for _, c in tools}) == 12
    names = re.findall(r"'([^']+)'", re.search(r"const TOOLS = \[([^\]]*)\]", boot)[1])
    colours = re.findall(r"'([^']+)'", re.search(r"const COLOR = \[([^\]]*)\]", boot)[1])
    assert list(zip(names, colours)) == tools
    hsv = [colorsys.rgb_to_hsv(*(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))) for _, c in tools]
    assert all(s > .6 and v > .9 for _, s, v in hsv), "bright and vivid"
    steps = [(b[0] - a[0]) % 1 * 360 for a, b in zip(hsv, hsv[1:] + hsv[:1])]
    assert abs(sum(steps) - 360) < .01 and min(steps) > 12, steps       # one turn, no two neighbours alike


@needs_node
def test_every_box_called_gathers_the_cloud_into_its_own_icon(tmp_path):
    """12-21 operator: "make sure that all boxes animate the cloud to their icon when called". Memory had no shape,
    seven boxes shared three, and a call soon after another, or while one was on screen, could show nothing."""
    import json
    import subprocess
    stage = (DASH / "stage.js").read_text()
    form = dict(re.findall(r"'?([A-Z][\w ]*?)'?:'(\w+)'", re.search(r"const FORM = \{([^}]*)\}", stage)[1]))
    assert set(form) == {n for n, _ in _stage_tools()} and len(set(form.values())) == 12
    three = DASH.parent / "vendor" / "three" / "three.module.js"
    (tmp_path / "cloud.mjs").write_text((DASH / "cloud.js").read_text().replace("from 'three'", f"from '{three.as_uri()}'"))
    (tmp_path / "t.mjs").write_text("""
import { createCloud } from './cloud.mjs';
const names = %s, on = () => true, off = () => false;
const make = () => createCloud({ add(){} }, { uT:{value:0}, uAnchor:{value:[]}, uPull:{value:[]}, uHue:{value:[]} }, [], 1);
// calls = [second, icon, still running]; what stood fully formed, in order
function play(calls, secs) { const c = make(), seen = []; let was = '';
  for (let f = 0; f < secs * 20; f++) { for (const [at, n, run] of calls) if (Math.round(at * 20) === f) c.form(n, run ? on : off);
    c.step(.05, { busy:0, think:0, voice:0, hist:new Float32Array(97), out:false, vol:0, swirl:0 });
    const { shape, morph } = c.stats(), now = morph > .95 ? shape : ''; if (now && now !== was) seen.push(now); was = now; }
  return seen; }
console.log(JSON.stringify({
  parallel: play(names.map(n => [0, n, true]), 50), quick: play([[0,'search'],[.4,'graph'],[.8,'page']], 14),
  again: play([[0,'search'],[5,'search']], 9), same: play([[0,'search'],[.5,'search']], 9), stale: play(names.map(n => [0, n, false]), 50) }));
""" % json.dumps(list(form.values())))
    out = subprocess.run(["node", str(tmp_path / "t.mjs")], capture_output=True, text=True, timeout=100)
    assert out.returncode == 0, out.stderr[-1500:]
    got = json.loads(out.stdout)
    assert got["parallel"] == list(form.values()), "all twelve at once: each in turn"
    assert got["quick"] == ["search", "graph", "page"], "calls that ended before their turn still show"
    assert got["again"] == ["search", "search"] and got["same"] == ["search"]
    assert 2 <= len(got["stale"]) <= 5, "finished long ago: skipped, not played for half a minute"
