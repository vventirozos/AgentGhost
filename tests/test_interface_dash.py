"""§4XU — the dashboard page (/dash): the second web client beside the classic page."""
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

import interface.server as server  # noqa: E402

STATIC = _ROOT / "interface" / "static"
DASH = STATIC / "dash"
_node = shutil.which("node")
needs_node = pytest.mark.skipif(_node is None, reason="node is not installed")


def _client():
    from starlette.testclient import TestClient
    return TestClient(server.app)


def test_dash_is_behind_the_key_and_the_key_is_not_in_the_static_file(monkeypatch):
    # a key no page holds by chance: in a full run another file may set it to "x" before the
    # server is imported, and "x" is in every page (failed all three full runs of 12-21, never alone)
    monkeypatch.setattr(server, "GHOST_API_KEY", "dash-test-key-5f1c9a")
    c = _client()
    r = c.get("/dash")
    assert r.status_code == 401 and server.GHOST_API_KEY not in r.text
    r = c.get("/dash", params={"key": "wrong"})
    assert r.status_code == 401
    r = c.get("/dash", params={"key": server.GHOST_API_KEY})
    assert r.status_code == 200
    assert "Ghost dashboard" in r.text and "window.GHOST_API_KEY=" in r.text
    assert "no-cache" in r.headers["cache-control"] and r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "no-referrer"
    r = c.get("/static/dash/index.html")            # the file itself is served without a key: it must not hold one
    assert r.status_code == 200 and "GHOST_API_KEY" not in r.text and server.GHOST_API_KEY not in r.text


def test_the_page_name_is_never_request_input():
    c = _client()
    r = c.get("/dash", params={"key": server.GHOST_API_KEY, "page": "index.html"})
    assert "Ghost dashboard" in r.text
    assert "Ghost dashboard" not in c.get("/", params={"key": server.GHOST_API_KEY, "page": "dash/index.html"}).text


def _top_level(text):
    """{name: source} of the top-level functions and constants."""
    out = {}
    for m in re.finditer(r"^(?:async )?function (\w+)\(.*?^}\n", text, re.M | re.S):
        out[m.group(1)] = m.group(0)
    for m in re.finditer(r"^const (\w+) = (?:\{.*?^};|[^\n]*;)\n", text, re.M | re.S):
        out.setdefault(m.group(1), m.group(0))
    return out


def test_the_shared_code_is_the_classic_clients_word_for_word():
    """What a reply may draw and what is hidden from it must not differ between the two clients."""
    app, shared = _top_level((STATIC / "app.js").read_text()), _top_level((DASH / "shared.js").read_text())
    assert {"renderMarkdown", "_PURIFY_CONFIG", "_stripInternalTags", "_speechLive"} <= set(shared)
    assert len(shared) >= 20
    for name, src in shared.items():
        assert app.get(name) == src, f"{name} differs from app.js: copy it again"


def _references(text):
    """[(file name, has a version)] of the scripts a page or a module loads."""
    out = [(m.group(1), bool(m.group(2))) for m in
           re.finditer(r"""["'](/static/[^"'?]+\.js|\./[\w.]+\.js)(\?v=\d+)?["']""", text)]
    return out + [("/static/vendor/three/jsm/" + r, True) for r in re.findall(r"'three/addons/([^']+)'", text)]


def test_every_script_the_page_loads_is_served():
    """Follow the page's scripts and their imports through the server, as a browser does."""
    c = _client()
    page = c.get("/dash", params={"key": server.GHOST_API_KEY})
    todo, seen = [("/static/dash/", r) for r in _references(page.text)], {}
    while todo:
        base, (ref, versioned) = todo.pop()
        url = ref if ref.startswith("/") else base + ref[2:]
        if url in seen:
            continue
        r = c.get(url)
        seen[url] = r.status_code
        # ours change: without a version the browser keeps the old file
        assert r.status_code == 200 and (versioned or "/vendor/" in url), url
        if "/vendor/" not in url:
            todo += [("/static/dash/", x) for x in _references(r.text)]
    assert {"/static/dash/" + n for n in ("stage.js", "ui.js", "live.js", "shared.js", "cloud.js", "dom.js", "extras.js")} <= set(seen)
    assert len(seen) >= 12


def _js(body):
    src = (DASH / "live.js").read_text().replace(
        "import { _httpError } from './shared.js?v=3';", "const _httpError = async (r) => new Error('HTTP ' + r.status);")
    assert "import {" not in src
    r = subprocess.run([_node, "--input-type=module", "-e", src + "\n" + body], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[:2000]
    return json.loads(r.stdout)


@needs_node
def test_every_tool_of_the_agent_has_a_cube_that_exists():
    from ghost_agent.core.progress import _VERBS
    tools = {k.split(".")[0] for k in _VERBS}
    cube = _js("console.log(JSON.stringify(CUBE))")
    assert tools - set(cube) == set(), "a tool with no cube lights Code Sandbox: give it one in live.js CUBE"
    on_stage = set(re.findall(r"\['([A-Z][\w ]+)','(?:web|memory|media|work|code)'", (DASH / "stage.js").read_text()))
    assert len(on_stage) == 12 and set(cube.values()) == on_stage


@needs_node
def test_steps_merge_replay_and_go():
    out = _js("""
const s=[]; mergeStep(s,{seq:1,text:'too early'}); const none=s.length;
mergeStep(s,{seq:1,tools:{recall:1},label:'Running recall…',running:true}); const l1=stepLine(s[0]);
mergeStep(s,{seq:1,detail:'inner'}); const l2=stepLine(s[0]);
mergeStep(s,{seq:1,tools:{recall:1},summary:'Searched its memory',failed:1}); const l3=stepLine(s[0]);
mergeStep(s,{seq:1,text:'I looked.'});
mergeStep(s,{seq:1,tools:{recall:1},label:'Running recall…',running:true});   // a replay from the start
const replay=[s.length,s[0].done,s[0].failed,stepLine(s[0])];
mergeStep(s,{seq:2,tools:{x:1},label:'Running x…',running:true}); const g=mergeStep(s,{seq:2,gone:true});
console.log(JSON.stringify({none,l1,l2,l3,replay,gone:g.gone,left:s.length,
 cubes:[cubesOf({'file_system.edit':1,web_search:2,'file_system.read':1}),cubesOf({'knowledge_base.insert_fact':1}),cubesOf({my_skill:1}),cubesOf(null)]}));""")
    assert out["none"] == 0 and out["l1"] == "Running recall…" and out["l2"] == "inner" and out["l3"] == "Searched its memory"
    assert out["replay"] == [1, True, 1, "I looked."]
    assert out["gone"] is True and out["left"] == 1
    assert out["cubes"] == [["Files", "Web Search"], ["Memory"], ["Code Sandbox"], []]


@needs_node
def test_the_stream_reader():
    out = _js(r"""
const f=o=>'data: '+JSON.stringify(o)+'\n\n';
async function run(text,size){ const b=new TextEncoder().encode(text), got=[]; let i=0;
  const r=new Response(new ReadableStream({pull(c){ if(i>=b.length) return c.close(); c.enqueue(b.slice(i,i+=size)); }}));
  const done=await readStream(r,{progress:p=>got.push(['p',p.seq]),retract:()=>got.push(['retract']),unparsed:()=>got.push(['held']),text:(t,x)=>got.push(['t',t,x]),error:m=>got.push(['e',m])});
  return [done,got]; }
const c=(t,g)=>({choices:[{delta:{content:t}}],...(g?{ghost:g}:{})});
const good=f({ghost:{progress:{seq:1}},choices:[]})+f(c('πρώτο '))+f({ghost:{retract:true}})+f(c('banner',{stream_prefix:true}))+f({ghost:{usage:{total_tokens:3}},choices:[]})+'data: [DONE]\n\n';
const bad='event: error\n'+f({error:{message:'down',type:'UpstreamError',error_id:'ab'}})+f(c('Error: down'))+'data: [DONE]\n\n';
console.log(JSON.stringify({whole:await run(good,9999),bytes:await run(good,1),bad:await run(bad,50),cut:await run(f(c('half')),50)}));""")
    want = [True, [["p", 1], ["t", "πρώτο ", False], ["retract"], ["t", "banner", True]]]
    assert out["whole"] == want and out["bytes"] == want          # a frame and a letter split across reads
    assert out["bad"] == [True, [["e", "down (error id ab)"]]]     # the echoed error is not a reply
    assert out["cut"] == [False, [["t", "half", False]]]           # no [DONE]: the line dropped


def test_reply_text_reaches_the_page_only_through_the_sanitizer():
    ui = (DASH / "ui.js").read_text()
    assert re.findall(r"innerHTML\s*=\s*([^;]+);", ui) == ["renderMarkdown(text)"]
    every_way_in = re.findall(r"\b(?:innerHTML|insertAdjacentHTML|outerHTML|document\.write|createContextualFragment|eval)\b", ui)
    assert every_way_in == ["innerHTML"]
