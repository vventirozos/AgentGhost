"""§4YP: the main model served by Splash (incoai) instead of llama-server.

What the agent does differently, and that a request to llama does not change:
tools strict and no model name (engine.shape), what was read from timings
(engine.prompt_read), the model and window from /v1/models + /status
(probe_splash), a profile per engine, head saves and the conversation keep
off (the prompt layout kept), Splash's /metrics names, outside calls, and
switch-model telling the engines apart.
"""
import asyncio
import http.server
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from ghost_agent.core import engine as E
from ghost_agent.core import model_profile as mp


@pytest.fixture(autouse=True)
def _engine_reset():
    E.set_main("")
    E._paths.clear()
    yield
    E.set_main("")
    E._paths.clear()


TOOLS = [{"type": "function", "function": {"name": "file_system", "description": "files",
                                           "parameters": {"type": "object", "properties": {"operation": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "execute", "strict": False, "parameters": {"type": "object"}}}]


def _payload():
    return {"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS,
            "tool_choice": "auto", "stream": True, "cache_prompt": True}


# --- engine.shape --------------------------------------------------------------

@pytest.mark.parametrize("engine", ["", "llama"])
def test_llama_and_an_unknown_engine_get_the_payload_itself(engine):
    E.set_main(engine)
    p = _payload()
    before = json.dumps(p, sort_keys=True)
    assert E.shape(p) is p
    assert json.dumps(p, sort_keys=True) == before


def test_splash_gets_strict_tools_and_no_model_name_on_a_copy():
    E.set_main("splash")
    p = _payload()
    before = json.dumps(p, sort_keys=True)
    out = E.shape(p)
    assert out is not p and json.dumps(p, sort_keys=True) == before        # the caller's payload untouched
    assert "model" not in out
    assert out["tools"][0]["function"]["strict"] is True
    assert out["tools"][1]["function"]["strict"] is False                  # a tool's own word stands
    assert out["tools"][0]["function"]["parameters"] == TOOLS[0]["function"]["parameters"]
    assert {k: v for k, v in out.items() if k not in ("tools",)} == {k: v for k, v in p.items() if k not in ("tools", "model")}


def test_splash_shape_without_tools_and_odd_inputs():
    E.set_main("splash")
    assert E.shape({"model": "x", "messages": []}) == {"messages": []}
    assert E.shape({"messages": [], "tools": []}) == {"messages": [], "tools": []}
    assert E.shape(None) is None and E.shape("x") == "x"
    odd = {"messages": [], "tools": ["not-a-dict", {"type": "function"}]}
    assert E.shape(odd)["tools"] == ["not-a-dict", {"type": "function"}]


# --- open schema parts (bench 12-21: browser actions came out [{}, {}]) ------------

def test_open_schema_writes_out_what_llama_reads_as_open():
    s = {"type": "object", "properties": {
        "actions": {"type": "array", "items": {"type": "object"}},          # browser: any action dict
        "meta": {"type": "object"},                                         # manage_projects metadata
        "tags": {"type": "array"},                                          # no items: any items
        "pt": {"type": "object", "properties": {"x": {"type": "number"}}},  # declared: stays closed
        "kv": {"type": "object", "additionalProperties": {"type": "string"}},
        "u": {"anyOf": [{"type": "object"}, {"type": "string"}]},
        "nul": {"type": ["object", "null"]},
    }, "required": ["actions"]}
    before = json.dumps(s, sort_keys=True)
    o = E.open_schema(s)
    assert json.dumps(s, sort_keys=True) == before                          # a copy
    P = o["properties"]
    assert "additionalProperties" not in o                                  # the root declares: closed
    assert P["actions"]["items"] == {"type": "object", "additionalProperties": True}
    assert P["meta"] == {"type": "object", "additionalProperties": True}
    assert P["tags"] == {"type": "array", "items": True}
    assert P["pt"] == {"type": "object", "properties": {"x": {"type": "number"}}}
    assert P["kv"] == {"type": "object", "additionalProperties": {"type": "string"}}
    assert P["u"] == {"anyOf": [{"type": "object", "additionalProperties": True}, {"type": "string"}]}
    assert P["nul"]["additionalProperties"] is True
    assert o["required"] == ["actions"]


def test_open_schema_reaches_nested_and_defs_and_stops_on_depth():
    s = {"type": "object", "properties": {"a": {"type": "array", "items": {"type": "object", "properties": {
        "b": {"type": "array", "items": {"type": "object"}}}}}},
        "$defs": {"D": {"type": "object"}}, "prefixItems": None}
    o = E.open_schema(s)
    assert o["properties"]["a"]["items"]["properties"]["b"]["items"]["additionalProperties"] is True
    assert o["$defs"]["D"]["additionalProperties"] is True
    assert E.open_schema({"type": "array", "prefixItems": [{"type": "object"}]}) == {
        "type": "array", "prefixItems": [{"type": "object", "additionalProperties": True}]}
    assert E.open_schema({"$ref": "#/$defs/D", "type": "object"}) == {"$ref": "#/$defs/D", "type": "object"}
    assert E.open_schema(True) is True and E.open_schema(None) is None
    deep = cur = {}
    for _ in range(200):
        cur["items"] = {}
        cur = cur["items"]
    E.open_schema(deep)                                                     # no RecursionError


def test_splash_shape_opens_tool_schemas_and_llama_does_not():
    tools = [{"type": "function", "function": {"name": "browser", "parameters": {
        "type": "object", "properties": {"actions": {"type": "array", "items": {"type": "object"}}}}}},
        {"type": "function", "function": {"name": "own", "strict": True, "parameters": {
            "type": "object", "properties": {"m": {"type": "object"}}}}}]
    E.set_main("llama")
    p = {"messages": [], "tools": tools}
    assert E.shape(p) is p
    E.set_main("splash")
    out = E.shape(p)["tools"]
    assert out[0]["function"]["parameters"]["properties"]["actions"]["items"]["additionalProperties"] is True
    assert "additionalProperties" not in tools[0]["function"]["parameters"]["properties"]["actions"]["items"]
    assert out[1] is tools[1]                                               # a tool's own strict: left as written


def test_the_real_tools_open_only_where_llama_reads_them_open():
    from ghost_agent.tools import registry as R
    tools = getattr(R, "TOOL_DEFINITIONS", None) or R.get_tool_definitions()
    E.set_main("splash")
    out = E.shape({"messages": [], "tools": tools})["tools"]
    opened = []

    def walk(a, b, path):
        if isinstance(a, dict):
            for k in b:
                if k not in a:
                    opened.append(path + "/" + k)
                    assert b[k] is True
                else:
                    walk(a[k], b[k], path + "/" + k)
        elif isinstance(a, list):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
    for t, u in zip(tools, out):
        walk(t["function"].get("parameters"), u["function"].get("parameters"), t["function"]["name"])
        assert u["function"]["strict"] is not E._order_matters(t["function"])          # §4ZB
    assert "browser/properties/actions/items/additionalProperties" in opened
    for path in opened:                                                     # only objects with no properties
        assert path.endswith("/additionalProperties") or path.endswith("/items")


def test_an_unknown_engine_word_is_not_splash():
    E.set_main("vllm")
    assert E.main() == "" and not E.is_splash()


# --- engine.prompt_read --------------------------------------------------------

def test_prompt_read_is_llamas_prompt_n_and_splashs_prompt_n_less_its_cache():
    llama = {"timings": {"prompt_n": 29, "cache_n": 128, "prompt_ms": 50}}
    splash = {"timings": {"prompt_n": 157, "cache_n": 128, "prompt_ms": 58}, "metrics": {"prefill": {"tokens": 29}}}
    assert E.prompt_read(llama) == 29
    assert E.prompt_read(splash) == 29
    # §5AN: a cache, and nothing that tells whether prompt_n holds it (1.9.1) or not (1.9.2)
    assert E.prompt_read({"timings": {"prompt_n": 10, "cache_n": 20}, "metrics": {}}) is None
    assert E.prompt_read({"timings": {"prompt_n": 157, "cache_n": 128}, "metrics": {}, "usage": {"prompt_tokens": 157}}) == 29
    assert E.prompt_read({"timings": {"prompt_n": 10}, "metrics": {}}) == 10        # no cache count: the whole
    assert E.prompt_read({"timings": {"prompt_n": 10, "cache_n": float("nan")}, "metrics": {}}) == 10
    for bad in (None, {}, {"timings": None}, {"timings": {"prompt_n": "9"}}, {"timings": {"prompt_n": True}},
                {"timings": {"prompt_n": float("inf")}}, {"timings": {"prompt_n": float("nan")}, "metrics": {}}):
        assert E.prompt_read(bad) is None


def test_node_throughput_learns_what_splash_read_not_the_whole_prompt():
    from ghost_agent.core.node_throughput import NodeThroughput
    nt = NodeThroughput()
    # 30,000 cached + 2,000 read in 2 s: 1,000 t/s read, not 16,000
    resp = {"timings": {"prompt_n": 32000, "cache_n": 30000, "prompt_ms": 2000.0, "predicted_n": 1, "predicted_ms": 1},
            "metrics": {"prefill": {"tokens": 2000}}}
    assert nt.observe("http://n", resp)
    rate = nt.prefill_rate("http://n") if hasattr(nt, "prefill_rate") else nt._rates["http://n"][0]
    assert 900 <= rate <= 1100


# --- a stand-in server ---------------------------------------------------------

class _Server:
    """llama-server (/props) or Splash (/v1/models owned_by splash, /status)."""

    def __init__(self, kind="splash", model_id="meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K",
                 n_ctx=524288, status=None, props_path="/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", metrics=""):
        self.kind, self.model_id, self.n_ctx, self.status, self.props_path, self.metrics = (
            kind, model_id, n_ctx, status, props_path, metrics)
        self.gets = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def _send(self, obj, status=200, raw=None):
                self.send_response(status)
                self.send_header("Content-Type", "text/plain" if raw is not None else "application/json")
                self.end_headers()
                self.wfile.write(raw.encode() if raw is not None else json.dumps(obj).encode())

            def do_GET(self):
                outer.gets.append(self.path)
                if outer.kind == "loading":
                    return self._send({"error": {"message": "Loading model"}}, 503)
                if outer.kind == "llama" and self.path == "/props":
                    return self._send({"model_path": outer.props_path, "total_slots": 1,
                                       "default_generation_settings": {"n_ctx": outer.n_ctx}})
                if self.path == "/v1/models":
                    owner = "splash" if outer.kind == "splash" else "llamacpp"
                    data = [{"id": outer.model_id, "owned_by": owner, "context_length": outer.n_ctx}]
                    if getattr(outer, "self_root", False):
                        data[0]["root"] = outer.model_id
                    alias = {"id": "qwen3.8-27b", "owned_by": owner, "context_length": outer.n_ctx, "root": outer.model_id}
                    data = [alias] + data if getattr(outer, "alias_first", False) else data + [alias]
                    return self._send({"object": "list", "data": data})
                if outer.kind == "splash" and self.path == "/status" and outer.status is not None:
                    return self._send(outer.status)
                if self.path == "/metrics" and outer.metrics:
                    return self._send(None, raw=outer.metrics)
                self._send({"error": "not found"}, 404)

            def log_message(self, *a):
                pass
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    made = []

    def make(**kw):
        made.append(_Server(**kw))
        return made[-1]
    yield make
    for s in made:
        s.close()


def _status(where):
    """Splash 1.9's /status names the model at memory_plan.model.model_name."""
    return {"ready": True, "memory_plan": {"model": {"model_name": str(where)}},
            "instance": {"model": "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K"}}


def _resolved(tmp_path, name="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"):
    """Splash's resolved model folder: target/<file> links to the model file."""
    real = tmp_path / "models" / name
    real.parent.mkdir(parents=True)
    real.write_bytes(b"GGUF")
    folder = tmp_path / "resolved" / "abc"
    (folder / "target").mkdir(parents=True)
    os.symlink(real, folder / "target" / name)
    return folder, real


# --- probe_splash / probe_server -----------------------------------------------

def test_probe_splash_names_the_model_file_through_its_resolved_folder(server, tmp_path):
    folder, real = _resolved(tmp_path)
    s = server(status=_status(folder))
    got = E.probe_splash(s.url)
    assert got == {"model_path": os.path.realpath(real), "n_ctx": 524288, "engine": "splash"}


def test_probe_splash_reads_the_file_itself_as_splash_names_it(server, tmp_path):
    _, real = _resolved(tmp_path)
    s = server(status=_status(real))
    assert E.probe_splash(s.url)["model_path"] == os.path.realpath(real)


def test_one_failed_status_read_keeps_the_file_last_read(server, tmp_path):
    """Review r2: a slow /status must not turn the model into its id (a full re-sync)."""
    _, real = _resolved(tmp_path)
    s = server(status=_status(real))
    assert E.probe_splash(s.url)["model_path"] == os.path.realpath(real)
    s.status = None                                        # /status: 404
    assert E.probe_splash(s.url)["model_path"] == os.path.realpath(real)
    s.model_id = "meta-models/Other-GGUF:Q8"               # another model: the old file says nothing
    assert E.probe_splash(s.url)["model_path"] == "meta-models/Other-GGUF:Q8"


def test_an_alias_is_never_taken_for_the_model(server):
    """Review r3: --served-model-name lists the agent's name too (with a ``root``); with no
    file from /status the model is Splash's own id, never the alias (which names Qwen)."""
    s = server()
    s.alias_first = True
    got = E.probe_splash(s.url)
    assert got["model_path"] == s.model_id
    s.self_root = True                                     # a server that roots the model in itself
    assert E.probe_splash(s.url)["model_path"] == s.model_id


def test_the_cache_is_per_server_and_follows_a_new_file(server, tmp_path):
    _, real = _resolved(tmp_path)
    other = tmp_path / "other" / "Other-Q8.gguf"
    other.parent.mkdir()
    other.write_bytes(b"GGUF")
    a, b = server(status=_status(real)), server(status=None)
    assert E.probe_splash(a.url)["model_path"] == os.path.realpath(real)
    assert E.probe_splash(b.url)["model_path"] == b.model_id            # another server: nothing kept for it
    a.status = _status(other)                                            # the same id, a new file read
    assert E.probe_splash(a.url)["model_path"] == os.path.realpath(other)
    a.status = None
    assert E.probe_splash(a.url)["model_path"] == os.path.realpath(other)


def test_odd_model_names_in_status(server, tmp_path):
    up = tmp_path / "M.GGUF"
    up.write_bytes(b"GGUF")
    assert E.probe_splash(server(status=_status(up)).url)["model_path"] == os.path.realpath(up)
    d = tmp_path / "dir.gguf"
    (d / "target").mkdir(parents=True)
    f = tmp_path / "F.gguf"
    f.write_bytes(b"GGUF")
    os.symlink(f, d / "target" / "F.gguf")
    assert E.probe_splash(server(status=_status(d)).url)["model_path"] == os.path.realpath(f)
    d2 = tmp_path / "upper"
    (d2 / "target").mkdir(parents=True)
    os.symlink(up, d2 / "target" / "X.GGUF")
    assert E.probe_splash(server(status=_status(d2)).url)["model_path"] == os.path.realpath(up)


def test_probe_splash_falls_back_to_the_model_id(server, tmp_path):
    for status in (None, {}, _status(tmp_path / "missing"), _status(tmp_path / "missing.gguf"),
                   {"memory_plan": {"model": {"model_name": "relative/x.gguf"}}},
                   {"memory_plan": {"model": "x"}}, {"memory_plan": []}, [1]):
        s = server(status=status)
        assert E.probe_splash(s.url) == {"model_path": s.model_id, "n_ctx": 524288, "engine": "splash"}


def test_probe_splash_is_empty_for_llama_a_dead_server_and_odd_answers(server):
    assert E.probe_splash(server(kind="llama").url) == {}
    assert E.probe_splash("http://127.0.0.1:9") == {}
    assert E.probe_splash("") == {}
    assert E.probe_splash(server(model_id="").url) == {}
    s = server(n_ctx="big")
    assert E.probe_splash(s.url)["n_ctx"] == 0


def test_a_llama_that_is_down_or_loading_is_read_once(server):
    """Review: only a 404 from /props means "maybe Splash" — a 503 (loading) or a dead
    server costs one read, as before."""
    s = server(kind="loading")
    assert mp.probe_server(s.url) == {}
    assert s.gets == ["/props"]
    assert mp.probe_server("http://127.0.0.1:9") == {}


def test_probe_server_reads_llama_as_before_and_splash_through_its_own_routes(server, tmp_path):
    llama = server(kind="llama", n_ctx=196608)
    assert mp.probe_server(llama.url) == {"model_path": "/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "n_ctx": 196608}
    assert "/v1/models" not in llama.gets                       # llama: one read, as before
    folder, real = _resolved(tmp_path)
    sp = server(status=_status(folder))
    assert mp.probe_server(sp.url) == {"model_path": os.path.realpath(real), "n_ctx": 524288, "engine": "splash"}
    assert mp.probe_server(server(n_ctx=10).url)["n_ctx"] == 0                   # outside the window bounds
    assert mp.probe_server(server(n_ctx=mp.MAX_WINDOW + 1).url)["n_ctx"] == 0


# --- a profile per engine ------------------------------------------------------

def _profiles():
    base = {"match": ["glimmer"], "arch": ["muse-glimmer"], "think_off": {"reasoning_effort": "low"}}
    any_ = mp.from_dict({"name": "muse", **base})
    spl = mp.from_dict({"name": "muse-splash", **base, "engine": "splash", "think_off": {"enable_thinking": False}})
    lla = mp.from_dict({"name": "muse-llama", **base, "engine": "llama"})
    return {"muse": any_, "muse-splash": spl}, lla


def test_profile_engine_is_validated_and_kept():
    known, lla = _profiles()
    assert known["muse-splash"].engine == "splash" and known["muse"].engine == "" and lla.engine == "llama"
    assert mp.from_dict({"name": "x", "engine": None}).engine == ""
    for bad in ("vllm", 3, "Splash"):
        with pytest.raises(mp.ProfileError):
            mp.from_dict({"name": "x", "engine": bad})


def test_a_profile_for_the_serving_engine_wins_and_one_for_another_never_fits():
    known, lla = _profiles()
    f = "/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    assert mp.resolve(known, f).name == "muse"                          # llama (default): the any-engine one
    assert mp.resolve(known, f, engine="llama").name == "muse"
    assert mp.resolve(known, f, engine="splash").name == "muse-splash"
    only_splash = {"muse-splash": known["muse-splash"]}
    assert mp.resolve(only_splash, f) is None                           # never on llama
    assert mp.resolve({"muse": known["muse"], "muse-llama": lla}, f).name == "muse-llama"
    assert mp.resolve({"muse": known["muse"], "muse-llama": lla}, f, engine="splash").name == "muse"


def test_by_architecture_the_engine_counts_too():
    known, _ = _profiles()
    meta = {"architecture": "muse-glimmer"}
    assert mp.resolve_by_arch(known, meta).name == "muse"
    assert mp.resolve_by_arch(known, meta, "splash").name == "muse-splash"
    assert mp.resolve_by_arch({"muse-splash": known["muse-splash"]}, meta) is None


def test_a_profile_made_from_a_splash_one_stays_splash():
    known, _ = _profiles()
    child = mp.from_dict({"name": "muse-splash-hot", "extends": "muse-splash",
                          "sampling": {"default": {"temperature": 0.7}}}, known)
    assert child.engine == "splash"
    assert mp.from_dict({"name": "muse-any", "extends": "muse-splash", "engine": None}, known).engine == ""


def test_a_profile_for_the_engine_wins_over_a_longer_any_engine_match():
    known, _ = _profiles()
    longer = mp.from_dict({"name": "muse-long", "match": ["glimmer-1.5"]})
    both = {**known, "muse-long": longer}
    f = "/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    assert mp.resolve(both, f, engine="splash").name == "muse-splash"
    assert mp.resolve(both, f).name == "muse-long"                       # llama: as before, the longest


def test_choose_main_by_engine_says_so():
    known, _ = _profiles()
    p, why, sure = mp.choose_main("", "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K", known, "", engine="splash")
    assert p.name == "muse-splash" and sure and why.endswith("on splash")
    p, why, _ = mp.choose_main("", "/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", known, "")
    assert p.name == "muse" and "on " not in why.split("runs", 1)[1]


def test_real_thinking_off_on_splash_and_low_on_llama():
    known, _ = _profiles()
    off = {"messages": [], "chat_template_kwargs": {"enable_thinking": False}}
    assert not mp.shape(off, known["muse-splash"]).get("chat_template_kwargs")      # §5BI: the budget is the switch
    assert mp.shape(off, known["muse-splash"])["thinking_token_budget"] == 0
    assert mp.shape(off, known["muse"])["chat_template_kwargs"] == {"reasoning_effort": "low"}


# --- shape_main and the main server as a node -----------------------------------

def test_shape_main_sends_llama_the_same_object_and_splash_strict_tools():
    p = _payload()
    E.set_main("llama")
    assert json.dumps(mp.shape_main(p), sort_keys=True) == json.dumps(mp.shape(p, mp.main()), sort_keys=True)
    assert mp.shape_main(p).get("model") == "qwen3.8-27b" and "strict" not in mp.shape_main(p)["tools"][0]["function"]
    llama_bytes = json.dumps(mp.shape_main(p), sort_keys=True)
    E.set_main("")
    assert json.dumps(mp.shape_main(p), sort_keys=True) == llama_bytes                 # unknown = llama, byte for byte
    E.set_main("splash")
    out = mp.shape_main(p)
    assert [t["function"].get("strict") for t in out["tools"]] == [True, False] and "model" not in out


def test_the_main_server_as_a_node_gets_the_engine_shaping_another_node_not():
    from ghost_agent.core.llm import LLMClient
    E.set_main("splash")
    c = LLMClient.__new__(LLMClient)
    c.__dict__["upstream_url"] = "http://127.0.0.1:8088"
    main_node = {"url": "http://127.0.0.1:8088", "model": "Eva"}
    other = {"url": "http://100.64.0.2:8088", "model": "Nova"}
    p = {"model": "default", "messages": [{"role": "user", "content": "x"}], "tools": TOOLS}
    assert "model" not in c._for_node(main_node, p)
    assert c._for_node(other, p).get("model") == "default"
    E.set_main("llama")
    assert c._for_node(main_node, p).get("model") == "default"


def test_the_main_box_as_a_node_learns_its_window_on_splash(server):
    from ghost_agent.core.llm import LLMClient
    from ghost_agent.core.node_throughput import NodeThroughput
    import httpx
    s = server(n_ctx=524288)
    c = LLMClient.__new__(LLMClient)
    c.__dict__["upstream_url"] = s.url + "/v1"
    c._node_slot_caps, c._node_cap_retry_at, c._node_slot_default = {}, {}, 3
    c.image_gen_clients, c.node_throughput = [], NodeThroughput()
    c._node_slots, c._node_slot_built_cap = {}, {}
    loop = asyncio.new_event_loop()
    try:
        node = {"url": s.url, "model": "Eva", "client": httpx.AsyncClient(base_url=s.url)}
        E.set_main("splash")
        assert loop.run_until_complete(c._node_capacity(node)) == 6      # §5BI: three of them for background calls
        assert c.node_throughput.context_tokens(s.url) == 524288
        other = server(n_ctx=131072)
        node2 = {"url": other.url, "model": "x", "client": httpx.AsyncClient(base_url=other.url)}
        loop.run_until_complete(c._node_capacity(node2))
        assert c.node_throughput.context_tokens(other.url) is None          # not the main server
    finally:
        loop.close()


# --- head saves off, layout kept ------------------------------------------------

def test_head_saves_and_the_conversation_keep_are_off_on_splash_the_layout_stays(monkeypatch):
    from ghost_agent.core import head_saves as hs
    from ghost_agent.core import llm as L
    from ghost_agent.core import agent as A
    for k in ("GHOST_HEAD_SAVES", "GHOST_CONV_KEEP", "GHOST_STATE_ANCHOR"):
        monkeypatch.setenv(k, "1")
    E.set_main("llama")
    assert hs.enabled() and L.conv_keep_enabled() and L.conv_keep_configured() and A._stable_first_message()
    E.set_main("splash")
    assert not hs.enabled() and not L.conv_keep_enabled()
    assert L.conv_keep_configured() and A._stable_first_message()
    monkeypatch.setenv("GHOST_HEAD_SAVES", "0")
    E.set_main("llama")
    assert not hs.enabled() and not L.conv_keep_enabled() and not L.conv_keep_configured()


def test_head_saves_run_standalone_without_the_package(tmp_path):
    """llama's launcher runs head_saves.py with `python -I` (no package): its gate must still work."""
    import subprocess
    import sys
    src = Path(__file__).resolve().parents[1] / "src" / "ghost_agent" / "core" / "head_saves.py"
    code = f"import importlib.util as u; s=u.spec_from_file_location('hs', {str(src)!r}); m=u.module_from_spec(s); s.loader.exec_module(m); print(m.enabled())"
    out = subprocess.run([sys.executable, "-I", "-c", code], env={"GHOST_HEAD_SAVES": "1"}, capture_output=True, text=True)
    assert out.stdout.strip() == "True", out.stderr
    # the gate reads the package's engine module when the package has loaded one
    code2 = ("import sys, types, importlib.util as u; eng=types.ModuleType('pk.engine'); eng.is_splash=lambda: True; "
             "sys.modules['pk']=types.ModuleType('pk'); sys.modules['pk.engine']=eng; "
             f"s=u.spec_from_file_location('pk.head_saves', {str(src)!r}); m=u.module_from_spec(s); s.loader.exec_module(m); print(m.enabled())")
    out = subprocess.run([sys.executable, "-I", "-c", code2], env={"GHOST_HEAD_SAVES": "1"}, capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


def _client_with_hooks():
    from ghost_agent.core.llm import LLMClient
    c = LLMClient.__new__(LLMClient)
    calls = []

    async def hook(*a):
        calls.append(a)
        return True
    c.before_main_dispatch = hook
    c.before_background_dispatch = hook
    c.before_side_main_dispatch = hook
    c.foreground_requests = 0
    return c, calls


def test_no_save_hook_says_nothing_on_splash(monkeypatch):
    from ghost_agent.core import llm as L
    from ghost_agent.core.llm import LLMClient
    for k in ("GHOST_HEAD_SAVES", "GHOST_CONV_KEEP", "GHOST_STATE_ANCHOR"):
        monkeypatch.setenv(k, "1")
    said = []
    monkeypatch.setattr(L, "pretty_log", lambda *a, **k: said.append(a))
    c = LLMClient.__new__(LLMClient)
    c.before_side_main_dispatch = None
    loop = asyncio.new_event_loop()
    try:
        E.set_main("splash")
        loop.run_until_complete(c._before_side_main_dispatch({}))
        assert said == []
        E.set_main("llama")
        loop.run_until_complete(c._before_side_main_dispatch({}))
        assert said and "not saved" in said[0][1]
    finally:
        loop.close()


def test_no_conversation_keeps_the_slot_on_splash(monkeypatch):
    """Review MAJOR: without it, every background call that opens with the head was held
    back for the 600 s keep window after each owner call — with nothing to save."""
    import time
    from ghost_agent.core.llm import slot_kept
    monkeypatch.delenv("GHOST_CONV_KEEP", raising=False)
    llm = SimpleNamespace(_slot_session="abc", _slot_session_used=time.monotonic() - 10)
    E.set_main("llama")
    assert slot_kept(llm)
    E.set_main("splash")
    assert not slot_kept(llm)
    for k in ("GHOST_HEAD_SAVES", "GHOST_CONV_KEEP", "GHOST_STATE_ANCHOR"):
        monkeypatch.setenv(k, "1")
    llm.before_background_dispatch = lambda *a: None
    assert not slot_kept(llm)
    E.set_main("llama")
    assert slot_kept(llm)


def test_the_slot_hooks_never_run_on_splash_and_run_on_llama():
    c, calls = _client_with_hooks()
    loop = asyncio.new_event_loop()
    try:
        E.set_main("splash")
        loop.run_until_complete(c._before_main_dispatch({}))
        loop.run_until_complete(c._before_side_main_dispatch({}))
        loop.run_until_complete(c._before_background_main({}, "deferred-verdict"))
        assert calls == []
        E.set_main("llama")
        loop.run_until_complete(c._before_main_dispatch({}))
        loop.run_until_complete(c._before_side_main_dispatch({}))
        loop.run_until_complete(c._before_background_main({}, "deferred-verdict"))
        assert len(calls) == 3
    finally:
        loop.close()


# --- /metrics names --------------------------------------------------------------

SPLASH_METRICS = """# HELP splash_info x
splash_requests_submitted_total 16
splash_requests_completed_total 9
splash_requests_cancelled_total 1
splash_requests_failed_total 1
splash_requests_timed_out_total 2
splash_scheduler_prefill_rows_total 56408
splash_cache_reuse_ends_total{reason="prefix_end"} 3
"""
LLAMA_METRICS = "llamacpp:requests_processing 1\nllamacpp:prompt_tokens_total 4242\n"


@pytest.mark.parametrize("text,want", [(SPLASH_METRICS, (3, 56408)), (LLAMA_METRICS, (1, 4242)),
                                       ("splash_requests_submitted_total 3\nsplash_requests_completed_total 5\n", (0, None)),
                                       # labelled samples add up; an unlabelled total beside them stands
                                       ('splash_requests_submitted_total 10\nsplash_requests_completed_total{reason="stop"} 4\n'
                                        'splash_requests_completed_total{reason="length"} 3\nsplash_requests_failed_total 9\n'
                                        'splash_requests_failed_total{kind="x y"} 50\n', (0, None)),
                                       ('splash_requests_submitted_total 10\nsplash_requests_completed_total{reason="stop"} 4\n'
                                        'splash_requests_completed_total{reason="length"} 3\n', (3, None)),
                                       # labels with spaces and braces, timestamps after values, a trailing space
                                       ('splash_requests_submitted_total 20 1700000000000\n'
                                        'splash_requests_completed_total{reason="a b",x="}"} 4 1700000000000\n'
                                        'splash_requests_completed_total{reason="c d"} 5 \n'
                                        'splash_scheduler_prefill_rows_total 77 1700000000000\n', (11, 77)),
                                       ("garbage\n", (None, None))])
def test_the_rewarm_reads_both_metrics_dialects(server, text, want):
    from ghost_agent.core.agent import GhostAgent
    s = server(kind="llama", metrics=text)
    ag = GhostAgent.__new__(GhostAgent)
    ag.context = SimpleNamespace(llm_client=SimpleNamespace(upstream_url=s.url + "/v1"))
    assert asyncio.new_event_loop().run_until_complete(ag._main_slot_metrics()) == want


# --- the window when the server has no /props ---------------------------------------

def test_the_turn_window_comes_from_splashs_models_list(server):
    from ghost_agent.core.agent import GhostAgent
    s = server(n_ctx=524288)
    ag = GhostAgent.__new__(GhostAgent)
    ag.context = SimpleNamespace(llm_client=SimpleNamespace(upstream_url=s.url + "/v1"))
    E.set_main("splash")
    assert asyncio.new_event_loop().run_until_complete(ag._main_window_tokens()) == 524288
    ag2 = GhostAgent.__new__(GhostAgent)
    ag2.context = ag.context
    E.set_main("llama")                    # llama with no /props: unknown, as before
    assert asyncio.new_event_loop().run_until_complete(ag2._main_window_tokens()) == 0


# --- outside calls ------------------------------------------------------------------

def _outside_start(llm):
    from unittest.mock import MagicMock
    from ghost_agent.api import routes
    req = MagicMock()
    req.app = SimpleNamespace(state=SimpleNamespace(agent=SimpleNamespace(context=SimpleNamespace(llm_client=llm))))

    async def _json():
        return {"state": "start", "label": "fly-sim"}
    req.json = _json

    async def _body():
        import json as _j
        return _j.dumps(await _json()).encode()
    req.body = _body
    resp = asyncio.new_event_loop().run_until_complete(routes.api_slot_outside_call(req))
    return resp.status_code


def test_a_kept_conversation_does_not_refuse_an_outside_call_on_splash(monkeypatch):
    import time
    monkeypatch.delenv("GHOST_CONV_KEEP", raising=False)
    kept = dict(foreground_requests=0, _slot_session="abc", _slot_session_used=time.monotonic())
    E.set_main("llama")
    assert _outside_start(SimpleNamespace(**kept)) == 409
    E.set_main("splash")
    assert _outside_start(SimpleNamespace(**kept)) == 200
    assert _outside_start(SimpleNamespace(**{**kept, "foreground_requests": 1})) == 409   # a live request still wins


# --- model_boot follows an engine change on the same file ----------------------------

def test_model_boot_follows_the_engine_on_the_same_model_file(monkeypatch, tmp_path):
    from ghost_agent.core import model_boot as mb
    known, _ = _profiles()
    monkeypatch.setattr(mp, "profiles", lambda: known)
    monkeypatch.setattr(mp, "reload_if_changed", lambda: False)
    monkeypatch.setattr(mp, "files_signature", lambda directory=None: ("same",))
    monkeypatch.setattr(mb, "_load_counting", lambda *a, **k: "profile")
    monkeypatch.setattr(mb._tc, "calibrate", lambda *a, **k: {})
    seen = {"v": {"model_path": "/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "n_ctx": 524288}}
    monkeypatch.setattr(mp, "probe_server", lambda base, timeout=3.0: dict(seen["v"]))
    mb.reset()
    args = SimpleNamespace(upstream_url="http://127.0.0.1:8088/v1", model="", max_context=500000)
    try:
        out = mb.sync(args, tmp_path, boot=True, now=0.0)
        assert out["profile"] == "muse" and out["engine"] == "llama" and E.main() == "llama"
        seen["v"] = {**seen["v"], "engine": "splash"}
        out = mb.sync(args, now=1000.0)
        assert out["profile"] == "muse-splash" and out["engine"] == "splash" and E.is_splash()
        assert mp.main().name == "muse-splash"
        seen["v"] = {k: v for k, v in seen["v"].items() if k != "engine"}
        out = mb.sync(args, now=2000.0)
        assert out["profile"] == "muse" and E.main() == "llama"
    finally:
        mb.reset()
        mp.set_main(None)


# --- switch-model ------------------------------------------------------------------

def _use_model():
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "scripts" / "use_model.py"
    spec = importlib.util.spec_from_file_location("use_model_4yp", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_launcher_engine_reads_the_command_not_a_comment(tmp_path):
    um = _use_model()
    a = tmp_path / "a"
    a.write_text('MODEL="/m/x.gguf"\n# splash serve is the other one\nexec "$LLAMA_SERVER" "${ARGS[@]}"\n')
    b = tmp_path / "b"
    b.write_text('SPLASH=/opt/homebrew/bin/splash\nMODEL="/m/x.gguf"\nARGS=(\n    serve\n)\nexec "$SPLASH" "${ARGS[@]}"\n')
    c = tmp_path / "c"
    c.write_text('MODEL=/m/x.gguf\nexec /opt/homebrew/bin/splash serve --model-dir "$MODEL"\n')
    assert um.launcher_engine(a) == "llama"
    assert um.launcher_engine(c) == "splash"
    assert um.launcher_engine(tmp_path / "missing") == "llama"
    d = tmp_path / "d"                                     # the program, but not its server
    d.write_text('MODEL=/m/x.gguf\nexec /opt/homebrew/bin/splash convert "$MODEL"\n')
    assert um.launcher_engine(d) == "llama"
    e = tmp_path / "e"                                     # a llama launcher with Splash-made folders
    e.write_text('MODEL=/m/x.gguf\nLORA=/m/splash-lora\nexec "$LLAMA_SERVER" serve --lora "$LORA"\n')
    assert um.launcher_engine(e) == "llama"
    # the array form (the real launcher) names `splash` and `serve` on different lines
    assert um.launcher_engine(b) == "splash"


def test_server_facts_tell_the_engines_apart(server, tmp_path):
    um = _use_model()
    llama = server(kind="llama")
    assert um.server_facts(llama.url) == ("/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "llama")
    folder, real = _resolved(tmp_path)
    sp = server(status=_status(folder))
    assert um.server_facts(sp.url) == (os.path.realpath(real), "splash")
    assert um.server_facts("http://127.0.0.1:9") == ("", "")
    loading = server(kind="loading")                      # llama loading: one read, no Splash guess
    assert um.server_facts(loading.url) == ("", "") and loading.gets == ["/props"]
    assert um.server_model(llama.url) == "/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"


def test_health_reports_the_engine_of_the_last_finished_sync(monkeypatch):
    """Review r2: a sync that failed after the engine flipped keeps the old profile — the
    switch must not read "followed" from the flag alone."""
    from ghost_agent.api import routes
    from ghost_agent.core import model_boot as mb
    monkeypatch.setattr(mb, "last", lambda: {"server_model": "M.gguf", "engine": "llama"})
    E.set_main("splash")
    assert routes._model_facts()["engine"] == "llama"
    monkeypatch.setattr(mb, "last", lambda: {"server_model": "M.gguf", "engine": "splash"})
    assert routes._model_facts()["engine"] == "splash"


def test_the_window_is_read_again_when_the_engine_changes(server):
    from ghost_agent.core.agent import GhostAgent
    llama = server(kind="llama", n_ctx=196608)
    ag = GhostAgent.__new__(GhostAgent)
    ag.context = SimpleNamespace(llm_client=SimpleNamespace(upstream_url=llama.url + "/v1"))
    loop = asyncio.new_event_loop()
    try:
        E.set_main("llama")
        assert loop.run_until_complete(ag._main_window_tokens()) == 196608
        llama.kind, llama.n_ctx = "splash", 524288          # the same port, now Splash
        assert loop.run_until_complete(ag._main_window_tokens()) == 196608        # cached
        E.set_main("splash")
        assert loop.run_until_complete(ag._main_window_tokens()) == 524288
    finally:
        loop.close()


def test_a_model_file_no_rule_reproduces_is_read_once_on_splash_every_time_on_llama(monkeypatch, tmp_path):
    from ghost_agent.core import model_boot as mb
    f = tmp_path / "M.gguf"
    f.write_bytes(b"GGUF")
    calls = []

    def fake(path, sysdir, base, timeout, expected_miss=False):
        calls.append(path)
        mb._gguf.last_outcome = mb._gguf.NO_RULE
        return None
    monkeypatch.setattr(mb._gguf, "from_model_file", fake)
    monkeypatch.setattr(mb._tc, "load_tokenizer", lambda *a, **k: None)
    prof = mp.from_dict({"name": "p", "tokenizer": None})
    mb.reset()
    try:
        E.set_main("splash")
        for _ in range(3):
            assert mb._load_counting(prof, str(f), None, "http://x", 1.0) == "none"
        assert len(calls) == 1
        E.set_main("llama")
        for _ in range(2):
            mb._load_counting(prof, str(f), None, "http://x", 1.0)
        assert len(calls) == 3
        os.utime(f, ns=(1, 1))                           # the file changed: read again on Splash
        E.set_main("splash")
        mb._load_counting(prof, str(f), None, "http://x", 1.0)
        assert len(calls) == 4
        mb._gguf.last_outcome = mb._gguf.SERVER_SILENT     # another model's outcome since …
        mb._load_counting(prof, str(f), None, "http://x", 1.0)
        assert len(calls) == 4 and mb._gguf.last_outcome == mb._gguf.NO_RULE   # … never stands for this one
    finally:
        mb.reset()


def test_a_server_that_did_not_answer_is_asked_again(monkeypatch, tmp_path):
    """Only "no rule reproduces it" is remembered — a /tokenize that was silent (loading) is not."""
    from ghost_agent.core import model_boot as mb
    f = tmp_path / "M.gguf"
    f.write_bytes(b"GGUF")
    calls = []

    def fake(path, sysdir, base, timeout, expected_miss=False):
        calls.append(path)
        mb._gguf.last_outcome = mb._gguf.SERVER_SILENT
        return None
    monkeypatch.setattr(mb._gguf, "from_model_file", fake)
    monkeypatch.setattr(mb._tc, "load_tokenizer", lambda *a, **k: None)
    prof = mp.from_dict({"name": "p", "tokenizer": None})
    mb.reset()
    try:
        E.set_main("splash")
        mb._load_counting(prof, str(f), None, "http://x", 1.0)
        mb._load_counting(prof, str(f), None, "http://x", 1.0)
        assert len(calls) == 2
    finally:
        mb.reset()


def test_the_model_file_is_read_for_its_family_only_when_no_profile_for_the_engine_fits(monkeypatch, tmp_path):
    from ghost_agent.core import model_boot as mb
    known, _ = _profiles()
    only_splash = {"muse-splash": known["muse-splash"]}
    read = []
    monkeypatch.setattr(mp, "profiles", lambda: only_splash)
    monkeypatch.setattr(mp, "reload_if_changed", lambda: False)
    monkeypatch.setattr(mp, "files_signature", lambda directory=None: ("same",))
    monkeypatch.setattr(mb, "_load_counting", lambda *a, **k: "profile")
    monkeypatch.setattr(mb._tc, "calibrate", lambda *a, **k: {})
    monkeypatch.setattr(mb, "_file_meta", lambda path: read.append(path))
    seen = {"model_path": "/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "n_ctx": 524288, "engine": "splash"}
    monkeypatch.setattr(mp, "probe_server", lambda base, timeout=3.0: dict(seen))
    mb.reset()
    try:
        mb.sync(SimpleNamespace(upstream_url="http://127.0.0.1:8088/v1", model="", max_context=500000), tmp_path, boot=True, now=0.0)
        assert read == []                                   # the Splash profile fits: no 17 GB read
        seen.pop("engine")
        mb.sync(SimpleNamespace(upstream_url="http://127.0.0.1:8088/v1", model="", max_context=500000), now=1000.0)
        assert read == [seen["model_path"]]                 # on llama nothing fits: the file says what it is
    finally:
        mb.reset()
        mp.set_main(None)


def test_health_engine_after_a_failed_boot_is_empty_and_read_as_llama(monkeypatch):
    from ghost_agent.api import routes
    from ghost_agent.core import model_boot as mb
    monkeypatch.setattr(mb, "last", lambda: {"profile": "qwen", "max_context": 1, "error": "x"})
    assert routes._model_facts()["engine"] == ""


def test_the_tokenizer_miss_is_expected_only_on_splash_with_a_profile_tokenizer(monkeypatch, tmp_path):
    """12-21 operator saw a WARNING at every boot: on Splash the GGUF-built tokenizer
    misses by design (the profile carries Splash's own) — that is INFO; on llama, or with
    no profile tokenizer to fall back to, a miss stays a WARNING."""
    from ghost_agent.core import model_boot as mb
    f = tmp_path / "M.gguf"
    f.write_bytes(b"GGUF")
    seen = []
    monkeypatch.setattr(mb._gguf, "from_model_file",
                        lambda p, s, b, t, expected_miss=False: seen.append(expected_miss))
    monkeypatch.setattr(mb._tc, "load_tokenizer", lambda *a, **k: None)
    named = mp.from_dict({"name": "p", "tokenizer": {"repo": "org/tok"}})
    bare = mp.from_dict({"name": "q", "tokenizer": None})
    for eng, prof, want in (("splash", named, True), ("splash", bare, False), ("llama", named, False)):
        mb.reset()
        E.set_main(eng)
        mb._load_counting(prof, str(f), None, "http://x", 1.0)
        assert seen[-1] is want, (eng, prof.name)
    mb.reset()


def test_an_expected_miss_whose_profile_tokenizer_cannot_load_warns(monkeypatch, tmp_path, caplog):
    """Review: the GGUF miss goes to INFO on the promise of the profile's tokenizer —
    if that promise fails too, a WARNING says the counts are estimated."""
    from ghost_agent.core import model_boot as mb
    f = tmp_path / "M.gguf"
    f.write_bytes(b"GGUF")
    outcome = {}

    def fake(*a, **k):
        mb._gguf.last_outcome = outcome["v"]
        return None
    monkeypatch.setattr(mb._gguf, "from_model_file", fake)
    monkeypatch.setattr(mb._tc, "load_tokenizer", lambda *a, **k: None)
    named = mp.from_dict({"name": "p", "tokenizer": {"repo": "org/tok"}})
    # review r2: only a real miss (NO_RULE) — a silent /tokenize checked nothing, so it says nothing here
    for eng, why, want in (("splash", mb._gguf.NO_RULE, True), ("llama", mb._gguf.NO_RULE, False),
                           ("splash", mb._gguf.SERVER_SILENT, False)):
        outcome["v"] = why
        mb.reset()
        E.set_main(eng)
        caplog.clear()
        with caplog.at_level("WARNING", logger="GhostAgent"):
            assert mb._load_counting(named, str(f), tmp_path, "http://x", 1.0) == "none"
        assert any("could not be loaded" in r.getMessage() for r in caplog.records) is want, eng
    mb.reset()
