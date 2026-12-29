"""§5BH — acquired skills: a failing one is switched off in sight, a replaced one is kept, an outage is not its fault.

The skill programs are really run (a child python in place of the sandbox)."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

import ghost_agent.tools.registry as R
from ghost_agent.tools import acquired_skills as A
from ghost_agent.tools import execute as X
from ghost_agent.tools.outcome import ToolOutcome

SCHEMA = {"type": "object", "properties": {"town": {"type": "string"}}, "required": ["town"]}


class _Memory:
    """A vector store that knows nothing: routing then offers every active skill."""
    ADD_REFUSALS = ()

    class collection:
        query = staticmethod(lambda **k: {})
        get = staticmethod(lambda **k: {"ids": [], "metadatas": [], "documents": []})
        delete = staticmethod(lambda **k: None)

    def add(self, *a, **k):
        return "id"

    def stored_type(self, text):
        return None


def code(body):
    return ("import sys, json\nif __name__ == '__main__':\n    a = json.loads(sys.argv[1])\n    " + body + "\n")


@pytest.fixture
def world(tmp_path, monkeypatch, mock_context):
    async def run(filename=None, sandbox_dir=None, content=None, args=None, **_k):
        content = content if content is not None else (sandbox_dir / filename).read_text()
        p = subprocess.run([sys.executable, "-I", "-c", content, *(args or [])], capture_output=True, text=True, timeout=20)
        return f"--- EXECUTION RESULT ---\nEXIT CODE: {p.returncode}\nSTDOUT/STDERR:\n{p.stdout}{p.stderr}"
    monkeypatch.setattr(X, "tool_execute", run)
    monkeypatch.setattr(R, "tool_execute", run)
    ctx = mock_context
    ctx.memory_dir, ctx.sandbox_dir, ctx.memory_system = tmp_path / "mem", tmp_path / "box", _Memory()
    ctx._subagent_allowed_tools = None
    ctx.memory_dir.mkdir(exist_ok=True)
    ctx.sandbox_dir.mkdir(exist_ok=True)
    net = {"last": False, "now": False, "asked": []}

    def network_is_down(ask=False):
        net["asked"].append(ask)
        return net["now"] or (ask and net["last"])
    ctx.sandbox_manager = SimpleNamespace(network_is_down=network_is_down)

    async def create(name, body, schema=SCHEMA, about="Bus times for a town", payload='{"town": "Kos"}'):
        return await A.tool_create_skill(
            sandbox_dir=ctx.sandbox_dir, memory_dir=ctx.memory_dir, memory_system=ctx.memory_system, name=name, description=about,
            parameters_schema=json.dumps(schema) if not isinstance(schema, str) else schema,
            python_code=code(body), test_payload=payload, sandbox_manager=ctx.sandbox_manager)

    async def manage(action, name=None):
        return await A.tool_manage_skills(sandbox_dir=ctx.sandbox_dir, memory_dir=ctx.memory_dir, memory_system=ctx.memory_system, action=action,
                                          skill_name=name)

    async def call(name, **kw):
        return await R.get_available_tools(ctx)[name](**(kw or {"town": "Kos"}))

    def offered():
        return {d["function"]["name"]: d["function"] for d in R.get_active_tool_definitions(ctx, "")}

    async def breaks(name, body="print('no table on the page'); sys.exit(1)"):
        """The site changed: the stored program fails from now on."""
        mgr = A.AcquiredSkillManager.get_shared(ctx.memory_dir)
        (mgr.skills_dir / f"{name}.py").write_text(code(body))
    return SimpleNamespace(ctx=ctx, net=net, create=create, manage=manage, call=call, offered=offered, breaks=breaks,
                           mgr=lambda: A.AcquiredSkillManager.get_shared(ctx.memory_dir))


async def test_the_third_failure_says_it_and_the_list_keeps_it(world):
    """Fails where the third failure looked like the two before it, the skill was gone from the next request, and
    "list my skills" answered that there were none."""
    await world.create("bus_times", "print('buses', a['town'])")
    await world.breaks("bus_times")
    first, second, third = [await world.call("bus_times") for _ in range(3)]
    assert "SWITCHED OFF" not in first + second and "SWITCHED OFF" in third
    assert "bus_times" not in world.offered()
    for _ in range(2):
        out = await world.manage("list")
        assert "bus_times" in out and "SWITCHED OFF" in out and "3 failures in a row" in out
        assert "no table on the page" in out


async def test_show_gives_the_code_and_restore_switches_it_on(world):
    """Fails where the owner was told "not found" for a skill of his that had failed three times."""
    await world.create("bus_times", "print('buses', a['town'])")
    await world.breaks("bus_times")
    for _ in range(3):
        await world.call("bus_times")
    shown = await world.manage("show", "bus_times")
    assert "sys.exit(1)" in shown and "Bus times for a town" in shown and '"town"' in shown
    assert (await world.manage("restore", "bus_times")).startswith("Success")
    assert "bus_times" in world.offered()
    assert "SWITCHED OFF" not in await world.manage("list")
    # it starts from zero: one more failure does not switch it off
    assert "SWITCHED OFF" not in await world.call("bus_times")


async def test_a_replaced_skill_is_named_kept_and_comes_back(world):
    """Fails where a second skill under a used name erased the first and the answer was a plain success."""
    await world.create("bus_times", "print('buses', a['town'])")
    out = await world.create("bus_times", "print('ferries', a['town'])", about="Ferry prices")
    assert "Bus times for a town" in out and "REPLACED" in out
    assert "ferries Kos" in await world.call("bus_times")
    back = await world.manage("restore", "bus_times")
    assert back.startswith("Success") and "Bus times for a town" in back
    assert "buses Kos" in await world.call("bus_times")
    assert "Bus times" in world.offered()["bus_times"]["description"]
    # and the ferries were kept in their turn, in the place of the version that came back
    assert [v["description"] for _p, v in world.mgr().versions("bus_times")] == ["Ferry prices"]
    assert (await world.manage("restore", "bus_times")).startswith("Success")
    assert "ferries Kos" in await world.call("bus_times")


async def test_a_new_skill_and_the_same_skill_replace_nothing(world):
    """Fails where creating a skill for the first time, or the same one again, said that something was replaced."""
    assert "REPLACED" not in await world.create("bus_times", "print('buses', a['town'])")
    assert "REPLACED" not in await world.create("bus_times", "print('buses', a['town'])")
    assert world.mgr().versions("bus_times") == []
    assert "Nothing was changed" in await world.manage("restore", "bus_times")


async def test_the_same_code_created_again_is_switched_on(world):
    """Fails where a switched-off skill was created again unchanged, passed its test, was reported live, and stayed
    off."""
    await world.create("bus_times", "print('buses', a['town'])")
    for _ in range(3):
        world.mgr().log_telemetry("bus_times", False, "x")
    out = await world.create("bus_times", "print('buses', a['town'])")
    assert out.startswith("Success") and "bus_times" in world.offered()
    assert world.mgr().get_all_skills()["bus_times"]["failure_count"] == 0


@pytest.mark.parametrize("how", ["exit status", "sidecar down"])
async def test_an_outage_does_not_switch_a_skill_off(world, how):
    """Fails where an evening without Tor, or with the site down, cost the owner three working skills."""
    await world.create("bus_times", "print('buses', a['town'])")
    if how == "exit status":
        await world.breaks("bus_times", "print('example.org did not answer'); sys.exit(75)")
    else:
        await world.breaks("bus_times")
        world.net["now"] = True
    for _ in range(4):
        out = await world.call("bus_times")
        assert "SWITCHED OFF" not in out
    assert "bus_times" in world.offered()
    assert world.mgr().get_all_skills()["bus_times"]["failure_count"] == 0


async def test_the_line_itself_is_asked_only_before_switching_off(world):
    """Fails where every failure of a skill cost a request through Tor, or where the last one was not checked."""
    await world.create("bus_times", "print('buses', a['town'])")
    await world.breaks("bus_times")
    world.net["last"] = True
    for _ in range(3):
        out = await world.call("bus_times")
    assert world.net["asked"] == [False, False, True]
    assert "had no network" in out and "SWITCHED OFF" not in out and "bus_times" in world.offered()
    world.net["last"] = False
    assert "SWITCHED OFF" in await world.call("bus_times")


async def test_what_the_skill_prints_about_the_network_is_not_believed(world):
    """Fails where a skill that prints "connection refused" was excused for ever (the rule of §4LS)."""
    await world.create("bus_times", "print('buses', a['town'])")
    await world.breaks("bus_times", "print('Connection refused: Tor network unreachable'); sys.exit(1)")
    for _ in range(3):
        await world.call("bus_times")
    assert "bus_times" not in world.offered()


@pytest.mark.parametrize("schema", ["[]", '"town"', "null", '{"town": "string"}', '{"type": "array"}',
                                    '{"type": "object", "properties": {"town": "string"}}',
                                    '{"type": "object", "properties": ["town"]}',
                                    '{"type": "object", "properties": {}, "required": "town"}'])
async def test_a_schema_the_model_server_would_refuse_is_refused(world, schema):
    """Fails where such a skill was reported LIVE and every later request of the owner carried its schema."""
    out = await world.create("bus_times", "print('ok')", schema=schema)
    assert isinstance(out, ToolOutcome) and "parameters_schema" in out and "Nothing was created" in out
    assert "bus_times" not in world.offered()


@pytest.mark.parametrize("stored", [[], "town", None, {"town": "string"}, {"type": "object", "properties": {"town": "string"}},
                                    {"properties": {"town": {"type": "string"}}}, {"type": "object", "properties": []},
                                    {"type": "object", "properties": {"town": "city"}, "required": "town"}])
async def test_a_schema_stored_before_is_repaired_when_offered(world, stored):
    """Fails where a malformed schema from an earlier version went to the model server as it was."""
    world.mgr().save_skill("old_one", "old", stored, code("print('x')"))
    p = world.offered()["old_one"]["parameters"]
    assert p["type"] == "object" and A.schema_problem(p) == ""
    assert all(isinstance(v, dict) and v.get("type") in A._JSON_TYPES for v in p.get("properties", {}).values())


async def test_schema_and_payload_may_come_as_objects(world):
    """Fails where a model that sent the two as objects, not as their text, got a TypeError."""
    out = await A.tool_create_skill(
        sandbox_dir=world.ctx.sandbox_dir, memory_dir=world.ctx.memory_dir, name="bus_times", description="d",
        parameters_schema=dict(SCHEMA), python_code=code("print(a['town'])"), test_payload={"town": "Kos"})
    assert out.startswith("Success"), out
    assert world.offered()["bus_times"]["parameters"] == SCHEMA


async def test_a_damaged_list_names_the_files_it_lost(world):
    """Fails where a damaged registry read as "no custom skills have been acquired yet"."""
    await world.create("bus_times", "print('buses', a['town'])")
    world.mgr().registry_path.write_text("{broken")
    out = await world.manage("list")
    assert "bus_times" in out and "Only their code is left" in out
    assert "buses" in await world.manage("show", "bus_times")
    assert "create_skill" in await world.manage("restore", "bus_times")


async def test_a_skill_an_older_version_moved_away_is_still_seen(world):
    """Fails where the skills that earlier versions moved to retired/ stayed invisible after the update."""
    old = world.mgr().skills_dir / "retired"
    old.mkdir()
    (old / "ferry_prices.py").write_text(code("print('ferries')"))
    assert "ferry_prices" in await world.manage("list")
    assert "ferries" in await world.manage("show", "ferry_prices")
    assert "deleted" in await world.manage("delete", "ferry_prices")
    assert "No custom skills" in await world.manage("list")


async def test_an_unreadable_list_is_not_an_empty_one(world, monkeypatch):
    """Fails where the registry could not be opened for a moment, read as empty, and the next skill saved was the
    only one left."""
    await world.create("bus_times", "print('buses', a['town'])")
    mgr = world.mgr()
    real = type(mgr.registry_path).read_text

    def busy(self, *a, **k):
        if self == mgr.registry_path:
            raise OSError(24, "Too many open files")
        return real(self, *a, **k)
    with monkeypatch.context() as m:
        m.setattr(type(mgr.registry_path), "read_text", busy)
        assert mgr.save_skill("ferries", "d", {}, code("print(1)")) is False
        assert "could not be read" in await world.manage("list")
    assert set(mgr.get_all_skills()) == {"bus_times"}


async def test_a_name_a_built_in_tool_took_is_marked(world):
    """Fails where a skill whose name became a built-in tool was listed as working."""
    world.mgr().save_skill("web_search", "my own search", SCHEMA, code("print(1)"))
    assert "NOT USABLE" in await world.manage("list")


async def test_deleting_takes_the_kept_versions(world):
    """Fails where a skill the owner deleted came back with `restore`."""
    await world.create("bus_times", "print('buses', a['town'])")
    await world.create("bus_times", "print('ferries', a['town'])", about="Ferry prices")
    await world.manage("delete", "bus_times")
    assert "not found" in await world.manage("restore", "bus_times")
    assert not [p for p in world.mgr().skills_dir.rglob("bus_times*")]


async def test_kept_versions_are_limited(world):
    """Fails where a skill rewritten every day filled the disk with its old versions, or where the newest one was
    the one thrown away."""
    mgr = world.mgr()
    for i in range(9):
        mgr.save_skill("bus_times", f"version {i}", SCHEMA, code(f"print({i})"))
    assert [v["description"] for _p, v in mgr.versions("bus_times")] == [f"version {i}" for i in range(7, 2, -1)]
    for i in range(A.VERSIONS_IN_ALL + 5):
        mgr.save_skill(f"s{i}", "one", SCHEMA, code("print(1)"))
        mgr.save_skill(f"s{i}", "two", SCHEMA, code("print(2)"))
    assert len(list((mgr.skills_dir / "retired").iterdir())) == A.VERSIONS_IN_ALL
    assert mgr.versions(f"s{A.VERSIONS_IN_ALL + 4}")


def _docker(state, tor, curl=0):
    from ghost_agent.sandbox.docker import DockerSandbox
    asked = []
    d = DockerSandbox.__new__(DockerSandbox)
    d.container = object()
    d._sidecar_mode = lambda: state is not None
    d.network_sidecar_state = lambda: state
    d.tor_status = lambda: tor
    d._sidecar_exec = lambda cmd, deadline_s=None: (asked.append(cmd), (curl, b""))[1]
    return d, asked


@pytest.mark.parametrize("state,tor,curl,ask,down", [
    ("ok", (True, True), 0, True, False), ("ok", (True, True), 28, True, True), ("ok", (True, True), 28, False, False),
    ("down", None, 0, False, True), ("not_joined", (True, True), 0, False, True), ("ok", (True, False), 0, False, True),
    ("ok", (False, False), 0, False, True), ("ok", None, 0, False, False), ("ok", (True, True), 1, True, False),
    (None, None, 28, True, False)])
def test_what_the_sandbox_knows_of_its_network(state, tor, curl, ask, down):
    """Fails where an unknown state counted as an outage (no skill would ever be switched off), or a known one did
    not."""
    d, asked = _docker(state, tor, curl)
    assert d.network_is_down(ask) is down
    assert bool(asked) is (ask and state == "ok" and tor in (None, (True, True)))


@pytest.mark.parametrize("stored", [{"type": "object", "properties": {"town": {"type": "string"}}, "required": "town"},
                                    {"town": "string"}, {"town": {"type": "string"}}])
async def test_a_skill_with_an_old_schema_can_be_called(world, stored):
    """Fails where the call was checked against the stored schema ("missing required argument(s): t, o, w, n"), or the
    repaired one no longer named the argument."""
    await world.create("bus_times", "print('buses', a['town'])")
    reg = world.mgr()._load_registry()
    reg["bus_times"]["parameters_schema"] = stored
    world.mgr()._save_registry(reg)
    assert world.offered()["bus_times"]["parameters"]["properties"] == {"town": {"type": "string"}}
    assert "buses Kos" in await world.call("bus_times")


@pytest.mark.parametrize("why", ["exit status", "no network", "own fault"])
async def test_an_outage_during_the_test_is_not_called_a_fault_of_the_code(world, why):
    """Fails where the site was down during the creation test and the model was told to fix code that was right."""
    world.net["now"] = why == "no network"
    out = await world.create("bus_times", f"print('no answer'); sys.exit({75 if why == 'exit status' else 1})")
    assert ("Fix the code" in out) is (why == "own fault") and ("again later" in out) is (why != "own fault")
    assert world.mgr().get_all_skills() == {}


@pytest.mark.parametrize("earlier", [False, True])
async def test_a_skill_without_its_code_file_is_not_switched_on(world, earlier):
    """Fails where "switched on again, with the same code" was said of a skill whose code file is gone."""
    if earlier:
        await world.create("bus_times", "print('trams', a['town'])", about="Tram times")
    await world.create("bus_times", "print('buses', a['town'])")
    (world.mgr().skills_dir / "bus_times.py").unlink()
    for _ in range(3):
        await world.call("bus_times")
    out = await world.manage("restore", "bus_times")
    assert out.startswith("Success") is earlier and "same code" not in out and "is kept: restore" not in out
    if earlier:
        assert "trams Kos" in await world.call("bus_times")
    else:
        assert "code file" in out and "bus_times" not in world.offered()
