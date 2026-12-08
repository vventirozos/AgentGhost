"""§4WY (2026-12-08, operator: the health check said "6 live labs" over 1 on the labs host).

`lab list` settles only the lister's own records, so labs made by conversations that never listed again stayed
"live" for ever. `reconcile_inventory` asks the host for EVERY owner's labs and settles each unlisted record
through `_settle_unlisted` (retired only when the host says it is gone with nothing left); it runs at boot and
in the health check, which now reports the host's own count."""
import asyncio
from types import SimpleNamespace

import pytest

from ghost_agent.memory.lab_inventory import LabInventory
from ghost_agent.tools import labs as L

HOST = "host-A"


def _ctx(tmp_path):
    kf = tmp_path / "labs.key"
    kf.write_text("k-123")
    mem = tmp_path / "memory"
    mem.mkdir()
    return SimpleNamespace(memory_dir=str(mem), tor_proxy=None,
                           args=SimpleNamespace(labs_host="100.64.0.4:8700", labs_key_file=str(kf),
                                                no_memory=False, mandatory_tor=False))


def _host(on_host, calls, *, leftovers=(), health=200, listing=200):
    async def fake(context, method, path, *, origin, json_body=None, params=None, timeout=30.0):
        calls.append((method, path, params))
        if path == "/v1/health":
            return health, {"host_id": HOST}
        if path == "/v1/labs" and method == "GET":
            return listing, {"labs": [{"lab_id": i} for i in on_host]}
        lid = path.rsplit("/", 1)[1]
        if method == "GET":
            return (200, {"state": "ready"}) if lid in on_host else (404, {"error": "unknown_lab"})
        if method == "DELETE":
            return (200, {"leftovers": list(leftovers)}) if lid in leftovers else (404, {"error": "unknown_lab"})
        raise AssertionError(path)
    return fake


def _inv(ctx, *rows):
    inv = LabInventory(ctx.memory_dir)
    for lid, owner, host in rows:
        inv.record_create(lid, owner=owner, origin="owner", template="pg", host_id=host)
    return inv


def _live(ctx):
    return sorted(r["lab_id"] for r in LabInventory(ctx.memory_dir).rows(live_only=True))


def test_every_owners_stale_record_is_closed(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    _inv(ctx, ("lab_a", "conversation:1", HOST), ("lab_b", "conversation:2", HOST), ("lab_keep", "project:p", HOST))
    calls = []
    monkeypatch.setattr(L, "_call", _host({"lab_keep"}, calls))
    res = asyncio.run(L.reconcile_inventory(ctx))
    assert res["asked"] and res["host_labs"] == 1 and sorted(res["retired"]) == ["lab_a", "lab_b"]
    assert _live(ctx) == ["lab_keep"]
    assert ("GET", "/v1/labs", None) in calls            # every owner, not the caller's
    assert not [c for c in calls if c[1].endswith("/lab_keep")]   # a listed lab is not asked about at all


def test_a_lab_made_while_the_host_was_asked_is_left_alone(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    calls = []
    base = _host(set(), calls)

    async def fake(context, method, path, **kw):
        if path == "/v1/labs":           # a create lands between the list and the records read
            await asyncio.sleep(0.01)
            LabInventory(ctx.memory_dir).record_create("lab_new", owner="conversation:9", origin="owner",
                                                       template="pg", host_id=HOST)
        return await base(context, method, path, **kw)
    monkeypatch.setattr(L, "_call", fake)
    res = asyncio.run(L.reconcile_inventory(ctx))
    assert res["asked"] and res["retired"] == [] and _live(ctx) == ["lab_new"]
    assert not [c for c in calls if c[1].endswith("/lab_new")]


def test_what_is_never_closed(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    inv = _inv(ctx, ("lab_other", "conversation:1", "host-B"), ("lab_left", "conversation:1", HOST),
               ("lab_still", "conversation:1", HOST), ("lab_nohost", "conversation:1", ""))
    inv.mark_leftovers("lab_left", "volume x")
    calls = []

    # lab_still: left out of the list, but the host still has it on its own page
    async def fake(context, method, path, **kw):
        if path.endswith("/lab_still") and method == "GET":
            return 200, {"state": "ready"}
        return await _host(set(), calls)(context, method, path, **kw)
    monkeypatch.setattr(L, "_call", fake)
    res = asyncio.run(L.reconcile_inventory(ctx))
    assert res["retired"] == [] and res["still_open"] == ["lab_still"]
    assert _live(ctx) == ["lab_left", "lab_nohost", "lab_other", "lab_still"]
    assert not [c for c in calls if c[1].endswith(("lab_other", "lab_left", "lab_nohost"))]


def test_leftovers_on_the_host_keep_the_record_open(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    _inv(ctx, ("lab_a", "conversation:1", HOST))
    monkeypatch.setattr(L, "_call", _host(set(), [], leftovers=("lab_a",)))
    res = asyncio.run(L.reconcile_inventory(ctx))
    assert res["still_open"] == ["lab_a"] and _live(ctx) == ["lab_a"]
    assert LabInventory(ctx.memory_dir).get("lab_a")["leftovers"]


@pytest.mark.parametrize("health,listing", [(503, 200), (200, 500)])
def test_a_host_that_does_not_answer_closes_nothing(tmp_path, monkeypatch, health, listing):
    ctx = _ctx(tmp_path)
    _inv(ctx, ("lab_a", "conversation:1", HOST))
    monkeypatch.setattr(L, "_call", _host(set(), [], health=health, listing=listing))
    res = asyncio.run(L.reconcile_inventory(ctx))
    assert res["asked"] is False and _live(ctx) == ["lab_a"]


def test_an_unreachable_host_closes_nothing(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    _inv(ctx, ("lab_a", "conversation:1", HOST))

    async def down(*a, **k):
        raise L.LabsUnreachable("ConnectError")
    monkeypatch.setattr(L, "_call", down)
    assert asyncio.run(L.reconcile_inventory(ctx))["asked"] is False and _live(ctx) == ["lab_a"]


def test_the_health_line_gives_the_hosts_count_and_changes_nothing(tmp_path, monkeypatch):
    from ghost_agent.tools import health_internals as HI
    ctx = _ctx(tmp_path)
    _inv(ctx, ("lab_a", "conversation:1", HOST), ("lab_keep", "project:p", HOST))
    calls = []
    monkeypatch.setattr(L, "_call", _host({"lab_keep"}, calls))
    out = HI._Parts()
    HI._labs(ctx, out)
    assert out.parts[0] == ("labs configured, 1 lab on the labs host; 1 record of labs the host no longer lists "
                            "(closed at the next store maintenance)")
    assert out.unchecked == [] and _live(ctx) == ["lab_a", "lab_keep"]       # §4SY: the check repairs nothing
    assert [c[:2] for c in calls] == [("GET", "/v1/health"), ("GET", "/v1/labs")]
    asyncio.run(L.reconcile_inventory(ctx))
    out = HI._Parts()
    HI._labs(ctx, out)
    assert out.parts[0] == "labs configured, 1 lab on the labs host"


def test_the_health_line_falls_back_to_records_and_says_so(tmp_path, monkeypatch):
    from ghost_agent.tools import health_internals as HI
    ctx = _ctx(tmp_path)
    _inv(ctx, ("lab_a", "conversation:1", HOST))

    async def slow(*a, **k):
        await asyncio.sleep(30)
    monkeypatch.setattr(L, "_call", slow)
    monkeypatch.setattr(HI, "LABS_HOST_WAIT_S", 0.2)
    out = HI._Parts()
    HI._labs(ctx, out)
    assert out.parts[0] == "labs configured, 1 live lab on record (the labs host did not answer)"
    assert out.unchecked and out.unchecked[0].startswith("the labs host (no usable answer")


def test_the_boot_pass_runs_it(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    ran = []

    async def rec(context, origin="autopilot"):
        ran.append(origin)
        return {}
    monkeypatch.setattr(L, "reconcile_inventory", rec)
    monkeypatch.setattr(L, "_call", _host(set(), []))
    asyncio.run(L._labs_boot_line(ctx))
    assert ran == ["autopilot"]


def test_the_store_maintenance_runs_it(monkeypatch):
    import ast
    import inspect
    from ghost_agent.core import dream
    fn = next(n for n in ast.walk(ast.parse(inspect.getsource(dream)))
              if isinstance(n, ast.AsyncFunctionDef) and n.name == "_store_maintenance")
    # bounded (review r1 m4: a host that lists and then hangs held up the rest of the maintenance)
    assert any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_lwait" and n.args
               and getattr(getattr(n.args[0], "func", None), "id", "") == "reconcile_inventory"
               for n in ast.walk(fn))


def test_the_health_check_uses_the_kept_host_id(tmp_path, monkeypatch):
    """live 12-08: /v1/health takes ~2 s on the labs host — the whole bound; the boot line's id is used"""
    from ghost_agent.tools import health_internals as HI
    ctx = _ctx(tmp_path)
    _inv(ctx, ("lab_keep", "project:p", HOST))
    calls = []
    monkeypatch.setattr(L, "_call", _host({"lab_keep"}, calls))
    monkeypatch.setitem(L._LAST_HOST_ID, "id", HOST)
    out = HI._Parts()
    HI._labs(ctx, out)
    assert out.parts[0] == "labs configured, 1 lab on the labs host"
    assert [c[1] for c in calls] == ["/v1/labs"]
    calls.clear()
    asyncio.run(L.reconcile_inventory(ctx))                    # the records pass asks afresh
    assert calls[0][1] == "/v1/health"


def test_with_no_kept_id_the_health_check_asks(tmp_path, monkeypatch):
    from ghost_agent.tools import health_internals as HI
    ctx = _ctx(tmp_path)
    _inv(ctx, ("lab_keep", "project:p", HOST))
    calls = []
    monkeypatch.setattr(L, "_call", _host({"lab_keep"}, calls))
    monkeypatch.setattr(L, "_LAST_HOST_ID", {})
    out = HI._Parts()
    HI._labs(ctx, out)
    assert [c[1] for c in calls] == ["/v1/health", "/v1/labs"]
