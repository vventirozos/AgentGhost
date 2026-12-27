"""§4ZV: the image node on nova serves one of two model families, chosen by IMAGE_NODE_FAMILY.

The server file is loaded here as a module (no model, no MLX: those are imported inside
`Engine.load`). What is checked is what the family switch decides before any render."""
import importlib.util
from io import BytesIO
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parent.parent / "interface/externals/image_generation/nova/server.py"
_NODE_ENV = ("IMAGE_NODE_IDLE_RESTART_GIB", "IMAGE_NODE_IDLE_RESTART_QUIET_S", "IMAGE_NODE_FAMILY", "IMAGE_NODE_MODEL", "IMAGE_NODE_LORA", "IMAGE_NODE_LORA_SCALE",
             "IMAGE_NODE_STEPS", "IMAGE_NODE_MULTI_REF_RES", "IMAGE_NODE_MAX_REFERENCES")


def _load(monkeypatch, **env):
    for name in _NODE_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GHOST_API_KEY", "test-key")
    # Engine.load() sets these with setdefault: keep them out of the test process afterwards
    for name in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_XET", "HF_HUB_DISABLE_TELEMETRY", "MFLUX_CACHE_DIR"):
        monkeypatch.setenv(name, "1")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("image_node_server_under_test", SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _png(w, h):
    from PIL import Image
    buf = BytesIO()
    Image.new("RGB", (w, h), (120, 90, 60)).save(buf, format="PNG")
    return buf.getvalue()


def _size(data):
    from PIL import Image
    return Image.open(BytesIO(data)).size


def test_unset_family_is_qwen_with_its_own_figures(monkeypatch):
    m = _load(monkeypatch)
    assert m.FAMILY == "qwen" and m.KLEIN is False
    assert m.DEFAULT_STEPS == 8
    assert m.MODEL_DIR.name == "qwen-image-2.1-turbo-heretic-q4"
    assert m.LORA_PATH == ""
    assert m.MODEL_LABEL == "Qwen-Image-2.1 Turbo Heretic"


@pytest.mark.parametrize("folder, label", [("/m/sakura-qwen21-q4", "Qwen-Image-2.1 Turbo Sakura"),
                                           ("/m/Qwen-Image-2.1-Turbo-HERETIC-q4", "Qwen-Image-2.1 Turbo Heretic"),
                                           ("/m/qwen-image-2.1-turbo-stock-q4", "Qwen-Image-2.1 Turbo (qwen-image-2.1-turbo-stock-q4)")])
def test_health_names_the_encoder_of_the_folder_that_is_served(monkeypatch, folder, label):
    """World where it fails: the service was pointed at the Sakura folder and /health went on saying Heretic."""
    m = _load(monkeypatch, IMAGE_NODE_MODEL=folder)
    assert m.MODEL_LABEL == label


def test_klein_family_has_four_steps_and_its_own_folder(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b")
    assert m.KLEIN is True
    assert m.DEFAULT_STEPS == 4 and m.MIN_STEPS == 4 and m.MAX_STEPS == 8
    assert m.MODEL_DIR.name == "flux2-klein-9b-q4"
    assert m.MODEL_LABEL == "FLUX.2 klein 9B"


def test_family_is_read_without_case_or_spaces(monkeypatch):
    assert _load(monkeypatch, IMAGE_NODE_FAMILY=" Klein-9B ").KLEIN is True


def test_unknown_family_stops_the_start(monkeypatch):
    with pytest.raises(SystemExit) as e:
        _load(monkeypatch, IMAGE_NODE_FAMILY="klein-4b")
    assert "klein-4b" in str(e.value)


def test_lora_is_a_klein_setting_only(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_LORA="/x/y/some.safetensors")
    assert m.LORA_PATH == "/x/y/some.safetensors" and m.LORA_SCALE == 1.0
    assert m.MODEL_LABEL == "FLUX.2 klein 9B + LoRA"
    q = _load(monkeypatch, IMAGE_NODE_LORA="/x/y/some.safetensors")
    assert q.LORA_PATH == "" and "LoRA" not in q.MODEL_LABEL


def test_lora_scale_is_clamped(monkeypatch):
    assert _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_LORA_SCALE="9").LORA_SCALE == 2.0
    assert _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_LORA_SCALE="-1").LORA_SCALE == 0.0
    assert _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_LORA_SCALE="0.8").LORA_SCALE == 0.8


def test_missing_lora_file_fails_the_load_before_any_import_of_the_model(monkeypatch, tmp_path):
    for part in ("transformer", "vae", "text_encoder", "tokenizer"):
        (tmp_path / part).mkdir()
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_MODEL=str(tmp_path),
              IMAGE_NODE_LORA=str(tmp_path / "absent.safetensors"))
    with pytest.raises(FileNotFoundError) as e:
        m.Engine().load()
    assert "LoRA" in str(e.value)


def test_missing_klein_part_is_named(monkeypatch, tmp_path):
    for part in ("transformer", "vae", "text_encoder"):
        (tmp_path / part).mkdir()
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_MODEL=str(tmp_path))
    with pytest.raises(FileNotFoundError) as e:
        m.Engine().load()
    assert "tokenizer" in str(e.value)


def test_lora_path_is_not_shown_to_callers(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_LORA="/x/y/some.safetensors")
    assert m._public("could not read /x/y/some.safetensors") == "could not read some.safetensors"


def test_extra_reference_default_cap_is_the_picture_budget(monkeypatch):
    m = _load(monkeypatch)
    w, h = _size(m.fit_extra_reference(_png(2304, 1536)))
    assert w * h <= m.MAX_PIXELS and w * h > 0.95 * m.MAX_PIXELS
    assert abs(w / h - 1.5) < 0.01
    assert _size(m.fit_extra_reference(_png(400, 300))) == (400, 300)      # never enlarged


def test_extra_reference_small_cap_keeps_the_shape(monkeypatch):
    m = _load(monkeypatch)
    w, h = _size(m.fit_extra_reference(_png(1200, 1600), 512 * 512))
    assert w * h <= 512 * 512 and w * h > 0.95 * 512 * 512
    assert abs(w / h - 0.75) < 0.01
    assert _size(m.fit_extra_reference(_png(400, 300), 512 * 512)) == (400, 300)


@pytest.mark.parametrize("family,expected_area", [("klein-9b", 512 * 512), ("qwen", 1152 * 768)])
def test_several_references_are_scaled_by_the_node_only_for_klein(monkeypatch, tmp_path, family, expected_area):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY=family)
    monkeypatch.setattr(m, "OUT_DIR", tmp_path)
    seen = {}

    def fake_render(prompt, width, height, steps, seed, ref_paths=None, transparent=False):
        seen["sizes"] = [_size(Path(p).read_bytes()) for p in ref_paths]
        return b"png"

    monkeypatch.setattr(m._engine, "render", fake_render)
    big = _png(2000, 2000)
    assert m._generate_png("a scene", 1152, 768, 4, 1, references=[big, big]) == b"png"
    for w, h in seen["sizes"]:
        assert w * h <= expected_area and w * h > 0.9 * expected_area
    assert not list(tmp_path.glob("ref_*.png"))                             # removed afterwards


@pytest.mark.parametrize("family", ["klein-9b", "qwen"])
def test_one_reference_is_fitted_to_the_canvas_in_both_families(monkeypatch, tmp_path, family):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY=family)
    monkeypatch.setattr(m, "OUT_DIR", tmp_path)
    seen = {}

    def fake_render(prompt, width, height, steps, seed, ref_paths=None, transparent=False):
        seen["sizes"] = [_size(Path(p).read_bytes()) for p in ref_paths]
        return b"png"

    monkeypatch.setattr(m._engine, "render", fake_render)
    m._generate_png("change the coat", 1152, 768, 4, 1, references=[_png(2000, 2000)])
    assert seen["sizes"] == [(1152, 768)]


def test_blank_family_is_qwen_and_tilde_in_the_lora_path_is_expanded(monkeypatch):
    assert _load(monkeypatch, IMAGE_NODE_FAMILY="   ").FAMILY == "qwen"
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_LORA="~/x/some.safetensors")
    assert m.LORA_PATH == str(Path.home() / "x/some.safetensors")


def test_klein_steps_are_clamped_to_four_and_eight(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b")
    assert m.resolve_steps(None) == 4 and m.resolve_steps(1) == 4 and m.resolve_steps(99) == 8


# --- the build and the render, with stand-ins for mflux (the test machine has no MLX) -------------
class _FakeArray:
    pass


class _FakeMx:
    array = _FakeArray

    def __init__(self):
        self.evaluated = []

    def eval(self, *a):
        self.evaluated.append(a)

    def clear_cache(self):
        pass

    def reset_peak_memory(self):
        pass

    def get_peak_memory(self):
        return 0

    def get_cache_memory(self):
        return 0


class _Callbacks:
    def __init__(self):
        self.registered = []

    def register(self, cb):
        self.registered.append(cb)


class _FakeImage:
    def __init__(self):
        from PIL import Image
        self.image = Image.new("RGB", (64, 64), (10, 20, 30))


def _fake_model_class(label, log, method):
    class Model:
        kind = label

        def __init__(self, **kw):
            log.append(("init", label, kw))
            self.text_encoder = object()
            self.transformer = object()
            self.vae = object()
            self.tiling_config = None
            self.callbacks = _Callbacks()

        def generate_image(self, **kw):
            log.append(("generate", label, kw))
            out = getattr(self, method)(prompt=kw["prompt"], negative_prompt=" ", guidance=1.0)
            log.append(("encoded", label, out, self.text_encoder))
            return _FakeImage()

    def encode(self, **kw):
        return (_FakeArray(), _FakeArray(), None, None)

    setattr(Model, method, encode)
    return Model


class _Saver:
    def __init__(self, **kw):
        self.kw = kw


def _engine(monkeypatch, m, log, family_method):
    import sys
    import types
    fake = _FakeMx()
    core = types.ModuleType("mlx.core")
    for name in ("get_peak_memory", "get_cache_memory", "reset_peak_memory", "clear_cache"):
        setattr(core, name, getattr(fake, name))
    pkg = types.ModuleType("mlx")
    pkg.core = core
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    e = m.Engine()
    e.mx = fake
    e._Model = _fake_model_class("new", log, family_method)
    e._EditModel = _fake_model_class("edit", log, family_method) if m.KLEIN else e._Model
    e._MemorySaver = _Saver
    e._config = "cfg"
    e._tiling = "tiles"
    e.loaded = True
    monkeypatch.setattr(m, "_watch", types.SimpleNamespace(over=""))
    return e


def test_klein_new_picture_uses_the_plain_class_with_the_lora_unmerged(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_LORA="/x/l.safetensors",
              IMAGE_NODE_LORA_SCALE="0.8")
    log = []
    e = _engine(monkeypatch, m, log, "_encode_prompt_pair")
    png = e.render("a pebble", 256, 256, 4, 1, ref_paths=None, transparent=True)
    assert png[:4] == b"\x89PNG"
    init = [x for x in log if x[0] == "init"][0]
    assert init[1] == "new"
    assert init[2]["lora_paths"] == ["/x/l.safetensors"] and init[2]["lora_scales"] == [0.8]
    assert init[2]["bake_lora"] is False
    gen = [x for x in log if x[0] == "generate"][0][2]
    assert gen["prompt"] == "a pebble"                  # no transparency wording for this model
    assert "image_paths" not in gen and "output_resolution" not in gen
    assert gen["num_inference_steps"] == 4 and gen["guidance"] == 1.0


def test_klein_without_a_lora_sends_no_lora_arguments(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b")
    log = []
    _engine(monkeypatch, m, log, "_encode_prompt_pair").render("a pebble", 256, 256, 4, 1)
    kw = [x for x in log if x[0] == "init"][0][2]
    assert not {"lora_paths", "lora_scales", "bake_lora"} & set(kw)


def test_klein_with_references_uses_the_edit_class_and_no_output_resolution(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b")
    log = []
    _engine(monkeypatch, m, log, "_encode_prompt_pair").render("a scene", 256, 256, 4, 1, ref_paths=["a.png", "b.png"])
    assert [x for x in log if x[0] == "init"][0][1] == "edit"
    gen = [x for x in log if x[0] == "generate"][0][2]
    assert gen["image_paths"] == ["a.png", "b.png"] and "output_resolution" not in gen


def test_klein_drops_the_text_encoder_right_after_the_prompt_and_returns_it_unchanged(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b")
    log = []
    e = _engine(monkeypatch, m, log, "_encode_prompt_pair")
    e.render("a pebble", 256, 256, 4, 1)
    _tag, _label, out, encoder_after = [x for x in log if x[0] == "encoded"][0]
    assert encoder_after is None
    assert len(out) == 4 and out[2] is None and out[3] is None
    assert len(e.mx.evaluated[0]) == 2                  # only the arrays were evaluated


def test_klein_gets_the_tiling_only_when_the_model_has_none(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b")
    e = _engine(monkeypatch, m, [], "_encode_prompt_pair")
    model = e._build(editing=True)
    assert model.tiling_config == "tiles"
    assert isinstance(model.callbacks.registered[0], _Saver)        # the saver frees first
    assert model.callbacks.registered[0].kw["keep_transformer"] is False


def test_qwen_keeps_its_one_class_its_wrapper_and_output_resolution(monkeypatch):
    m = _load(monkeypatch)
    log = []
    e = _engine(monkeypatch, m, log, "_encode_prompt")
    e.render("a scene", 256, 256, 8, 1, ref_paths=["a.png", "b.png"], transparent=True)
    init = [x for x in log if x[0] == "init"][0]
    assert init[1] == "new" and "bake_lora" not in init[2]
    gen = [x for x in log if x[0] == "generate"][0][2]
    assert gen["output_resolution"] == m.MULTI_REF_RES
    assert gen["prompt"].startswith(m.TRANSPARENT_PREFIX)
    assert [x for x in log if x[0] == "encoded"][0][3] is not None  # dropped later, by the saver
    assert e._build().tiling_config is None


def test_a_model_that_cannot_be_built_is_a_load_error(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b", IMAGE_NODE_LORA="/x/l.safetensors")
    e = _engine(monkeypatch, m, [], "_encode_prompt_pair")

    def boom(**kw):
        raise ValueError("bad file /x/l.safetensors")

    e._Model = boom
    with pytest.raises(m.RenderLoadError) as err:
        e.render("a pebble", 256, 256, 4, 1)
    assert m._public(err.value).count("/x/") == 0


def test_klein_start_check_also_draws_with_a_reference(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b")
    calls = []
    monkeypatch.setattr(m._engine, "load", lambda: None)
    monkeypatch.setattr(m, "_generate_png", lambda *a, **k: calls.append(k.get("references")) or b"png")
    m._load_model_blocking()
    assert calls == [None, [b"png"]]
    q = _load(monkeypatch)
    calls.clear()
    monkeypatch.setattr(q._engine, "load", lambda: None)
    monkeypatch.setattr(q, "_generate_png", lambda *a, **k: calls.append(k.get("references")) or b"png")
    q._load_model_blocking()
    assert calls == [None]


def test_reference_encode_patch_casts_once_and_passes_nothing_through(monkeypatch):
    import sys
    import types
    m = _load(monkeypatch, IMAGE_NODE_FAMILY="klein-9b")

    class Lat:
        def __init__(self, dtype):
            self.dtype = dtype

        def astype(self, d):
            return Lat(d)

    class Helpers:
        results = []

        @staticmethod
        def prepare_reference_image_conditioning(**k):
            return Helpers.results.pop(0)

    mod = types.ModuleType("flux2_klein_edit_helpers")
    mod._Flux2KleinEditHelpers = Helpers
    edit = types.ModuleType("mflux.models.flux2.variants.edit")
    edit.flux2_klein_edit_helpers = mod
    for name in ("mflux", "mflux.models", "mflux.models.flux2", "mflux.models.flux2.variants"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mflux.models.flux2.variants.edit", edit)
    monkeypatch.setitem(sys.modules, "mflux.models.flux2.variants.edit.flux2_klein_edit_helpers", mod)
    import types as _t
    monkeypatch.setattr(m, "_watch", _t.SimpleNamespace(over=""))
    e = m.Engine()
    e.mx = _FakeMx()
    e._patch_reference_encode("bf16")
    first = Helpers.prepare_reference_image_conditioning
    e._patch_reference_encode("bf16")
    assert Helpers.prepare_reference_image_conditioning is first      # not wrapped twice
    Helpers.results = [(Lat("f32"), "ids"), (Lat("bf16"), "ids"), (None, None)]
    assert Helpers.prepare_reference_image_conditioning()[0].dtype == "bf16"
    assert Helpers.prepare_reference_image_conditioning()[0].dtype == "bf16"
    assert Helpers.prepare_reference_image_conditioning() == (None, None)


# --- idle restart: the process ends itself when it is quiet and holds too much memory -------------
def test_idle_restart_defaults_and_switch_off(monkeypatch):
    m = _load(monkeypatch)
    assert m.IDLE_RESTART_GIB == 3.0 and m.IDLE_RESTART_QUIET_S == 600.0
    off = _load(monkeypatch, IMAGE_NODE_IDLE_RESTART_GIB="0")
    assert off.IDLE_RESTART_GIB == 0.0
    assert off.idle_restart_due(99.0, 99999.0, ready=True, inflight=0, busy=False) is False
    assert _load(monkeypatch, IMAGE_NODE_IDLE_RESTART_QUIET_S="1").IDLE_RESTART_QUIET_S == 30.0


@pytest.mark.parametrize("kw,expected", [
    (dict(footprint=3.2, quiet_s=700.0, ready=True, inflight=0, busy=False), True),
    (dict(footprint=3.0, quiet_s=600.0, ready=True, inflight=0, busy=False), True),
    (dict(footprint=2.9, quiet_s=700.0, ready=True, inflight=0, busy=False), False),    # under the limit
    (dict(footprint=3.2, quiet_s=599.0, ready=True, inflight=0, busy=False), False),    # not quiet yet
    (dict(footprint=3.2, quiet_s=700.0, ready=False, inflight=0, busy=False), False),   # starting up
    (dict(footprint=3.2, quiet_s=700.0, ready=True, inflight=1, busy=False), False),    # a request is queued
    (dict(footprint=3.2, quiet_s=700.0, ready=True, inflight=0, busy=True), False),     # rendering
])
def test_idle_restart_due(monkeypatch, kw, expected):
    m = _load(monkeypatch)
    fp, quiet = kw.pop("footprint"), kw.pop("quiet_s")
    assert m.idle_restart_due(fp, quiet, **kw) is expected


def _run_idle_loop(monkeypatch, m, *, footprint, quiet_s, ready=True, inflight=0, arrive_during_wait=False,
                   busy=False, baseline=0.0):
    import asyncio
    import time as _time
    exits, sleeps = [], []
    m._ready = ready
    m._inflight = inflight
    m._last_activity = _time.monotonic() - quiet_s
    monkeypatch.setattr(m, "footprint_gib", lambda: footprint)
    monkeypatch.setattr(m, "_exit_for_restart", lambda: exits.append(m._ready))

    class Stop(Exception):
        pass

    async def fake_sleep(sec):
        sleeps.append(sec)
        if sec == 1.0 and arrive_during_wait:
            # what a real arrival does: it is answered "warming up" at once, so nothing stays
            # in flight; only the time of the last request moves
            assert m._ready is False
            m._last_activity = _time.monotonic()
        if len(sleeps) > 3:
            raise Stop

    monkeypatch.setattr(m.asyncio, "sleep", fake_sleep)

    m._idle_baseline = baseline

    async def main():
        m._gpu_lock = asyncio.Lock()
        if busy:
            await m._gpu_lock.acquire()
        try:
            await m._idle_restart_loop()
        except Stop:
            pass

    asyncio.run(main())
    return exits, sleeps


def test_idle_loop_ends_the_process_after_saying_not_ready(monkeypatch):
    m = _load(monkeypatch)
    exits, sleeps = _run_idle_loop(monkeypatch, m, footprint=3.4, quiet_s=900.0)
    assert exits == [False]                  # not ready at the moment of the exit
    assert sleeps == [m.IDLE_RESTART_CHECK_S, 1.0]


def test_idle_loop_leaves_a_small_or_busy_or_recent_node_alone(monkeypatch):
    m = _load(monkeypatch)
    assert _run_idle_loop(monkeypatch, m, footprint=1.2, quiet_s=900.0)[0] == []
    assert _run_idle_loop(monkeypatch, m, footprint=3.4, quiet_s=60.0)[0] == []
    assert _run_idle_loop(monkeypatch, m, footprint=3.4, quiet_s=900.0, inflight=1)[0] == []
    assert _run_idle_loop(monkeypatch, m, footprint=3.4, quiet_s=900.0, ready=False)[0] == []
    assert m._ready is False                 # a node that was not ready is not made ready


def test_idle_loop_steps_back_when_a_request_is_in_flight_after_the_wait(monkeypatch):
    m = _load(monkeypatch)
    exits, _ = _run_idle_loop(monkeypatch, m, footprint=3.4, quiet_s=900.0, arrive_during_wait=True)
    assert exits == [] and m._ready is True


def test_every_request_counts_as_in_flight_and_marks_activity(monkeypatch):
    import asyncio
    m = _load(monkeypatch)
    seen = {}

    async def inner(req, request):
        seen["inflight"] = m._inflight
        raise m.HTTPException(status_code=503, detail="node warming up, retry shortly")

    monkeypatch.setattr(m, "_generate_image", inner)
    m._last_activity = 0.0
    with pytest.raises(m.HTTPException):
        asyncio.run(m.generate_image(None, None))
    assert seen["inflight"] == 1 and m._inflight == 0 and m._last_activity > 0.0


def test_lifespan_is_still_the_app_lifespan_and_starts_the_idle_loop(monkeypatch):
    import asyncio
    m = _load(monkeypatch)
    started = []

    async def fake_loader():
        started.append("loader")

    async def fake_idle():
        started.append("idle")

    monkeypatch.setattr(m, "_background_load", fake_loader)
    monkeypatch.setattr(m, "_idle_restart_loop", fake_idle)
    monkeypatch.setattr(m, "_sweep_out_dir", lambda: 0)
    monkeypatch.setattr(m._watch, "is_alive", lambda: True)
    monkeypatch.setattr(m._gpu, "shutdown", lambda **k: None)

    async def main():
        async with m.lifespan(m.app):
            await asyncio.sleep(0)

    asyncio.run(main())
    assert sorted(started) == ["idle", "loader"]
    off = _load(monkeypatch, IMAGE_NODE_IDLE_RESTART_GIB="0")
    started.clear()
    monkeypatch.setattr(off, "_background_load", fake_loader)
    monkeypatch.setattr(off, "_idle_restart_loop", fake_idle)
    monkeypatch.setattr(off, "_sweep_out_dir", lambda: 0)
    monkeypatch.setattr(off._watch, "is_alive", lambda: True)
    monkeypatch.setattr(off._gpu, "shutdown", lambda **k: None)

    async def main_off():
        async with off.lifespan(off.app):
            await asyncio.sleep(0)

    asyncio.run(main_off())
    assert started == ["loader"]


def test_idle_loop_waits_while_a_render_holds_the_lock(monkeypatch):
    m = _load(monkeypatch)
    assert _run_idle_loop(monkeypatch, m, footprint=3.4, quiet_s=900.0, busy=True)[0] == []


def test_no_restart_that_could_not_win_memory_back(monkeypatch):
    m = _load(monkeypatch, IMAGE_NODE_IDLE_RESTART_GIB="1")
    kw = dict(ready=True, inflight=0, busy=False)
    assert m.idle_restart_due(1.3, 900.0, baseline=1.16, **kw) is False     # a fresh process holds this
    assert m.idle_restart_due(1.7, 900.0, baseline=1.16, **kw) is True
    assert _run_idle_loop(monkeypatch, m, footprint=1.3, quiet_s=900.0, baseline=1.16)[0] == []
    assert _run_idle_loop(monkeypatch, m, footprint=1.7, quiet_s=900.0, baseline=1.16)[0] == [False]


def test_both_routes_go_through_the_counting_handler(monkeypatch):
    m = _load(monkeypatch)
    ends = {r.path: r.endpoint for r in m.app.routes if getattr(r, "path", "") in ("/generate", "/v1/images/generations")}
    assert ends == {"/generate": m.generate_image, "/v1/images/generations": m.generate_image}


def test_an_arriving_upload_marks_activity_before_its_body_is_read(monkeypatch):
    import asyncio
    m = _load(monkeypatch)
    seen = {}

    async def inner_app(scope, receive, send):
        seen["at_app"] = m._last_activity

    async def run(path, key):
        m._last_activity = 0.0
        scope = {"type": "http", "method": "POST", "path": path,
                 "headers": [(b"x-ghost-key", key), (b"content-length", b"10")]}
        sent = []

        async def send(msg):
            sent.append(msg)

        await m._BodyCapMiddleware(inner_app)(scope, None, send)
        return m._last_activity

    assert asyncio.run(run("/generate", b"test-key")) > 0.0 and seen["at_app"] > 0.0
    assert asyncio.run(run("/v1/images/generations", b"test-key")) > 0.0
    assert asyncio.run(run("/generate", b"wrong")) == 0.0          # a stranger does not hold the restart off
    assert asyncio.run(run("/other", b"test-key")) == 0.0
