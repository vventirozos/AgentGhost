"""Model swap: SD1.5 DreamShaper 8 (diffusers) → Qwen-Image-2.1 Q4_K via
stable-diffusion.cpp (2026-09-22, §4JT/§4JU).

The HTTP contract is unchanged; what changed is everything behind it and
the advice the agent gives its model. These pins name the worlds where the
swap regresses:

  * CFG is OFF by default (guidance 1.0) and the default negative prompt is
    EMPTY — a "(worst quality:1.3)…" negative would double the runtime and
    be read as literal text by the LLM encoder.
  * Sizes are /32 inside a 1152x768 budget (§4VJ; 768x512 before — sd.cpp
    rejects other sizes for this model); a requested size is only a SHAPE and
    the node's `_resolve_size` tells ONE story (R5 — one input, one story on
    both surfaces).
  * A1111 weight syntax is flattened to plain words before it reaches the
    encoder; the agent no longer advertises it.
  * The subprocess runner starts the page-cache sidecar bound to sd-cli's
    pid (the Tegra NvMap trap — see the server docstring), reaps it, turns
    a non-zero exit / timeout into a RuntimeError with the log tail, and
    always removes the temp PNG.
  * Readiness is a REAL 1-step generation, not a file check.
"""
import asyncio
import base64
import importlib.util
import itertools
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
SERVER_PATH = REPO / "interface" / "externals" / "image_generation" / "img_gen_server.py"
_seq = itertools.count()


def _load_server(monkeypatch, key="sekrit"):
    monkeypatch.setenv("GHOST_API_KEY", key)
    name = f"img_gen_server_swap_{next(_seq)}"
    spec = importlib.util.spec_from_file_location(name, SERVER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- defaults
class TestSwapDefaults:
    def test_cfg_free_and_no_negative_for_plain_generation(self, monkeypatch):
        mod = _load_server(monkeypatch)
        req = mod.ImageRequest(prompt="a cat")
        assert req.negative_prompt == ""
        assert mod.NEGATIVE_PROMPT_DEFAULT == ""
        # Unset means "the mode's default": CFG-free, Turbo's 12 steps (§4VJ).
        assert mod.resolve_guidance(req.guidance_scale, False) == 1.0
        assert mod.resolve_steps(req.steps, False) == 12

    def test_default_size_is_the_operators_envelope(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert mod._resolve_size(mod.ImageRequest(prompt="x")) == (1152, 768)
        assert mod.MAX_PIXELS == 1152 * 768          # §4VJ (768x512 before)

    def test_clip_skip_is_accepted_and_ignored(self, monkeypatch):
        # Wire compatibility: an old client may still send clip_skip. There
        # is no CLIP; it must neither 422 nor reach the argv.
        mod = _load_server(monkeypatch)
        req = mod.ImageRequest(prompt="x", clip_skip=2)
        argv = mod.build_sd_cli_args(req.prompt, 768, 512, 30, "o.png")
        assert not any("clip" in a for a in argv)


# ---------------------------------------------------------------- sizing
class TestResolveSize:
    @pytest.mark.parametrize("w,h", [
        (1024, 1024), (2048, 512), (512, 2048), (3000, 100), (100, 3000),
        (768, 768), (640, 640), (1, 1), (777, 333), (512, 768), (768, 512),
    ])
    def test_every_output_is_node_legal(self, monkeypatch, w, h):
        mod = _load_server(monkeypatch)
        rw, rh = mod._resolve_size(mod.ImageRequest(prompt="x", width=w, height=h))
        assert rw % 32 == 0 and rh % 32 == 0, (rw, rh)
        assert mod.MIN_DIM <= rw <= mod.MAX_DIM and mod.MIN_DIM <= rh <= mod.MAX_DIM
        assert rw * rh <= mod.MAX_PIXELS, (rw, rh)

    def test_square_lands_on_928(self, monkeypatch):
        # §4VJ: 928x928 is the largest /32 square inside the 1152x768 budget.
        mod = _load_server(monkeypatch)
        assert mod._resolve_size(mod.ImageRequest(prompt="x", width=1024, height=1024)) == (928, 928)

    def test_size_string_sets_the_shape_at_full_budget(self, monkeypatch):
        # §4VJ: a size string is a SHAPE, never a smaller render — 512x768
        # keeps its 2:3 portrait and renders on the whole pixel budget.
        mod = _load_server(monkeypatch)
        w, h = mod._resolve_size(mod.ImageRequest(prompt="x", size="512x768"))
        assert (w, h) == (768, 1152)
        assert w / h == 512 / 768 and w * h == mod.MAX_PIXELS

    def test_the_tool_passes_geometry_through_untouched(self, monkeypatch):
        """R5 — one input, one story. The tool no longer keeps a ladder of its
        own (§4KA): whatever the caller asks for reaches the node, and the node
        is the single owner of what is legal. Snapping in both places meant the
        worse answer won and was then reported as the node's."""
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools import image_gen
        for gone in ("_NODE_BUCKETS", "_DEFAULT_BUCKET", "_snap_to_bucket"):
            assert not hasattr(image_gen, gone), f"{gone} is back"
        mod = _load_server(monkeypatch)
        # Full-budget sizes the node itself would choose come back untouched…
        for w, h in (mod.LEGAL_SIZES[-1], (1152, 768), (768, 1152), (928, 928)):
            assert mod._resolve_size(mod.ImageRequest(prompt="x", width=w, height=h)) == (w, h)
        # …and a small legal size is a SHAPE (§4VJ): same aspect, full budget.
        assert mod.LEGAL_SIZES[0] == (256, 256)
        assert mod._resolve_size(mod.ImageRequest(prompt="x", width=256, height=256)) == (928, 928)
        assert mod._resolve_size(mod.ImageRequest(prompt="x", width=768, height=512)) == (1152, 768)


# ---------------------------------------------------------------- prompt
class TestAttentionSyntax:
    def test_weights_are_flattened_to_words(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert mod.strip_attention_syntax("(sharp focus:1.2), [background], ((x))") == \
            "sharp focus, background, x"

    def test_plain_prose_is_untouched(self, monkeypatch):
        mod = _load_server(monkeypatch)
        p = 'A rustic sign that reads "GHOST BAKERY", warm light.'
        assert mod.strip_attention_syntax(p) == p

    def test_escaped_parens_survive_as_literal(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert mod.strip_attention_syntax(r"a \(real\) bracket") == "a (real) bracket"

    def test_argv_carries_the_flattened_prompt(self, monkeypatch):
        mod = _load_server(monkeypatch)
        argv = mod.build_sd_cli_args("(cat:1.4) on a mat", 768, 512, 30, "o.png")
        assert argv[argv.index("-p") + 1] == "cat on a mat"

    def test_agent_no_longer_advertises_weights(self, monkeypatch):
        # Behavioural (R4): build the schema the model is actually shown and
        # the system prompt it is actually given, then assert on those —
        # whatever these texts say, the model will do.
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from unittest.mock import MagicMock
        from ghost_agent.tools.registry import get_active_tool_definitions
        from ghost_agent.core.prompts import SYSTEM_PROMPT
        ctx = MagicMock()
        ctx.llm_client.image_gen_clients = ["http://gpu"]
        tool = next(t for t in get_active_tool_definitions(ctx)
                    if t.get("function", {}).get("name") == "image_generation")
        desc = tool["function"]["description"]
        props = tool["function"]["parameters"]["properties"]
        assert "attention weights work" not in desc
        assert "Qwen-Image-2.1" in desc and "double quotes" in desc and "MINUTES" in desc
        assert "(x:1.2)" in desc                       # forbidden, by name
        assert "prose" in props["prompt"]["description"]
        wd = props["width"]["description"]
        # §4KA: the schema no longer promises a fixed ladder — the node
        # chooses and the result reports what was used. §4VJ: the size is a
        # SHAPE on the full budget, and every advertised example is a size the
        # node's real resolver returns unchanged, in the named orientation.
        assert "SHAPE" in wd and "full" in wd and "budget" in wd
        assert "which size it actually used" in wd
        assert "nearest size it supports" not in wd and "512x768" not in wd
        import re
        examples = re.findall(r"(\d+)x(\d+) (portrait|square|landscape)", wd)
        assert {kind for _, _, kind in examples} == {"portrait", "square", "landscape"}
        node = _load_server(monkeypatch)
        for w, h, kind in examples:
            w, h = int(w), int(h)
            assert node._resolve_size(node.ImageRequest(prompt="x", width=w, height=h)) == (w, h), (w, h)
            assert w * h > 0.95 * node.MAX_PIXELS, (w, h)
            assert {"portrait": h > w, "square": h == w, "landscape": w > h}[kind], (w, h, kind)
        assert "Snapped" not in wd
        assert "624x624" not in wd                      # the SD1.5 ladder is long gone
        assert "Attention weights are supported" not in SYSTEM_PROMPT
        assert "Qwen-Image-2.1" in SYSTEM_PROMPT and "double quotes" in SYSTEM_PROMPT


# ---------------------------------------------------------------- argv
class TestBuildArgs:
    def test_models_flags_and_values(self, monkeypatch):
        mod = _load_server(monkeypatch)
        argv = mod.build_sd_cli_args("p", 672, 576, 25, "/tmp/x.png", seed=7)
        assert argv[0] == mod.SD_CLI
        for flag, val in (("--diffusion-model", mod.DIT_PATH), ("--llm", mod.TE_PATH),
                          ("--vae", mod.VAE_PATH), ("--params-backend", "disk"),
                          ("--max-vram", mod.MAX_VRAM_GIB), ("--steps", "25"),
                          ("-W", "672"), ("-H", "576"), ("--seed", "7"),
                          ("-o", "/tmp/x.png"), ("--cfg-scale", "1")):
            assert argv[argv.index(flag) + 1] == val, flag
        assert "--diffusion-fa" in argv and "--vae-tiling" in argv

    def test_no_seed_means_no_seed_flag(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert "--seed" not in mod.build_sd_cli_args("p", 768, 512, 30, "o.png")

    def test_negative_prompt_only_when_cfg_is_on(self, monkeypatch):
        mod = _load_server(monkeypatch)
        off = mod.build_sd_cli_args("p", 768, 512, 30, "o.png",
                                    guidance=1.0, negative_prompt="blurry")
        assert "--negative-prompt" not in off
        on = mod.build_sd_cli_args("p", 768, 512, 30, "o.png",
                                   guidance=4.0, negative_prompt="(blurry:1.3)")
        assert on[on.index("--negative-prompt") + 1] == "blurry"
        assert on[on.index("--cfg-scale") + 1] == "4"


# ---------------------------------------------------------------- runner
class _FakeProc:
    """A Popen stand-in: `script` decides returncode/output/timeout."""
    instances: "list" = []

    def __init__(self, args, **kw):
        self.args = args
        self.pid = 4242
        self.killed = False
        self.waited = None
        self.returncode = None
        _FakeProc.instances.append(self)

    def communicate(self, timeout=None):
        beh = _FakeProc.behaviour.get(self.args[0], {})
        if beh.get("hang") and not self.killed:
            raise subprocess.TimeoutExpired(self.args, timeout)
        self.returncode = beh.get("rc", 0)
        return beh.get("out", ""), None

    def kill(self):
        self.killed = True
        self.returncode = -9

    def poll(self):
        """Real Popen exposes this; the reaping path calls it on EVERY exit.
        A double that lacks it turns a genuine bug into an AttributeError."""
        return self.returncode

    def wait(self, timeout=None):
        self.waited = timeout
        return 0


@pytest.fixture
def fake_popen(monkeypatch):
    _FakeProc.instances = []
    _FakeProc.behaviour = {}
    monkeypatch.setattr(subprocess, "Popen", _FakeProc)
    # drop_caches uses subprocess.run; keep it hermetic and "available".
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, b"", b""))
    return _FakeProc


class TestRunner:
    def test_sidecar_bound_to_the_sdcli_pid_and_reaped(self, monkeypatch, fake_popen):
        mod = _load_server(monkeypatch)
        mod.run_sd_cli(["sd-cli", "-p", "x"], timeout=5)
        main, side = fake_popen.instances
        assert main.args[0] == "sd-cli"
        assert side.args[:2] == ["sudo", "-n"]
        assert f"kill -0 {main.pid}" in side.args[-1]
        assert "drop_caches" in side.args[-1]
        assert side.waited is not None      # reaped after the main process

    def test_pre_drop_drains_the_whole_nvmap_pool(self, monkeypatch, tmp_path):
        """12-12: the pre-run drop writes pool_size into shrink_page_pools
        (writing 1 released nothing on ghost; the page count drains it), and
        skips the drain where the knob is missing without failing."""
        mod = _load_server(monkeypatch)
        params = tmp_path / "nvmap"
        params.mkdir()
        (params / "pool_size").write_text("243836\n")
        (params / "shrink_page_pools").write_text("0\n")
        proc = tmp_path / "proc"
        proc.mkdir()
        cmd = (mod._PRE_DROP.replace(mod._NVMAP_PARAMS, str(params))
               .replace("/proc/sys/vm", str(proc)).replace("sync; ", ""))
        assert subprocess.run(["sh", "-c", cmd]).returncode == 0
        assert (params / "shrink_page_pools").read_text().strip() == "243836"
        assert (proc / "drop_caches").read_text().strip() == "3"
        assert (proc / "compact_memory").read_text().strip() == "1"
        # No nvmap driver: the drain is skipped, caches still dropped, rc 0.
        missing = tmp_path / "absent"
        cmd2 = cmd.replace(str(params), str(missing))
        (proc / "compact_memory").unlink()
        assert subprocess.run(["sh", "-c", cmd2]).returncode == 0
        assert (proc / "compact_memory").read_text().strip() == "1"
        assert not missing.exists()

    def test_nonzero_exit_raises_with_log_tail(self, monkeypatch, fake_popen):
        mod = _load_server(monkeypatch)
        fake_popen.behaviour["sd-cli"] = {"rc": 1, "out": "a\nb\nCUDA error: out of memory\n"}
        with pytest.raises(RuntimeError) as ei:
            mod.run_sd_cli(["sd-cli"], timeout=5)
        assert "out of memory" in str(ei.value) and "exit 1" in str(ei.value)

    def test_sd_cli_is_reaped_when_communicate_itself_fails(self, monkeypatch, fake_popen):
        """Only TimeoutExpired used to kill it. Any OTHER exception here —
        a MemoryError accumulating stdout on an 8 GB box, a decode error —
        left sd-cli running with ~6.8 GB of the GPU while the endpoint's
        `finally` released the lock, so the next request ran concurrently:
        the NvMap `error 12` regime this module exists to avoid."""
        mod = _load_server(monkeypatch)

        def boom(self, timeout=None):
            raise MemoryError("stdout")

        monkeypatch.setattr(fake_popen, "communicate", boom, raising=False)
        with pytest.raises(MemoryError):
            mod.run_sd_cli(["sd-cli"], timeout=5)
        main = fake_popen.instances[0]
        assert main.killed, "sd-cli was left running while the GPU lock was released"

    def test_a_root_sidecar_that_will_not_die_does_not_fail_the_generation(self, monkeypatch, fake_popen):
        """The sidecar is `sudo`, a ROOT child of an unprivileged parent:
        .kill() raises PermissionError. Raised from the `finally`, it replaced
        the return of a COMPLETED 15-minute edit with a 500."""
        mod = _load_server(monkeypatch)

        def stubborn(self, timeout=None):
            raise subprocess.TimeoutExpired("sidecar", timeout or 5)

        def eperm(self):
            raise PermissionError(1, "Operation not permitted")

        sidecar_cls = fake_popen
        monkeypatch.setattr(sidecar_cls, "wait", stubborn, raising=False)
        monkeypatch.setattr(sidecar_cls, "kill", eperm, raising=False)
        mod.run_sd_cli(["sd-cli"], timeout=5)      # must simply return

    def test_timeout_kills_and_raises(self, monkeypatch, fake_popen):
        mod = _load_server(monkeypatch)
        fake_popen.behaviour["sd-cli"] = {"hang": True}
        with pytest.raises(RuntimeError, match="timed out"):
            mod.run_sd_cli(["sd-cli"], timeout=3)
        assert fake_popen.instances[0].killed

    def test_generate_png_reads_and_removes_the_temp_file(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod.OUT_DIR = tmp_path
        seen = {}

        def fake_run(argv, timeout=None):
            out = Path(argv[argv.index("-o") + 1])
            seen["out"] = out
            out.write_bytes(b"\x89PNG-fake")

        monkeypatch.setattr(mod, "run_sd_cli", fake_run)
        assert mod._generate_png("p", 768, 512, 30) == b"\x89PNG-fake"
        assert not seen["out"].exists()
        assert seen["out"].parent == tmp_path

    def test_generate_png_empty_output_is_an_error(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod.OUT_DIR = tmp_path

        def fake_run(argv, timeout=None):
            Path(argv[argv.index("-o") + 1]).write_bytes(b"")

        monkeypatch.setattr(mod, "run_sd_cli", fake_run)
        with pytest.raises(RuntimeError, match="empty"):
            mod._generate_png("p", 768, 512, 30)
        assert not list(tmp_path.iterdir())     # temp file cleaned up

    def test_generate_png_no_output_is_an_error(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod.OUT_DIR = tmp_path
        monkeypatch.setattr(mod, "run_sd_cli", lambda argv, timeout=None: None)
        with pytest.raises(RuntimeError, match="no image"):
            mod._generate_png("p", 768, 512, 30)


# ---------------------------------------------------------------- readiness
class TestPreflight:
    def test_missing_model_file_fails_preflight(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod.SD_CLI = str(tmp_path / "nope")
        with pytest.raises(FileNotFoundError, match="nope"):
            mod._load_model_blocking()

    def test_preflight_is_a_real_turbo_generation(self, monkeypatch, tmp_path):
        # §4QG item 7 (edited from "a real one-step generation"): the 1-step
        # run used sd-cli's default scheduler, so it never proved TURBO_SIGMAS;
        # the preflight is the real 8-step schedule now (and checks mmproj).
        mod = _load_server(monkeypatch)
        for attr in ("SD_CLI", "DIT_PATH", "TE_PATH", "VAE_PATH", "MMPROJ_PATH"):
            f = tmp_path / attr
            f.write_bytes(b"x")
            f.chmod(0o755)
            setattr(mod, attr, str(f))
        calls = []
        monkeypatch.setattr(mod, "_generate_png",
                            lambda *a, **k: calls.append((a, k)) or b"png")
        mod._load_model_blocking()
        (prompt, w, h, steps), kw = calls[0]
        assert steps == mod.TURBO_STEPS and w == h == mod.PREFLIGHT_SIZE
        assert "--sigmas" in mod.build_sd_cli_args(prompt, w, h, steps, "o.png")

    def test_preflight_generation_failure_is_not_ready(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        # §4QG: MMPROJ_PATH is preflight-checked too, and sd-cli must be executable
        for attr in ("SD_CLI", "DIT_PATH", "TE_PATH", "VAE_PATH", "MMPROJ_PATH"):
            f = tmp_path / attr
            f.write_bytes(b"x")
            f.chmod(0o755)
            setattr(mod, attr, str(f))

        def boom(*a, **k):
            raise RuntimeError("sd-cli exit 134: CUDA error: out of memory")

        monkeypatch.setattr(mod, "_generate_png", boom)
        monkeypatch.setattr(mod, "LOAD_RETRY_DELAY_S", 0.0)
        monkeypatch.setattr(mod, "LOAD_RETRIES", 2)
        asyncio.run(mod._background_load())
        assert mod._ready is False and "out of memory" in mod._load_error


# ---------------------------------------------------------------- endpoint
class TestGenerateEndpoint:
    def _ready(self, mod):
        mod._ready = True
        mod._load_error = None

    def test_returns_b64_of_the_png(self, monkeypatch):
        mod = _load_server(monkeypatch)
        self._ready(mod)
        seen = {}

        def fake_gen(prompt, w, h, steps, *, seed=None, guidance=1.0, negative_prompt="", references=None):
            seen.update(prompt=prompt, w=w, h=h, steps=steps, seed=seed, guidance=guidance)
            return b"PNGBYTES"

        monkeypatch.setattr(mod, "_generate_png", fake_gen)
        c = TestClient(mod.app)
        r = c.post("/generate", json={"prompt": "a cat", "seed": 42, "width": 1024, "height": 1024},
                   headers={"X-Ghost-Key": "sekrit"})
        assert r.status_code == 200
        assert base64.b64decode(r.json()["data"][0]["b64_json"]) == b"PNGBYTES"
        assert seen == dict(prompt="a cat", w=928, h=928, steps=12, seed=42, guidance=1.0)

    def test_requested_steps_are_ignored_turbo_has_one_schedule(self, monkeypatch):
        # §4OY: Turbo is distilled to ONE trajectory (12 steps on it, §4VJ);
        # the model card says other schedules are unevaluated. A caller's steps — high, low,
        # junk — must not reach sd-cli, and the response reports what ran.
        mod = _load_server(monkeypatch)
        self._ready(mod)
        seen = {}
        monkeypatch.setattr(mod, "_generate_png",
                            lambda p, w, h, steps, **k: seen.update(steps=steps) or b"x")
        c = TestClient(mod.app)
        for asked in (500, 1, 30, "nonsense"):
            r = c.post("/generate", json={"prompt": "x", "steps": asked},
                       headers={"X-Ghost-Key": "sekrit"})
            assert seen["steps"] == mod.TURBO_STEPS == 12, asked
            if r.status_code == 200:
                assert r.json()["steps"] == 12

    def test_a_turbo_run_carries_the_models_sigma_schedule(self, monkeypatch):
        mod = _load_server(monkeypatch)
        argv = mod.build_sd_cli_args("a cat", 768, 512, mod.TURBO_STEPS, "o.png", seed=1)
        sig = argv[argv.index("--sigmas") + 1].split(",")
        assert [float(x) for x in sig] == list(mod.TURBO_SIGMAS)
        assert len(sig) == int(argv[argv.index("--steps") + 1]) + 1 and float(sig[-1]) == 0.0
        # §4VJ: the card's 8-step list at its even positions sits at every third point of the 12-step schedule, verbatim
        assert sig[::3] == ["1", "0.95418", "0.89508", "0.704534", "0"]
        assert [float(x) for x in sig[::3]] == list(mod.TURBO_SIGMAS_8[::2])
        assert "turbo" in mod.DIT_PATH.lower()
        # the 1-step preflight proves the pipeline, not the image: no schedule
        assert "--sigmas" not in mod.build_sd_cli_args("p", 256, 256, 1, "o.png")

    def test_default_weights_are_the_unsloth_turbo_and_official_encoder(self, monkeypatch):
        # 2026-10-20 (operator): back to the unsloth Turbo DiT + the OFFICIAL
        # encoder (the §4PA Sakura pair stays on disk). §4QG synced this repo
        # copy with the deployed server, which already carried that revert —
        # this test used to pin the Sakura pair the node no longer runs.
        monkeypatch.delenv("IMGGEN_DIT", raising=False)
        monkeypatch.delenv("IMGGEN_TE", raising=False)
        mod = _load_server(monkeypatch)
        assert mod.DIT_PATH == "qwen21/models/qwen-image-2.1-turbo-Q4_K_M.gguf"
        assert mod.TE_PATH == "qwen21/models/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
        assert mod.VAE_PATH.endswith("qwen_image_2.1_vae_bf16.safetensors")
        assert mod.MMPROJ_PATH.endswith("mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf")
        argv = mod.build_sd_cli_args("a cat", 768, 512, mod.TURBO_STEPS, "o.png", seed=1)
        assert argv[argv.index("--diffusion-model") + 1] == mod.DIT_PATH
        assert argv[argv.index("--llm") + 1] == mod.TE_PATH
        # the same fixed Turbo recipe the repo card prescribes
        assert argv[argv.index("--cfg-scale") + 1] == "1" and argv[argv.index("--steps") + 1] == "12"

    def test_failure_is_500_and_the_gpu_lock_is_released(self, monkeypatch):
        mod = _load_server(monkeypatch)
        self._ready(mod)
        n = {"calls": 0}

        def flaky(*a, **k):
            n["calls"] += 1
            if n["calls"] == 1:
                raise RuntimeError("sd-cli exit 1: boom")
            return b"ok"

        monkeypatch.setattr(mod, "_generate_png", flaky)
        monkeypatch.setattr(mod, "BUSY_WAIT_TIMEOUT", 0.5)   # a wedged lock → 503 fast, not a 180 s hang
        c = TestClient(mod.app)
        r1 = c.post("/generate", json={"prompt": "x"}, headers={"X-Ghost-Key": "sekrit"})
        assert r1.status_code == 500 and "boom" in r1.json()["detail"]
        r2 = c.post("/generate", json={"prompt": "x"}, headers={"X-Ghost-Key": "sekrit"})
        assert r2.status_code == 200       # a failed run did not wedge the lock


# ================================================================ §4JV editing
# Reference-image editing rides the same node. Measured 2026-09-22: one
# reference at 768x512 = 28 s/step (measured 2026-09-22; an earlier 14.2 figure was per-forward) and 6.7 GB peak, so the cap is ONE
# on this box. Transparency: the 2026-09-22 sd.cpp build returned α noise ≈
# opaque; the a1ded76 build decodes it (§4MH), so it is now advertised.
_PNG_1x1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")


def _png_bytes(w, h):
    """A minimal PNG header carrying the given IHDR size (body irrelevant)."""
    return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + w.to_bytes(4, "big") + h.to_bytes(4, "big") + b"\x08\x06\x00\x00\x00" + b"\x00" * 8


class TestReferenceDecoding:
    def test_base64_and_data_uri_are_accepted(self, monkeypatch):
        mod = _load_server(monkeypatch)
        b64 = base64.b64encode(_PNG_1x1).decode()
        assert mod.decode_reference_images([b64]) == [_PNG_1x1]
        assert mod.decode_reference_images(["data:image/png;base64," + b64]) == [_PNG_1x1]

    @pytest.mark.parametrize("bad,msg", [
        (["not base64!!"], "base64"),
        ([base64.b64encode(b"hello").decode()], "PNG/JPEG"),
        ([""], "empty"),
        ([base64.b64encode(_PNG_1x1).decode()] * 2, "at most 1"),
    ])
    def test_bad_input_is_a_caller_error(self, monkeypatch, bad, msg):
        mod = _load_server(monkeypatch)
        with pytest.raises(ValueError, match=msg):
            mod.decode_reference_images(bad)

    def test_oversized_reference_is_refused(self, monkeypatch):
        mod = _load_server(monkeypatch)
        monkeypatch.setattr(mod, "MAX_REFERENCE_BYTES", 16)
        with pytest.raises(ValueError, match="exceeds"):
            mod.decode_reference_images([base64.b64encode(_PNG_1x1).decode()])

    def test_png_size_reads_ihdr(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert mod.png_size(_png_bytes(768, 512)) == (768, 512)
        assert mod.png_size(b"\xff\xd8\xffjpeg") is None

    def test_edit_inherits_the_reference_size_when_none_requested(self, monkeypatch):
        mod = _load_server(monkeypatch)
        req = mod.ImageRequest(prompt="x")
        # §4VJ: the edit inherits the reference's SHAPE at the full budget.
        assert mod._resolve_size(req, (512, 768)) == (768, 1152)
        # …but an explicit request still wins, and a big reference is budgeted.
        assert mod._resolve_size(mod.ImageRequest(prompt="x", width=768, height=512), (512, 768)) == (1152, 768)
        assert mod._resolve_size(req, (2048, 2048)) == (928, 928)


class TestEditArgv:
    def test_refs_add_vision_projector_and_r_flags(self, monkeypatch):
        mod = _load_server(monkeypatch)
        argv = mod.build_sd_cli_args("p", 768, 512, 30, "o.png", ref_paths=["tmp/ref_a.img"])
        assert argv[argv.index("--llm_vision") + 1] == mod.MMPROJ_PATH
        assert argv[argv.index("-r") + 1] == "tmp/ref_a.img"

    def test_no_refs_no_projector(self, monkeypatch):
        # The projector costs encoder-phase memory: never loaded for plain T2I.
        mod = _load_server(monkeypatch)
        argv = mod.build_sd_cli_args("p", 768, 512, 30, "o.png")
        assert "--llm_vision" not in argv and "-r" not in argv

    def test_generate_png_writes_refs_then_removes_them(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod.OUT_DIR = tmp_path
        seen = {}

        def fake_run(argv, timeout=None):
            rp = Path(argv[argv.index("-r") + 1])
            # The file must EXIST and hold a usable image while sd-cli runs;
            # its bytes are the output-fitted version, not the input verbatim
            # (see TestReferenceFitting).
            seen["ref_size"] = mod.png_size(rp.read_bytes())
            Path(argv[argv.index("-o") + 1]).write_bytes(b"PNG")

        monkeypatch.setattr(mod, "run_sd_cli", fake_run)
        assert mod._generate_png("p", 768, 512, 30, references=[_PNG_1x1]) == b"PNG"
        assert seen["ref_size"] == (768, 512)
        assert not list(tmp_path.iterdir())               # output AND reference temp files gone

    def test_transparent_wrap_is_the_model_card_recipe(self, monkeypatch):
        mod = _load_server(monkeypatch)
        w = mod.wrap_transparent("a dragon sticker")
        assert w.startswith("This is an RGBA image with transparency. ")
        assert w.endswith(" The image has alpha channel and the background is transparent.")
        assert "a dragon sticker." in w
        assert mod.wrap_transparent(w) == w                # idempotent


class TestEditEndpoint:
    def _ready(self, mod, tmp_path, projector=True):
        mod._ready, mod._load_error = True, None
        mp = tmp_path / "mmproj.gguf"
        if projector:
            mp.write_bytes(b"x")
        mod.MMPROJ_PATH = str(mp)

    def test_edit_passes_refs_and_inherits_size(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        self._ready(mod, tmp_path)
        seen = {}

        def fake_gen(prompt, w, h, steps, *, seed=None, guidance=1.0, negative_prompt="", references=None):
            seen.update(prompt=prompt, w=w, h=h, refs=references)
            return b"OUT"

        monkeypatch.setattr(mod, "_generate_png", fake_gen)
        # §4QG: a REAL opaque RGB PNG — the header-only stub is undecodable,
        # and an undecodable reference is now a 400 (fit_reference runs
        # before the lock and refuses it instead of passing it raw)
        from PIL import Image
        from io import BytesIO
        _b = BytesIO(); Image.new("RGB", (512, 768), (9, 9, 9)).save(_b, format="PNG")
        ref = _b.getvalue()
        c = TestClient(mod.app)
        r = c.post("/generate", json={"prompt": "make it night",
                                      "reference_images": [base64.b64encode(ref).decode()]},
                   headers={"X-Ghost-Key": "sekrit"})
        assert r.status_code == 200
        # §4VJ: the reference's 2:3 SHAPE, rendered on the full budget
        assert seen["refs"] == [ref] and (seen["w"], seen["h"]) == (768, 1152)
        assert seen["prompt"] == "make it night"           # not wrapped: transparent is off

    def test_bad_reference_is_400_before_the_gpu(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        self._ready(mod, tmp_path)
        called = []
        monkeypatch.setattr(mod, "_generate_png", lambda *a, **k: called.append(1) or b"x")
        c = TestClient(mod.app)
        r = c.post("/generate", json={"prompt": "x", "reference_images": ["@@@"]},
                   headers={"X-Ghost-Key": "sekrit"})
        assert r.status_code == 400 and not called

    def test_edit_without_projector_is_501(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        self._ready(mod, tmp_path, projector=False)
        c = TestClient(mod.app)
        r = c.post("/generate", json={"prompt": "x",
                                      "reference_images": [base64.b64encode(_PNG_1x1).decode()]},
                   headers={"X-Ghost-Key": "sekrit"})
        assert r.status_code == 501

    def test_transparent_flag_wraps_the_prompt(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        self._ready(mod, tmp_path)
        seen = {}
        monkeypatch.setattr(mod, "_generate_png",
                            lambda prompt, *a, **k: seen.update(prompt=prompt) or b"x")
        c = TestClient(mod.app)
        c.post("/generate", json={"prompt": "a sticker", "transparent": True},
               headers={"X-Ghost-Key": "sekrit"})
        assert seen["prompt"].startswith("This is an RGBA image")


# ---------------------------------------------------------------- the agent tool
class TestToolEditing:
    def _client(self):
        from unittest.mock import AsyncMock, MagicMock
        llm = MagicMock()
        llm.image_gen_clients = [{"x": 1}]
        cap = {}

        async def gen(payload):
            cap.update(payload)
            return {"data": [{"b64_json": base64.b64encode(_png_bytes(512, 768)).decode()}]}

        llm.generate_image = gen
        return llm, cap

    def _tool(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools.image_gen import tool_generate_image
        return tool_generate_image

    @pytest.mark.parametrize("spelling", [
        "gen_ab12.png", "/gen_ab12.png", "/sandbox/gen_ab12.png", "/api/download/gen_ab12.png", "sandbox/gen_ab12.png",
    ])
    def test_reference_spellings_resolve_inside_the_sandbox(self, tmp_path, spelling):
        (tmp_path / "gen_ab12.png").write_bytes(_PNG_1x1)
        llm, cap = self._client()
        out = asyncio.run(self._tool()(prompt="make it night", llm_client=llm, sandbox_dir=tmp_path,
                                       reference_images=[spelling]))
        assert "SUCCESS" in out, out
        assert cap["reference_images"] == [base64.b64encode(_PNG_1x1).decode()]
        assert "width" not in cap                         # size inherited from the reference
        assert "Rendered at 512x768" in out               # read back from the returned PNG
        # §4VD-A: the result names the file the edit was made from, whatever spelling was passed
        assert "edited from gen_ab12.png (a retry of this change edits gen_ab12.png again" in out

    def test_single_string_and_synonyms_are_healed(self, tmp_path):
        (tmp_path / "gen_ab12.png").write_bytes(_PNG_1x1)
        llm, cap = self._client()
        out = asyncio.run(self._tool()(prompt="x", llm_client=llm, sandbox_dir=tmp_path,
                                       reference_image="gen_ab12.png"))
        assert "SUCCESS" in out and len(cap["reference_images"]) == 1

    def test_traversal_and_missing_are_refused_before_the_node(self, tmp_path):
        outside = tmp_path.parent / "secret.png"
        outside.write_bytes(_PNG_1x1)
        llm, cap = self._client()
        out = asyncio.run(self._tool()(prompt="x", llm_client=llm, sandbox_dir=tmp_path,
                                       reference_images=["../secret.png"]))
        assert out.startswith("ERROR") and "outside the sandbox" in out and not cap
        out = asyncio.run(self._tool()(prompt="x", llm_client=llm, sandbox_dir=tmp_path,
                                       reference_images=["nope.png"]))
        assert out.startswith("ERROR") and "not found" in out and not cap

    def test_more_than_the_cap_is_refused(self, tmp_path):
        for n in ("a.png", "b.png", "c.png", "d.png"):
            (tmp_path / n).write_bytes(_PNG_1x1)
        llm, cap = self._client()
        out = asyncio.run(self._tool()(prompt="x", llm_client=llm, sandbox_dir=tmp_path,
                                       reference_images=["a.png", "b.png", "c.png", "d.png"]))
        assert out.startswith("ERROR") and "at most 3" in out and not cap

    def test_an_explicit_size_on_an_edit_reaches_the_node_verbatim(self, tmp_path):
        """It used to be snapped client-side to one of five shapes; now the
        node decides, so an edit can use any size the node supports."""
        (tmp_path / "a.png").write_bytes(_PNG_1x1)
        llm, cap = self._client()
        asyncio.run(self._tool()(prompt="x", llm_client=llm, sandbox_dir=tmp_path,
                                 reference_images=["a.png"], width=1000, height=1000))
        assert (cap["width"], cap["height"]) == (1000, 1000)

    def test_schema_teaches_editing_and_transparency(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from unittest.mock import MagicMock
        from ghost_agent.tools.registry import get_active_tool_definitions
        from ghost_agent.core.prompts import SYSTEM_PROMPT
        ctx = MagicMock()
        ctx.llm_client.image_gen_clients = ["http://gpu"]
        tool = next(t for t in get_active_tool_definitions(ctx)
                    if t.get("function", {}).get("name") == "image_generation")
        props = tool["function"]["parameters"]["properties"]
        assert props["reference_images"]["type"] == "array" and props["reference_images"]["maxItems"] == 3
        assert "EDITING" in tool["function"]["description"]
        # §4MH: the a1ded76 node decodes the alpha channel → advertised (it was
        # withheld while the old build returned noise around opaque)
        assert props["transparent"]["type"] == "boolean"
        assert "REALLY transparent background" in props["transparent"]["description"]
        assert "set `transparent` to true" in tool["function"]["description"]
        assert "reference_images" in SYSTEM_PROMPT and "keep everything else the same" in SYSTEM_PROMPT

    def test_edit_result_caps_the_retry_loop(self, tmp_path):
        # Live §4JV: a backend-ignored edit drove THREE ~8-min attempts on one
        # request. The tool result is where that budget is visible to the model.
        (tmp_path / "a.png").write_bytes(_PNG_1x1)
        llm, cap = self._client()
        edit_out = asyncio.run(self._tool()(prompt="x", llm_client=llm, sandbox_dir=tmp_path,
                                            reference_images=["a.png"]))
        assert "AT MOST ONCE" in edit_out and "STOP and tell the user" in edit_out
        plain_out = asyncio.run(self._tool()(prompt="x", llm_client=llm, sandbox_dir=tmp_path))
        assert "AT MOST ONCE" not in plain_out        # only edits carry the cap


class TestEditGuidance:
    """Edit guidance is MODEL-specific. The BASE DiT ignored an edit's
    instruction at guidance 1.0 (§4JV) and needed 4.0. TURBO (§4OY, measured
    live 2026-10-14) applies both a sign-text and a scene edit at 1.0 in ~118 s
    and gives the same edits at 4.0 in ~224 s — so the default is CFG-free and
    an explicit value still wins."""

    def test_turbo_edits_cfg_free_by_default(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert mod.resolve_guidance(None, True) == mod.EDIT_GUIDANCE == 1.0
        assert mod.resolve_guidance(None, False) == 1.0

    def test_explicit_guidance_is_bounded_by_max_guidance(self, monkeypatch):
        mod = _load_server(monkeypatch)
        # §4VJ: MAX_GUIDANCE = 1 — a CFG > 1 render cannot finish inside
        # GEN_TIMEOUT_S at 1152x768 (cfg 4 measured 1,066 s), so it is clamped
        assert mod.resolve_guidance(2.5, True) == mod.MAX_GUIDANCE == 1.0
        assert mod.resolve_guidance(1.0, True) == 1.0
        assert mod.resolve_guidance(7.0, False) == 1.0
        monkeypatch.setattr(mod, "MAX_GUIDANCE", 20.0)     # the clamp is the bound, not a constant 1
        assert mod.resolve_guidance(2.5, True) == 2.5 and mod.resolve_guidance(7.0, False) == 7.0

    def test_edit_runs_the_same_fixed_schedule(self, monkeypatch):
        mod = _load_server(monkeypatch)
        for asked in (None, 25, 999, "nonsense"):
            assert mod.resolve_steps(asked, True) == mod.resolve_steps(asked, False) == 12

    def test_the_edit_path_end_to_end_carries_cfg_into_argv(self, monkeypatch, tmp_path):
        # A request that sets NOTHING but prompt+reference must reach sd-cli
        # with the model's edit guidance (Turbo: 1.0) and its schedule.
        mod = _load_server(monkeypatch)
        mod._ready, mod._load_error = True, None
        mp = tmp_path / "mmproj.gguf"; mp.write_bytes(b"x"); mod.MMPROJ_PATH = str(mp)
        mod.OUT_DIR = tmp_path
        seen = {}

        def fake_run(argv, timeout=None):
            seen["cfg"] = argv[argv.index("--cfg-scale") + 1]
            seen["steps"] = argv[argv.index("--steps") + 1]
            seen["refs"] = argv.count("-r")
            Path(argv[argv.index("-o") + 1]).write_bytes(b"PNG")

        monkeypatch.setattr(mod, "run_sd_cli", fake_run)
        c = TestClient(mod.app)
        r = c.post("/generate", json={"prompt": "change the sign",
                                      "reference_images": [base64.b64encode(_PNG_1x1).decode()]},
                   headers={"X-Ghost-Key": "sekrit"})
        assert r.status_code == 200
        assert float(seen["cfg"]) == mod.EDIT_GUIDANCE and seen["refs"] == 1
        assert int(seen["steps"]) == mod.DEFAULT_EDIT_STEPS == 12

    def test_plain_generation_stays_cfg_free_end_to_end(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod._ready, mod._load_error = True, None
        mod.OUT_DIR = tmp_path
        seen = {}

        def fake_run(argv, timeout=None):
            seen["cfg"] = argv[argv.index("--cfg-scale") + 1]
            seen["steps"] = argv[argv.index("--steps") + 1]
            Path(argv[argv.index("-o") + 1]).write_bytes(b"PNG")

        monkeypatch.setattr(mod, "run_sd_cli", fake_run)
        TestClient(mod.app).post("/generate", json={"prompt": "a cat"},
                                 headers={"X-Ghost-Key": "sekrit"})
        assert float(seen["cfg"]) == 1.0 and int(seen["steps"]) == mod.DEFAULT_STEPS

    def test_timeout_covers_a_cfg_edit(self, monkeypatch):
        # A caller-forced CFG edit measured 224 s on Turbo; the hard stop must
        # not cut a healthy one.
        mod = _load_server(monkeypatch)
        assert mod.GEN_TIMEOUT_S >= 2 * 224


class TestReferenceFitting:
    """sd-cli VAE-encodes a reference at ITS OWN resolution and those latents
    join the DiT sequence, so an unresized 4000x3000 upload would put ~30x the
    output's tokens through an 8 GB box that already peaks at 6.7 GB on a
    768x512 edit. The node therefore resizes every reference to the geometry it
    will actually render."""

    def _png(self, w, h, mode="RGB"):
        from PIL import Image
        from io import BytesIO
        b = BytesIO()
        Image.new(mode, (w, h), (120, 30, 30)).save(b, format="PNG")
        return b.getvalue()

    def test_oversized_reference_is_resized_to_the_output(self, monkeypatch):
        mod = _load_server(monkeypatch)
        out = mod.fit_reference(self._png(4000, 3000), 768, 512)
        assert mod.png_size(out) == (768, 512)

    def test_matching_reference_is_untouched(self, monkeypatch):
        mod = _load_server(monkeypatch)
        data = self._png(768, 512)
        assert mod.fit_reference(data, 768, 512) is data      # no re-encode

    def test_other_formats_and_modes_are_normalised(self, monkeypatch):
        from PIL import Image
        from io import BytesIO
        mod = _load_server(monkeypatch)
        j = BytesIO(); Image.new("RGB", (1600, 1200), (10, 80, 10)).save(j, format="JPEG")
        assert mod.png_size(mod.fit_reference(j.getvalue(), 768, 512)) == (768, 512)
        assert mod.png_size(mod.fit_reference(self._png(900, 900, "RGBA"), 608, 608)) == (608, 608)

    def test_unreadable_reference_is_refused_not_passed_through(self, monkeypatch):
        # §4QG item 1 (edited from "passes through for sd-cli to reject"):
        # sd-cli rejected it only after the GPU lock, the cache drop and the
        # model load, as a 500 the client then retried twice. Refused here →
        # the endpoint's 400, before the lock.
        mod = _load_server(monkeypatch)
        junk = b"\xff\xd8\xffnot-really-a-jpeg"
        with pytest.raises(ValueError, match="could not be decoded"):
            mod.fit_reference(junk, 768, 512)

    def test_generate_png_fits_the_reference_it_writes(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod.OUT_DIR = tmp_path
        seen = {}

        def fake_run(argv, timeout=None):
            rp = Path(argv[argv.index("-r") + 1])
            seen["size"] = mod.png_size(rp.read_bytes())
            seen["suffix"] = rp.suffix
            Path(argv[argv.index("-o") + 1]).write_bytes(b"PNG")

        monkeypatch.setattr(mod, "run_sd_cli", fake_run)
        mod._generate_png("p", 768, 512, 20, references=[self._png(2048, 2048)])
        assert seen["size"] == (768, 512)
        assert seen["suffix"] == ".png"


class TestSizeGeometry:
    """`_resolve_size` picks the closest LEGAL render size. It used to scale to
    the budget and then clamp each side on its own, which squashed anything far
    from 3:2 — and an edit inherits its reference's shape, so the squash landed
    in the result."""

    # (w, h) a caller/reference can realistically carry, and the model's own
    # supported aspect range (model card: 1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16).
    REAL_SHAPES = [(768, 512), (1024, 1024), (4000, 3000), (3000, 4000), (1200, 3000),
                   (1920, 1080), (1080, 1920), (3000, 2000), (2048, 2048), (64, 48)]

    def test_every_result_is_legal(self, monkeypatch):
        mod = _load_server(monkeypatch)
        for w, h in self.REAL_SHAPES + [(4000, 800), (1, 1), (5, 4000)]:
            W, H = mod._resolve_size(mod.ImageRequest(prompt="x"), (w, h))
            assert (W, H) in mod.LEGAL_SIZES, (w, h, W, H)
            assert W % 32 == 0 and H % 32 == 0
            assert mod.MIN_DIM <= W <= mod.MAX_DIM and mod.MIN_DIM <= H <= mod.MAX_DIM
            assert W * H <= mod.MAX_PIXELS

    def test_aspect_is_preserved_within_the_band(self, monkeypatch):
        mod = _load_server(monkeypatch)
        for w, h in self.REAL_SHAPES:
            W, H = mod._resolve_size(mod.ImageRequest(prompt="x"), (w, h))
            err = abs((W / H) - (w / h)) / (w / h)
            assert err <= mod.ASPECT_BAND, f"{w}x{h} -> {W}x{H} is {err:.1%} off"

    def test_the_independent_clamp_regression(self, monkeypatch):
        # The exact shape that squashed: 1200x3000 became 384x768 (25% off)
        # while 256x640 (exact) was legal all along. At the §4VJ budget the
        # exact legal shape is 448x1120.
        mod = _load_server(monkeypatch)
        W, H = mod._resolve_size(mod.ImageRequest(prompt="x"), (1200, 3000))
        assert (W, H) == (448, 1120)
        assert W / H == 1200 / 3000

    def test_resolution_is_not_thrown_away_for_an_exact_ratio(self, monkeypatch):
        # 1920x1080 is exactly 16:9 and 512x288 matches it exactly — but it is
        # 147k px when 736x416 (0.5% off) gives 306k. The band exists for this.
        mod = _load_server(monkeypatch)
        W, H = mod._resolve_size(mod.ImageRequest(prompt="x"), (1920, 1080))
        assert W * H > 250_000, (W, H)

    def test_an_aspect_beyond_the_models_range_is_clamped_not_crashed(self, monkeypatch):
        # 5:1 cannot exist inside [256, 1152] (max 4.5:1, §4VJ). The node must
        # still return a legal size rather than raise or emit an illegal one.
        mod = _load_server(monkeypatch)
        assert mod._resolve_size(mod.ImageRequest(prompt="x"), (4000, 800)) == (1152, 256)

    def test_an_oversized_request_lands_near_the_budget(self, monkeypatch):
        mod = _load_server(monkeypatch)
        for w, h in [(4000, 3000), (2048, 2048), (3000, 2000)]:
            W, H = mod._resolve_size(mod.ImageRequest(prompt="x"), (w, h))
            assert W * H > 0.8 * mod.MAX_PIXELS, (w, h, W, H)


class TestSeedReporting:
    """sd-cli's own default seed is a FIXED 42, so omitting `--seed` makes every
    image for a given prompt byte-identical — "give me another one" returns the
    same picture. The diffusers node this replaced randomised, so the node must
    resolve a concrete seed itself and report it. Reporting is what lets a
    caller re-roll the SAME seed with a tweaked prompt: ~3 min at full quality,
    versus ~11 min and a VAE round trip for an edit."""

    def test_unspecified_seed_is_random_not_fixed(self, monkeypatch):
        mod = _load_server(monkeypatch)
        seeds = {mod.resolve_seed(None) for _ in range(20)}
        assert len(seeds) > 15, seeds          # not a constant
        assert 42 not in seeds or len(seeds) > 15

    def test_explicit_seed_is_honoured(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert mod.resolve_seed(7) == 7
        assert mod.resolve_seed("7") == 7
        assert mod.resolve_seed(0) == 0        # 0 is a seed, not "unset"

    def test_seed_reaches_argv_and_the_response(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod._ready, mod._load_error = True, None
        mod.OUT_DIR = tmp_path
        seen = {}

        def fake_run(argv, timeout=None):
            seen["seed"] = argv[argv.index("--seed") + 1]
            Path(argv[argv.index("-o") + 1]).write_bytes(b"PNG")

        monkeypatch.setattr(mod, "run_sd_cli", fake_run)
        r = TestClient(mod.app).post("/generate", json={"prompt": "a cat"},
                                     headers={"X-Ghost-Key": "sekrit"})
        body = r.json()
        assert int(seen["seed"]) == body["seed"]        # rendered with what we report
        assert (body["width"], body["height"]) == (1152, 768) and body["steps"] == 12

    def test_two_plain_calls_use_different_seeds(self, monkeypatch, tmp_path):
        mod = _load_server(monkeypatch)
        mod._ready, mod._load_error = True, None
        mod.OUT_DIR = tmp_path
        monkeypatch.setattr(mod, "run_sd_cli",
                            lambda argv, timeout=None: Path(argv[argv.index("-o") + 1]).write_bytes(b"P"))
        c = TestClient(mod.app)
        got = {c.post("/generate", json={"prompt": "a cat"},
                      headers={"X-Ghost-Key": "sekrit"}).json()["seed"] for _ in range(6)}
        assert len(got) > 1, "the same prompt twice must not be the same picture"

    def test_tool_surfaces_the_seed_for_a_lossless_revision(self, tmp_path):
        from unittest.mock import MagicMock
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools.image_gen import tool_generate_image
        llm = MagicMock()
        llm.image_gen_clients = [{"x": 1}]

        async def gen(payload):
            return {"data": [{"b64_json": base64.b64encode(_png_bytes(768, 512)).decode()}],
                    "seed": 123456}

        llm.generate_image = gen
        out = asyncio.run(tool_generate_image(prompt="a cat", llm_client=llm, sandbox_dir=tmp_path))
        # §4KD: the seed is REPORTED as a record, and the result suggests no
        # next action — the reuse-vs-edit facts live in the tool DESCRIPTION
        # (read when an action is chosen), not in the result (read when the
        # model decides what to do next): a Slack member's `emp1` after an
        # image turn resolved into the old "Reuse seed=N … ANOTHER TAKE".
        assert "Seed 123456" in out
        assert "reuse seed" not in out.lower() and "another take" not in out.lower()
        from ghost_agent.tools.registry import get_active_tool_definitions
        _ctx = MagicMock()
        _ctx.llm_client.image_gen_clients = ["http://gpu"]
        seed_desc = next(t for t in get_active_tool_definitions(_ctx)
                         if t.get("function", {}).get("name") == "image_generation"
                         )["function"]["parameters"]["properties"]["seed"]["description"]
        assert "different composition" in seed_desc
        assert "reference_images" in seed_desc                    # the honest route for a fix

    def test_an_edit_result_does_not_advertise_a_reroll(self, tmp_path):
        # Re-rolling a seed cannot reproduce someone else's image, so the
        # advice would be wrong on the edit path.
        from unittest.mock import MagicMock
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools.image_gen import tool_generate_image
        (tmp_path / "a.png").write_bytes(_PNG_1x1)
        llm = MagicMock()
        llm.image_gen_clients = [{"x": 1}]

        async def gen(payload):
            return {"data": [{"b64_json": base64.b64encode(_png_bytes(768, 512)).decode()}],
                    "seed": 999}

        llm.generate_image = gen
        out = asyncio.run(tool_generate_image(prompt="x", llm_client=llm, sandbox_dir=tmp_path,
                                              reference_images=["a.png"]))
        assert "Seed 999" not in out and "seed" not in out.lower()


def test_queue_wait_fits_inside_the_clients_timeout(monkeypatch):
    """A queued request must be able to wait out the longest generation and
    still answer before the agent's httpx pool gives up (core/llm.py uses
    timeout=1200 for the image pool). Otherwise the second of two image calls
    in one turn fails instead of queueing."""
    mod = _load_server(monkeypatch)
    # WORST_GENERATION_S is the measured end-to-end worst case (a CFG edit),
    # not a formula — the 28 s/step measurement already contains CFG's two
    # forwards, and deriving it as 2 x steps x 30 double-counts that.
    # The invariant, at the settings the node PERMITS (not at its defaults):
    # wait out the worst generation and still answer before the client gives up.
    assert mod.BUSY_WAIT_TIMEOUT + mod.WORST_GENERATION_S < mod.CLIENT_TIMEOUT_S
    # …and WORST_GENERATION_S must be derived from the permitted ceiling, not
    # from the default: hand-picking 700 (the 20-step number) let 400 + 935
    # pass two pins separately while the real case blew the client's window.
    assert mod.WORST_GENERATION_S >= mod.MAX_EDIT_STEPS * mod.EDIT_S_PER_STEP
    assert mod.BUSY_WAIT_TIMEOUT >= 60          # still worth queueing behind
    assert mod.GEN_TIMEOUT_S > mod.WORST_GENERATION_S           # the hard stop cannot cut a healthy run
    # CLIENT_TIMEOUT_S must be what the agent ACTUALLY configures for the
    # image pool, not a number that drifted: build a client the way llm.py
    # does and read the timeout off it.
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from unittest.mock import patch
    import httpx
    from ghost_agent.core.llm import LLMClient
    seen = {}
    real_client = httpx.AsyncClient

    def spy(*a, **kw):
        seen.setdefault("timeouts", []).append(kw.get("timeout"))
        return real_client(*a, **kw)

    with patch("ghost_agent.core.llm.httpx.AsyncClient", side_effect=spy):
        LLMClient("http://main:8088",
                  image_gen_nodes=[{"url": "http://img:8000", "model": "Ghost"}])
    assert mod.CLIENT_TIMEOUT_S in seen["timeouts"], seen["timeouts"]


def test_edit_steps_cannot_outlive_the_clients_patience(monkeypatch):
    """A model asking for 'maximum detail' must not buy an edit that outlives
    the caller: the base model's 50-step edit was ~23 min against a 1200 s
    client. On Turbo the count is fixed, so the bound is the base per-step
    figure (28 s with CFG) at 8 steps — above the 224 s measured."""
    mod = _load_server(monkeypatch)
    assert mod.resolve_steps(50, True) == mod.MAX_EDIT_STEPS == 12   # §4VJ
    # §4QR: 16 steps at the measured cfg-4 Turbo per-step cost (EDIT_S_PER_STEP), not the base model's 28
    worst_edit = mod.MAX_EDIT_STEPS * mod.EDIT_S_PER_STEP + mod.GENERATION_OVERHEAD_S
    assert worst_edit == mod.WORST_GENERATION_S < mod.CLIENT_TIMEOUT_S, worst_edit
    assert worst_edit < mod.GEN_TIMEOUT_S


class TestResultWording:
    """The tool result IS the instruction the model follows, so the two modes
    must not share a closing line: after an edit, 'describe what you generated
    and the mood you went for' produces a fresh description of a picture the
    user is already looking at, instead of saying what changed."""

    def _run(self, tmp_path, **kw):
        from unittest.mock import MagicMock
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools.image_gen import tool_generate_image
        llm = MagicMock()
        llm.image_gen_clients = [{"x": 1}]

        async def gen(payload):
            return {"data": [{"b64_json": base64.b64encode(_png_bytes(768, 512)).decode()}],
                    "seed": 5}

        llm.generate_image = gen
        return asyncio.run(tool_generate_image(prompt="p", llm_client=llm,
                                               sandbox_dir=tmp_path, **kw))

    def test_edit_asks_for_what_changed(self, tmp_path):
        (tmp_path / "a.png").write_bytes(_PNG_1x1)
        out = self._run(tmp_path, reference_images=["a.png"])
        assert "ASKED the model to change" in out
        assert "mood/style you aimed" not in out
        assert "reference image(s)" not in out          # no clumsy plural for the one-ref cap
        assert "edited from a.png (a retry of this change edits a.png again, never this result)" in out

    def test_plain_generation_keeps_the_original_closing(self, tmp_path):
        out = self._run(tmp_path)
        assert "mood/style you aimed" in out and "ASKED the model to change" not in out
        # §4LM: the closing never invites describing pixels nobody has seen
        assert "You have NOT seen this image" in out


def test_seed_parameter_does_not_promise_a_refinement():
    """The schema and the tool result must tell the same story: a re-rolled
    seed with a tweaked prompt is another take, not a refinement of the same
    picture (measured — mean abs pixel diff 30/255 on the bakery->cafe test).
    The two texts contradicting each other is how the model ends up choosing
    the wrong tool for 'fix this image'."""
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from unittest.mock import MagicMock
    from ghost_agent.tools.registry import get_active_tool_definitions
    ctx = MagicMock()
    ctx.llm_client.image_gen_clients = ["http://gpu"]
    tool = next(t for t in get_active_tool_definitions(ctx)
                if t.get("function", {}).get("name") == "image_generation")
    seed_desc = tool["function"]["parameters"]["properties"]["seed"]["description"]
    assert "refine an image" not in seed_desc
    assert "reference_images" in seed_desc          # points at the tool that does preserve it


def test_the_two_reference_caps_agree(monkeypatch):
    """R5 — one input, one story. If the tool's cap drifts above the node's,
    the model is invited to send a reference the node will 400; below it, a
    capability silently disappears."""
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from ghost_agent.tools import image_gen as tool
    mod = _load_server(monkeypatch)
    assert tool.MAX_REFERENCES == mod.MAX_REFERENCES


def test_a_user_uploaded_photo_can_be_edited(tmp_path):
    """The real story: someone uploads a phone photo through /api/upload — which
    writes it into the project-scoped sandbox under its own name — and asks for a
    change. The tool must resolve that name, send the bytes, and let the node fit
    the geometry; nothing about it is PNG- or gen_-specific."""
    from io import BytesIO
    from unittest.mock import MagicMock
    import sys
    from PIL import Image
    sys.path.insert(0, str(REPO / "src"))
    from ghost_agent.tools.image_gen import tool_generate_image

    jpg = BytesIO()
    Image.new("RGB", (4032, 3024), (90, 120, 60)).save(jpg, format="JPEG")   # 4:3 phone photo
    (tmp_path / "IMG_4821.JPG").write_bytes(jpg.getvalue())

    cap = {}
    llm = MagicMock()
    llm.image_gen_clients = [{"x": 1}]

    async def gen(payload):
        cap.update(payload)
        return {"data": [{"b64_json": base64.b64encode(_png_bytes(672, 512)).decode()}], "seed": 11}

    llm.generate_image = gen
    out = asyncio.run(tool_generate_image(
        prompt="Make the sky overcast; keep everything else the same.",
        llm_client=llm, sandbox_dir=tmp_path, reference_images=["IMG_4821.JPG"]))
    assert "SUCCESS" in out, out
    assert base64.b64decode(cap["reference_images"][0]) == jpg.getvalue()   # sent verbatim
    assert "width" not in cap                    # the node derives it from the photo
    assert "Rendered at 672x512" in out          # and the tool reports what came back


def test_an_unreadable_reference_is_a_result_not_an_exception(tmp_path):
    """Reference reading happens BEFORE the tool's own try/except, so an
    OSError there (permissions, a dead symlink, a directory) escaped the tool
    instead of returning a message the model can act on."""
    from unittest.mock import MagicMock
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from ghost_agent.tools.image_gen import tool_generate_image
    import os
    # ⚠ A directory or a dead symlink does NOT reach the read: both fail
    # `is_file()` and come back as the ValueError "not found" case. Only a
    # real file the process cannot open exercises this handler — the first
    # version of this test used those two and passed without the handler
    # existing at all (caught by the mutation battery).
    unreadable = tmp_path / "locked.png"
    unreadable.write_bytes(_PNG_1x1)
    os.chmod(unreadable, 0o000)
    if os.access(unreadable, os.R_OK):          # running as root: the premise is gone
        pytest.skip("cannot make a file unreadable as this user")
    llm = MagicMock()
    llm.image_gen_clients = [{"x": 1}]
    llm.generate_image = MagicMock()
    try:
        out = asyncio.run(tool_generate_image(prompt="x", llm_client=llm,
                                              sandbox_dir=tmp_path, reference_images=["locked.png"]))
    finally:
        os.chmod(unreadable, 0o600)             # so tmp_path cleanup can remove it
    assert out.startswith("ERROR") and "cannot read reference image" in out, out
    assert not llm.generate_image.called
    # And the two shapes that look similar but take the other path:
    (tmp_path / "adir.png").mkdir()
    (tmp_path / "dead.png").symlink_to(tmp_path / "nowhere.png")
    for name in ("adir.png", "dead.png"):
        out = asyncio.run(tool_generate_image(prompt="x", llm_client=llm,
                                              sandbox_dir=tmp_path, reference_images=[name]))
        assert out.startswith("ERROR") and "not found in the sandbox" in out, (name, out)


class TestIdentityNeedsAPhoto:
    """Live failure 2026-09-22 (§4JX): asked to put the Greek PM in space, the
    agent searched, downloaded a real photo of him into the sandbox, ran
    `vision_analysis describe_picture` on it — and then called image_generation
    with a TEXT prompt and no reference (`refs=0` at the node). The result was a
    generic dark-haired man in an astronaut suit.

    The cause was the advice, not the model: `reference_images` was described
    only as "EDIT MODE … change an EXISTING image", so "put this person in
    space" did not read as an edit. Both texts the model reads must say that a
    specific real person's likeness comes from PIXELS, and that looking at a
    photo is not the same as passing it."""

    def _tool(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from unittest.mock import MagicMock
        from ghost_agent.tools.registry import get_active_tool_definitions
        ctx = MagicMock()
        ctx.llm_client.image_gen_clients = ["http://gpu"]
        return next(t for t in get_active_tool_definitions(ctx)
                    if t.get("function", {}).get("name") == "image_generation")["function"]

    def test_the_schema_says_a_real_person_needs_a_photo(self):
        # ⚠ Assert the CLAIM, not a topic word. A first draft checked for
        # "specific real person", which survives replacing the steer with
        # "A specific real person is fine to name" — the mutation battery
        # caught that the pin could not tell the steer from its opposite.
        # §4MG: the photo is now FETCHED by the tool — the imperative is to
        # name the subject in `subjects`, not to download and pass it.
        desc = self._tool()["description"].lower()
        assert "list them in `subjects`" in desc            # the imperative
        assert "the tool itself finds a photo of each" in desc
        assert "do not download photos yourself" in desc
        assert "never from a name" in desc                  # why naming fails
        # the WHOLE consequence clause — review: "generic stranger" and
        # "vision_analysis" alone survived reversing the sentence
        assert ("a name in the prompt alone, or a face described in words (even from a "
                "`vision_analysis` caption), yields a generic stranger") in desc

    def test_the_reference_parameter_is_not_edit_only(self):
        # It was labelled "EDIT MODE." — the label itself is what made the
        # model skip it for a new scene.
        d = self._tool()["parameters"]["properties"]["reference_images"]["description"]
        assert not d.startswith("EDIT MODE")
        # §4MG: identity of findable subjects moved to `subjects`; this
        # parameter keeps editing AND a photo the user uploaded
        assert "editing" in d.lower() and "the user uploaded" in d.lower()
        # §4PA: findable subjects still go to `subjects`, but the two now COMBINE
        assert "use `subjects`" in d.lower() and "the two combine" in d.lower()
        assert "cannot be combined" not in d.lower()

    def test_the_system_prompt_says_it_too(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.core.prompts import SYSTEM_PROMPT
        block = SYSTEM_PROMPT[SYSTEM_PROMPT.index("- IMAGE GENERATION:"):][:1200]
        assert "reference_images" in block
        assert "HAS TO COME FROM A PHOTO" in block          # the imperative, not the topic
        # the whole consequence clause (review: the topic words survived a reversal)
        assert ("A name in the prompt alone, or a face described in words — even from a "
                "`vision_analysis` caption — produces a generic stranger.") in block

    def test_the_tool_still_accepts_a_downloaded_photo_by_name(self, tmp_path):
        # End of the chain the agent was supposed to complete: a file that
        # arrived via file_system download, passed straight through.
        from unittest.mock import MagicMock
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools.image_gen import tool_generate_image
        (tmp_path / "mitsotakis_blinken.jpg").write_bytes(b"\xff\xd8\xff" + b"0" * 64)
        cap = {}
        llm = MagicMock()
        llm.image_gen_clients = [{"x": 1}]

        async def gen(payload):
            cap.update(payload)
            return {"data": [{"b64_json": base64.b64encode(_png_bytes(768, 512)).decode()}], "seed": 3}

        llm.generate_image = gen
        out = asyncio.run(tool_generate_image(
            prompt="floating in space above Earth in an astronaut suit",
            llm_client=llm, sandbox_dir=tmp_path,
            reference_images=["mitsotakis_blinken.jpg"]))
        assert "SUCCESS" in out and len(cap["reference_images"]) == 1


def test_the_reference_cap_is_one_and_says_why(monkeypatch):
    """§4JW measured the second reference instead of assuming it: at 768x512
    two references OOM the DiT ("need 1604 MB / available 1467 MB", segment
    5/34) — and only AFTER 921 s of sampling. The cap is what stops a caller
    spending a quarter-hour of the node's only GPU on a guaranteed failure, so
    it must not drift upward on optimism."""
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from ghost_agent.tools import image_gen as tool
    mod = _load_server(monkeypatch)
    assert mod.MAX_REFERENCES == tool.MAX_REFERENCES == 1
    # One reference is SENT; more files than can be joined are refused BEFORE
    # the node is called at all.
    from unittest.mock import MagicMock
    import tempfile
    from pathlib import Path as _P
    d = _P(tempfile.mkdtemp())
    for n in ("a.png", "b.png", "c.png", "d.png"):
        (d / n).write_bytes(_PNG_1x1)
    llm = MagicMock()
    llm.image_gen_clients = [{"x": 1}]
    llm.generate_image = MagicMock()
    out = asyncio.run(tool.tool_generate_image(prompt="x", llm_client=llm, sandbox_dir=d,
                                               reference_images=["a.png", "b.png", "c.png", "d.png"]))
    assert out.startswith("ERROR") and not llm.generate_image.called


class TestEncodedFilenames:
    """Live §4JZ: `file_system download` derived the filename straight from the
    URL path, so a Wikimedia photo landed as
    `960px-Zoi_..._%28cropped%29.jpg` while the model — reading the page, the
    caption, its own earlier message — asked for `...(cropped).jpg`. The edit
    failed with "not found in the sandbox" and the agent had to guess the
    encoding. Both halves are fixed: downloads decode the name, and reference
    resolution accepts either spelling for files already on disk."""

    def _resolve(self, sandbox, name):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools.image_gen import _resolve_reference
        return _resolve_reference(name, sandbox)

    def test_a_decoded_request_finds_an_encoded_file(self, tmp_path):
        (tmp_path / "960px-Zoi_a_Sept_2015_%28cropped%29.jpg").write_bytes(_PNG_1x1)
        got = self._resolve(tmp_path, "960px-Zoi_a_Sept_2015_(cropped).jpg")
        assert got.name.endswith("%28cropped%29.jpg")

    def test_an_encoded_request_finds_a_decoded_file(self, tmp_path):
        (tmp_path / "960px-Zoi_a_Sept_2015_(cropped).jpg").write_bytes(_PNG_1x1)
        got = self._resolve(tmp_path, "960px-Zoi_a_Sept_2015_%28cropped%29.jpg")
        assert got.name.endswith("(cropped).jpg")

    def test_an_exact_name_still_wins(self, tmp_path):
        (tmp_path / "plain.png").write_bytes(_PNG_1x1)
        assert self._resolve(tmp_path, "plain.png").name == "plain.png"

    def test_a_missing_file_is_still_missing(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            self._resolve(tmp_path, "nope_%28x%29.png")

    def test_decoding_cannot_walk_out_of_the_sandbox(self, tmp_path):
        # %2F decodes to a separator; the containment check runs per candidate.
        outside = tmp_path.parent / "secret.png"
        outside.write_bytes(_PNG_1x1)
        for name in ("..%2Fsecret.png", "%2E%2E%2Fsecret.png"):
            with pytest.raises(ValueError):
                self._resolve(tmp_path, name)


class TestDownloadNamesAreReadable:
    """Behavioural: drive the REAL `file_system(operation="download")` auto-heal
    branch and capture the filename it hands the downloader. A first version of
    this grepped file_system.py for "unquote" — a source-text pin the ratchet
    hard-rejects, and rightly: it passes just as well if the call is in a
    comment."""

    def _derive(self, url, tmp_path):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from unittest.mock import patch
        import ghost_agent.tools.file_system as fs
        seen = {}

        async def fake_download(url, sandbox_dir, tor_proxy, filename=None, **_kw):   # §4UN-fetch: name_from_url
            seen["filename"] = filename
            return f"SUCCESS: Downloaded '{url}' to '{filename}'."

        with patch.object(fs, "tool_download_file", fake_download):
            asyncio.run(fs.tool_file_system(operation="download", sandbox_dir=tmp_path,
                                            url=url))
        return seen.get("filename")

    @pytest.mark.parametrize("url,expected", [
        ("https://u/a/960px-Zoi_%28cropped%29.jpg", "960px-Zoi_(cropped).jpg"),
        ("https://u/y/photo.jpg", "photo.jpg"),
        ("https://u/", "download.bin"),
    ])
    def test_names_come_back_readable(self, url, expected, tmp_path):
        assert self._derive(url, tmp_path) == expected

    @pytest.mark.parametrize("url", ["https://evil/%2F%2E%2E%2Fetc%2Fpasswd",
                                     "https://evil/..%2F..%2Fsecret.png"])
    def test_a_decoded_separator_cannot_escape(self, url, tmp_path):
        got = self._derive(url, tmp_path)
        assert "/" not in got and ".." not in got, got


class TestAnyFormatReferenceKeepsItsShape:
    """§4KA, found by review after the live run: the size probe was PNG-only,
    so a JPEG reference returned None, the node fell back to its 768x512
    default and `fit_reference` LANCZOS-squashed the photo into it. The live
    run downloaded a 960x1264 PORTRAIT and rendered 768x512 landscape — a 0.76
    aspect crushed to 1.50. JPEG is the COMMON case: the tool tells the model
    to download photos."""

    def _img(self, w, h, fmt):
        from io import BytesIO
        from PIL import Image
        b = BytesIO()
        Image.new("RGB", (w, h), (90, 120, 60)).save(b, format=fmt)
        return b.getvalue()

    @pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
    def test_every_supported_format_reports_its_size(self, monkeypatch, fmt):
        mod = _load_server(monkeypatch)
        assert mod.image_size(self._img(1200, 900, fmt)) == (1200, 900)

    @pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
    def test_a_portrait_reference_is_not_rendered_landscape(self, monkeypatch, fmt):
        mod = _load_server(monkeypatch)
        ref = self._img(960, 1264, fmt)                      # the live shape
        w, h = mod._resolve_size(mod.ImageRequest(prompt="x"), mod.image_size(ref))
        assert h > w, f"{fmt} portrait came back {w}x{h}"
        err = abs((w / h) - (960 / 1264)) / (960 / 1264)
        assert err <= mod.ASPECT_BAND, f"{fmt} aspect off by {err:.1%}"

    def test_the_endpoint_uses_the_format_agnostic_probe(self, monkeypatch, tmp_path):
        # The whole point: a JPEG reference through the real request path.
        mod = _load_server(monkeypatch)
        mod._ready, mod._load_error = True, None
        mp = tmp_path / "mmproj.gguf"; mp.write_bytes(b"x"); mod.MMPROJ_PATH = str(mp)
        mod.OUT_DIR = tmp_path
        seen = {}
        monkeypatch.setattr(mod, "_generate_png",
                            lambda p, w, h, s, **k: seen.update(w=w, h=h) or b"PNG")
        TestClient(mod.app).post(
            "/generate",
            json={"prompt": "put him in space",
                  "reference_images": [base64.b64encode(self._img(960, 1264, "JPEG")).decode()]},
            headers={"X-Ghost-Key": "sekrit"})
        assert seen["h"] > seen["w"], f"JPEG portrait rendered {seen['w']}x{seen['h']}"

    def test_an_unreadable_reference_still_falls_back_cleanly(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert mod.image_size(b"\xff\xd8\xffnot-an-image") is None
        # …and the caller then uses the default rather than raising
        assert mod._resolve_size(mod.ImageRequest(prompt="x"), None) == (1152, 768)


class TestNodeInputHardening:
    """Adversarial-review findings, each verified against the running code
    before the fix: a negative seed was reported back although sd-cli treats it
    as 'randomise'; a 400-digit width raised OverflowError out of an unwrapped
    call; the aspect metric saturated so a 100000x1 request came back PORTRAIT;
    NaN guidance reached the CLI."""

    def test_a_negative_seed_becomes_a_concrete_one(self, monkeypatch):
        mod = _load_server(monkeypatch)
        got = {mod.resolve_seed(-1) for _ in range(20)}
        assert -1 not in got and all(0 <= g <= 2**31 - 1 for g in got)
        assert len(got) > 15, "a negative seed must randomise, not pin a constant"

    def test_an_out_of_range_seed_is_folded_not_crashed(self, monkeypatch):
        mod = _load_server(monkeypatch)
        assert 0 <= mod.resolve_seed(2**64) <= 2**31 - 1
        assert mod.resolve_seed(7) == 7          # ordinary seeds untouched

    @pytest.mark.parametrize("w,h", [(10**400, 1), (1, 10**400), (10**400, 10**400)])
    def test_an_absurd_dimension_clamps_instead_of_raising(self, monkeypatch, w, h):
        mod = _load_server(monkeypatch)
        got = mod._resolve_size(mod.ImageRequest(prompt="x", width=w, height=h))
        assert got in mod.LEGAL_SIZES

    def test_an_extreme_landscape_request_stays_landscape(self, monkeypatch):
        # The saturating metric returned 288x352 — portrait — for 100000x1.
        mod = _load_server(monkeypatch)
        w, h = mod._resolve_size(mod.ImageRequest(prompt="x", width=100000, height=1))
        assert w > h, f"got {w}x{h}"
        w2, h2 = mod._resolve_size(mod.ImageRequest(prompt="x", width=1, height=100000))
        assert h2 > w2, f"got {w2}x{h2}"          # the direction that always worked

    def test_the_good_cases_survive_the_new_metric(self, monkeypatch):
        mod = _load_server(monkeypatch)
        # §4VJ budget: 1152x640 is 1.25% off 16:9 (inside the band) at 737k px
        W, H = mod._resolve_size(mod.ImageRequest(prompt="x", width=1920, height=1080))
        assert (W, H) == (1152, 640)
        assert abs((W / H) / (1920 / 1080) - 1) <= mod.ASPECT_BAND
        assert mod._resolve_size(mod.ImageRequest(prompt="x", width=1024, height=1024)) == (928, 928)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -5.0, 1e9])
    def test_guidance_is_bounded(self, monkeypatch, bad):
        mod = _load_server(monkeypatch)
        g = mod.resolve_guidance(bad, False)
        assert mod.MIN_GUIDANCE <= g <= mod.MAX_GUIDANCE and g == g

    def test_an_oversized_body_is_refused_without_a_key(self, monkeypatch):
        """Auth cannot defend this: the body is parsed before the handler runs,
        so the cap has to sit in front of parsing."""
        import json as _json
        mod = _load_server(monkeypatch)
        c = TestClient(mod.app)
        # §4PB: the key is checked before ANY byte of the body — an
        # unauthenticated caller gets 401 even when oversized; the 413 is
        # for a keyed caller
        r = c.post("/generate", content=_json.dumps({"prompt": "A" * (mod.MAX_BODY_BYTES + 1024)}),
                   headers={"Content-Type": "application/json"})
        assert r.status_code == 401
        r = c.post("/generate", content=_json.dumps({"prompt": "A" * (mod.MAX_BODY_BYTES + 1024)}),
                   headers={"Content-Type": "application/json", mod.API_KEY_NAME: mod.API_KEY})
        assert r.status_code == 413
        # …and an ordinary unauthenticated request is still a 401, not a 413
        assert c.post("/generate", json={"prompt": "a cat"}).status_code == 401

    def test_the_rgba_wrap_is_not_defeated_by_the_words_appearing(self, monkeypatch):
        mod = _load_server(monkeypatch)
        p = "a transparent rgba colour swatch"
        assert mod.wrap_transparent(p).startswith(mod.RGBA_PROMPT_PREFIX)
        assert mod.wrap_transparent(mod.wrap_transparent(p)) == mod.wrap_transparent(p)


def test_an_oversized_sandbox_reference_is_refused_before_it_is_read(tmp_path):
    """The reference read sits OUTSIDE the tool's try/except, so a MemoryError
    on a huge file escaped the tool entirely — and the node rejects anything
    over its cap anyway, after the bytes have crossed the LAN. Refuse first."""
    from unittest.mock import MagicMock
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from ghost_agent.tools import image_gen as tool
    big = tmp_path / "huge.png"
    big.write_bytes(_PNG_1x1 + b"\0" * (tool.MAX_REFERENCE_BYTES + 1 - len(_PNG_1x1)))
    llm = MagicMock()
    llm.image_gen_clients = [{"x": 1}]
    llm.generate_image = MagicMock()
    out = asyncio.run(tool.tool_generate_image(prompt="x", llm_client=llm,
                                               sandbox_dir=tmp_path,
                                               reference_images=["huge.png"]))
    assert out.startswith("ERROR") and "MB" in out, out
    assert not llm.generate_image.called, "the node was called with an oversized reference"


class TestNodeHousekeeping:
    def test_an_overlong_prompt_is_a_400_not_an_E2BIG(self, monkeypatch):
        """A prompt is an argv entry (Linux caps one at 128 KiB → Popen fails
        with E2BIG, a 500) and a parser input (the A1111 attention parser is
        quadratic in bracket depth, burning CPU on the GPU thread while the
        lock is held)."""
        mod = _load_server(monkeypatch)
        mod._ready, mod._load_error = True, None
        called = []
        monkeypatch.setattr(mod, "_generate_png", lambda *a, **k: called.append(1) or b"x")
        r = TestClient(mod.app).post("/generate", json={"prompt": "A" * (mod.MAX_PROMPT_CHARS + 1)},
                                     headers={"X-Ghost-Key": "sekrit"})
        assert r.status_code == 400 and not called

    def test_a_normal_long_prompt_still_works(self, monkeypatch):
        mod = _load_server(monkeypatch)
        mod._ready, mod._load_error = True, None
        monkeypatch.setattr(mod, "_generate_png", lambda *a, **k: b"x")
        r = TestClient(mod.app).post("/generate", json={"prompt": "a cat. " * 200},
                                     headers={"X-Ghost-Key": "sekrit"})
        assert r.status_code == 200

    def test_startup_sweeps_files_a_crash_left_behind(self, monkeypatch, tmp_path):
        """`_generate_png`'s finally only runs on a clean exit; a SIGKILL or an
        OOM kill mid-render leaked its temp files for ever."""
        mod = _load_server(monkeypatch)
        mod.OUT_DIR = tmp_path
        (tmp_path / "gen_abandoned.png").write_bytes(b"x")
        (tmp_path / "ref_abandoned_0.png").write_bytes(b"x")
        keep = tmp_path / "something_else.txt"
        keep.write_bytes(b"x")
        assert mod._sweep_out_dir() == 2
        assert keep.exists(), "the sweep must only take its own leftovers"
        assert not list(tmp_path.glob("gen_*.png")) and not list(tmp_path.glob("ref_*.png"))

    def test_the_sweep_runs_before_the_preflight(self):
        import ast
        src = SERVER_PATH.read_text()
        fn = next(n for n in ast.walk(ast.parse(src))
                  if isinstance(n, ast.AsyncFunctionDef) and n.name == "lifespan")
        calls = [n.func.id for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        assert "_sweep_out_dir" in calls


class TestTheReportedSizeIsTheRenderedSize:
    """Review finding: "Rendered at WxH" echoed the REQUEST on every path but
    one, although the response carries the node's authoritative width/height
    and the PNG is in hand. Any disagreement — the node choosing a different
    legal size, an edit deriving it from the reference — was told to the user
    as fact."""

    def _run(self, tmp_path, node_reply, **kw):
        from unittest.mock import MagicMock
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools.image_gen import tool_generate_image
        llm = MagicMock()
        llm.image_gen_clients = [{"x": 1}]

        async def gen(payload):
            return node_reply

        llm.generate_image = gen
        return asyncio.run(tool_generate_image(prompt="a cat", llm_client=llm,
                                               sandbox_dir=tmp_path, **kw))

    def test_the_nodes_size_wins_over_the_request(self, tmp_path):
        # asked 1920x1080; the node rendered 736x416 and says so
        out = self._run(tmp_path,
                        {"data": [{"b64_json": base64.b64encode(_png_bytes(736, 416)).decode()}],
                         "width": 736, "height": 416, "seed": 1},
                        width=1920, height=1080)
        assert "Rendered at 736x416" in out
        assert "1920x1080" in out and "sets only the shape" in out   # and says what was asked (§4VJ wording)

    def test_it_falls_back_to_reading_the_png(self, tmp_path):
        # an older node that reports no dimensions
        out = self._run(tmp_path,
                        {"data": [{"b64_json": base64.b64encode(_png_bytes(608, 608)).decode()}],
                         "seed": 1},
                        width=1024, height=1024)
        assert "Rendered at 608x608" in out

    def test_no_size_disagreement_means_no_noise(self, tmp_path):
        out = self._run(tmp_path,
                        {"data": [{"b64_json": base64.b64encode(_png_bytes(768, 512)).decode()}],
                         "width": 768, "height": 512, "seed": 1},
                        width=768, height=512)
        assert "Rendered at 768x512" in out and "you asked for" not in out

    def test_a_malformed_png_is_not_reported_as_0x0(self, tmp_path):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from ghost_agent.tools.image_gen import _png_size
        broken = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + (0).to_bytes(4, "big") \
            + (0).to_bytes(4, "big") + b"\x08\x06\x00\x00\x00" + b"\x00" * 8
        assert _png_size(broken) is None
        out = self._run(tmp_path, {"data": [{"b64_json": base64.b64encode(broken).decode()}],
                                   "seed": 1})
        assert "0x0" not in out
