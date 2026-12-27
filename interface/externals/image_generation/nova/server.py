"""
Image node on nova: Qwen-Image-2.1 Turbo with the Heretic or the Sakura text encoder, by the folder
in IMAGE_NODE_MODEL (4-bit, mflux / MLX),
behind the SAME HTTP contract as the image node on ghost (ImgGen/server.py there: Qwen-Image 2.1
Turbo through sd-cli). With IMAGE_NODE_FAMILY=klein-9b the same server serves FLUX.2 klein 9B
(4 steps) with an optional LoRA instead; what differs for it is marked "klein" below and in the
README under "klein 9B".

  POST /v1/images/generations  (alias /generate)   key in X-Ghost-Key
  GET  /health   GET /ready   GET /props            open

Same request fields, same response fields, same status codes and the same texts the agent's
client reads ("GPU busy", "do not retry", 503 while warming up). What differs is listed in the
README under "Differences from ghost".

How it runs here
  * ONE model (mflux's QwenImage21Edit) makes new pictures and edits. (The klein family has two
    classes, one for each; the rest of this list holds for it with its own figures, see README.)
  * NOTHING of the model stays loaded between requests. The machine has 16 GB and other services;
    the text encoder (4.9 GB), the transformer (4.0 GB) and the float32 VAE decode (about 6 GiB
    for a few seconds) do not fit together. Each request therefore runs what mflux's `--low-ram`
    runs, which is what was measured (7.9 GiB peak for a new picture, 8.8 GiB for an edit):
    the model object is built with lazy weights, the text encoder reads the prompt and the
    reference pictures and is dropped before the steps (callbacks/instances/memory_saver.py),
    the transformer is read during the first step and dropped BEFORE the decode, and the object
    is discarded after the picture. Reading the weights again costs a few seconds (they stay in
    the file cache when memory allows); the steps are 17-22 s each and dominate.
  * Every MLX call runs on ONE worker thread: one render at a time, and MLX streams belong to
    the thread that made them.
  * A render cannot be killed from outside (it is a thread, not a process as on ghost), so a
    disconnect, the time limit and the memory guard are checked between stages and steps.
  * Memory guard: swap is read during a render. Growth past SWAP_ABORT_MB stops the render
    with 507; growth past SWAP_EXIT_MB ends the process (launchd starts it again), because a
    single step cannot be interrupted and the other services on this machine come first.
"""

import asyncio
import base64
import ctypes
import gc
import hmac
import json
import math
import os
import re as _re
import secrets
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Tunables. Measured on nova (base M4 Mac mini, 16 GB) at 1152x768, 8 steps.
# ---------------------------------------------------------------------------
# Which model family this node serves. "qwen" = Qwen-Image-2.1 Turbo (the figures in this file
# without another label are its figures). "klein-9b" = FLUX.2 klein 9B, with an optional LoRA
# (IMAGE_NODE_LORA) that is applied when the model is built and never merged into the weights.
# An unknown value stops the start: a node must not serve another model than the one asked for.
FAMILY = (os.environ.get("IMAGE_NODE_FAMILY") or "").strip().lower() or "qwen"
if FAMILY not in ("qwen", "klein-9b"):
    raise SystemExit(f"IMAGE_NODE_FAMILY={FAMILY!r} is not one of: qwen, klein-9b")
KLEIN = FAMILY == "klein-9b"
MODEL_DIR = Path(os.environ.get("IMAGE_NODE_MODEL", str(Path.home() / (
    "Data/AI/Models/flux2-klein-9b-q4" if KLEIN else "Data/AI/Models/qwen-image-2.1-turbo-heretic-q4"))))
# klein only. The file is read at every render (the weights are lazy), scale 1.0 = as trained.
LORA_PATH = (os.environ.get("IMAGE_NODE_LORA") or "").strip() if KLEIN else ""
if LORA_PATH:
    LORA_PATH = str(Path(LORA_PATH).expanduser())
LORA_SCALE = max(0.0, min(2.0, _env_float("IMAGE_NODE_LORA_SCALE", 1.0)))
OUT_DIR = Path(os.environ.get("IMAGE_NODE_TMP", str(ROOT / "tmp")))
HOST = os.environ.get("IMAGE_NODE_HOST", "0.0.0.0")          # as ghost binds
PORT = int(os.environ.get("IMAGE_NODE_PORT", "8000") or 8000)

# Same envelope as ghost, on purpose: the agent's tool tells the model "every picture uses the
# node's full 1152x768 pixel budget" and plans joined strips at that size. A requested size is
# a SHAPE; every render uses the whole budget.
DEFAULT_WIDTH = 1152
DEFAULT_HEIGHT = 768
MIN_DIM = 256
MAX_DIM = 1152
MAX_PIXELS = 1152 * 768
SIZE_STEP = 32                # ghost's grid, and what this model needs (multiples of 32)
ASPECT_BAND = 0.02

# The Turbo checkpoint is distilled to 8 steps on fixed sigma nodes (model_index.json). mflux
# samples the same curve at evenly spaced points for another count. Measured: 6 is clean and a
# little softer, 4 leaves a grid pattern. IMAGE_NODE_STEPS sets the default without a code change.
# klein 9B is distilled to 4 steps (measured: 25 s a step for a new picture); 8 was no better on
# klein 4B, so 4 is its default and 8 its ceiling.
MIN_STEPS = 4
MAX_STEPS = 8                 # a caller may ask up to this; GEN_TIMEOUT_S covers it
DEFAULT_STEPS = int(max(MIN_STEPS, min(MAX_STEPS, _env_float("IMAGE_NODE_STEPS", 4 if KLEIN else 8))))
GUIDANCE = 1.0                # distilled: guidance stays 1.0, whatever is asked (ghost clamps to 1 too)

# klein 9B at its 4 steps: new image 107 s, 1 reference 225 s (2.7x under the limit); at the
# 8 steps a caller may ask, an edit is about 445 s (54 s a step), still inside it.
# Measured here (8 steps, 1152x768): new image ~155 s, 1 reference ~200 s. 600 s is 3x the
# slowest measured and leaves room for a second reference.
GEN_TIMEOUT_S = _env_float("IMAGE_NODE_GEN_TIMEOUT_S", 600.0)
CLIENT_TIMEOUT_S = 1560.0     # the agent's read timeout for this pool (core/llm.py IMAGE_NODE_TIMEOUT_S)
RESPONSE_MARGIN_S = 30.0
# ghost's value, which is also the agent's own wait for the node's one permit
# (IMAGE_NODE_SLOT_WAIT_S). Must hold: BUSY_WAIT + GEN_TIMEOUT + margin <= CLIENT_TIMEOUT.
BUSY_WAIT_TIMEOUT = _env_float(
    "IMAGE_NODE_BUSY_WAIT_S", min(780.0, max(60.0, CLIENT_TIMEOUT_S - GEN_TIMEOUT_S - RESPONSE_MARGIN_S)))

# References: what was measured to fit and to look right (see the README). More is refused, not
# tried. ONE reference is an edit: it is fitted to the render size and read at full size.
# SEVERAL references are photos of the things to draw (the agent sends one per subject): each
# keeps its own shape and is read at MULTI_REF_RES x MULTI_REF_RES pixels of area, so three of
# them cost fewer tokens than the one full-size reference of an edit. Two FULL-size references
# were measured at 10.9 GiB and do not fit.
MAX_REFERENCES = int(max(1, min(3, _env_float("IMAGE_NODE_MAX_REFERENCES", 3))))
# floor 384: at 256 a reference can round below the vision processor smallest area (65536 px)
MULTI_REF_RES = int(max(384, min(768, _env_float("IMAGE_NODE_MULTI_REF_RES", 512))) // 32 * 32)
MAX_REFERENCE_BYTES = 12 * 1024 * 1024
MAX_PROMPT_CHARS = 8000
# One reference is 12 MB raw, ~16 MB in base64; with the prompt it fits in 23.5 MB (ghost: 24 MB).
MAX_BODY_BYTES = int(MAX_REFERENCES * 16.5 * 1024 * 1024) + 7 * 1024 * 1024

MLX_CACHE_LIMIT_GB = _env_float("IMAGE_NODE_MLX_CACHE_GB", 1.0)   # what --low-ram sets; the figures were measured with it
BASE_MODEL = "qwen-image-2.1-turbo"


def _qwen_label(folder: str) -> str:
    """What /health calls the Qwen model: the text encoder is named from the folder that is served
    (IMAGE_NODE_MODEL), since the encoder is the only part that differs between the folders. A folder
    that names neither encoder is shown by its own name instead of a guess."""
    name = folder.lower()
    for word, encoder in (("sakura", "Sakura"), ("heretic", "Heretic")):
        if word in name:
            return f"Qwen-Image-2.1 Turbo {encoder}"
    return f"Qwen-Image-2.1 Turbo ({folder})"


MODEL_LABEL = ("FLUX.2 klein 9B" + (" + LoRA" if LORA_PATH else "")) if KLEIN else _qwen_label(MODEL_DIR.name)
# klein: the reference pictures are VAE-encoded in tiles of this many pixels (0 = untiled).
# Untiled, one 1152x768 reference cost ~4.3 GiB for a second on klein 4B, the peak of every edit.
VAE_ENCODE_TILE = int(_env_float("IMAGE_NODE_VAE_ENCODE_TILE", 512))
# The model's own wording for a picture with a transparent background (Qwen-Image-2.1 model card).
TRANSPARENT_PREFIX = "This is an RGBA image with transparency. "
TRANSPARENT_SUFFIX = " The image has alpha channel and the background is transparent."
ALPHA_SEE_THROUGH = 128       # an alpha value below this counts as see-through
ALPHA_MIN_SHARE = 0.01        # at least this share of see-through pixels makes the PNG RGBA
SWAP_ABORT_MB = _env_float("IMAGE_NODE_SWAP_ABORT_MB", 700.0)     # stop the render, answer 507
SWAP_EXIT_MB = _env_float("IMAGE_NODE_SWAP_EXIT_MB", 1400.0)      # end the process
# Idle restart. The idle footprint of this process rises by about 0.08 GiB with every render
# (both families, cause not found) and only a new process gives it back. When the node has been
# quiet for IDLE_RESTART_QUIET_S and holds more than IDLE_RESTART_GIB, it ends itself and launchd
# starts it again (about a minute with the start-up renders). 0 turns it off. The quiet time is
# there because a request that arrives during the restart gets 503 "warming up" and the agent's
# client waits 45 s in all before it gives up: requests come in runs, so a restart waits for a gap.
IDLE_RESTART_GIB = max(0.0, _env_float("IMAGE_NODE_IDLE_RESTART_GIB", 3.0))
IDLE_RESTART_QUIET_S = max(30.0, _env_float("IMAGE_NODE_IDLE_RESTART_QUIET_S", 600.0))
IDLE_RESTART_CHECK_S = 30.0
PREFLIGHT_SIZE = 256
LOAD_RETRIES = 5
LOAD_RETRY_DELAY_S = 20.0
NOT_RETRYABLE_NOTE = "deterministic failure — do not retry the same request"

# --- auth: ghost's mechanism, unchanged -----------------------------------------------------
API_KEY_NAME = "X-Ghost-Key"
KEY_FILE = Path.home() / "Data" / "AI" / ".ghost_api_key"


def _load_api_key():
    """GHOST_API_KEY env wins (explicit '' = auth knowingly off); else the fleet key file; else
    None and the server refuses to start. An empty key file is a mistake, so it is None too."""
    v = os.environ.get("GHOST_API_KEY")
    if v is not None:
        return v.strip()
    try:
        return KEY_FILE.read_text().strip() or None
    except OSError:
        return None


API_KEY = _load_api_key()
if API_KEY is None:
    raise SystemExit(
        f"REFUSING TO START: no API key. This server binds {HOST}; put the fleet key in {KEY_FILE} "
        f"(or set GHOST_API_KEY), or GHOST_API_KEY='' to knowingly disable auth on a trusted network.")
if API_KEY == "":
    print(f"SECURITY WARNING: auth explicitly DISABLED (GHOST_API_KEY='') on a {HOST} bind.", flush=True)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _public(msg) -> str:
    """An error text a caller may see: server paths reduced to their last part."""
    s = str(msg)
    for p in (str(OUT_DIR.resolve()), str(OUT_DIR), str(MODEL_DIR), LORA_PATH, str(ROOT)):
        if p and p in s:
            s = s.replace(p, Path(p).name)
    return s.replace(str(Path.home()), "~")


# --- memory probes ---------------------------------------------------------------------------
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


class _XswUsage(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64), ("used", ctypes.c_uint64),
                ("pagesize", ctypes.c_uint32), ("encrypted", ctypes.c_bool)]


def footprint_gib() -> float:
    """phys_footprint of this process (what Activity Monitor calls Memory), in GiB."""
    buf = (ctypes.c_uint64 * 64)()
    if _libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(buf)) != 0:
        return 0.0
    return buf[9] / 2**30      # rusage_info_v0: uuid[16], then u64s; index 9 = ri_phys_footprint


def swap_used_mb() -> float:
    x = _XswUsage()
    size = ctypes.c_size_t(ctypes.sizeof(x))
    if _libc.sysctlbyname(b"vm.swapusage", ctypes.byref(x), ctypes.byref(size), None, 0) != 0:
        return 0.0
    return x.used / 2**20


class _Watch(threading.Thread):
    """Samples footprint (4/s) and swap (1/s). During a render it keeps the peak and sets
    `over` when swap grew past SWAP_ABORT_MB; past SWAP_EXIT_MB it ends the process."""

    def __init__(self):
        super().__init__(daemon=True, name="memwatch")
        self.active = False
        self.peak = 0.0
        self.swap0 = 0.0
        self.swap_max = 0.0
        self.over = ""

    def begin(self):
        self.peak = footprint_gib()
        self.swap0 = self.swap_max = swap_used_mb()
        self.over = ""
        self.active = True

    def end(self) -> dict:
        self.active = False
        sw = swap_used_mb()
        self.swap_max = max(self.swap_max, sw)
        return {"peak_footprint_gib": round(max(self.peak, footprint_gib()), 2),
                "swap_before_mb": round(self.swap0), "swap_after_mb": round(sw),
                "swap_max_mb": round(self.swap_max)}

    def run(self):
        n = 0
        while True:
            time.sleep(0.25)
            if not self.active:
                continue
            self.peak = max(self.peak, footprint_gib())
            n += 1
            if n % 4:
                continue
            sw = swap_used_mb()
            self.swap_max = max(self.swap_max, sw)
            grew = sw - self.swap0
            if grew > SWAP_EXIT_MB:
                _log(f"MEMORY GUARD: swap grew {self.swap0:.0f} -> {sw:.0f} MB during one render "
                     f"(limit {SWAP_EXIT_MB:.0f}) — ending the process")
                sys.stdout.flush()
                os._exit(3)
            if grew > SWAP_ABORT_MB and not self.over:
                self.over = f"swap grew {self.swap0:.0f} -> {sw:.0f} MB (limit {SWAP_ABORT_MB:.0f} MB)"
                _log(f"MEMORY GUARD: {self.over} — the render stops at its next step")


_watch = _Watch()


# --- failures ----------------------------------------------------------------------------------
class RenderCancelled(RuntimeError):
    """The client disconnected. -> 499"""


class RenderTimeout(RuntimeError):
    """The render passed GEN_TIMEOUT_S. -> 504"""


class RenderOOM(RuntimeError):
    """The memory guard stopped the render, or MLX could not allocate. -> 507"""


class RenderLoadError(RuntimeError):
    """A model file could not be loaded. -> 500, and the node turns not ready."""


class ReferenceUnusable(ValueError):
    """A reference could not be decoded or fitted on the worker thread. -> 400"""


_OOM_RE = _re.compile(r"out of memory|failed to allocate|insufficient memory|malloc|"
                      r"\[metal::malloc\]|unable to allocate", _re.I)

_RENDER = {"cancelled": False, "reason": "", "t0": 0.0}
_RENDER_LOCK = threading.Lock()


def cancel_current_render(reason: str = "client disconnected") -> None:
    with _RENDER_LOCK:
        _RENDER["cancelled"] = True
        _RENDER["reason"] = reason


def _arm_render() -> None:
    with _RENDER_LOCK:
        _RENDER["cancelled"] = False
        _RENDER["reason"] = ""
        _RENDER["t0"] = time.monotonic()


def _checkpoint(where: str) -> None:
    """Between stages and steps, on the worker thread: the only places a render can stop."""
    with _RENDER_LOCK:
        cancelled, reason, t0 = _RENDER["cancelled"], _RENDER["reason"], _RENDER["t0"]
    if cancelled:
        raise RenderCancelled(f"render cancelled {where}: {reason or 'client disconnected'}")
    if _watch.over:
        raise RenderOOM(_watch.over)
    if t0 and time.monotonic() - t0 > GEN_TIMEOUT_S:
        raise RenderTimeout(f"render passed {GEN_TIMEOUT_S:.0f}s {where} (the node's hard limit)")


_STAGES: list = []


def _stage(name: str) -> None:
    """Worker thread: what the stage that just ended cost — seconds since the previous mark,
    footprint now, MLX's own peak inside the stage and its buffer cache now. One log line a render."""
    import mlx.core as mx
    now = time.monotonic()
    prev = _STAGES[-1][1] if _STAGES else _RENDER["t0"] or now
    _STAGES.append((name, now, now - prev, footprint_gib(), mx.get_peak_memory() / 2**30,
                    mx.get_cache_memory() / 2**30))
    mx.reset_peak_memory()


def _stages_line() -> str:
    return " | ".join(f"{n} {dt:.1f}s fp={fp:.2f} mlxpeak={pk:.2f} cache={c:.2f}" for n, _t, dt, fp, pk, c in _STAGES)


class _StepGuard:
    """Registered with mflux's callbacks: runs `_checkpoint` before, between and after steps."""

    def call_before_loop(self, **_k):
        _stage("refs")
        _checkpoint("before the steps")

    def call_in_loop(self, t=None, **_k):
        # mflux calls this BEFORE it evaluates the step it has just built: at t=0 nothing has
        # been computed yet, at t=n the work that just ended is step n
        n = int(t) if isinstance(t, int) else -1
        _stage("loop-start" if n == 0 else f"step{n}")
        _checkpoint("before step 1" if n == 0 else f"after step {n}")

    def call_after_loop(self, **_k):
        import mlx.core as mx
        gc.collect()
        mx.clear_cache()
        _stage("last-step")
        _checkpoint("before the decode")


# --- the model ---------------------------------------------------------------------------------
class Engine:
    """Everything that touches MLX. Call ONLY from the worker thread."""

    def __init__(self):
        self.loaded = False
        self.timing = {}
        self.last_alpha = None

    def load(self) -> None:
        """Checks the files and imports mflux. No weight is read here: see `render`."""
        if self.loaded:
            return
        os.environ.setdefault("HF_HOME", str(ROOT / "hf-home"))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")          # no network, ever
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("MFLUX_CACHE_DIR", str(ROOT / "mflux-cache"))
        if KLEIN:
            for part in ("transformer", "vae", "text_encoder", "tokenizer"):
                if not (MODEL_DIR / part).is_dir():
                    raise FileNotFoundError(f"missing model part: {part}")
            if LORA_PATH and not Path(LORA_PATH).is_file():
                raise FileNotFoundError("missing LoRA file (IMAGE_NODE_LORA)")
        else:
            for part in ("transformer", "vae", "text_encoder", "processor"):
                if not (MODEL_DIR / part / ("config.json" if part != "processor" else "tokenizer.json")).is_file():
                    raise FileNotFoundError(f"missing model part: {part}")
        t = time.monotonic()
        import mlx.core as mx
        from mflux.callbacks.instances.memory_saver import MemorySaver
        self.mx = mx
        self._MemorySaver = MemorySaver
        if KLEIN:
            from mflux.models.common.config.model_config import ModelConfig
            from mflux.models.common.vae.tiling_config import TilingConfig
            from mflux.models.flux2.variants import Flux2Klein, Flux2KleinEdit
            self._Model, self._EditModel = Flux2Klein, Flux2KleinEdit
            self._config = ModelConfig.flux2_klein_9b()
            # decode tiles None: this VAE decodes in strips on its own; were mflux ever to send
            # it through the tiled decoder, the tiles would show as colour offsets
            self._tiling = (TilingConfig(vae_decode_tiles_per_dim=None,
                                         vae_encode_tiled=True, vae_encode_tile_size=VAE_ENCODE_TILE,
                                         vae_encode_tile_overlap=min(64, VAE_ENCODE_TILE // 4))
                            if VAE_ENCODE_TILE > 0 else None)
            self._patch_reference_encode(ModelConfig.precision)
        else:
            from mflux.models.common.resolution.config_resolution import ConfigResolution
            from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit
            self._Model = self._EditModel = QwenImage21Edit
            self._config = ConfigResolution.resolve_restricted(
                str(MODEL_DIR), "qwen-image-2.1", model_path=str(MODEL_DIR),
                extra_keys=(BASE_MODEL,), base_model=BASE_MODEL)
        mx.set_cache_limit(int(MLX_CACHE_LIMIT_GB * 1000**3))
        self.loaded = True
        _log(f"mflux imported in {time.monotonic() - t:.1f}s (nothing of the model stays loaded; "
             f"footprint {footprint_gib():.2f} GiB)")

    def _patch_reference_encode(self, precision) -> None:
        """klein: the tiled encoder assembles its tiles in numpy and returns FLOAT32 latents;
        joined to the picture's own latents they made every step run in float32 (measured on
        klein 4B: 24 s a step instead of 20, and 1.25 GiB more). Cast them back to the model's
        precision, evaluated here so that the encode is finished (and its memory returned)
        before the first step. A patch on mflux's class, applied once."""
        from mflux.models.flux2.variants.edit import flux2_klein_edit_helpers as helpers_mod
        H = helpers_mod._Flux2KleinEditHelpers
        if getattr(H, "_image_node_patched", False):
            return
        orig = H.prepare_reference_image_conditioning
        mx = self.mx

        def prepare(*a, **k):
            _checkpoint("before the references")
            latents, ids = orig(*a, **k)
            if latents is not None:
                if latents.dtype != precision:
                    latents = latents.astype(precision)
                mx.eval(latents, ids)
                gc.collect()
                mx.clear_cache()
            return latents, ids

        H.prepare_reference_image_conditioning = staticmethod(prepare)
        H._image_node_patched = True

    def _build(self, editing: bool = False):
        """A model object with LAZY weights (each is read when a forward pass first needs it),
        mflux's memory saver (text encoder dropped before the steps, transformer dropped before
        the decode, tiled reference encode, buffer-cache limit) and the step guard.
        klein has one class for new pictures and one for pictures with references; its LoRA is
        applied to the layers at build time (`bake_lora=False`: the weights are never merged)."""
        try:
            if KLEIN:
                extra = (dict(lora_paths=[LORA_PATH], lora_scales=[LORA_SCALE], bake_lora=False)
                         if LORA_PATH else {})
                model = (self._EditModel if editing else self._Model)(
                    quantize=None, model_path=str(MODEL_DIR), model_config=self._config, **extra)
            else:
                model = self._Model(quantize=None, model_path=str(MODEL_DIR), model_config=self._config)
        except Exception as e:  # noqa: BLE001
            raise RenderLoadError(f"model could not be loaded: {type(e).__name__}: {e}") from e
        saver = self._MemorySaver(model=model, keep_transformer=False,
                                  cache_limit_bytes=int(MLX_CACHE_LIMIT_GB * 1000**3), num_seeds=1)
        if KLEIN and self._tiling is not None and getattr(model, "tiling_config", None) is None:
            # mflux does not tile this VAE on its own; the decode ignores this setting
            model.tiling_config = self._tiling
        model.callbacks.register(saver)          # first: it frees, then the guard measures
        model.callbacks.register(_StepGuard())
        name = "_encode_prompt_pair" if KLEIN else "_encode_prompt"
        orig = getattr(model, name)

        def encode(*a, **k):
            _checkpoint("before the prompt")
            t = time.monotonic()
            out = orig(*a, **k)
            self.mx.eval(*[x for x in out if isinstance(x, self.mx.array)])
            self.timing["prompt"] = self.timing.get("prompt", 0.0) + time.monotonic() - t
            _stage("prompt")
            if KLEIN:
                # one stage earlier than the memory saver: the references are VAE-encoded
                # without the text encoder in memory
                model.text_encoder = None
                gc.collect()
                self.mx.clear_cache()
                _stage("dropped")
            _checkpoint("after the prompt")
            return out

        setattr(model, name, encode)
        return model

    def render(self, prompt: str, width: int, height: int, steps: int, seed: int,
               ref_paths: "list[str] | None" = None, transparent: bool = False) -> bytes:
        self.timing = {}
        self.last_alpha = None
        del _STAGES[:]
        self.mx.reset_peak_memory()
        t = time.monotonic()
        model = None
        data = b""
        try:
            model = self._build(editing=bool(ref_paths))
            self.timing["build"] = time.monotonic() - t
            _stage("build")
            if KLEIN:
                transparent = False        # this model has no alpha output: the PNG is opaque
            if transparent:
                prompt = TRANSPARENT_PREFIX + prompt.rstrip() + ("" if prompt.rstrip().endswith((".", "!", "?")) else ".") \
                    + TRANSPARENT_SUFFIX
            kw = dict(seed=seed, prompt=prompt, num_inference_steps=steps, width=width, height=height,
                      guidance=GUIDANCE)
            if ref_paths:
                kw["image_paths"] = list(ref_paths)
                # klein reads each reference at the size of its file: `_generate_png` has
                # already scaled several references down to MULTI_REF_RES
                if len(ref_paths) > 1 and not KLEIN:
                    # mflux scales EVERY reference to this area (default 1024: a full picture each)
                    kw["output_resolution"] = MULTI_REF_RES
            img = model.generate_image(**kw)
            _stage("decode")
            pil = img.image
            del img
            see_through = 0.0
            if pil.mode == "RGBA":
                hist = pil.getchannel("A").histogram()
                see_through = sum(hist[:ALPHA_SEE_THROUGH]) / float(max(1, pil.width * pil.height))
            self.last_alpha = round(see_through, 4)
            # ghost's contract: a PNG; RGBA only when the background really is see-through
            if not (transparent and see_through >= ALPHA_MIN_SHARE):
                pil = pil.convert("RGB")
            buf = BytesIO()
            pil.save(buf, format="PNG")
            data = buf.getvalue()
            del pil
        except (RenderCancelled, RenderTimeout, RenderOOM, RenderLoadError):
            raise
        except (MemoryError, RuntimeError) as e:
            if isinstance(e, MemoryError) or _OOM_RE.search(str(e)):
                raise RenderOOM(f"{type(e).__name__}: {e}") from e
            raise
        finally:
            if model is not None:
                model.text_encoder = None
                model.transformer = None
                model.vae = None
                if not KLEIN:
                    model.prompt_cache = {}
            model = None
            gc.collect()
            self.mx.clear_cache()
            _stage("end")
            _log("stages: " + _stages_line())
        self.timing["total"] = time.monotonic() - t
        if not data:
            raise RuntimeError("the model produced an empty image")
        return data


_engine = Engine()

# --- runtime state -----------------------------------------------------------------------------
_ready = False
_load_error: "str | None" = None
_preflight_done = False
_recheck_task = None
_last_render: "dict | None" = None
_gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
_gpu_lock = asyncio.Lock()
_inflight = 0                       # requests inside the generate handler, queued ones included
_last_activity = time.monotonic()   # when a request last arrived or ended
_idle_baseline = 0.0                # idle footprint right after the first start-up check


async def _run_on_gpu(fn):
    return await asyncio.get_running_loop().run_in_executor(_gpu, fn)


# --- prompt handling (ghost's, unchanged: "(x:1.3)" and "[x]" are flattened to plain words) ----
_ATTN_RE = _re.compile(
    r"\\\(|\\\)|\\\[|\\\]|\\\\|\(|\[|:\s*([+-]?[\d.]+)\s*\)|\)|\]|[^\\()\[\]:]+|:"
)


def parse_prompt_attention(text):
    res, round_b, square_b = [], [], []

    def mul(start, m):
        for p in range(start, len(res)):
            res[p][1] *= m

    for match in _ATTN_RE.finditer(text):
        tok, w = match.group(0), match.group(1)
        if tok.startswith("\\"):
            res.append([tok[1:], 1.0])
        elif tok == "(":
            round_b.append(len(res))
        elif tok == "[":
            square_b.append(len(res))
        elif w is not None and round_b:
            mul(round_b.pop(), float(w))
        elif tok == ")" and round_b:
            mul(round_b.pop(), 1.1)
        elif tok == "]" and square_b:
            mul(square_b.pop(), 1 / 1.1)
        else:
            res.append([tok, 1.0])
    for pos in round_b:
        mul(pos, 1.1)
    for pos in square_b:
        mul(pos, 1 / 1.1)
    if not res:
        res = [["", 1.0]]
    i = 0
    while i + 1 < len(res):
        if res[i][1] == res[i + 1][1]:
            res[i][0] += res[i + 1][0]
            del res[i + 1]
        else:
            i += 1
    return res


def strip_attention_syntax(text: str) -> str:
    flat = "".join(chunk for chunk, _w in parse_prompt_attention(text or ""))
    return _re.sub(r"\s+", " ", flat).strip()


def resolve_seed(requested) -> int:
    """Always a concrete number, reported back; negative or missing = a fresh random one."""
    _MAX = 2**31 - 1
    try:
        if requested is not None:
            n = int(requested)
            return secrets.randbelow(_MAX) if n < 0 else (n if n <= _MAX else n % _MAX)
    except (TypeError, ValueError):
        pass
    return secrets.randbelow(_MAX)


def resolve_steps(requested) -> int:
    """DEFAULT_STEPS unless the caller asks, then clamped to MIN_STEPS..MAX_STEPS.
    (ghost ignores the field: its checkpoint has one fixed schedule. The agent sends none.)"""
    try:
        if requested is not None:
            return max(MIN_STEPS, min(MAX_STEPS, int(requested)))
    except (TypeError, ValueError, OverflowError):
        pass
    return DEFAULT_STEPS


# --- reference images ----------------------------------------------------------------------------
_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")


def _is_supported_image(data: bytes) -> bool:
    if data.startswith(_IMAGE_MAGIC):
        return True
    return data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def png_size(data: bytes) -> "tuple[int, int] | None":
    if len(data) >= 24 and data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR":
        w, h = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if w and h:
            return w, h
    return None


def _header_pixels(data: bytes) -> "int | None":
    px = png_size(data)
    if px:
        return px[0] * px[1]
    try:
        from PIL import Image
        with Image.open(BytesIO(data)) as im:
            w, h = im.size
            return w * h if w and h else None
    except Exception:  # noqa: BLE001
        return None


def _structure_ok(data: bytes) -> bool:
    try:
        from PIL import Image
        with Image.open(BytesIO(data)) as im:
            im.verify()
        return True
    except Exception as e:  # noqa: BLE001
        return "truncated" in str(e).lower()      # the full decode under the lock decides


def decode_reference_images(items) -> "list[bytes]":
    """base64 (a data: prefix is tolerated) -> bytes, validated. ValueError -> HTTP 400."""
    items = list(items or [])
    if len(items) > MAX_REFERENCES:
        raise ValueError(f"at most {MAX_REFERENCES} reference images (got {len(items)})")
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"reference image {i} is empty")
        b64 = item.split(",", 1)[-1] if item.startswith("data:") else item
        try:
            data = base64.b64decode(b64, validate=True)
        except (ValueError, TypeError) as e:
            raise ValueError(f"reference image {i} is not valid base64: {e}")
        if not data:
            raise ValueError(f"reference image {i} decoded to zero bytes")
        if len(data) > MAX_REFERENCE_BYTES:
            raise ValueError(f"reference image {i} exceeds {MAX_REFERENCE_BYTES // (1024 * 1024)} MB")
        if not _is_supported_image(data):
            raise ValueError(f"reference image {i} is not a PNG/JPEG/WEBP")
        _px = _header_pixels(data)
        if _px is None:
            raise ValueError(f"reference image {i} is not a decodable image")
        try:
            from PIL import Image
            _limit = int(Image.MAX_IMAGE_PIXELS or 89_478_485)
        except Exception:  # noqa: BLE001
            _limit = 89_478_485
        if _px > _limit:
            raise ValueError(f"reference image {i} is too large ({_px:,} pixels)")
        if not _structure_ok(data):
            raise ValueError(f"reference image {i} could not be decoded — send a valid PNG/JPEG/WEBP")
        out.append(data)
    return out


def _flatten_on_white(im):
    """Any mode -> RGB with transparency on WHITE (a plain convert leaves it black)."""
    from PIL import Image
    has_alpha = im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in im.info
    if has_alpha:
        rgba = im.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        canvas.alpha_composite(rgba)
        return canvas.convert("RGB")
    return im if im.mode == "RGB" else im.convert("RGB")


def aspect_band_index(ar: float, target_ar: float) -> int:
    return int(abs(math.log(ar) - math.log(target_ar)) / math.log(1.0 + ASPECT_BAND))


def _open_upright(data: bytes):
    """Decoded, EXIF rotation applied, flattened on white."""
    from PIL import Image, ImageOps
    im = Image.open(BytesIO(data))
    try:
        if int(im.getexif().get(0x0112, 1) or 1) != 1:
            im = ImageOps.exif_transpose(im) or im
    except Exception:  # noqa: BLE001
        pass
    return _flatten_on_white(im)


def _reference_errors(fn):
    def wrapped(*a, **k):
        try:
            return fn(*a, **k)
        except (MemoryError, RecursionError) as e:
            raise ValueError(f"reference image is too large to process ({type(e).__name__})")
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001
            if "DecompressionBomb" in type(e).__name__:
                raise ValueError("reference image is a decompression bomb — refusing it")
            raise ValueError(f"reference image could not be decoded ({type(e).__name__}) — "
                             f"send a valid PNG/JPEG/WEBP")
    return wrapped


@_reference_errors
def fit_reference(data: bytes, width: int, height: int) -> bytes:
    """The FIRST reference, fitted to the render geometry exactly as on ghost: cover and
    centre-crop inside the aspect band, else scale to fit and letterbox on white. It keeps an
    edit aligned with its source (the agent pastes regions of the result back onto the source).
    mflux then leaves it alone: it is inside its 1 MP reference area and on the /32 grid."""
    from PIL import Image
    im = _open_upright(data)
    if im.size != (width, height):
        if aspect_band_index(im.width / im.height, width / height) == 0:
            scale = max(width / im.width, height / im.height)
            nw = max(width, round(im.width * scale))
            nh = max(height, round(im.height * scale))
            fitted = im.resize((nw, nh), Image.LANCZOS)
            left, top = (nw - width) // 2, (nh - height) // 2
            im = fitted.crop((left, top, left + width, top + height))
        else:
            scale = min(width / im.width, height / im.height)
            nw, nh = max(1, round(im.width * scale)), max(1, round(im.height * scale))
            fitted = im.resize((nw, nh), Image.LANCZOS)
            if (nw, nh) != (width, height):
                canvas = Image.new("RGB", (width, height), (255, 255, 255))
                canvas.paste(fitted, ((width - nw) // 2, (height - nh) // 2))
                im = canvas
            else:
                im = fitted
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@_reference_errors
def fit_extra_reference(data: bytes, max_pixels: int = 0) -> bytes:
    """A second (third...) reference keeps its OWN shape — it is a source of content, not the
    canvas — and is scaled down to the pixel budget, so that each reference costs at most one
    more picture of tokens (what the memory figures were measured with)."""
    from PIL import Image
    im = _open_upright(data)
    if im.width < 32 or im.height < 32:
        raise ValueError("reference image is too small (needs at least 32 px per side)")
    area = im.width * im.height
    cap = int(max_pixels) if max_pixels and max_pixels > 0 else MAX_PIXELS
    if area > cap:
        s = math.sqrt(cap / area)
        im = im.resize((max(32, int(im.width * s)), max(32, int(im.height * s))), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def image_size(data: bytes) -> "tuple[int, int] | None":
    """(w, h) as DISPLAYED (EXIF applied), from the header: an edit inherits this shape."""
    px = png_size(data)
    if px:
        return px
    try:
        from PIL import Image
        with Image.open(BytesIO(data)) as im:
            w, h = im.size
            try:
                if int(im.getexif().get(0x0112, 1) or 1) in (5, 6, 7, 8):
                    w, h = h, w
            except Exception:  # noqa: BLE001
                pass
            return (w, h) if w and h else None
    except Exception:  # noqa: BLE001
        return None


# --- sizing (ghost's rule, unchanged) -------------------------------------------------------------
def _legal_sizes() -> "list[tuple[int, int]]":
    vals = range(MIN_DIM, MAX_DIM + 1, SIZE_STEP)
    return [(w, h) for w in vals for h in vals if w * h <= MAX_PIXELS]


LEGAL_SIZES = _legal_sizes()


def _resolve_size(req: "ImageRequest", fallback: "tuple[int, int] | None" = None) -> "tuple[int, int]":
    """(w, h) from the fields or an OpenAI-style "size", else `fallback` (an edit's reference
    shape), else the default. The asked size is a SHAPE: the legal size closest in aspect wins,
    and inside the aspect band the one closest to the whole pixel budget."""
    w, h = req.width, req.height
    if (w is None) != (h is None):
        raise ValueError("give both width and height, or neither")
    if (not w or not h) and req.size and "x" in req.size.lower():
        try:
            a, b = req.size.lower().split("x", 1)
            w, h = int(a.strip()), int(b.strip())
        except (ValueError, AttributeError):
            w = h = None
    if (w is not None and w <= 0) or (h is not None and h <= 0):
        raise ValueError("width and height must be positive")
    if (not w or not h) and fallback:
        w, h = fallback
    if not w or not h:
        w, h = DEFAULT_WIDTH, DEFAULT_HEIGHT
    w, h = max(1, min(int(w), 1_000_000)), max(1, min(int(h), 1_000_000))
    target_ar = w / h
    return min(LEGAL_SIZES,
               key=lambda c: (aspect_band_index(c[0] / c[1], target_ar),
                              abs(c[0] * c[1] - MAX_PIXELS)))


# --- one render, on the worker thread -------------------------------------------------------------
def _generate_png(prompt: str, width: int, height: int, steps: int, seed: int,
                  references: "list[bytes] | None" = None, transparent: bool = False) -> bytes:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex
    ref_paths = []
    try:
        _checkpoint("before start")
        for i, data in enumerate(references or []):
            rp = OUT_DIR / f"ref_{tag}_{i}.png"
            ref_paths.append(rp)
            try:
                # one reference = the picture being edited, fitted to the canvas; several = photos
                # of the subjects, none of them the canvas
                # (klein reads a reference at its file size, so several are scaled down HERE to
                # the area the other family asks mflux for)
                fitted = (fit_reference(data, width, height) if len(references) == 1
                          else fit_extra_reference(data, MULTI_REF_RES * MULTI_REF_RES if KLEIN else 0))
            except ValueError as e:
                raise ReferenceUnusable(str(e)) from e
            rp.write_bytes(fitted)
        return _engine.render(strip_attention_syntax(prompt), width, height, steps, seed,
                              ref_paths=[str(p) for p in ref_paths], transparent=transparent)
    finally:
        for p in ref_paths:
            try:
                p.unlink()
            except OSError:
                pass


def _sweep_out_dir() -> int:
    removed = 0
    try:
        for stale in list(OUT_DIR.glob("ref_*.png")) + list(OUT_DIR.glob("gen_*.png")):
            try:
                stale.unlink()
                removed += 1
            except OSError:
                pass
    except OSError:
        pass
    if removed:
        _log(f"swept {removed} stale file(s) from {OUT_DIR.name}")
    return removed


# --- readiness --------------------------------------------------------------------------------------
def _load_model_blocking():
    """On the worker thread, after the port is bound: import mflux, then prove the whole
    path with one small real render. A node that says ready has rendered."""
    _engine.load()
    t0 = time.monotonic()
    _watch.begin()
    try:
        png = _generate_png("preflight: a grey pebble on white paper", PREFLIGHT_SIZE, PREFLIGHT_SIZE,
                            DEFAULT_STEPS, seed=0)
        if KLEIN:
            # klein draws with references through ANOTHER class (and this file's patch on the
            # reference encode): prove that path too, or a node could say ready while every
            # edit fails
            _generate_png("preflight: make the pebble blue", PREFLIGHT_SIZE, PREFLIGHT_SIZE,
                          DEFAULT_STEPS, seed=0, references=[png])
    finally:
        m = _watch.end()
    _log(f"preflight OK ({len(png)} bytes, {time.monotonic() - t0:.1f}s, peak {m['peak_footprint_gib']} GiB, "
         f"default steps {DEFAULT_STEPS}) — ready, idle footprint {footprint_gib():.2f} GiB")


def _mark_not_ready(err: str) -> None:
    """A model file stopped loading after boot: not ready, and the preflight runs again."""
    global _ready, _load_error, _preflight_done, _recheck_task
    _ready = False
    _load_error = err
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is None:
        _preflight_done = True
        return
    _preflight_done = False
    if _recheck_task is None or _recheck_task.done():
        _log("NOT READY after a model-load failure — running the preflight again in the background")
        _recheck_task = loop.create_task(_background_load(initial_delay=LOAD_RETRY_DELAY_S))


async def _background_load(initial_delay: float = 0.0):
    global _preflight_done
    try:
        if initial_delay > 0:
            await asyncio.sleep(initial_delay)
        await _background_load_attempts()
    finally:
        _preflight_done = True


async def _background_load_attempts():
    global _ready, _load_error, _idle_baseline
    for attempt in range(1, LOAD_RETRIES + 1):
        try:
            async with _gpu_lock:
                _arm_render()
                await _run_on_gpu(_load_model_blocking)
            _ready = True
            _load_error = None
            if not _idle_baseline:
                _idle_baseline = footprint_gib()      # what a fresh process holds
            return
        except Exception as e:  # noqa: BLE001 — stay up and report
            _load_error = f"{type(e).__name__}: {e}"
            _log(f"PREFLIGHT FAILED (attempt {attempt}/{LOAD_RETRIES}): {_load_error}")
            if attempt < LOAD_RETRIES:
                await asyncio.sleep(LOAD_RETRY_DELAY_S)
    _log("PREFLIGHT: all retries failed; answering errors until restart.")


IDLE_RESTART_MIN_GAIN_GIB = 0.5


def idle_restart_due(footprint: float, quiet_s: float, *, ready: bool, inflight: int, busy: bool,
                     baseline: float = 0.0) -> bool:
    """True when the process should end itself to give its memory back: switched on, ready,
    no request being handled or queued, nothing rendering, quiet for long enough, and over the
    limit. `baseline` is the footprint right after the start: a restart that could not win back
    at least IDLE_RESTART_MIN_GAIN_GIB is not due, or a low limit would restart the node every
    quiet period for nothing. Pure."""
    return bool(IDLE_RESTART_GIB > 0 and ready and inflight <= 0 and not busy
                and quiet_s >= IDLE_RESTART_QUIET_S
                and footprint >= max(IDLE_RESTART_GIB, baseline + IDLE_RESTART_MIN_GAIN_GIB))


def _exit_for_restart() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)             # launchd (KeepAlive) starts the service again


async def _idle_restart_loop() -> None:
    global _ready
    while True:
        await asyncio.sleep(IDLE_RESTART_CHECK_S)
        fp = footprint_gib()
        if not idle_restart_due(fp, time.monotonic() - _last_activity, ready=_ready,
                                inflight=_inflight, busy=_gpu_lock.locked(), baseline=_idle_baseline):
            continue
        # from here a request that arrives is told "warming up" (the client waits and asks
        # again) instead of losing its connection in the middle
        seen = _last_activity
        _ready = False
        await asyncio.sleep(1.0)
        if _last_activity != seen or _inflight > 0 or _gpu_lock.locked():
            # someone asked in that second (and was told "warming up"): stay, so that the
            # client's next try in 10 s is served; the restart waits for the next quiet period
            _ready = True
            continue
        _log(f"IDLE RESTART: footprint {fp:.2f} GiB (limit {IDLE_RESTART_GIB:g}) after "
             f"{time.monotonic() - _last_activity:.0f}s without a request — ending the process, "
             f"launchd starts it again")
        _exit_for_restart()
        return


@asynccontextmanager
async def lifespan(app: FastAPI):
    _sweep_out_dir()
    if not _watch.is_alive():
        _watch.start()
    app.state.loader = asyncio.create_task(_background_load())
    if IDLE_RESTART_GIB > 0:
        app.state.idle_restart = asyncio.create_task(_idle_restart_loop())
    _log(f"port open on {HOST}:{PORT}; model loading in the background. Requests get 503 until ready.")
    yield
    # stopping: a render in flight stops at its next step instead of holding the exit
    cancel_current_render("server stopping")
    _gpu.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title=f"Image node ({MODEL_LABEL}, MLX)", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)


async def _send_json(send, status: int, body: dict):
    payload = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(payload)).encode())]})
    await send({"type": "http.response.body", "body": payload})


class _BodyTooLarge(Exception):
    pass


class _BodyCapMiddleware:
    """Pure ASGI, in front of all parsing: the key is checked from the headers and an
    oversized body is refused before a byte of it is buffered or parsed. (Pure ASGI also lets
    `request.is_disconnected()` see the client leave.)"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        if API_KEY and scope.get("path") in ("/generate", "/v1/images/generations"):
            provided = headers.get(API_KEY_NAME.lower().encode(), b"").decode("utf-8", "replace")
            if not hmac.compare_digest(provided.encode(), API_KEY.encode()):
                return await _send_json(send, 401, {"detail": f"invalid or missing {API_KEY_NAME}"})
        if scope.get("path") in ("/generate", "/v1/images/generations"):
            # the body is still to be read and parsed before the handler runs: mark the
            # arrival here, so the idle restart does not end the process under an upload
            global _last_activity
            _last_activity = time.monotonic()
        declared = headers.get(b"content-length", b"").decode("ascii", "replace")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return await _send_json(send, 413, {"detail": "request body too large"})
        seen = {"n": 0}

        async def counting_receive():
            msg = await receive()
            if msg.get("type") == "http.request":
                seen["n"] += len(msg.get("body") or b"")
                if seen["n"] > MAX_BODY_BYTES:
                    raise _BodyTooLarge()
            return msg

        try:
            await self.app(scope, counting_receive, send)
        except _BodyTooLarge:
            await _send_json(send, 413, {"detail": "request body too large"})


app.add_middleware(_BodyCapMiddleware)


class ImageRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""             # accepted; without CFG (guidance 1.0) it has no effect, as on ghost
    steps: "int | None" = None
    guidance_scale: "float | None" = None  # accepted; always 1.0
    width: "int | None" = None
    height: "int | None" = None
    size: "str | None" = None             # OpenAI-style "WxH"
    seed: "int | None" = None
    clip_skip: int = 0                    # accepted for wire compatibility, ignored
    reference_images: "list[str] | None" = None   # base64 PNG/JPEG/WEBP, at most MAX_REFERENCES
    transparent: bool = False             # the model's RGBA prompt wording; the PNG is RGBA when the background came out see-through (klein: accepted, the PNG is opaque)


def _require_key(request: Request) -> None:
    if not API_KEY:
        return
    provided = request.headers.get(API_KEY_NAME) or ""
    if not hmac.compare_digest(provided.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail=f"invalid or missing {API_KEY_NAME}")


@app.get("/health")
async def health():
    # ghost's three fields first; the rest is extra (no client reads it)
    return {"ok": True, "ready": _ready, "load_error": (_public(_load_error) if _load_error else _load_error),
            "model": MODEL_LABEL, "busy": _gpu_lock.locked(), "footprint_gib": round(footprint_gib(), 2),
            "swap_used_mb": round(swap_used_mb()), "last_render": _last_render}


@app.get("/props")
async def props():
    """The agent's per-node gate reads `total_slots` here: ONE."""
    return {"total_slots": 1, "default_generation_settings": {}}


def _preflight_error():
    if _load_error and not _preflight_done:
        return HTTPException(status_code=503, detail=f"preflight retrying: {_public(_load_error)}")
    return HTTPException(status_code=500, detail=f"preflight failed: {_public(_load_error)}")


@app.get("/ready")
async def ready():
    if _load_error:
        raise _preflight_error()
    if not _ready:
        raise HTTPException(status_code=503, detail="warming up")
    return {"ready": True}


async def _client_gone(request) -> bool:
    try:
        fn = getattr(request, "is_disconnected", None)
        if fn is None:
            return False
        r = fn()
        if asyncio.iscoroutine(r):
            r = await r
        return bool(r)
    except Exception:  # noqa: BLE001
        return False


async def _await_render(gpu_task, request, poll_s: float = 1.0):
    """Wait for the worker; if the client leaves, flag the render (it stops at its next step)
    and wait for the worker to unwind, so the lock is released in order."""
    while True:
        done, _ = await asyncio.wait({gpu_task}, timeout=poll_s)
        if done:
            return gpu_task.result()
        if await _client_gone(request):
            cancel_current_render("client disconnected")
            try:
                await gpu_task
            except RenderCancelled:
                raise
            except Exception as e:  # noqa: BLE001
                raise RenderCancelled(f"render cancelled: client disconnected ({type(e).__name__})") from e
            raise RenderCancelled("render cancelled: client disconnected")


async def _acquire_gpu(request, deadline: float, poll_s: float = 1.0) -> bool:
    """Take the lock by `deadline`. False on timeout; 499 when the caller left while queued."""
    acq = asyncio.ensure_future(_gpu_lock.acquire())
    granted = False
    try:
        while True:
            remaining = deadline - time.monotonic()
            done, _ = await asyncio.wait({acq}, timeout=max(0.0, min(poll_s, remaining)))
            if done:
                granted = True
                return True
            if await _client_gone(request):
                _log("GEN dropped while queued: client disconnected — nothing rendered")
                raise HTTPException(status_code=499, detail="render cancelled: client disconnected")
            if time.monotonic() >= deadline:
                return False
    finally:
        if not granted:
            acq.cancel()
            acq.add_done_callback(_release_if_granted)


def _release_if_granted(acq) -> None:
    if not acq.cancelled() and acq.exception() is None:
        _gpu_lock.release()


@app.post("/generate")
@app.post("/v1/images/generations")
async def generate_image(req: ImageRequest, request: Request):
    """Counts the request as in flight (the idle restart waits for none) and handles it."""
    global _inflight, _last_activity
    _inflight += 1
    _last_activity = time.monotonic()
    try:
        return await _generate_image(req, request)
    finally:
        _inflight -= 1
        _last_activity = time.monotonic()


async def _generate_image(req: ImageRequest, request: Request):
    global _last_render
    t_arrival = time.monotonic()
    _require_key(request)
    if _load_error:
        raise _preflight_error()
    if not _ready:
        raise HTTPException(status_code=503, detail="node warming up, retry shortly")

    try:
        references = decode_reference_images(req.reference_images)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # an edit comes back at its reference's shape; several references are not a canvas
    fallback = image_size(references[0]) if len(references) == 1 else None
    if len(req.prompt or "") > MAX_PROMPT_CHARS:
        raise HTTPException(status_code=400, detail=f"prompt exceeds {MAX_PROMPT_CHARS} characters")
    if len(req.negative_prompt or "") > MAX_PROMPT_CHARS:
        raise HTTPException(status_code=400, detail=f"negative_prompt exceeds {MAX_PROMPT_CHARS} characters")
    if "\x00" in (req.prompt or "") or "\x00" in (req.negative_prompt or ""):
        raise HTTPException(status_code=400, detail="prompt contains a NUL byte")
    if not strip_attention_syntax(req.prompt or "").strip():
        raise HTTPException(status_code=400, detail="prompt is empty")
    try:
        width, height = _resolve_size(req, fallback)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    steps = resolve_steps(req.steps)
    seed = resolve_seed(req.seed)

    if not await _acquire_gpu(request, t_arrival + BUSY_WAIT_TIMEOUT):
        raise HTTPException(status_code=503, detail="GPU busy, retry shortly")

    t0 = time.monotonic()
    status = 200
    try:
        if await _client_gone(request):
            raise RenderCancelled("render cancelled before start: client disconnected")
        _log(f"GEN start: {width}x{height} steps={steps} cfg={GUIDANCE:g} seed={seed} "
             f"refs={len(references)} transparent={bool(req.transparent)} waited={t0 - t_arrival:.1f}s "
             f"prompt={req.prompt[:48]!r}")
        _arm_render()
        _watch.begin()
        _gpu_task = asyncio.ensure_future(_run_on_gpu(
            lambda: _generate_png(req.prompt, width, height, steps, seed, references=references,
                                  transparent=bool(req.transparent))))
        png = await _await_render(_gpu_task, request)
        img_str = base64.b64encode(png).decode("utf-8")
        return {"data": [{"b64_json": img_str}], "seed": seed,
                "width": width, "height": height, "steps": steps}
    except RenderCancelled as e:
        status = 499
        _log(f"GEN cancelled after {time.monotonic() - t0:.1f}s: {e}")
        raise HTTPException(status_code=499, detail="render cancelled: client disconnected")
    except HTTPException as e:
        status = e.status_code
        raise
    except ReferenceUnusable as e:
        status = 400
        _log(f"GEN refused (reference unusable, 400): {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except RenderTimeout as e:
        status = 504
        _log(f"GEN failed (timeout, 504): {e}")
        raise HTTPException(status_code=504, detail=(
            f"Image generation failed: {_public(e)}. A healthy render here takes ~150-260 s; "
            f"this one was stuck and was stopped ({NOT_RETRYABLE_NOTE})."))
    except RenderOOM as e:
        status = 507
        _log(f"GEN failed (out of memory, 507): {e}")
        raise HTTPException(status_code=507, detail=(
            f"Image generation failed: out of memory for this render — {_public(e)} "
            f"({NOT_RETRYABLE_NOTE}; fewer or no reference images need less memory — the size "
            f"only sets the shape, every render uses the full pixel budget)."))
    except RenderLoadError as e:
        status = 500
        _log(f"GEN failed (model load error -> NOT READY, 500): {e}")
        _mark_not_ready(f"{type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail=(
            f"Image generation failed: the node could not load its model files — {_public(e)}. "
            f"The node is now marked not ready and re-checks its model files in the background "
            f"({NOT_RETRYABLE_NOTE})."))
    except Exception as e:  # noqa: BLE001
        status = 500
        _log(f"GEN failed: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail=f"Image generation failed: {_public(e)}")
    finally:
        m = _watch.end() if _watch.active else {}
        tm = _engine.timing
        _last_render = {"status": status, "seconds": round(time.monotonic() - t0, 1),
                        "waited_s": round(t0 - t_arrival, 1), "width": width, "height": height,
                        "steps": steps, "references": len(references), "seed": seed,
                        "text_encoder_load_s": 0.0,      # read inside prompt_s: the weights are lazy
                        "prompt_s": round(tm.get("prompt", 0.0), 1),
                        "build_s": round(tm.get("build", 0.0), 1),
                        "see_through_share": _engine.last_alpha, **m}
        _log(f"GEN end: status={status} {_last_render['seconds']}s refs={len(references)} "
             f"prompt={_last_render['prompt_s']}s peak={m.get('peak_footprint_gib')} GiB "
             f"swap {m.get('swap_before_mb')} -> {m.get('swap_after_mb')} MB (max {m.get('swap_max_mb')}) "
             f"idle={footprint_gib():.2f} GiB")
        _gpu_lock.release()


if __name__ == "__main__":
    import uvicorn
    # one worker on purpose: one model, one render at a time
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
