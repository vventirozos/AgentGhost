from ..core.model_profile import no_think_kwargs as _no_think_kwargs   # §4VM
import re
import asyncio
import io
import shlex
import threading
import base64
import mimetypes
import os
import httpx  # pylint: disable=unused-import  # tests patch `vision.httpx.AsyncClient`
from pathlib import Path
from ..utils.logging import Icons, pretty_log
from ..utils.picture_files import FILE_SUFFIXES as _FILE_SUFFIXES, in_projects, nothing_said, picture_targets
from .file_system import _get_safe_path, _download_redirect_target, _MAX_DOWNLOAD_REDIRECTS

# Thinking suppression for EVERY vision action. The same env knob as the
# verifier's visual gate: on a thinking vision model the <think> prelude can
# consume the whole token budget and the content never appears. This used
# to cover only the verdict-shaped `verify_ui`; `describe_picture` kept
# thinking and, live on 2026-09-24, five of six captions came back EMPTY —
# each one a ~410-token prompt that generated exactly `max_tokens` (4096)
# tokens of reasoning in 44 s (llama-server timing lines), while the
# verifier's own no-think visual call on the same node answered in 3.4 s.
# A caption is prose about pixels; it does not need a reasoning prelude
# either. GHOST_VISUAL_NO_THINK=0 restores thinking for every path.
def find_verdict(text: str):
    """§4XO run 4: the LAST JSON object in a verify_ui answer that carries a verdict key ("answer" or
    "shows_problem"), or None. Each `{` is decoded on its own (raw_decode), so prose before or after it — a
    `{maybe}` in the reasoning, a `{a,b}` after the verdict — does not hide it. Shared with
    `core.code_claims._vision_verdict`."""
    import json as _json
    t = str(text or "")
    dec, found, i = _json.JSONDecoder(), None, t.find("{")
    while i >= 0:
        try:
            v, end = dec.raw_decode(t, i)
        except ValueError:
            i = t.find("{", i + 1)
            continue
        if isinstance(v, dict) and ("answer" in v or "shows_problem" in v):
            found = v
        i = t.find("{", max(end, i + 1))
    return found


#: §4XQ-6: from this many problem-seeing looks in one request, the result says to measure instead
REPEAT_NO_LOOKS = 3
_PROBLEM_LOOKS: dict = {}
_PROBLEM_LOOKS_MAX = 256


def _count_problem_look() -> int:
    """How many verify_ui looks of THIS request saw a problem, this one included (0 with no request id)."""
    try:
        from ..utils.logging import request_id_context as _ridc
        rid = str(_ridc.get() or "")
    except Exception:  # noqa: BLE001
        rid = ""
    if not rid or rid == "SYSTEM":                    # the context's default: no request
        return 0
    if rid not in _PROBLEM_LOOKS and len(_PROBLEM_LOOKS) >= _PROBLEM_LOOKS_MAX:
        _PROBLEM_LOOKS.pop(next(iter(_PROBLEM_LOOKS)))
    _PROBLEM_LOOKS[rid] = _PROBLEM_LOOKS.get(rid, 0) + 1
    return _PROBLEM_LOOKS[rid]


def _log_verdict(target, text: str) -> None:
    """§4XQ-8 (reviews of 12-15: only the question and a progress line reached the log — a reply quoting vision
    could not be checked): the verdict's answer, problem flag and evidence, one INFO line."""
    try:
        v = find_verdict(text) or {}
        pretty_log("Vision", f"verify_ui answer — {str(v.get('answer', '?'))[:40]} · problem "
                             f"{v.get('shows_problem', '?')} · {' '.join(str(v.get('evidence') or '').split())[:240]}"
                             f" · {str(target)[:60]}", icon=Icons.TOOL_DEEP)
    except Exception:  # noqa: BLE001
        pass


def _shows_problem(text: str) -> bool:
    """§4XO run 4: the verify_ui verdict says `shows_problem: true` (or "true")."""
    v = find_verdict(text)
    sp = v.get("shows_problem") if v else None
    return sp is True or (isinstance(sp, str) and sp.strip().lower() == "true")


def _has_verdict(text: str) -> bool:
    """§4XO run 4: does a verify_ui answer carry its JSON verdict?"""
    return find_verdict(text) is not None


_VISION_NO_THINK = os.getenv("GHOST_VISUAL_NO_THINK", "1").strip().lower() not in ("0", "false", "no")

from ..utils.helpers import env_positive
_VISION_TIMEOUT_S = env_positive("GHOST_VISION_TIMEOUT", 300.0)


def _hit_token_cap(resp_data) -> bool:
    """True iff the first choice stopped on the generation cap. Read
    defensively: a stub or an odd server shape is "no" (contention path),
    never an exception in a tool result."""
    try:
        choice = (resp_data.get("choices") or [{}])[0]
        return str(choice.get("finish_reason") or "").strip().lower() == "length"
    except Exception:  # noqa: BLE001
        return False


# Magic-byte signatures for the formats vision servers actually accept.
# Used to (a) type local files that lack a useful extension and (b) refuse
# non-image files early — a .txt/.bin used to be guessed as image/jpeg and
# shipped to the vision model to hallucinate over.
_IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)
#: §5BG: the brands of an iPhone photo, also when it is named .jpg
_HEIC_BRANDS = frozenset({b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"})


def _sniff_image_mime(head: bytes):
    """Return the image mime type from magic bytes, or None if `head` does
    not start with a known image signature."""
    try:
        for magic, mime in _IMAGE_MAGIC:
            if head.startswith(magic):
                return mime
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            return "image/webp"
        if head[4:8] == b"ftyp" and head[8:12] in _HEIC_BRANDS:
            return "image/heic"
    except Exception:
        pass
    return None


# Types the sniffer CAN detect: a server header claiming one of these while
# the bytes carry no matching signature is mislabeled (error page served as
# image/jpeg) and must be refused, while sniff-blind types (SVG, AVIF, ICO)
# still pass on the header alone.
_SNIFFABLE_MIMES = frozenset(
    {mime for _, mime in _IMAGE_MAGIC} | {"image/webp"}
)

# Formats every deployed vision server decodes: Splash (JPEG, PNG, WebP, GIF;
# §5BG: no BMP) and llama.cpp's stb_image (no WebP, no TIFF). Anything outside
# this set is re-encoded to PNG before shipping.
_NODE_SAFE_MIMES = frozenset({"image/png", "image/jpeg", "image/gif"})

# §5BG: Splash's limits (server/images.py of 1.9.3). A picture over one is refused, so it is made smaller here.
_NODE_MAX_PIXELS = 64 * 1024 * 1024
_NODE_MAX_BYTES = 32 * 1024 * 1024
#: …and what one request may carry: 128 MB of JSON, a third of it base64's own
_REQUEST_BYTES = 90 * 1024 * 1024
#: the most pixels a model sees of one picture: Muse 4,096 squares of 28x28 (Qwen: 4,194,304). A larger one is shrunk.
_SEEN_PIXELS = 4096 * 28 * 28
#: below this scale 15-pixel text is about 7 pixels: a tall picture is cut into strips, another one gets a note
_SMALL_SCALE = 0.5
_TALL = 2.5
_MAX_STRIPS = 8
#: pictures in one look
MAX_PICTURES = 8
#: the most pixels opened here. PIL holds 4 bytes a pixel; a JPEG is decoded at a reduced scale instead.
_OPEN_MAX_PIXELS = 100_000_000
_OPEN_MAX_JPEG_PIXELS = 400_000_000
#: one large picture in memory at a time, over all calls of a batch
_BIG_PICTURE = threading.Lock()


def _has_alpha(img) -> bool:
    """Does this decoded image carry transparency (alpha band, or a tRNS /
    GIF transparency index)?"""
    return (img.mode in ("RGBA", "LA", "PA")
            or (img.mode in ("P", "L", "RGB", "1") and "transparency" in img.info))


def _alpha_may_matter(mime_type, file_bytes) -> bool:
    """Header-only check (PIL opens lazily) for the node-safe formats that can
    carry transparency. Anything unreadable is "no" — it ships as before."""
    if mime_type not in ("image/png", "image/gif"):
        return False
    try:
        with _open_picture(file_bytes) as img:
            return _has_alpha(img)
    except Exception:  # noqa: BLE001
        return False


def _flatten_alpha(img):
    """Composite a transparent image onto an opaque background that CONTRASTS
    with its visible pixels. llama.cpp decodes with stb_image at 3 channels,
    which drops alpha WITHOUT compositing: transparent pixels become their
    stored RGB — usually black — so black text on a transparent PNG arrived
    as "a completely solid black rectangle" (§4LM live probe V5). Light
    content (white text/logo) gets a dark background, everything else white."""
    from PIL import Image, ImageStat
    rgba = img.convert("RGBA")
    alpha = rgba.getchannel("A")
    try:
        lum = ImageStat.Stat(rgba.convert("L"), mask=alpha).mean[0]
    except Exception:  # noqa: BLE001 — a fully transparent image has no opaque pixels
        lum = 0.0
    bg = Image.new("RGB", rgba.size, (32, 32, 32) if lum > 160 else (255, 255, 255))
    bg.paste(rgba, mask=alpha)
    return bg


def _open_picture(data):
    """The picture, not decoded yet. One above the process-wide pixel cap (`utils.host_paths.cap_image_pixels`, 40
    million) is opened by its format's own class, up to this module's bound: a 48-megapixel phone photo is ordinary."""
    from PIL import Image
    try:
        return Image.open(io.BytesIO(data))
    except Image.DecompressionBombError:
        Image.init()
        for fmt in ("JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF"):
            factory, accept = Image.OPEN.get(fmt, (None, None))
            if factory and accept(data[:16]) is not False:
                try:
                    img = factory(io.BytesIO(data), "")
                except SyntaxError:                  # not this format after all
                    continue
                w, h = img.size
                if w * h > (_OPEN_MAX_JPEG_PIXELS if fmt == "JPEG" else _OPEN_MAX_PIXELS):
                    raise ValueError(f"{w}x{h} pixels is too large to open here")
                return img
        raise


def _orientation(img) -> int:
    """The EXIF orientation, 1 (upright) when there is none. TIFF: Pillow turns it itself."""
    try:
        if img.format == "TIFF" or (img.format == "PNG" and "exif" not in img.info):     # (a PNG would be decoded for it)
            return 1
        return int(img.getexif().get(0x0112) or 1)
    except Exception:  # noqa: BLE001 — a broken tag: as stored
        return 1


def _upright_size(data) -> tuple:
    with _open_picture(data) as img:
        w, h = img.size
        return (h, w) if _orientation(img) >= 5 else (w, h)


def _turned(img, orientation: int):
    from PIL import Image
    t = Image.Transpose
    how = {2: t.FLIP_LEFT_RIGHT, 3: t.ROTATE_180, 4: t.FLIP_TOP_BOTTOM, 5: t.TRANSPOSE,
           6: t.ROTATE_270, 7: t.TRANSVERSE, 8: t.ROTATE_90}.get(orientation)
    return img if how is None else img.transpose(how)


def _fit(w: int, h: int, pixels: int) -> tuple:
    scale = min(1.0, (pixels / (w * h)) ** 0.5)
    return max(1, int(w * scale)), max(1, int(h * scale))


def _plain(img):
    """A mode that can be made smaller without loss of sense: PIL resizes black-and-white and palette pictures by
    dropping pixels (a fax loses its strokes), and cuts 16-bit grey off at 255 (all white)."""
    if img.mode == "1":
        return img.convert("L")
    if img.mode in ("P", "PA"):
        return img.convert("RGBA" if _has_alpha(img) else "RGB")
    if img.mode.startswith("I;16"):
        return img.point(lambda v: v / 256).convert("L")
    return img


def _encoded(img) -> tuple:
    """(mime, bytes): PNG, opaque. A picture whose PNG is heavy (a large photo) goes as JPEG, or eight of them would
    not fit into one request."""
    if _has_alpha(img):
        img = _flatten_alpha(img)
    elif img.mode not in ("RGB", "L", "1"):
        img = _plain(img).convert("RGB")             # PNG cannot hold CMYK/YCbCr; palette and exotic modes too
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    if buf.tell() <= 6 * 1024 * 1024:
        return "image/png", buf.getvalue()
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=95, subsampling=0)
    return "image/jpeg", buf.getvalue()


def _over_node_limits(data, max_bytes: int) -> bool:
    if len(data) > max_bytes:
        return True
    try:
        with _open_picture(data) as img:             # (reads the header only)
            return img.size[0] * img.size[1] > _NODE_MAX_PIXELS
    except Exception:  # noqa: BLE001 — unreadable: it ships as before, and the node says why it refuses
        return False


def _normalize_for_node(mime_type, file_bytes, max_bytes: int = _NODE_MAX_BYTES):
    """Return (mime, bytes) the vision node can decode natively.

    Node-safe formats pass through untouched — unless they carry
    transparency, which the node would drop (see `_flatten_alpha`), or are
    over the node's limits (§5BG). Everything else (webp, tiff, bmp, ...) is
    re-encoded, upright (§5BG: the PNG has no EXIF tag, so the node cannot turn
    it any more) — first frame only for animations. If Pillow is missing or
    cannot decode the bytes (e.g. SVG), the original data ships unchanged with a
    warning instead of dying here.
    """
    big = _over_node_limits(file_bytes, max_bytes)
    if mime_type in _NODE_SAFE_MIMES and not big and not _alpha_may_matter(mime_type, file_bytes):
        return mime_type, file_bytes
    try:
        with _BIG_PICTURE, _open_picture(file_bytes) as img:
            if (mime_type in _NODE_SAFE_MIMES and not big and img.mode in ("RGBA", "LA")
                    and img.getchannel("A").getextrema()[0] == 255):
                # an alpha band that is fully opaque (most RGBA screenshots):
                # nothing to composite — ship the original, untouched (review)
                return mime_type, file_bytes
            # Bound the OUTPUT, not just the input: a 10 MB webp can decode
            # to a 100+ MB PNG. Same pixel budget as PDF rasterisation —
            # far above what vision models sample at. Resized BEFORE the
            # flatten, so the RGBA copies are made at the bounded size.
            size = _fit(*img.size, _MAX_PDF_PAGE_PIXELS)
            if size != img.size:
                # §4XC: a JPEG decodes straight at a reduced scale (draft)
                # instead of full size first
                try:
                    img.draft(img.mode, size)
                except Exception:  # noqa: BLE001 — not a JPEG / already loaded
                    pass
            img.load()
            turn = _orientation(img)
            out = _encoded(_turned(img if size == img.size else _plain(img).resize(size), turn))
        pretty_log("Vision Transcode", f"{mime_type} → {out[0]} (node-safe, opaque)", icon=Icons.TOOL_DEEP)
        return out
    except Exception as e:
        pretty_log("Vision Transcode",
                   f"cannot convert {mime_type} to PNG ({type(e).__name__}) — sending original bytes",
                   level="WARNING", icon=Icons.WARN)
        return mime_type, file_bytes


def _convert_command(sandbox_dir, path) -> str:
    """The command that turns the file into a PNG, for `execute`. HEIC: the first picture only, and without the photo's
    tags, because the decoder has turned it already."""
    from .file_system import _to_container_path
    photo = Path(path).suffix.lower() not in (".svg", ".svgz")
    out = Path(path).with_suffix(".png")
    if os.path.lexists(out):                         # never over another picture of the owner
        out = out.with_name(f"{Path(path).stem}_{Path(path).suffix.lstrip('.').lower() or 'converted'}.png")
    src, dst = _to_container_path(sandbox_dir, path), _to_container_path(sandbox_dir, out)
    return (f"execute(command={_said('convert ' + shlex.quote(src + ('[0]' if photo else '')) + (' -strip ' if photo else ' ') + shlex.quote(dst))}) "
            f"and then vision_analysis on target={_said(dst[len('/workspace'):] if dst.startswith('/workspace/') else dst)}")


def _undecodable(mime_type, target, how: str = "") -> str:
    """The deterministic refusal for bytes the node cannot decode (SVG, HEIC
    … after a failed transcode), or "". Shipping them anyway made the
    node answer 4xx and the tool say "the vision node is offline" — a false
    cause that invited a retry (§4LM). ``how``: the exact way out (§5BG)."""
    if mime_type in _NODE_SAFE_MIMES:
        return ""
    if mime_type in ("image/webp", "image/tiff", "image/bmp"):       # Pillow reads these: it is the file
        return (f"Error: '{target}' ({mime_type}) could not be opened: it is damaged, incomplete or too large. "
                "Do NOT retry; say so and ask for the file again.")
    return (f"Error: '{target}' is {mime_type or 'an unknown image type'}, which the vision "
            "model cannot decode and which could not be converted. Do NOT retry; convert it "
            f"to PNG first: {how or 'download it, then `convert <file> <name>.png` in execute, and analyse that.'}")


_SIDES = {"top": (0, 0, 100, 52), "bottom": (0, 48, 100, 100), "left": (0, 0, 52, 100), "right": (48, 0, 100, 100),
          "center": (25, 25, 75, 75), "top third": (0, 0, 100, 35), "middle third": (0, 32, 100, 68),
          "bottom third": (0, 65, 100, 100), "left third": (0, 0, 35, 100), "center third": (32, 0, 68, 100),
          "right third": (65, 0, 100, 100)}
_REGION_FORMS = ("'top half', 'bottom half', 'left half', 'right half', 'top left', 'top right', 'bottom left', "
                 "'bottom right', 'center', 'top third', 'middle third', 'bottom third', or four numbers in percent, "
                 "'left,top,right,bottom' (e.g. '50,0,100,25' = the right half of the top quarter)")


def _region_box(region):
    """(left, top, right, bottom) in percent of the picture's sides, or None. Neighbouring parts overlap a little, so
    a line of text on the border is whole in one of them."""
    if isinstance(region, dict):
        region = [region.get(k) for k in ("left", "top", "right", "bottom")]
    text = " ".join(str(x) for x in region) if isinstance(region, (list, tuple)) else str(region)
    text = text.strip().lower()
    if re.search(r"\d", text):
        nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]
        if len(nums) != 4:
            return None
        if max(nums) <= 1:                           # fractions of one
            nums = [n * 100 for n in nums]
        l, t, r, b = nums
        return (l, t, r, b) if 0 <= l < r <= 100 and 0 <= t < b <= 100 else None
    words = re.sub(r"[^a-z]+", " ", text).replace("upper", "top").replace("lower", "bottom").replace("centre", "center")
    words = [w for w in words.split() if w not in ("the", "half", "corner", "side", "part", "quarter", "of", "picture",
                                                   "image", "page")]
    if words == ["middle"]:
        words = ["center"]
    if len(words) == 2 and "third" not in words:     # a corner, in either order
        a, b = _SIDES.get(words[0]), _SIDES.get(words[1])
        if not a or not b or {*words} & {"center"} or {*words} in ({"top", "bottom"}, {"left", "right"}) or a == b:
            return None
        return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return _SIDES.get(" ".join(words))


def _no_region(region) -> bool:
    """§5BG: no part is meant: an empty value filled in ("none", 0, "0,0,0,0"), or the whole picture in words or numbers.
    The tool's optional arguments are not held by the engine's grammar, and such a value refused an ordinary look."""
    if nothing_said(region):
        return True
    if isinstance(region, dict):
        region = [region.get(k) for k in ("left", "top", "right", "bottom")]
    if isinstance(region, (list, tuple)):
        region = " ".join("" if nothing_said(x) and x != 0 else str(x) for x in region)
    text = str(region).lower()
    nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]
    if nums:
        return not any(nums) or nums in ([0, 0, 100, 100], [0, 0, 1, 1])
    said = set(re.findall(r"[^\W\d_]+", text))
    return bool(said) and said - {"the", "of", "picture", "image", "page", "photo", "region", "part"} <= {"full", "whole", "entire", "complete", "all", "everything", "none", "null", "no", "any"}


def _strip_boxes(w: int, h: int) -> list:
    """The (top, bottom) of the strips of a tall picture, in order: each at full size when at most `_MAX_STRIPS` do it,
    with an overlap of some lines of text."""
    over = max(80, w // 20)
    high = max(over * 4, _SEEN_PIXELS // w)
    n = max(1, min(_MAX_STRIPS, -(-(h - over) // (high - over))))
    high = -(-(h + (n - 1) * over) // n)
    return [(i * (high - over), min(h, i * (high - over) + high)) for i in range(n)]


def _seen_scale(w: int, h: int) -> float:
    return min(1.0, (_SEEN_PIXELS / (w * h)) ** 0.5)


def _prepare_picture(mime, data, box=None, strips: bool = True, max_bytes: int = _NODE_MAX_BYTES) -> dict:
    """What is sent of one picture: ``pieces`` [(mime, bytes)], its ``size`` (of the part, with ``box``), and the
    ``scale`` at which the model sees it. ``box``: percent, cut from the full-size original. A tall picture that would
    be seen below `_SMALL_SCALE` goes in strips. Raises for a part of a picture that cannot be opened."""
    try:
        w, h = _upright_size(data)
    except Exception:  # noqa: BLE001 — SVG, HEIC, damaged: as before
        if box:
            raise
        return {"pieces": [_normalize_for_node(mime, data, max_bytes)], "size": None, "scale": 1.0}

    def _cuts(w, h):
        l, t, r, b = box or (0, 0, 100, 100)
        l, t = min(int(w * l / 100), w - 1), min(int(h * t / 100), h - 1)
        r, b = max(l + 1, -(-w * r // 100)), max(t + 1, -(-h * b // 100))
        l, t, r, b = int(l), int(t), int(min(w, r)), int(min(h, b))
        tall = strips and (b - t) >= _TALL * (r - l) and _seen_scale(r - l, b - t) < _SMALL_SCALE
        return [(l, t + y0, r, t + y1) for y0, y1 in (_strip_boxes(r - l, b - t) if tall else [(0, b - t)])]

    def _info(cuts):
        l, t, r, _b = cuts[0]
        return {"size": (r - l, cuts[-1][3] - t), "scale": min(_seen_scale(c[2] - c[0], c[3] - c[1]) for c in cuts)}

    cuts = _cuts(w, h)
    if not box and len(cuts) == 1:
        return {"pieces": [_normalize_for_node(mime, data, max_bytes)], **_info(cuts)}
    try:
        with _BIG_PICTURE, _open_picture(data) as img:
            if img.size[0] * img.size[1] > _OPEN_MAX_PIXELS:         # a JPEG: decoded at a half, a quarter …
                img.draft(img.mode, _fit(*img.size, _OPEN_MAX_PIXELS // 4))
            img.load()
            up = _turned(img, _orientation(img))
            if up.size != (w, h):
                cuts = _cuts(*up.size)
            pieces = []
            for c in cuts:
                size = _fit(c[2] - c[0], c[3] - c[1], _SEEN_PIXELS if len(cuts) > 1 else _MAX_PDF_PAGE_PIXELS)
                # (`crop` refuses a part above the process-wide cap; a part to be shrunk is cut by `resize`)
                part = (up.crop(c) if size == (c[2] - c[0], c[3] - c[1])
                        else _plain(up).resize(size, box=c))
                pieces.append(_encoded(part))
    except Exception as e:
        if box:
            raise
        pretty_log("Vision Transcode", f"cannot cut {mime} into strips ({type(e).__name__}) — sending it whole",
                   level="WARNING", icon=Icons.WARN)
        return {"pieces": [_normalize_for_node(mime, data, max_bytes)], "size": (w, h), "scale": _seen_scale(w, h)}
    return {"pieces": pieces, **_info(cuts)}


def _said(value) -> str:
    """A value as it stands in a call named to the model."""
    return repr(str(value))


#: §4QE (slack-55bbb388): hosts whose links are posts or pages, never the image
#: itself (their images live on CDN hosts — pbs.twimg.com, *.cdninstagram.com,
#: *.fbcdn.net). A Threads share link was fetched twice: 429, and the HTML it
#: would have returned is refused anyway.
_POST_HOSTS = ("threads.com", "threads.net", "x.com", "twitter.com", "instagram.com",
               "facebook.com", "fb.com", "fb.watch", "tiktok.com")
_PAGE_LINK_ADVICE = ("vision_analysis reads image or PDF files only — it cannot open a web "
                     "page or a social-media post. If your tools include `browser`, take "
                     "browser(operation='screenshot', url=…, out_path='shot.png') and run "
                     "vision_analysis on that file; otherwise ask the user to paste the post's "
                     "text or attach a screenshot.")


def _host(url) -> str:
    from urllib.parse import urlparse
    try:
        return (urlparse(str(url)).hostname or "").lower()
    except ValueError:
        return ""


def is_post_link(url) -> bool:
    """True for a post/page link on a known social host — never an image file."""
    from urllib.parse import urlparse
    host = _host(url)
    if not any(host == h or host.endswith("." + h) for h in _POST_HOSTS):
        return False
    try:
        path = urlparse(str(url)).path.lower()
    except ValueError:
        path = ""
    return not path.endswith(_FILE_SUFFIXES)


def _page_link_refusal(url) -> str:
    """The refusal for a post/page link on a known social host, or "" — said
    BEFORE the fetch, so no request leaves for a page vision can never read."""
    if not is_post_link(url):
        return ""
    host = _host(url)
    return (f"Error: '{url}' is a {host} post/page link, not an image file — nothing was "
            f"downloaded. Do NOT retry it or search for it. {_PAGE_LINK_ADVICE}")


def _site_refused(url, status: int) -> str:
    """A 4xx/5xx from the REMOTE site (§4QE): it used to surface as
    `Vision API Error: Client error '429 …'` — the vision model blamed for a
    download it never saw, and "too many requests" booked as transient, so the
    model retried. Only a REFUSAL gets the `STATUS: BLOCKED` head (no strike):
    a 404/410 is usually a URL the model guessed (§4PC), and a 5xx is a server
    fault that may clear — both stay ordinary failures."""
    host = _host(url) or "the site"
    never = "the vision model was never reached"
    if status in (404, 410):
        return (f"Error (HTTP {status}): there is no file at this URL on {host}; {never}. "
                f"Do not try variants — find the image's real URL or ask the user for the file.")
    if status >= 500:
        return (f"Error (HTTP {status}): {host} failed to serve the file (a server fault, which "
                f"may clear); {never}.")
    return (f"STATUS: BLOCKED (HTTP {status}) — {host} refused the download; {never}. "
            f"A retry from here will not pass. If the link is a web page or a post rather "
            f"than the image itself, {_PAGE_LINK_ADVICE}")


# Raster budget for PDF pages: the 50 MB *file* cap cannot bound get_pixmap —
# a KB-sized vector PDF declaring a 10000x10000pt page allocates
# (w*zoom)·(h*zoom)·3 bytes (1.2 GB at 2x) per page. Cap pixels instead and
# derive the zoom per page; A4 at 2x is ~2M px, so normal documents keep the
# full 2x quality.
_MAX_PDF_PAGE_PIXELS = 4_000_000


_ACTIONS = frozenset({"describe_picture", "verify_ui", "graph_analysis",
                      "extract_text_picture", "extract_text_pdf"})
# The short names the model reaches for, mapped to the action they mean (the
# old fall-through answered them all with a generic caption — `ocr` got no
# transcription, `verify` no verdict).
_ACTION_ALIASES = {
    "describe": "describe_picture", "describe_image": "describe_picture", "caption": "describe_picture",
    "analyze": "describe_picture", "analyse": "describe_picture",
    "ocr": "extract_text_picture", "extract_text": "extract_text_picture", "read_text": "extract_text_picture",
    "verify": "verify_ui", "check_ui": "verify_ui",
    "graph": "graph_analysis", "chart": "graph_analysis", "chart_analysis": "graph_analysis",
    "pdf": "extract_text_pdf", "extract_pdf": "extract_text_pdf",
}


#: §5BG, scanned PDFs. Measured with both models' tokenizers on invented A4 pages: a letter 1,080 tokens, a contract
#: 1,330, 9-point print or a two-column paper 1,650, a ledger of 60 rows 2,200 (Muse) to 3,200 (Qwen). Ten pages in 4,096
#: tokens were cut. Five pages have 2,048 each: about two minutes when all is used, inside the call's 300 s.
PDF_PAGES_TEXT = 5
PDF_PAGES_MOST = 10
TEXT_TOKENS = 10240
ANSWER_TOKENS = 4096
_PAGE_MARK = re.compile(r"^[\s*#_>-]*\[Page (\d+)\b", re.M | re.I)


def _page_range(page, pages, default: int):
    """(first page, how many), or None for what is no page. A filled-in empty value (`nothing_said`, 0) counts as not
    given; "6-10", in either argument, is the pages 6 to 10."""
    def number(value, fallback):
        if nothing_said(value) or value is True:
            return fallback
        try:
            n = int(float(str(value).strip().strip("'\"")))
        except (ValueError, OverflowError):          # words, nan, inf
            return None
        return n if n >= 1 else fallback if n == 0 else None
    for value in (pages, page):
        m = re.fullmatch(r"['\"\s]*(\d+)\s*(?:-|–|to)\s*(\d+)['\"\s]*", str(value))
        if m:
            a, b = int(m[1]), int(m[2])
            return (a, b - a + 1) if 1 <= a <= b else None
    first, count = number(page, 1), number(pages, default)
    return None if first is None or count is None else (first, count)


def _pdf_pages(data, first: int, count: int, box=None) -> dict:
    """``pieces`` (JPEG) of the pages ``first`` … of a PDF, ``total``, and ``text``: the page after them has a text
    layer. With ``box`` (percent) only that part of each page, drawn finer."""
    import pymupdf
    doc = pymupdf.open(stream=data, filetype="pdf")
    try:
        if doc.needs_pass:
            return {"locked": True}
        total, pieces = len(doc), []
        for i in range(first - 1, min(total, first - 1 + count)):
            page = doc.load_page(i)
            r, clip = page.rect, None
            if box:
                clip = r = pymupdf.Rect(r.x0 + r.width * box[0] / 100, r.y0 + r.height * box[1] / 100,
                                        r.x0 + r.width * box[2] / 100, r.y0 + r.height * box[3] / 100)
            # Zoom from a PIXEL budget, not a fixed 2x (see
            # _MAX_PDF_PAGE_PIXELS): caps the raster allocation
            # per page regardless of declared page size.
            pts = max(1.0, float(r.width) * float(r.height))
            zoom = min(4.0 if box else 2.0, (_MAX_PDF_PAGE_PIXELS / pts) ** 0.5)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip)
            pieces.append(("image/jpeg", pix.tobytes("jpeg")))
        after = first - 1 + len(pieces)
        return {"pieces": pieces, "total": total,
                "text": bool(after < total and pieces and doc.load_page(after).get_text().strip())}
    finally:
        doc.close()


def _pages_said(first: int, last: int) -> str:
    return f"page {first}" if first == last else f"pages {first}-{last}"


def _smaller_parts(box) -> list:
    """The upper and the lower half of a part (percent), as `region` values with a small overlap; [] for a part so low
    that it cannot be too much text: there the model repeats itself, and a smaller part ends the same way."""
    l, t, r, b = box
    if b - t < 40:
        return []
    mid = (t + b) / 2
    return [f"{l:g},{t:g},{r:g},{mid + 2:g}", f"{l:g},{mid - 2:g},{r:g},{b:g}"]


_PART_UNREAD = ("the end of this part is missing, and a smaller part will not help: do NOT read it again, and say that this part "
                 "could not be read to its end")


def _pdf_note(action, target, first, last, total, *, cut, answer, region, box, text_layer, is_url, prompt) -> str:
    """What was read of the PDF and the exact next call, so that following the notes ends at the last page. A cut
    answer goes on from the page it was cut in; one that ends in its own first page gets fewer pages, then parts of the
    page: the same call again would be cut at the same place."""
    def call(**more):
        return f"vision_analysis(action='{action}', target={_said(target)}, " + ", ".join(
            f"{k}={v!r}" for k, v in more.items()) + ")" + (" with the same prompt" if prompt else "")
    what = f"of the {total} pages of this PDF, {_pages_said(first, last)} went into this look"
    if region:
        what += f", only the part {_said(region)}"
    going_on = f" After that go on with page={last + 1}." if last < total else ""
    if cut and action.startswith("extract_text"):
        if region:
            below = " Then read what is below this part, if you have not." if box[3] < 95 else ""
            parts = _smaller_parts(box)
            if not parts:
                return f"\nNOTE: {what}, and the answer was CUT at its length limit: {_PART_UNREAD}.{below}{going_on}"
            return (f"\nNOTE: {what}, and the answer was CUT at its length limit: the end of this part is missing. Read "
                    f"it in two smaller parts: {call(page=first, region=parts[0])}, then region='{parts[1]}'.{below}{going_on}")
        reached = first
        for m in _PAGE_MARK.finditer(answer):        # one after the other: a page may print "[Page 90]" itself
            if int(m.group(1)) == reached + 1 <= last:
                reached += 1
        if reached > first:
            return (f"\nNOTE: {what}, but the answer was CUT at its length limit inside page {reached}: pages up to "
                    f"{reached - 1} are complete. Go on with {call(page=reached)}, which reads page {reached} again "
                    f"from its start.")
        if last > first:
            return (f"\nNOTE: {what}, but the answer was CUT at its length limit. Read fewer pages at a time: "
                    f"{call(page=first, pages=(last - first + 1) // 2)}.")
        return (f"\nNOTE: {what}, and the answer was CUT at its length limit: the end of the page is missing. Read "
                f"the page in two parts: {call(page=first, region='top half')}, then region='bottom half'.{going_on}")
    note = "" if first == 1 and last == total and not region else f"\nNOTE: {what}."
    if cut:
        note += ("\nNOTE: this answer was cut at its length limit, so it may be incomplete. Ask a narrower question, "
                 "or look at fewer pages with page= and pages=.")
    if last < total and not region:
        note += f" For the next pages: {call(page=last + 1)}."
        if text_layer and not is_url:
            note += (f" (Page {last + 1} has a text layer: file_system(operation='read_chunked', path={_said(target)}, "
                     f"page={last + 1}) reads it faster and exactly.)")
    elif last == total and first > 1:
        note += " That was the last page."
    return note


def _tiff_page(mime, data, page: int) -> tuple:
    """(mime, data, pages): one page of a TIFF that holds several (a scanner's file); a TIFF of one page as it is."""
    try:
        with _BIG_PICTURE, _open_picture(data) as img:
            total = int(getattr(img, "n_frames", 1))
            if page == 1 or page > total:
                return mime, data, total
            img.seek(page - 1)
            img.load()
            return (*_encoded(img), total)
    except Exception:  # noqa: BLE001 — damaged: told where the picture is prepared
        return mime, data, 1


def _picture_note(target, got, region, box) -> str:
    """What the model did not see of a picture as it is: strips, or a scale at which small text is lost."""
    if not got.get("size"):
        return ""
    (w, h), n, scale = got["size"], len(got["pieces"]), got["scale"]
    what = f"{_said(target)}" + (f", part {_said(region)}," if region else "") + f" is {w}x{h} pixels"
    l, t, r, b = box or (0, 0, 100, 100)
    side = _seen_scale(w, h)                         # a part of this share of both sides is seen at full size
    part = f"{int(l)},{int(t)},{max(int(l) + 1, int(l + (r - l) * side))},{max(int(t) + 1, int(t + (b - t) * side))}"
    small = (f"the model saw it at about {round(scale * 100)}% of its size, so small text may be missed or misread. A "
             f"smaller part is seen at full size: call again with region='{part}' (left,top,right,bottom in percent) or "
             "another part of that size")
    if n > 1:
        return f"\nNOTE: {what}, too tall for one look: it was read in {n} strips from top to bottom" + (
            f"; {small}." if scale < _SMALL_SCALE else ".")
    return f"\nNOTE: {what}: {small}." if scale < _SMALL_SCALE else ""


#: the most bytes read of one picture or PDF
MAX_VISION_BYTES = 50 * 1024 * 1024


async def _fetch_target(target, tor_proxy):
    """{"data", "mime", "is_pdf", …} of a picture or PDF at an address, or the refusal (a str)."""
    # SSRF guard (shared): block internal/metadata hosts before fetch.
    from ..utils.helpers import url_ssrf_reason
    from ..utils.egress_guard import resolve_egress_proxy, socks5h as _eg_socks5h, async_client as _eg_client
    # Fail-closed like the download (§4P), and the guard WITHOUT a
    # host-side DNS lookup over Tor (§4LM): resolving first sent the
    # target's name to the local resolver in cleartext.
    proxy_url = resolve_egress_proxy(tor_proxy, target)
    proxy_url = _eg_socks5h(proxy_url)       # §4XC: any case of the scheme (SOCKS5:// slipped past)
    _ssrf_resolve = not bool(proxy_url)

    def _url_ssrf_reason(u):
        return url_ssrf_reason(u, resolve=_ssrf_resolve)
    _ssrf = _url_ssrf_reason(target)
    if _ssrf:
        return f"Error: {_ssrf}"
    _page = _page_link_refusal(target)
    if _page:
        return _page

    # Same 50 MB ceiling as the local-file branch — STREAM with a byte
    # cap so a multi-GB URL can't OOM the host before the cap is seen
    # (resp.content buffers the whole body regardless of size).
    file_bytes = None
    content_type = ""
    # follow_redirects OFF + manual hop loop: every redirect Location
    # is re-validated against the SSRF guard before it is fetched. The
    # previous auto-follow meant a public URL 302-redirecting to
    # 127.0.0.1 / 169.254.169.254 / a LAN host bypassed the original-
    # URL check above — the exact hole closed in tool_download_file
    # (2026-07-07); vision never got that fix until now.
    async with _eg_client(proxy=proxy_url, follow_redirects=False, timeout=60.0) as client:   # §4XC
        cur_url = target
        for _hop in range(_MAX_DOWNLOAD_REDIRECTS + 1):
            async with client.stream("GET", cur_url) as resp:
                _next, _rerr = _download_redirect_target(
                    resp.status_code, resp.headers, cur_url, _url_ssrf_reason)
                if _rerr:
                    return _rerr
                if _next is not None:
                    cur_url = _next
                    # a short link (t.co, bit.ly) landing on a post host
                    _page = _page_link_refusal(cur_url)
                    if _page:
                        return _page
                    continue  # closes this stream, fetches the validated hop
                if resp.status_code >= 400:
                    from .outcome import ToolOutcome
                    return ToolOutcome.failed(_site_refused(cur_url, resp.status_code),
                                              world_changed=False,
                                              reason_code="vision_site_refused")
                _cl = resp.headers.get("content-length")
                try:
                    if _cl and int(_cl) > MAX_VISION_BYTES:
                        return f"Error: '{target}' is {int(_cl)//(1024*1024)} MB; vision refuses files >{MAX_VISION_BYTES//(1024*1024)} MB to avoid host OOM."
                except (TypeError, ValueError):
                    pass  # garbage Content-Length — the streamed cap below still applies
                _buf = bytearray()
                async for _chunk in resp.aiter_bytes():
                    _buf.extend(_chunk)
                    if len(_buf) > MAX_VISION_BYTES:
                        return f"Error: '{target}' exceeds the {MAX_VISION_BYTES//(1024*1024)} MB vision cap (server omitted/exceeded Content-Length)."
                file_bytes = bytes(_buf)
                content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                break
        else:
            return "Error: too many redirects while fetching the image (possible redirect loop)."
    is_pdf = (content_type == "application/pdf"
              or target.lower().split('?')[0].endswith('.pdf')
              or (file_bytes or b"")[:5] == b"%PDF-")
    if not is_pdf:
        # Type from CONTENT first, header second — same policy the
        # local branch got in the hardening pass but the URL branch
        # never did: a server answering with a wrong/absent
        # Content-Type used to ship arbitrary bytes (HTML error page)
        # to the vision model to hallucinate over.
        _sniffed = _sniff_image_mime(file_bytes[:16] if isinstance(file_bytes, (bytes, bytearray)) else b"")
        if _sniffed:
            content_type = _sniffed
        elif content_type in ("text/html", "application/xhtml+xml"):
            # §4QE: say what it IS — a page — and what to do instead
            return (f"Error: '{target}' is a web page ({content_type}), not an image "
                    f"or PDF. Do NOT retry it. {_PAGE_LINK_ADVICE}")
        elif not content_type.startswith("image/"):
            return f"Error: '{target}' returned content-type '{content_type or 'unknown'}', not an image or PDF."
        elif content_type in _SNIFFABLE_MIMES:
            # Header claims a sniffable raster type but the bytes carry
            # no image signature — mislabeled response, refuse it.
            return (f"Error: '{target}' claims content-type '{content_type}' but the "
                    f"downloaded bytes carry no image signature — refusing to send "
                    f"non-image data to the vision model.")
    return {"data": file_bytes, "mime": content_type, "is_pdf": is_pdf, "how": "", "note": ""}


async def _read_target(target, sandbox_dir):
    """The same for a file of the sandbox. ``how``: the command that converts it, should it need one."""
    from ..utils.host_paths import outer_root
    from ..utils.logging import requester_is_member
    note = how = mime_type = ""
    path = _get_safe_path(sandbox_dir, target)
    # Root fallback: when a project is active, sandbox_dir is scoped to
    # <root>/projects/<id>/, but the image may have been written by a
    # tool that stays at the sandbox root (e.g. browser screenshots).
    # As a READ-only tool, vision can safely look at the root too, so
    # it finds images regardless of which tool produced them.
    if not path.exists() and sandbox_dir is not None and Path(sandbox_dir).parent.name == "projects":
        root_path = _get_safe_path(Path(sandbox_dir).parent.parent, target)
        if root_path.exists():
            path = root_path
    if not path.exists() and not requester_is_member():
        # §5BG: the owner names a picture of a project from outside it; one file of that name is the one meant
        found = await asyncio.to_thread(in_projects, sandbox_dir, target)
        names = ["/" + f.relative_to(outer_root(sandbox_dir)).as_posix() for f in found]
        if len(found) == 1:
            path = found[0]
            note = f"\nNOTE: '{target}' was read from a project's folder: {names[0]}."
        elif found:
            return (f"Error: File '{target}' is not in this folder, and more than one project has a file of that "
                    f"name: {', '.join(names)}. Call again with the path of the one that is meant.")
    if not path.exists() and sandbox_dir is not None:
        # the other spellings the image tool accepts (a macOS screenshot's no-break space): the same file opens here
        from .image_gen import _resolve_reference
        try:
            path = await asyncio.to_thread(_resolve_reference, target, sandbox_dir)
        except (ValueError, OSError):
            pass
    if not path.exists():
        pretty_log("Vision Error", f"not found: {str(target)[:72]}", level="WARNING", icon=Icons.WARN)
        return f"Error: File '{target}' not found. Use the `file_system` tool with operation='list_files' to check the sandbox directory."

    # Hard cap PDFs / images at 50 MB. Without this an attacker
    # (or the model itself) could feed a 1 GB PDF and OOM the host —
    # PyMuPDF's get_pixmap rasterises pages at 2× zoom into JPEG.
    # §4XC M3: ONE open — no symlink at any component below the
    # sandbox root, a regular file only, at most cap+1 bytes. The old
    # `path.stat()` then `path.read_bytes()` re-walked the path: a
    # container loop swapping `shot.png` for a link between the two
    # described a host file to the model, or read /dev/zero unbounded.
    from ..utils.host_paths import read_capped, sandbox_boundary
    try:
        file_bytes = await asyncio.to_thread(
            read_capped, path, MAX_VISION_BYTES + 1, root=sandbox_boundary(sandbox_dir))
    except (OSError, ValueError) as _rx:
        pretty_log("Vision Error", f"unsafe or unreadable: {str(target)[:60]}",
                   level="WARNING", icon=Icons.WARN)
        return (f"Error: '{target}' could not be read as a regular file inside the sandbox "
                f"({_rx.__class__.__name__}) — a symbolic link, a device or a FIFO is refused.")
    if len(file_bytes) > MAX_VISION_BYTES:
        return (f"Error: '{target}' is over {MAX_VISION_BYTES // (1024*1024)} MB; vision tool "
                f"refuses files >{MAX_VISION_BYTES // (1024*1024)} MB to avoid host OOM.")
    is_pdf = (str(path).lower().endswith('.pdf')
              or (file_bytes or b"")[:5] == b"%PDF-")
    if not is_pdf:
        # Type from CONTENT first (magic bytes), the ORIGINAL target
        # name second — sniffing catches images with a wrong/absent
        # extension, and the name check keeps odd-but-legit types
        # (e.g. SVG) working. A file that is neither is refused
        # instead of being labelled image/jpeg and shipped to the
        # vision model to hallucinate over.
        mime_type = _sniff_image_mime(file_bytes[:16] if isinstance(file_bytes, (bytes, bytearray)) else b"")
        if not mime_type:
            mime_type, _ = mimetypes.guess_type(str(target))
            if not mime_type or not mime_type.startswith("image/"):
                return (
                    f"Error: '{target}' does not look like an image (no image "
                    f"signature; guessed type: {mime_type or 'unknown'}). "
                    f"vision_analysis reads images and PDFs — for a text file "
                    f"use file_system(operation='read') instead."
                )
        how = "" if mime_type in _NODE_SAFE_MIMES else _convert_command(sandbox_dir, path)
    return {"data": file_bytes, "mime": mime_type, "is_pdf": is_pdf, "how": how, "note": note}


def _strip_prefix(target) -> str:
    # Strip these ONLY as a leading prefix — str.replace() would also clobber
    # the substring mid-path (e.g. "assets/sandbox/logo.png").
    t = str(target)
    if t.startswith("/api/download/"):
        t = t[len("/api/download/"):]
    if t.startswith("/sandbox/"):
        t = t[len("/sandbox"):]  # keep the leading slash: /sandbox/x → /x
    return t


async def tool_vision_analysis(action: str = None, target: str = None, llm_client=None, sandbox_dir: Path = None, tor_proxy: str = None, prompt: str = None, **kwargs):
    if not action or not target:
        return "SYSTEM ERROR: The 'action' and 'target' parameters are MANDATORY."
    # Normalize the action the same way prompt aliases are healed below:
    # "Verify_UI" / "verify-ui" must not silently fall into the generic
    # else-branch and return a caption where a verdict was asked for.
    action = str(action).strip().lower().replace("-", "_")
    action = _ACTION_ALIASES.get(action, action)
    # §4LM: an unknown action used to fall through to "Analyze the image."
    # and return a normal caption — `ocr` / `verify` got a description where
    # text or a verdict was asked for, and it still counted as a look.
    if action not in _ACTIONS:
        return ("SYSTEM ERROR: unknown vision_analysis action "
                f"'{action}'. Use one of: {', '.join(sorted(_ACTIONS))}.")
    # 72, not 30: the old cap cut real filenames mid-word in the operator
    # stream ("pinball_render_chec") — the target IS the signal here.
    pretty_log("Vision", f"{action} -> {str(target)[:72]}", icon=Icons.TOOL_DEEP)

    # Accept the aliases the model reaches for (same healing policy as
    # file_system): the custom instruction usually lands in one of these.
    prompt = next((p if isinstance(p, str) else str(p) for p in (prompt, *(kwargs.get(k) for k in (
        "question", "query", "text", "instruction"))) if not nothing_said(p)), None)

    # verify_ui is a targeted claim-check, not a caption — without the
    # question there is nothing to verify. Fail fast, before any file I/O.
    if action == "verify_ui" and not prompt:
        return (
            "SYSTEM ERROR: action='verify_ui' requires 'prompt' — the specific "
            "question or claim to check against the image. Example: "
            "prompt='Is the ball inside the main play area (left of the "
            "launcher channel), or still inside the channel? Give its "
            "approximate position.'"
        )

    targets = [_strip_prefix(t) for t in picture_targets(target)]
    if not targets:
        return "SYSTEM ERROR: The 'action' and 'target' parameters are MANDATORY."
    if len(targets) > MAX_PICTURES:
        return (f"Error: {len(targets)} pictures in one call; at most {MAX_PICTURES} go into one look. Nothing was looked "
                f"at. Call again with {MAX_PICTURES} or fewer, and once more for the rest.")
    several = len(targets) > 1
    target = targets[0] if not several else ", ".join(targets)
    region = None if _no_region(kwargs.get("region")) else kwargs.get("region")
    box = _region_box(region) if region else None
    if region and not box:
        return f"Error: region {_said(region)} is not understood. Use one of: {_REGION_FORMS}."
    reads_text = action.startswith("extract_text")
    asked = _page_range(kwargs.get("page"), kwargs.get("pages"), PDF_PAGES_TEXT if reads_text else PDF_PAGES_MOST)
    if asked is None:
        return "Error: `page` (the first page) and `pages` (how many) are whole numbers from 1."
    first, count = asked
    count = 1 if box else min(count, PDF_PAGES_MOST)

    same_prompt = " with the same prompt" if prompt else ""
    is_pdf = False
    pdf = {}
    sent = []                                   # [(label or "", mime, bytes)]
    picture_note = ""

    try:
        for name in targets:
            is_url = name.lower().startswith(("http://", "https://"))
            got = await (_fetch_target(name, tor_proxy) if is_url else _read_target(name, sandbox_dir))
            if isinstance(got, str):
                return got
            picture_note += got["note"]
            if got["is_pdf"] and several:
                return (f"Error: '{name}' is a PDF; a PDF goes alone. Nothing was looked at. Call again with the pictures "
                        f"only, and once with target={_said(name)}.")
            # PDF rasterisation is gated on the file ACTUALLY being a PDF.
            # Previously `action='extract_text_pdf'` forced this branch for ANY
            # target, so calling it on an image REPLACED the already-extracted
            # image data with a doomed pymupdf parse. For a non-PDF target that
            # action is now just a prompt choice (OCR over the image).
            if got["is_pdf"]:
                is_pdf = True
                try:
                    pdf = await asyncio.to_thread(_pdf_pages, got["data"], first, count, box)
                except ImportError:
                    return "Error: PyMuPDF is not installed."
                except Exception as e:
                    return f"Error processing PDF: {e}"
                if pdf.get("locked"):
                    return (f"Error: '{name}' is protected with a password, so its pages cannot be read. Do NOT retry; ask "
                            "the user for an open copy.")
                if pdf["total"] and first > pdf["total"]:
                    return (f"Error: '{name}' has only {pdf['total']} page(s); page {first} does not exist. Do NOT ask for "
                            "a higher page.")
                sent = [(f"[Page {first + i}]" if pdf["total"] > 1 else "", *piece)
                        for i, piece in enumerate(pdf["pieces"])]
                continue
            if got["mime"] == "image/tiff" and several:
                _m, _d, total = await asyncio.to_thread(_tiff_page, got["mime"], got["data"], 1)
                if total > 1:
                    picture_note += (f"\nNOTE: '{name}' has {total} pages; only its first page was in this look. Its other "
                                     f"pages: vision_analysis(action='{action}', target={_said(name)}, page=2).")
            elif got["mime"] == "image/tiff":
                got["mime"], got["data"], total = await asyncio.to_thread(_tiff_page, got["mime"], got["data"], first)
                if first > total:
                    return (f"Error: '{name}' has only {total} page(s); page {first} does not exist. Do NOT ask for a higher "
                            "page.")
                if total > 1:
                    picture_note += f"\nNOTE: this file has {total} pages; this look was page {first} (give page={first} with a region of it)." + (
                        f" For the next one: vision_analysis(action='{action}', target={_said(name)}, page={first + 1}){same_prompt}."
                        if first < total else " That was the last page.")
            try:
                pic = await asyncio.to_thread(_prepare_picture, got["mime"], got["data"], box, not several,
                                              min(_NODE_MAX_BYTES, _REQUEST_BYTES // len(targets)))
            except Exception as e:  # noqa: BLE001 — a part of a picture that does not open
                return (_undecodable(got["mime"], name, got["how"])
                        or f"Error: no part of '{name}' could be cut out, the picture does not open here ({e}). It is "
                           "probably damaged or incomplete; do NOT retry with another region.")
            _bad = _undecodable(pic["pieces"][0][0], name, got["how"])
            if _bad:
                return _bad
            n = len(pic["pieces"])
            for i, piece in enumerate(pic["pieces"], 1):
                label = (f"[Strip {i} of {n}]" if n > 1 else
                         f"[Picture {len(sent) + 1}: {' '.join(name.split())[:200]}]" if several else "")
                sent.append((label, *piece))
            picture_note += _picture_note(name, pic, region, box)

        if not sent:
            return "Error: No valid image data extracted."

        sys_prompt = "You are an advanced Vision AI. Analyze the images carefully and provide the exact requested information."
        if action == "graph_analysis":
            default_prompt = "Analyze this graph/chart. Extract key data points, trends, legends, and conclusions."
        elif action == "describe_picture":
            default_prompt = "Describe this image in high detail. Mention objects, text, people, colors, and layout."
        elif action == "extract_text_picture":
            default_prompt = "Extract all text from this image exactly as written (OCR)."
        elif action == "extract_text_pdf":
            default_prompt = "Extract all text and describe any diagrams from these document pages exactly as written."
        else:
            default_prompt = "Analyze the image."

        if action == "verify_ui":
            # Verdict-shaped: the caller's question is answered strictly from
            # the pixels, in a fixed JSON schema, so the answer can feed both
            # the agent's own loop and the verifier's evidence set. A generic
            # caption structurally cannot do this — the 2026-07-31 pinball
            # session burned 5 describe_picture round-trips inferring a
            # yes/no from prose (and the late verifier refuted the turn
            # because the coordinates it claimed were "not found in the
            # vision" output).
            sys_prompt = (
                "You are a meticulous UI auditor. Judge ONLY what is actually "
                "visible in the image(s) — never what the caller hopes or "
                "expects to see."
            )
            final_prompt = (
                "Answer the QUESTION strictly from the pixels of the image(s).\n\n"
                f"QUESTION:\n{prompt}\n\n"
                "Respond ONLY with a JSON object:\n"
                "{\n"
                '  "answer": "YES" | "NO" | "UNCERTAIN" | "<the specific value asked for>",\n'
                '  "confidence": 0.0-1.0,\n'
                '  "evidence": "one sentence describing exactly what you see that supports the answer",\n'
                '  "details": "positions/coordinates/colors/text relevant to the question, if applicable",\n'
                # §4XO run 2 (assembly task): the look saw "some triangles appear mis-oriented/stretched (rendering
                # artifacts)" in `details` and still said false ("false only when the content is present") — the
                # model trusted the verdict and shipped run 1's torn terrain again; run 4: "blocks over blue gaps" (sky
                # through missing top faces) was described and still false — see-through surfaces are named
                # §4VK: a verdict the reply can be checked against, whatever way the question was put —
                # 16faf8b4 replied "the engine UI renders" after this check had seen a solid black window
                '  "shows_problem": true | false\n'
                "}\n"
                "`shows_problem` is true when the image does NOT show what the question is checking for: an "
                "unexpected error or crash, a blank / black / empty area where that content should be, a "
                "loading screen or spinner still showing, or the thing asked about not there at all (no "
                "window, a different page). An error, empty or loading screen that IS what the question asks "
                "to see is not a problem. It is ALSO true when what was asked about is there but drawn wrong: "
                "torn, stretched or missing triangles / faces, holes where the sky or background shows THROUGH a "
                "surface that should be solid (ground, walls), garbled geometry, flicker bands or other "
                "rendering defects — name the defect in `evidence`. False only when the content asked about is "
                "visibly present and drawn cleanly.\n"
                "If the image cannot answer the question (blank frame, loading "
                "screen, a start MENU instead of the running app), answer "
                "UNCERTAIN and say why in `evidence` — do NOT guess."
            )
        else:
            final_prompt = prompt if prompt else default_prompt
        # §5BG: what the pictures are, when there is more than one
        if is_pdf and pdf["total"] > 1:
            final_prompt += (f"\n\nEach picture is one page of a PDF of {pdf['total']} pages; the line before it gives the page's "
                             "number.")
            if reads_text:
                final_prompt += (" Begin the text of every page with that line, for example [Page "
                                 f"{first}], also when the page is blank.")
        elif several:
            final_prompt += (f"\n\nThere are {len(sent)} pictures, in the order of the request; the line before each gives its "
                             "number and file name. Name the picture you speak about by its file name.")
        elif len(sent) > 1:
            final_prompt += (f"\n\nThis is ONE tall picture, cut into {len(sent)} strips from top to bottom. Each strip begins "
                             "with the last lines of the strip before it: do not count or write those twice, and answer "
                             "for the whole picture.")
        if box:
            final_prompt += "\n\nYou see only one part of the picture."
        if _VISION_NO_THINK:
            final_prompt += "\n\n/no_think"

        content_array = [{"type": "text", "text": final_prompt}]
        for label, mime, raw in sent:
            if label:
                content_array.append({"type": "text", "text": label})
            b64 = base64.b64encode(raw).decode("utf-8")
            content_array.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        payload = {
            "model": "default", # Will be overridden in routing
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content_array}
            ],
            "temperature": 0.1,
            "max_tokens": TEXT_TOKENS if reads_text else ANSWER_TOKENS
        }
        if _VISION_NO_THINK:
            # Hard-switch companion to the /no_think soft-switch above —
            # without it a thinking vision model spends the whole budget on
            # the <think> prelude and content comes back empty (the exact
            # silent failure that kept the verifier's VISUAL gate inert, and
            # that emptied five of six live captions on 2026-09-24).
            payload["chat_template_kwargs"] = _no_think_kwargs()

        # Bounded (§4LM): the vision node is the single main llama slot, and
        # the client default is 1200 s. A no-think caption takes seconds; a
        # 4096-token cap hit ~45 s.
        # §5BA: queue_wait — a batch of pictures waits its turn on the node as long as the line needs
        resp_data = await llm_client.chat_completion(payload, use_vision=True, timeout=_VISION_TIMEOUT_S, queue_wait=True)
        # `.get("content", "")` returns None when the key exists with a null
        # value (some OpenAI-compatible servers do that) → the concat below
        # would TypeError and a SUCCESS gets reported as an error. Coerce.
        analysis = (resp_data["choices"][0]["message"].get("content") or "")
        # §4YI: the node's reasoning ran into its answer — the answer is what follows the tag (not one quoted from the
        # picture: "`if '</think>' in s:`")
        analysis = re.split(r"(?<![`'\"\w])</think>(?![`'\"])", analysis)[-1].lstrip() if (
            "</think>" in analysis and "<think>" not in analysis) else analysis
        # An empty answer must not ship under a success banner: live req
        # 2c5ec4b5 got "" back from a contended node and the agent had to
        # NOTICE the emptiness itself before retrying (57s lost). Name the
        # failure so the retry decision has signal — and name the RIGHT
        # failure: an empty answer whose generation stopped on the token
        # cap (`finish_reason == "length"`) is the model thinking past its
        # budget, which a retry of the same call reproduces exactly (live
        # 2026-09-24: 44 s × 5 retries on one request). Only an empty
        # answer that did NOT hit the cap is contention worth one retry.
        if not analysis.strip():
            from .outcome import ToolOutcome
            pretty_log("Vision Error", f"EMPTY answer for {str(target)[:72]}"
                       + (" (token cap)" if _hit_token_cap(resp_data) else ""),
                       level="WARNING", icon=Icons.WARN)
            if _hit_token_cap(resp_data):
                return ToolOutcome.failed(
                    "Vision API Error: the vision model spent its whole token "
                    "budget reasoning and returned NO answer (finish_reason="
                    "length). Do NOT retry this call — the same call gives "
                    "the same result. You have NOT seen this image: tell the "
                    "user it could not be read, and do not describe its content.",
                    world_changed=False, reason_code="vision_thinking_cap")
            return ToolOutcome.failed(
                "Vision API Error: the vision node returned an EMPTY result "
                "(node contention or truncation — the image itself was "
                "readable). Retry the same call once; if it stays empty, "
                "the node is unhealthy.",
                world_changed=False, reason_code="vision_empty_result")
        # Truncation must never be silent (same policy as file listings): a
        # 50-page PDF analysed as if complete misleads every downstream step.
        cut = _hit_token_cap(resp_data)
        if is_pdf:
            page_note = _pdf_note(action, target, first, first + len(sent) - 1, pdf["total"], cut=cut, answer=analysis,
                                  region=region, box=box, text_layer=pdf["text"], is_url=is_url, prompt=prompt)
        elif cut:
            page_note = "\nNOTE: this answer was cut at its length limit, so it is incomplete. " + (
                "Look at fewer pictures in one call." if several else
                "Read it in two smaller parts: call again{0} with region='{1}', then with region='{2}'.".format(
                    same_prompt, *_smaller_parts(box)) if box and _smaller_parts(box) else
                _PART_UNREAD[0].upper() + _PART_UNREAD[1:] + "." if box else
                f"Read the picture in two parts: call again{same_prompt} with region='top half', then with region='bottom half'.")
        else:
            page_note = ""
        page_note += picture_note
        # §4LM: a caption is CONTENT — it may quote "Traceback", "EXIT CODE: 2"
        # or "SYSTEM ERROR" off a screenshot. Declared OK so no text sniffer
        # re-reads a description of an error as this call failing.
        from .outcome import ToolOutcome
        if action == "verify_ui":
            if not _has_verdict(analysis) and _hit_token_cap(resp_data):
                # review: reasoning to the cap reproduces on a retry — the thinking-cap rule, not "retry once"
                return ToolOutcome.failed(
                    "Vision API Error: the vision model spent its whole token budget reasoning and returned NO "
                    "verdict (finish_reason=length). Do NOT retry this call — the same call gives the same result. "
                    "You have NOT got an answer: say the picture could not be checked.",
                    world_changed=False, reason_code="vision_thinking_cap")
            if not _has_verdict(analysis):
                # §4XO run 4 (trees task): the node answered with 4,000+ chars of its own reasoning ("Thinking
                # Process: …") and no JSON verdict; shipped as OK, the model read "cut off midway but confirmed"
                pretty_log("Vision Error", f"verify_ui answered without a verdict for {str(target)[:60]}",
                           level="WARNING", icon=Icons.WARN)
                return ToolOutcome.failed(
                    "Vision API Error: verify_ui got NO verdict — the vision model answered with its reasoning "
                    "instead of the JSON answer. You have NOT got an answer to the question: do not read one into "
                    "it. Retry the same call once; if it fails again, say the picture could "
                    "not be checked.", world_changed=False, reason_code="vision_no_verdict")
            _log_verdict(target, analysis)                         # §4XQ-8: the answer, in the durable log
            if _shows_problem(analysis):
                _n_no = _count_problem_look()
                # §4XO run 4 (player task): vision said "garbled: large flat faces float over an empty blue void";
                # the model thought "the tests read the actual data, so the code is correct" and closed the task
                # §4XO run 8: replayed on the live model (trees step, 6 samples per arm): the old last sentence led
                # to an investigation 3/6 ("preview lighting, accept it" otherwise), this one 6/6
                page_note += ("\nNOTE: this check SAW A PROBLEM. Tests that read data or a clean page load do not "
                              "clear it — they passed on broken renders before. Do not explain it away: a guessed "
                              "harmless cause (lighting, a preview page, transparency, the camera angle) is not a "
                              "check, and a look from another viewpoint does not clear it. Find the cause (read the "
                              "code that draws it, or measure the pixels), then fix it and look again from the SAME "
                              "view, or report it as not working.")
                if _n_no >= REPEAT_NO_LOOKS:
                    # §4XQ-6 (reqs c43fa313, 07657b05: 6+ looks said "no animals" / "no flame" while a pixel count
                    # saw 10,917 cow pixels and the cause was a gravity line — 15 minutes of looking again)
                    page_note += (f"\nNOTE: {_n_no} looks this request saw a problem. Another look will not tell "
                                  "you why: MEASURE the state instead — log the object's positions or values over a "
                                  "few frames, read the pixel at its projected point, or draw one big solid test "
                                  "shape — and read the code behind the assumption you are making.")
            return ToolOutcome.ok("UI VERIFICATION RESULT (judged from pixels only):\n" + analysis + page_note,
                                  world_changed=False)
        # Moment-of-use steer (same pattern as browser's PRE_INTERACTION /
        # RENDER_CHECK lines): the prompt-level guidance loses to habit and
        # to auto-learned lessons that embed the old caption workflow — a
        # tip on the RESULT lands exactly when the agent is mid-decision.
        # Only for bare describe_picture: a caller-supplied prompt already
        # targeted the question.
        tip = ""
        if action == "describe_picture" and not prompt:
            tip = (
                "\nTIP: if you were checking for something SPECIFIC (does X "
                "render? is the ball past the wall?), call "
                "action='verify_ui' with prompt='<your exact question>' — "
                "it returns a JSON verdict {answer, confidence, evidence, "
                "details} instead of a caption that may omit the detail "
                "you need."
            )
        return ToolOutcome.ok("VISION ANALYSIS RESULT:\n" + analysis + page_note + tip, world_changed=False)

    except Exception as e:
        pretty_log("Vision Error", str(e), level="ERROR", icon=Icons.FAIL)
        from .outcome import ToolOutcome
        # The head is `Vision API Error:`, so `result_is_failure`'s anchored
        # `Error\b` never matches — 4 live hard failures reached the loop as
        # clean successes: no strike, no guard record, a competence SUCCESS
        # and world-changed credit.
        from ..core.llm import NodeSaturated, PictureRefused
        _which = f"NOT READ: {str(target)[:300]}. "
        if isinstance(e, NodeSaturated):
            # §5BA: "offline … does not support images" sent the model away from a node that only had a line
            return ToolOutcome.failed(
                f"Vision API Error: {_which}{e}. The picture is fine. Call vision_analysis again with this same target "
                "when the other pictures of this batch have their answers; do not describe it before that.",
                world_changed=False, reason_code="vision_node_busy")
        if isinstance(e, PictureRefused):
            # §5BG: it said "offline" and the reason was only in the log
            if several:
                return ToolOutcome.failed(
                    f"Vision API Error: {_which}The vision model's server is running and refused this look at {len(targets)} "
                    f"pictures ({e}). It does not say which picture is the cause. Do NOT send the same list again: look at "
                    "them one at a time to find it, then compare the others without it.",
                    world_changed=False, reason_code="vision_refused")
            return ToolOutcome.failed(
                f"Vision API Error: {_which}The vision model's server is running and refused this request ({e}). The same "
                "call gets the same answer: do NOT retry it. A picture that could not be processed is usually damaged or "
                "incomplete: say so, and do not describe it.",
                world_changed=False, reason_code="vision_refused")
        return ToolOutcome.failed(f"Vision API Error: {_which}{e}",
                                  world_changed=False,
                                  reason_code="vision_call_failed")
