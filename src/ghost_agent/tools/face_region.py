"""§4VQ — a face swap edits only the head, at full detail, and is put back.

``image_generation(keep_first=true)`` redraws the WHOLE first picture beside
its reference and returns it at about half the node's pixel budget (live
slack-af, 2026-11-26: a phone photo came back 577x768, the face ~100 px wide,
the body and background redrawn too). For a face swap only the head has to
change. This module finds the face (a small local detector, no model call),
cuts a square around the head out of the first picture and the face out of
the other, and after the render puts the redrawn square back into the
ORIGINAL picture with a soft edge. The head gets about 760 px of the render
instead of about 100, and every pixel outside the square is the original.

The detector is YuNet (``data/face_detection_yunet_2023mar.onnx``, 232 KB,
MIT licence, from the OpenCV model zoo), run with onnxruntime on the CPU.
Everything here is synchronous: call it through ``asyncio.to_thread``.
"""
from __future__ import annotations

import io
import math
import threading
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple, Union

from .subject_photos import COMBINED_GAP, COMBINED_HEIGHT, _on_white

MODEL_PATH = Path(__file__).with_name("data") / "face_detection_yunet_2023mar.onnx"
#: the detector's fixed input (square, the picture scaled to fit, top-left)
_NET_SIDE = 640
_STRIDES = (8, 16, 32)
#: a detection below this score is not a face (the model's own default is 0.6)
MIN_SCORE = 0.6
_NMS_IOU = 0.3

#: the square cut around the face, in face sizes: hair or a hat, the beard and
#: the neck have to be inside it (measured 2026-11-27: 2.6 on a seated man in a cap)
HEAD_SCALE = 2.6
#: the reference panel fills the strip's height (no white bands: the model
#: paints them over with more of the person, live 2026-11-27) and is this
#: narrow to this wide, as a share of the height. Narrow leaves the head square
#: more of the render (760 px against 650 at the wide end).
REFERENCE_ASPECT = (0.5, 0.75)
#: the reference's cut: this many face heights tall, at least this many face
#: widths wide, the face's middle this far down it
REFERENCE_TALL = 2.6
REFERENCE_MIN_WIDE = 1.4
REFERENCE_FACE_AT = 0.4
#: a face smaller than this (its longer side, in the picture's own pixels) has
#: too few pixels to enlarge: the square would be a blur
MIN_FACE_PX = 40
#: the square may cover at most this share of the picture's shorter side;
#: above it the whole-picture edit already gives the face most of the render
MAX_REGION_SHARE = 0.85
#: a second face at least this share of the main one's area: two people of
#: similar size, and nothing here can tell which one the user means
RIVAL_AREA_SHARE = 0.5
#: the picture is worked on at no more than this many pixels on its longer side
MAX_SIDE = 2048
#: the soft edge of the pasted square, as a share of its side
FEATHER_SHARE = 0.10
#: Where the head square ends in a render is found by REGISTRATION: every
#: width this far (share of the render's width) either side of where the strip
#: put the edge is tried, and the one whose cut matches the original best is
#: taken. (Looking for the edge itself failed four ways in review: a line in
#: the reference, a pillar in the photo, a white wall and a flat studio
#: backdrop were each taken for it; the model paints the white gap over.)
EDGE_SEARCH = 0.08
#: The square is put back only when that best width is this close to its
#: place. Measured 2026-11-27 on 12 renders: the 10 that kept the layout were
#: off by at most 0.6 % of the width; the 2 that moved it by 3.0 % and 4.6 %.
EDGE_TOLERANCE = 0.015
#: ...and when the match there is at least this: the correlation of the gray
#: values of the square's outer band (the soft edge's width), render against
#: original. Same 12 renders at their best width: kept layouts 0.974-0.989,
#: moved ones 0.863 and 0.939.
ALIGN_MIN = 0.95
#: The match needs something to match: the gray values of the head square's
#: outer band must spread at least this much (their standard deviation, 0-255),
#: or the photo is not edited head-only at all. Review 2026-11-27: on a band
#: this plain the redraw's own noise decides the match — faithful renders
#: scored 6/6 over the limit at a spread of 19, 5/6 at 15, 2/6 at 12, 0/6 at 8
#: (dark clothes on a dark backdrop, a night photo, a white wall). The photo
#: measured live had 85.
BAND_MIN_CONTRAST = 20.0
#: the size the match is measured at (finer was less stable on the moved renders)
_MATCH_SIDE = 128
#: detections kept before overlapping ones are merged (8,400 took 17 s in review)
_MAX_CANDIDATES = 200
#: the face changed at least this many times more than the rest of the square
#: when a swap applied (measured on the 10 renders that kept the layout: the 9
#: where it applied 2.45-4.38, the one that showed the old face 0.70)
FACE_CHANGED_RATIO = 1.5

Face = Tuple[float, float, float, float, float]          # score, x, y, w, h
Box = Tuple[int, int, int, int]                          # left, top, right, bottom

_session = None
_session_lock = threading.Lock()


def _net():
    """The detector, loaded once (onnxruntime is imported here, never at
    module import: it is heavy and most requests never need it)."""
    global _session
    if _session is None:
        with _session_lock:
            if _session is None:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.log_severity_level = 3
                _session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts,
                                                providers=["CPUExecutionProvider"])
    return _session


def _iou(a: Face, b: Face) -> float:
    ix = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    iy = max(0.0, min(a[2] + a[4], b[2] + b[4]) - max(a[2], b[2]))
    union = a[3] * a[4] + b[3] * b[4] - ix * iy
    return (ix * iy / union) if union > 0 else 0.0


def decode(outputs: dict, scale: float, min_score: float = MIN_SCORE) -> List[Face]:
    """The detector's raw outputs as faces in the PICTURE's pixels, best first,
    overlapping detections of one face reduced to the best. ``scale`` is
    picture pixels → network pixels."""
    import numpy as np
    found: List[Face] = []
    for s in _STRIDES:
        n = _NET_SIDE // s
        score = np.sqrt(np.clip(outputs[f"cls_{s}"][0, :, 0], 0, 1) * np.clip(outputs[f"obj_{s}"][0, :, 0], 0, 1))
        bb = outputs[f"bbox_{s}"][0]
        for i in np.nonzero(score >= min_score)[0]:
            row, col = divmod(int(i), n)
            cx, cy = (col + float(bb[i, 0])) * s, (row + float(bb[i, 1])) * s
            w, h = float(np.exp(bb[i, 2])) * s, float(np.exp(bb[i, 3])) * s
            face = (float(score[i]), (cx - w / 2) / scale, (cy - h / 2) / scale, w / scale, h / scale)
            # a broken output (NaN, inf, an absurd size) is not a face: boxes are built from these
            if all(math.isfinite(v) for v in face) and 0 < face[3] < 1e6 and 0 < face[4] < 1e6:
                found.append(face)
    found.sort(reverse=True)
    del found[_MAX_CANDIDATES:]
    kept: List[Face] = []
    for f in found:
        if all(_iou(f, k) <= _NMS_IOU for k in kept):
            kept.append(f)
    return kept


def find_faces(im) -> List[Face]:
    """Faces in a PIL picture: (score, x, y, w, h) in its pixels, best first."""
    import numpy as np
    from PIL import Image
    rgb = _on_white(im)                 # as it looks: transparency on white, 16-bit scaled
    scale = _NET_SIDE / max(rgb.size)
    nw, nh = max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))
    canvas = np.zeros((_NET_SIDE, _NET_SIDE, 3), np.float32)
    canvas[:nh, :nw] = np.asarray(rgb.resize((nw, nh), Image.Resampling.BILINEAR), np.float32)[:, :, ::-1]   # BGR
    net = _net()
    names = [o.name for o in net.get_outputs()]
    with _session_lock:
        raw = net.run(None, {net.get_inputs()[0].name: canvas.transpose(2, 0, 1)[None]})
    return decode(dict(zip(names, raw)), scale)


def main_face(faces: List[Face], *, alone: bool) -> Union[Face, str]:
    """The face to work on, or why there is none. ``alone``: refuse when a
    second face is nearly as large (the picture being changed: which person?);
    a reference simply gives its largest face."""
    if not faces:
        return "no face was found"
    by_area = sorted(faces, key=lambda f: f[3] * f[4], reverse=True)
    best = by_area[0]
    if alone and len(by_area) > 1 and by_area[1][3] * by_area[1][4] >= RIVAL_AREA_SHARE * best[3] * best[4]:
        return "it shows two or more faces of similar size"
    return best


def head_box(size: Tuple[int, int], face: Face, scale: float) -> Box:
    """A square of ``scale`` face sizes around the face, moved inside the
    picture (never shrunk below what fits, never past an edge)."""
    w, h = size
    _, x, y, fw, fh = face
    side = max(1, min(round(scale * max(fw, fh)), w, h))
    cx, cy = x + fw / 2, y + fh / 2
    left = min(max(0, round(cx - side / 2)), w - side)
    top = min(max(0, round(cy - side / 2)), h - side)
    return (left, top, left + side, top + side)


def reference_box(size: Tuple[int, int], face: Face) -> Box:
    """The upright cut of the reference that fills its panel: the face with
    hair and shoulders, between ``REFERENCE_ASPECT`` narrow and wide, inside
    the picture."""
    w, h = size
    _, x, y, fw, fh = face
    lo, hi = REFERENCE_ASPECT
    bh = max(1, min(h, round(REFERENCE_TALL * fh)))
    bw = max(round(bh * lo), round(REFERENCE_MIN_WIDE * fw))
    bw = max(1, min(w, bw, round(bh * hi)))
    if bw < bh * lo:                       # a narrow picture: less height, not a thinner panel
        bh = max(1, min(h, round(bw / lo)))
    left = min(max(0, round(x + fw / 2 - bw / 2)), w - bw)
    top = min(max(0, round(y + fh / 2 - REFERENCE_FACE_AT * bh)), h - bh)
    return (left, top, left + bw, top + bh)


class FacePlan(NamedTuple):
    """What one face-only edit needs: the strip for the node, where the head
    square sits in it (``crop_first_panel``'s box), and where it goes back."""
    scene: object                 # PIL RGB: the first picture as it will be returned
    box: Box                      # the head square in ``scene``
    strip: bytes                  # JPEG: head square | gap | reference face
    crop_box: Tuple[float, float, float, float]
    face: Face                    # the face found in ``scene``
    reduced_from: Optional[Tuple[int, int]] = None      # the photo's own size when ``scene`` is a reduced copy
    #: the strip's two panels as pictures of their own (PNG), for a node that takes several
    #: references: the head square, and the face it is redrawn from
    head: bytes = b""
    other: bytes = b""


#: §4XC r2: the most bytes of one picture read for a face plan
_MAX_PHOTO_BYTES = 64 * 1024 * 1024


def _open(path: Path, max_side: int = MAX_SIDE, sandbox_dir=None):
    from PIL import Image, ImageOps
    from .subject_photos import open_picture
    from ..utils.host_paths import read_agent_path
    # §4XC r2 D: the photo (often a sandbox image) is read as capped bytes at the path AS CHECKED — inside the
    # sandbox through the pinned walk from its outer root, a link or FIFO refused; never re-resolved at use
    # (PIL's by-path open, then `realpath` at use, both followed a folder swapped for a link)
    _data = read_agent_path(path, _MAX_PHOTO_BYTES + 1, sandbox_dir=sandbox_dir)
    if len(_data) > _MAX_PHOTO_BYTES:
        raise OSError(27, "the picture is over the size cap")
    with open_picture(_data) as im:
        by = im.info.get("reduced_by", 1)
        rgb = _on_white(ImageOps.exif_transpose(im))
    full = (rgb.width * by, rgb.height * by)
    if max(rgb.size) > max_side:
        k = max_side / max(rgb.size)
        rgb = rgb.resize((max(1, round(rgb.width * k)), max(1, round(rgb.height * k))), Image.Resampling.LANCZOS)
    return rgb, full


def plan(first: Path, other: Path, sandbox_dir=None) -> Union[FacePlan, str]:
    """The plan for editing only the head of ``first`` with the face of
    ``other`` — or a short reason (a sentence fragment about the picture) why
    this call has to edit the whole picture instead."""
    from PIL import Image
    (scene, full), (ref, _) = _open(first, sandbox_dir=sandbox_dir), _open(other, sandbox_dir=sandbox_dir)
    face = main_face(find_faces(scene), alone=True)
    if isinstance(face, str):
        return f"in the picture to edit {face}"
    if max(face[3], face[4]) < MIN_FACE_PX:
        return "the face in the picture to edit is too small to enlarge"
    box = head_box(scene.size, face, HEAD_SCALE)
    if (box[2] - box[0]) > MAX_REGION_SHARE * min(scene.size):
        return "the face already fills most of the picture to edit"
    if band_contrast(scene.crop(box)) < BAND_MIN_CONTRAST:
        return "the area around the head is too plain to check that a redrawn head lines up with it"
    ref_face = main_face(find_faces(ref), alone=False)
    if isinstance(ref_face, str):
        return f"in the other picture {ref_face}"
    if max(ref_face[3], ref_face[4]) < MIN_FACE_PX:
        return "the face in the other picture is too small to copy"
    ref_box = reference_box(ref.size, ref_face)
    left = scene.crop(box).resize((COMBINED_HEIGHT, COMBINED_HEIGHT), Image.Resampling.LANCZOS)
    panel_w = round(COMBINED_HEIGHT * (ref_box[2] - ref_box[0]) / (ref_box[3] - ref_box[1]))
    right = ref.crop(ref_box).resize((panel_w, COMBINED_HEIGHT), Image.Resampling.LANCZOS)
    width = COMBINED_HEIGHT + COMBINED_GAP + panel_w
    strip = Image.new("RGB", (width, COMBINED_HEIGHT), (255, 255, 255))
    strip.paste(left, (0, 0))
    strip.paste(right, (COMBINED_HEIGHT + COMBINED_GAP, 0))
    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=90)
    alone = []
    for panel in (left, right):
        one = io.BytesIO()
        panel.save(one, format="PNG")
        alone.append(one.getvalue())
    return FacePlan(scene, box, buf.getvalue(), (COMBINED_HEIGHT / width, 0.0, 1.0, COMBINED_GAP / width), face,
                    full if full != scene.size else None, alone[0], alone[1])


def feather_mask(side: int, flush: Tuple[bool, bool, bool, bool]):
    """The paste's opacity: full inside, falling smoothly to nothing at each
    edge of the square — except an edge ``flush`` with the picture's own
    border (left, top, right, bottom), which stays full: there is nothing
    beyond it to blend into, and a face pushed against it must not show
    the old one through."""
    import numpy as np
    from PIL import Image
    ramp = max(1, round(side * FEATHER_SHARE))

    def axis(lo_flush: bool, hi_flush: bool):
        a = np.ones(side, np.float32)
        t = (np.arange(min(ramp, side), dtype=np.float32) + 0.5) / ramp
        s = t * t * (3 - 2 * t)                       # smoothstep
        if not lo_flush:
            a[:len(s)] = np.minimum(a[:len(s)], s)
        if not hi_flush:
            a[side - len(s):] = np.minimum(a[side - len(s):], s[::-1])
        return a
    m = np.outer(axis(flush[1], flush[3]), axis(flush[0], flush[2]))
    return Image.fromarray(np.round(m * 255).astype(np.uint8), "L")


def _band(side: int):
    """The outer band of a ``side`` square (the soft edge's width), as a mask."""
    import numpy as np
    ramp = max(1, round(side * FEATHER_SHARE))
    m = np.ones((side, side), bool)
    if side > 2 * ramp:
        m[ramp:side - ramp, ramp:side - ramp] = False
    return m


def _gray_square(im, n: int = _MATCH_SIDE):
    import numpy as np
    from PIL import Image
    return np.asarray(im.convert("L").resize((n, n), Image.Resampling.BILINEAR), np.float32)


def band_contrast(square) -> float:
    """How much the outer band of a head square (a PIL picture) varies: the
    standard deviation of its gray values, at the size the match is measured."""
    g = _gray_square(square)
    return float(g[_band(g.shape[0])].std())


def _band_match(new, old) -> Optional[float]:
    """Correlation of two gray squares over their outer band. None: a flat band (no evidence)."""
    import numpy as np
    band = _band(old.shape[0])
    a, b = new[band], old[band]
    if a.std() < 1e-3 or b.std() < 1e-3:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def register(plan_: FacePlan, render) -> Optional[Tuple[int, float]]:
    """(width, match): the width of the head square in ``render`` (a PIL
    picture of the strip as the node drew it) that matches the original best,
    among every width within ``EDGE_SEARCH`` of the expected one. None: the
    render is too small to tell, or nothing in it matches at all."""
    from PIL import Image
    w, h = render.size
    if h < 8 or w < 16:                # nothing to line up, and a sliver would be enlarged to a huge copy
        return None
    # measured on a copy 2 x the match size tall: one column of it is ~0.3 % of the width
    k = 2 * _MATCH_SIDE / h
    small = render.convert("L").resize((max(16, round(w * k)), 2 * _MATCH_SIDE), Image.Resampling.BOX)
    sw = small.width
    expected = plan_.crop_box[0] * sw
    reach = max(2.0, EDGE_SEARCH * sw)
    lo, hi = max(4, math.floor(expected - reach)), min(sw, math.ceil(expected + reach))
    if hi - lo < 2:
        return None
    old = _gray_square(plan_.scene.crop(plan_.box))
    best_c, best_m = 0, float("-inf")
    for c in range(lo, hi + 1):
        m = _band_match(_gray_square(small.crop((0, 0, c, small.height))), old)
        if m is not None and m > best_m:                # (a NaN is never greater: it cannot win)
            best_c, best_m = c, m
    if best_c == 0:
        return None
    return max(1, min(w, round(best_c * w / sw))), best_m


def take_head(plan_: FacePlan, render_png: bytes) -> Optional[bytes]:
    """The head square cut out of the node's render of the strip (PNG), or
    None when the render moved the layout: the width that matches the
    original best is not where the strip put the edge (``EDGE_TOLERANCE``),
    or even there the square's outer band does not match (``ALIGN_MIN``). A
    paste would put a shifted or rescaled picture into the photo."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(render_png)) as im:
            rgb = im.convert("RGB")
    except Exception:  # noqa: BLE001 — unreadable: the caller keeps it whole
        return None
    found = register(plan_, rgb)
    if found is None:
        return None
    width, match = found
    if abs(width - round(plan_.crop_box[0] * rgb.width)) > EDGE_TOLERANCE * rgb.width or match < ALIGN_MIN:
        return None
    buf = io.BytesIO()
    rgb.crop((0, 0, width, rgb.height)).save(buf, format="PNG")
    return buf.getvalue()


#: a render of the head square ALONE is this close to square (the node renders a square shape
#: at a legal size; anything else is not the head square it was asked for)
WHOLE_SQUARE_TOLERANCE = 0.02


def take_whole(plan_: FacePlan, render_png: bytes) -> Optional[bytes]:
    """The same verdict as ``take_head`` for a node that was sent the head square and the
    face as SEPARATE references: the whole render is the head square. Returned (PNG) only
    when it is square and its outer band matches the original (``ALIGN_MIN``); None when the
    render moved or rescaled the head, which a paste would put into the photo."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(render_png)) as im:
            rgb = im.convert("RGB")
    except Exception:  # noqa: BLE001 — unreadable: nothing to put back
        return None
    w, h = rgb.size
    if min(w, h) < 16 or abs(w - h) > WHOLE_SQUARE_TOLERANCE * max(w, h):
        return None
    match = _band_match(_gray_square(rgb), _gray_square(plan_.scene.crop(plan_.box)))
    if match is None or not match >= ALIGN_MIN:          # (a NaN is not a match)
        return None
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return buf.getvalue()


def face_unchanged(change: Optional[Tuple[float, float]]) -> bool:
    """``face_change``'s numbers say the swap did not apply: the face moved
    no more than the rest of the square. No measurement is not a verdict."""
    if not change:
        return False
    inside, outside = change
    return inside < FACE_CHANGED_RATIO * max(outside, 1e-6)


def paste_back(plan_: FacePlan, panel_png: bytes) -> bytes:
    """The picture with the redrawn head square put back: PNG bytes at the
    picture's own size. Outside the square (and its soft edge) every pixel is
    the original's."""
    from PIL import Image
    l, t, r, b = plan_.box
    side = r - l
    with Image.open(io.BytesIO(panel_png)) as im:
        patch = im.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
    out = plan_.scene.copy()
    w, h = out.size
    out.paste(patch, (l, t), feather_mask(side, (l == 0, t == 0, r == w, b == h)))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def face_change(plan_: FacePlan, panel_png: bytes) -> Optional[Tuple[float, float]]:
    """How much the render changed the face and how much it changed the rest
    of the square: mean absolute gray difference (0-255) inside the face box
    and outside it. An edit that did not apply redraws both about equally."""
    import numpy as np
    from PIL import Image
    l, t, r, _ = plan_.box
    side = r - l
    try:
        with Image.open(io.BytesIO(panel_png)) as im:
            new = np.asarray(im.convert("L").resize((side, side), Image.Resampling.LANCZOS), np.float32)
    except Exception:  # noqa: BLE001 — unreadable: no measurement
        return None
    old = np.asarray(plan_.scene.crop(plan_.box).convert("L"), np.float32)
    diff = np.abs(new - old)
    _, fx, fy, fw, fh = plan_.face
    x0, y0 = max(0, round(fx - l)), max(0, round(fy - t))
    x1, y1 = min(side, round(fx - l + fw)), min(side, round(fy - t + fh))
    if x1 <= x0 or y1 <= y0:
        return None
    inside = np.zeros((side, side), bool)
    inside[y0:y1, x0:x1] = True
    if inside.all():
        return None
    return float(diff[inside].mean()), float(diff[~inside].mean())
