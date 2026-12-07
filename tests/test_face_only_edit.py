"""§4VQ — a face swap edits only the head and puts it back (`face_only`).

Live slack-af (2026-11-26): a `keep_first` face swap came back as the whole
picture redrawn at half the node's pixel budget — the face about 100 px wide,
the body and background changed too. With `face_only` the tool finds the face
with a local detector, renders only a square around the head beside the face
to use, and pastes that square back into the original picture.

The two photos in tests/fixtures/faces are generated pictures of people who
do not exist.
"""
import base64
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from PIL import Image

import ghost_agent.tools.face_region as FR
import ghost_agent.tools.image_gen as IG
import ghost_agent.tools.subject_photos as SP
from ghost_agent.core.agent import GhostAgent, _turn_edit_reference, _turn_edit_was_joined
from ghost_agent.tools.image_gen import expected_render_seconds, tool_generate_image
from ghost_agent.tools.registry import get_active_tool_definitions

FACES = Path(__file__).parent / "fixtures" / "faces"
SCENE, PORTRAIT = FACES / "scene.jpg", FACES / "portrait.jpg"
GREEN = (20, 200, 20)
#: the strip the node gets for the two fixtures: head square 1024 | gap 16 | reference 512, all 1024 tall (§4VQ)
STRIP = (1552, 1024)
#: where the detector puts the man's face in scene.jpg (x, y, w, h), measured once
SCENE_FACE = (280.6, 197.8, 101.7, 130.7)


def _png(im) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _plain(d, name="wall.jpg", size=(600, 800), colour=(120, 90, 60)):
    p = Path(d) / name
    Image.new("RGB", size, colour).save(p, format="JPEG", quality=95)
    return p


def _copy(d, src, name):
    return Path(shutil.copyfile(src, Path(d) / name))


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:                 # (a data file, not source text)
        h.update(f.read())
    return h.hexdigest()


def _two_people(d, name="two.jpg"):
    """The same portrait twice, side by side: two faces of the same size."""
    one = Image.open(PORTRAIT).convert("RGB")
    both = Image.new("RGB", (one.width * 2, one.height * 2), (40, 40, 40))
    both.paste(one, (0, one.height // 2))
    both.paste(one, (one.width, one.height // 2))
    p = Path(d) / name
    both.save(p, format="JPEG", quality=92)
    return p


def _render(payload, w=1152, left=GREEN, keep_layout=True, shift=0.0, squeeze=1.0, flip=False, mark=False):
    """What the node does with a face-only strip: the same layout at its own
    size, the middle of the LEFT panel repainted (``left`` colour: the new
    face) and its border kept, as an edit does. ``shift``: the whole render
    moved sideways by that share of its width (a render that lost the layout)."""
    ref = Image.open(io.BytesIO(base64.b64decode(payload["reference_images"][0]))).convert("RGB")
    h = round(ref.height * w / ref.width)
    out = ref.resize((w, h))
    if not keep_layout:
        out = Image.new("RGB", (w, h), left)
    elif left is not None:
        edge = round(w * SP.COMBINED_HEIGHT / ref.width)
        out.paste(Image.new("RGB", (round(edge * 0.6), round(h * 0.6)), left), (round(edge * 0.2), round(h * 0.2)))
    if flip or squeeze != 1.0:
        # the left picture redrawn narrower (the other one fills the room), or as another picture in place
        edge = round(w * SP.COMBINED_HEIGHT / ref.width)
        lp, rp = out.crop((0, 0, edge, h)), out.crop((edge, 0, w, h))
        if flip:
            lp = lp.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        new_edge = round(edge * squeeze)
        out = Image.new("RGB", (w, h))
        out.paste(lp.resize((new_edge, h)), (0, 0))
        out.paste(rp.resize((w - new_edge, h)), (new_edge, 0))
    if shift:
        moved = Image.new("RGB", (w, h), (255, 255, 255))
        moved.paste(out, (round(shift * w), 0))
        out = moved
    if mark:                                    # tells two otherwise equal renders apart (top-right corner)
        out.paste(Image.new("RGB", (24, 24), (255, 0, 255)), (w - 24, 0))
    return {"data": [{"b64_json": base64.b64encode(_png(out)).decode()}], "width": w, "height": h, "seed": 7}


def _llm(render=None):
    llm = AsyncMock()
    llm.image_gen_clients = [{"model": "Ghost"}]
    llm.generate_image.side_effect = render or (lambda p, **k: _render(p))
    llm.chat_completion.return_value = {"choices": [{"message": {"content": json.dumps(
        {"collage": "NO", "confidence": 0.9, "evidence": "e", "scene": "a scene"})}}]}
    return llm


def _sent_ref(llm, n=0):
    return Image.open(io.BytesIO(base64.b64decode(
        llm.generate_image.call_args_list[n].args[0]["reference_images"][0]))).convert("RGB")


def _saved(out, d):
    name = out.split("/api/download/")[1].split(")")[0]
    return Image.open(Path(d) / name).convert("RGB")


def _match(plan, png):
    """The outer-band match of a cut-out head square against the plan's original."""
    return FR._band_match(FR._gray_square(Image.open(io.BytesIO(png))), FR._gray_square(plan.scene.crop(plan.box)))


def _near(px, colour, tol=40):
    return all(abs(int(a) - int(b)) < tol for a, b in zip(px, colour))


# ── the detector ─────────────────────────────────────────────────────────────

def test_the_detector_file_is_the_one_that_was_reviewed():
    # a swapped binary would run with the agent's rights on every face swap
    assert _sha(FR.MODEL_PATH) == \
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def test_it_finds_the_face_where_it_is():
    faces = FR.find_faces(Image.open(SCENE))
    best = max(faces, key=lambda f: f[3] * f[4])
    assert best[0] > 0.85
    for got, want in zip(best[1:], SCENE_FACE):
        assert abs(got - want) < 8, (best, SCENE_FACE)


def test_the_face_is_found_at_any_picture_size():
    # the detector works on a 640 px copy: boxes must come back in the picture's own pixels
    big = Image.open(SCENE).resize((1800, 2448))
    best = max(FR.find_faces(big), key=lambda f: f[3] * f[4])
    for got, want in zip(best[1:], SCENE_FACE):
        assert abs(got - want * 3) < 24, best


def test_a_landscape_picture_is_not_stretched_into_the_square():
    wide = Image.new("RGB", (1600, 816), (30, 60, 30))
    wide.paste(Image.open(SCENE), (900, 0))
    best = max(FR.find_faces(wide), key=lambda f: f[3] * f[4])
    assert abs(best[1] - (900 + SCENE_FACE[0])) < 12 and abs(best[2] - SCENE_FACE[1]) < 12
    assert abs(best[3] - SCENE_FACE[2]) < 12 and abs(best[4] - SCENE_FACE[3]) < 12


def test_a_picture_with_no_face_gives_none(tmp_path):
    rng = np.random.default_rng(3)
    noise = Image.fromarray(rng.integers(0, 255, (400, 500, 3), dtype=np.uint8), "RGB")
    assert FR.find_faces(noise) == []
    assert FR.find_faces(Image.open(_plain(tmp_path))) == []


def _raw(cells):
    """Detector outputs with the given cells set: {(stride, row, col): (cls, obj, dx, dy, lw, lh)}."""
    out = {}
    for s in (8, 16, 32):
        n = (640 // s) ** 2
        out[f"cls_{s}"], out[f"obj_{s}"] = np.zeros((1, n, 1), np.float32), np.zeros((1, n, 1), np.float32)
        out[f"bbox_{s}"] = np.zeros((1, n, 4), np.float32)
    for (s, row, col), (cls, obj, dx, dy, lw, lh) in cells.items():
        i = row * (640 // s) + col
        out[f"cls_{s}"][0, i, 0], out[f"obj_{s}"][0, i, 0] = cls, obj
        out[f"bbox_{s}"][0, i] = (dx, dy, lw, lh)
    return out


def test_a_cell_decodes_to_its_box_in_picture_pixels():
    # stride 16, row 5, col 10, centre offset (0.5, 0.25), size e^1 x e^0.5 cells; the picture is twice the net
    faces = FR.decode(_raw({(16, 5, 10): (0.81, 1.0, 0.5, 0.25, 1.0, 0.5)}), scale=0.5)
    assert len(faces) == 1
    score, x, y, w, h = faces[0]
    assert score == pytest.approx(0.9)                       # sqrt(cls * obj)
    cx, cy = (10 + 0.5) * 16, (5 + 0.25) * 16
    bw, bh = np.exp(1.0) * 16, np.exp(0.5) * 16
    assert (x, y, w, h) == pytest.approx(((cx - bw / 2) / 0.5, (cy - bh / 2) / 0.5, bw / 0.5, bh / 0.5), rel=1e-5)


def test_a_weak_detection_is_not_a_face():
    just_under = FR.MIN_SCORE ** 2 - 0.01
    assert FR.decode(_raw({(8, 3, 3): (just_under, 1.0, 0, 0, 1, 1)}), scale=1.0) == []
    assert len(FR.decode(_raw({(8, 3, 3): (FR.MIN_SCORE ** 2 + 0.01, 1.0, 0, 0, 1, 1)}), scale=1.0)) == 1


def test_two_detections_of_one_face_are_one_face_and_the_better_stays():
    faces = FR.decode(_raw({(16, 5, 10): (0.7, 1.0, 0.5, 0.5, 1.0, 1.0),
                            (16, 5, 11): (0.9, 1.0, -0.4, 0.5, 1.0, 1.0)}), scale=1.0)
    assert len(faces) == 1 and faces[0][0] == pytest.approx(0.9 ** 0.5)


def test_two_faces_apart_stay_two_best_first():
    faces = FR.decode(_raw({(16, 5, 10): (0.7, 1.0, 0.5, 0.5, 1.0, 1.0),
                            (16, 30, 30): (0.9, 1.0, 0.5, 0.5, 1.0, 1.0)}), scale=1.0)
    assert [round(f[0], 3) for f in faces] == [round(0.9 ** 0.5, 3), round(0.7 ** 0.5, 3)]


@pytest.mark.parametrize("cells_apart, faces", [(1, 1), (2, 2)])
def test_overlap_decides_whether_two_detections_are_one_face(cells_apart, faces):
    # 43 px boxes one cell (16 px) apart overlap 0.46 of their union: one face; two cells apart 0.15: two faces
    got = FR.decode(_raw({(16, 5, 10): (0.9, 1.0, 0.5, 0.5, 1.0, 1.0),
                          (16, 5, 10 + cells_apart): (0.8, 1.0, 0.5, 0.5, 1.0, 1.0)}), scale=1.0)
    assert len(got) == faces


def test_the_score_limit_is_the_detectors_own():
    assert FR.MIN_SCORE == 0.6


@pytest.mark.parametrize("box", [(float("nan"), 0.5, 1.0, 1.0), (0.5, float("inf"), 1.0, 1.0),
                                 (0.5, 0.5, 500.0, 1.0), (0.5, 0.5, 1.0, float("nan")), (0.5, 0.5, 40.0, 40.0)])
def test_a_broken_detector_output_is_not_a_face(box):
    # boxes are built from these numbers: NaN or an astronomic size raised deep inside the plan
    assert FR.decode(_raw({(16, 5, 10): (0.9, 1.0, *box)}), scale=1.0) == []


def test_only_the_best_candidates_are_merged():
    # thousands of detections (a broken or adversarial picture) took 17 s to merge
    cells = {(8, r, c): (0.5 + (r * 80 + c) / 20000, 1.0, 0.5, 0.5, -1.0, -1.0) for r in range(0, 80, 2) for c in range(0, 80, 2)}
    got = FR.decode(_raw(cells), scale=1.0)
    assert len(got) == 200 and got[0][0] == pytest.approx(max(v[0] for v in cells.values()) ** 0.5)


# ── which face, which square ─────────────────────────────────────────────────

def test_the_largest_face_is_the_one_and_a_small_bystander_does_not_matter():
    big, small = (0.9, 100, 100, 100, 130), (0.95, 400, 300, 20, 26)
    assert FR.main_face([small, big], alone=True) == big


def test_two_people_of_similar_size_are_refused_for_the_picture_being_changed():
    a, b = (0.9, 100, 100, 100, 100), (0.9, 400, 100, 71, 71)       # 50.4 % of the area
    assert isinstance(FR.main_face([a, b], alone=True), str)
    assert FR.main_face([a, b], alone=False) == a                   # a reference just gives its largest
    c = (0.9, 400, 100, 70, 70)                                     # 49 %
    assert FR.main_face([a, c], alone=True) == a


def test_no_faces_is_said():
    assert "no face" in FR.main_face([], alone=True)
    assert "no face" in FR.main_face([], alone=False)


def test_the_square_is_centred_on_the_face_and_sized_by_its_longer_side():
    box = FR.head_box((2000, 2000), (0.9, 900, 800, 100, 200), 2.5)
    assert box == (700, 650, 1200, 1150)


@pytest.mark.parametrize("face, want", [
    ((0.9, 0, 0, 100, 100), (0, 0, 300, 300)),                      # top-left corner
    ((0.9, 900, 500, 100, 100), (700, 400, 1000, 700)),             # right edge
    ((0.9, 450, 700, 100, 100), (350, 500, 650, 800)),              # bottom edge
])
def test_the_square_is_moved_inside_the_picture_not_shrunk(face, want):
    assert FR.head_box((1000, 800), face, 3.0) == want


def test_the_square_never_exceeds_the_picture():
    box = FR.head_box((300, 900), (0.9, 100, 300, 200, 250), 3.0)
    assert box == (0, 275, 300, 575)


# ── the plan ─────────────────────────────────────────────────────────────────

def test_the_plan_is_the_head_beside_the_face_to_use():
    plan = FR.plan(SCENE, PORTRAIT)
    assert plan.scene.size == (600, 816)
    l, t, r, b = plan.box
    side = round(FR.HEAD_SCALE * max(plan.face[3], plan.face[4]))
    assert (r - l, b - t) == (side, side) == (340, 340)          # 2.6 face sizes: the measured geometry
    # the face sits in the middle of the square
    assert abs((l + r) / 2 - (plan.face[1] + plan.face[3] / 2)) <= 1
    assert abs((t + b) / 2 - (plan.face[2] + plan.face[4] / 2)) <= 1
    strip = Image.open(io.BytesIO(plan.strip)).convert("RGB")
    assert strip.size == STRIP
    edge, top, bottom, gap = plan.crop_box
    assert (round(edge * strip.width), top, bottom, round(gap * strip.width)) == \
        (SP.COMBINED_HEIGHT, 0.0, 1.0, SP.COMBINED_GAP)
    # the left panel is the head square of the scene, enlarged
    want = plan.scene.crop(plan.box).resize((64, 64))
    got = strip.crop((0, 0, SP.COMBINED_HEIGHT, SP.COMBINED_HEIGHT)).resize((64, 64))
    assert np.abs(np.asarray(want, np.int16) - np.asarray(got, np.int16)).mean() < 4
    # the gap is white; the right panel is the other picture's face and fills the strip's height:
    # no white band above or below it (the model paints bands over with more of the person)
    for y in (4, 500, 1019):
        assert _near(strip.getpixel((SP.COMBINED_HEIGHT + SP.COMBINED_GAP // 2, y)), (255, 255, 255), 12)
    x0 = SP.COMBINED_HEIGHT + SP.COMBINED_GAP
    ref_panel = strip.crop((x0, 0, strip.width, SP.COMBINED_HEIGHT))
    white = (np.asarray(ref_panel.convert("L")) > 235)
    assert white[:8].mean() < 0.05 and white[-8:].mean() < 0.05 and white[:, :8].mean() < 0.05 and white[:, -8:].mean() < 0.05
    faces = FR.find_faces(ref_panel)
    assert len(faces) == 1
    # upright, not stretched: the face keeps its own proportions (0.70 wide to tall in the photo)
    assert abs(faces[0][3] / faces[0][4] - 0.70) < 0.08
    assert 0.3 < faces[0][4] / SP.COMBINED_HEIGHT < 0.45 and 0.45 < faces[0][3] / ref_panel.width < 0.65


# ── the reference's cut ──────────────────────────────────────────────────────

def test_the_reference_cut_is_the_face_with_hair_and_shoulders():
    # a 1000x1500 portrait, face 200x280 at (400, 300): 2.6 faces tall, half as wide, the face 40 % down
    assert FR.reference_box((1000, 1500), (0.9, 400, 300, 200, 280), ) == (318, 149, 682, 877)


def test_a_wide_face_gets_the_width_it_needs_up_to_the_cap():
    # 1.4 face widths is more than half the height here: the panel widens, never past 3:4
    box = FR.reference_box((2000, 2000), (0.9, 800, 800, 300, 300))
    assert (box[2] - box[0], box[3] - box[1]) == (420, 780)
    box = FR.reference_box((2000, 2000), (0.9, 800, 800, 500, 300))
    assert (box[2] - box[0], box[3] - box[1]) == (585, 780)             # 0.75 of the height


def test_a_narrow_picture_gives_a_shorter_cut_not_a_thinner_panel():
    box = FR.reference_box((300, 2000), (0.9, 60, 500, 180, 250))
    assert box == (0, 385, 300, 985)                                    # all 300 wide, 600 tall


@pytest.mark.parametrize("size", [(480, 480), (300, 900), (1600, 400), (90, 70), (2048, 1365), (64, 2000)])
@pytest.mark.parametrize("face", [(0.2, 0.1, 0.3, 0.4), (0.0, 0.0, 0.2, 0.2), (0.7, 0.7, 0.3, 0.3),
                                  (0.05, 0.05, 0.9, 0.9), (0.45, 0.4, 0.05, 0.08)])
def test_the_reference_cut_is_always_inside_the_picture_and_within_the_panel_shapes(size, face):
    w, h = size
    f = (0.9, face[0] * w, face[1] * h, face[2] * w, face[3] * h)
    l, t, r, b = FR.reference_box(size, f)
    assert 0 <= l < r <= w and 0 <= t < b <= h
    lo, hi = FR.REFERENCE_ASPECT
    assert lo - 0.02 <= (r - l) / (b - t) <= hi + 0.02 or (r - l) <= 2      # (a sliver cannot do better)
    if f[4] <= (b - t) and f[3] <= (r - l):                                # a face that fits is inside the cut
        assert l <= f[1] + f[3] / 2 <= r and t <= f[2] + f[4] / 2 <= b


# ── the cut out of the render, and whether it still lines up ─────────────────

def _strip_render(plan, w=1152, **kw):
    payload = {"reference_images": [base64.b64encode(plan.strip).decode()]}
    return base64.b64decode(_render(payload, w=w, **kw)["data"][0]["b64_json"])


def test_the_head_is_cut_where_the_two_pictures_meet():
    plan = FR.plan(SCENE, PORTRAIT)
    head = Image.open(io.BytesIO(FR.take_head(plan, _strip_render(plan, left=None))))
    edge = round(1152 * 1024 / STRIP[0])
    assert edge - 4 <= head.width <= edge and head.height == round(1024 * 1152 / STRIP[0])
    # nothing of the gap or the reference came along: the last column is the scene's, not white
    assert not _near(head.convert("RGB").getpixel((head.width - 1, head.height // 2)), (255, 255, 255), 25)


def test_a_redrawn_middle_with_the_border_kept_lines_up():
    plan = FR.plan(SCENE, PORTRAIT)
    render = _strip_render(plan)
    head = FR.take_head(plan, render)
    assert head is not None and _match(plan, head) > 0.97


@pytest.mark.parametrize("shift", [0.05, -0.05, 0.12])
def test_a_render_that_moved_the_picture_is_not_cut_for_pasting(shift):
    plan = FR.plan(SCENE, PORTRAIT)
    assert FR.take_head(plan, _strip_render(plan, shift=shift)) is None


@pytest.mark.parametrize("squeeze, kept", [(1.0, True), (0.995, True), (1.006, True),      # measured: kept layouts ≤ 0.6 % off
                                           (0.968, False), (0.951, False), (1.04, False),  # measured misses: 3.2 % and 4.9 %
                                           (0.90, False)])                                 # past the search: no edge there
def test_the_edge_between_the_pictures_must_be_where_the_strip_put_it(squeeze, kept):
    # live f1 (2026-11-27): the left picture came back 5 % narrower with the old face; the outer band
    # still matched at 0.92 and a flat studio backdrop passed for the gap — the head was pasted with a blue edge
    plan = FR.plan(SCENE, PORTRAIT)
    got = FR.take_head(plan, _strip_render(plan, left=None, squeeze=squeeze))
    assert (got is not None) is kept
    if kept:
        edge = round(1152 * 1024 / STRIP[0] * squeeze)
        assert edge - 5 <= Image.open(io.BytesIO(got)).width <= edge + 1


def _edge_px(w=1152):
    return round(w * 1024 / STRIP[0])


def test_a_painted_over_gap_is_cut_at_the_same_place():
    # what the node really does (10 of 10 live renders): the white gap is gone, the other picture starts at once
    plan = FR.plan(SCENE, PORTRAIT)
    render = Image.open(io.BytesIO(_strip_render(plan, left=None))).convert("RGB")
    edge, gap = _edge_px(), round(1152 * 16 / STRIP[0])
    render.paste(render.crop((edge + gap, 0, edge + 2 * gap, render.height)), (edge, 0))
    head = Image.open(io.BytesIO(FR.take_head(plan, _png(render))))
    assert edge - 4 <= head.width <= edge


def test_a_strong_upright_edge_inside_the_picture_is_not_taken_for_its_end():
    # a pillar: a full-height black/white line 5 % left of the edge, stronger than the edge itself
    plan = FR.plan(SCENE, PORTRAIT)
    render = Image.open(io.BytesIO(_strip_render(plan, left=None))).convert("RGB")
    edge = _edge_px()
    x = edge - round(0.05 * 1152)
    render.paste(Image.new("RGB", (3, render.height), (0, 0, 0)), (x, 0))
    render.paste(Image.new("RGB", (3, render.height), (255, 255, 255)), (x + 3, 0))
    head = FR.take_head(plan, _png(render))
    assert head is not None and edge - 4 <= Image.open(io.BytesIO(head)).width <= edge


def test_a_photo_with_a_white_wall_at_the_edge_does_not_take_the_gap_along(tmp_path):
    # the head square ends in white: the only step is gap|other, one gap further right
    walled = Image.open(SCENE).convert("RGB")
    walled.paste(Image.new("RGB", (walled.width - 440, walled.height), (255, 255, 255)), (440, 0))
    p = tmp_path / "walled.png"
    walled.save(p)
    plan = FR.plan(p, PORTRAIT)
    assert isinstance(plan, FR.FacePlan) and plan.box[2] > 470                     # the square reaches into the wall
    head = Image.open(io.BytesIO(FR.take_head(plan, _strip_render(plan, left=None))))
    edge = _edge_px()
    assert edge - 4 <= head.width <= edge + 1


@pytest.mark.parametrize("line_at", [-15, -10, -5, 4])
def test_a_line_in_the_other_picture_near_the_expected_edge_does_not_pass_a_moved_render(line_at):
    # review: with the edge looked for as a step, such a line was taken for it and the moved render was pasted
    plan = FR.plan(SCENE, PORTRAIT)
    render = Image.open(io.BytesIO(_strip_render(plan, left=None, squeeze=0.968))).convert("RGB")
    render.paste(Image.new("RGB", (5, render.height), (250, 250, 250)), (_edge_px() + line_at, 0))
    assert FR.take_head(plan, _png(render)) is None


def test_the_best_width_is_found_and_reported_with_its_match():
    plan = FR.plan(SCENE, PORTRAIT)
    for squeeze in (1.0, 0.968, 1.03):
        render = Image.open(io.BytesIO(_strip_render(plan, left=None, squeeze=squeeze))).convert("RGB")
        width, match = FR.register(plan, render)
        assert abs(width - _edge_px() * squeeze) <= 4 and match > 0.97, (squeeze, width, match)
    assert FR.register(plan, Image.new("RGB", (1152, 760), GREEN)) is None                 # nothing to match
    for size in ((12, 6), (3, 1), (1, 300), (1152, 2), (1152, 7), (15, 768)):            # a sliver is no render to line up
        assert FR.register(plan, Image.new("RGB", size, (9, 9, 9))) is None              # (1152 x 2 took a minute in review)
    assert FR.register(plan, Image.open(io.BytesIO(_strip_render(plan, left=None, w=24))).convert("RGB")) is not None
    import time
    t0 = time.monotonic()
    FR.register(plan, Image.new("RGB", (1152, 2), (9, 9, 9)))
    assert time.monotonic() - t0 < 5, "a sliver must be refused at once, not enlarged and searched"
    big = Image.open(io.BytesIO(_strip_render(plan, left=None, w=2304))).convert("RGB")
    assert abs(FR.register(plan, big)[0] - _edge_px(2304)) <= 8
    assert FR.EDGE_SEARCH == 0.08


def test_a_picture_in_place_that_no_longer_matches_is_not_pasted():
    # the best width is where it should be, but what is there is mostly something else
    plan = FR.plan(SCENE, PORTRAIT)
    render = Image.open(io.BytesIO(_strip_render(plan, left=None))).convert("RGB")
    edge = _edge_px()
    rng = np.random.default_rng(11)
    noise = Image.fromarray(rng.integers(0, 255, (render.height // 16 + 1, edge // 16 + 1, 3), dtype=np.uint8))
    noise = noise.resize((edge, render.height), Image.Resampling.BILINEAR)
    left = Image.blend(render.crop((0, 0, edge, render.height)), noise, 0.6)
    render.paste(left, (0, 0))
    width, match = FR.register(plan, render)
    assert abs(width - edge) <= FR.EDGE_TOLERANCE * 1152 and match < FR.ALIGN_MIN, (width, match)
    assert FR.take_head(plan, _png(render)) is None


def test_another_picture_in_the_same_place_is_not_pasted():
    # the edge is where it should be, but the square is not this photo any more
    plan = FR.plan(SCENE, PORTRAIT)
    assert FR.take_head(plan, _strip_render(plan, left=None, flip=True)) is None


def test_the_edge_limit_sits_between_what_was_measured():
    assert 0.006 < FR.EDGE_TOLERANCE < 0.030


def test_the_line_up_limits_sit_between_what_was_measured():
    # 12 live renders at their best width: kept layouts 0.974-0.989 and at most 0.6 % off; moved ones 0.863 / 0.939, 4.6 % / 3.0 % off
    assert 0.939 < FR.ALIGN_MIN < 0.974


def test_the_match_reads_the_border_not_the_middle():
    plan = FR.plan(SCENE, PORTRAIT)
    square = plan.scene.crop(plan.box)
    side = square.width
    ramp = round(side * FR.FEATHER_SHARE)
    middle = square.copy()
    middle.paste(Image.new("RGB", (side - 2 * ramp - 8, side - 2 * ramp - 8), GREEN), (ramp + 4, ramp + 4))
    assert _match(plan, _png(middle)) > 0.97
    border = Image.new("RGB", (side, side), GREEN)
    border.paste(square.crop((ramp + 4, ramp + 4, side - ramp - 4, side - ramp - 4)), (ramp + 4, ramp + 4))
    assert (_match(plan, _png(border)) or 0.0) < 0.5          # the border is what is read
    upside = square.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    assert _match(plan, _png(upside)) < 0.5


@pytest.mark.parametrize("change, unchanged", [
    ((10.6, 15.1), True),                                       # the measured miss: 0.70
    ((36.6, 14.9), False), ((61.3, 14.0), False),               # the weakest and strongest measured swaps: 2.45, 4.38
    ((30.0, 20.0), False), ((29.9, 20.0), True),                # the limit: 1.5 times the rest
    (None, False), ((0.0, 0.0), True),      # no measurement is no verdict; an untouched render is unchanged
])
def test_a_face_that_moved_no_more_than_the_rest_is_called_unchanged(change, unchanged):
    assert FR.face_unchanged(change) is unchanged


def test_reasons_the_head_cannot_be_edited_alone(tmp_path):
    wall = _plain(tmp_path)
    assert FR.plan(wall, PORTRAIT) == "in the picture to edit no face was found"
    assert FR.plan(SCENE, wall) == "in the other picture no face was found"
    # a close-up: the square would be nearly the whole picture
    assert "already fills" in FR.plan(PORTRAIT, SCENE)
    assert "two or more faces" in FR.plan(_two_people(tmp_path), PORTRAIT)
    # two people in the REFERENCE are fine: its largest face is used
    assert isinstance(FR.plan(SCENE, _two_people(tmp_path)), FR.FacePlan)


def test_a_head_on_a_plain_background_is_not_edited_alone(tmp_path):
    # review: with nothing around the head to match, the line-up check refused faithful renders every
    # time — two renders, 13 minutes, and an error blaming the image model. Decided before any render now.
    plain = Image.new("RGB", (900, 900), (60, 60, 64))
    plain.paste(Image.open(PORTRAIT).crop((150, 40, 330, 270)), (360, 300))        # a face, no shoulders, on a wall
    p = tmp_path / "plain.png"
    plain.save(p)
    assert FR.find_faces(plain), "the fixture must still show a face"
    assert FR.plan(p, PORTRAIT) == \
        "the area around the head is too plain to check that a redrawn head lines up with it"
    assert FR.BAND_MIN_CONTRAST == 20.0


def test_the_contrast_of_the_band_is_what_is_measured():
    flat = Image.new("RGB", (200, 200), (120, 120, 120))
    assert FR.band_contrast(flat) == 0.0
    busy_middle = flat.copy()
    busy_middle.paste(Image.open(SCENE).resize((120, 120)), (40, 40))             # detail only inside the band
    assert FR.band_contrast(busy_middle) < 6
    assert FR.band_contrast(Image.open(SCENE).crop((161, 93, 501, 433))) > 60     # the fixture's head square


def test_a_face_too_small_to_enlarge_is_refused(tmp_path):
    # the same man, far away: his face is ~25 px on a large canvas
    far = Image.new("RGB", (900, 900), (90, 120, 90))
    far.paste(Image.open(SCENE).resize((150, 204)), (380, 300))
    p = tmp_path / "far.png"
    far.save(p)
    faces = FR.find_faces(far)
    assert faces and max(faces[0][3], faces[0][4]) < FR.MIN_FACE_PX          # found, and small
    assert "too small" in FR.plan(p, PORTRAIT)


def _on_canvas(tmp_path, name, size, scale, at, src=SCENE, colour=(90, 120, 90)):
    im = Image.open(src)
    canvas = Image.new("RGB", size, colour)
    canvas.paste(im.resize((round(im.width * scale), round(im.height * scale))), at)
    p = tmp_path / name
    canvas.save(p)
    return p


def test_the_face_size_limit_reads_the_longer_side(tmp_path):
    # ~37 x 47 px: its width is under the limit, its height is not — enough to enlarge
    p = _on_canvas(tmp_path, "smallish.png", (900, 900), 0.36, (300, 250))
    face = FR.main_face(FR.find_faces(Image.open(p)), alone=True)
    assert min(face[3], face[4]) < FR.MIN_FACE_PX <= max(face[3], face[4]), face
    assert isinstance(FR.plan(p, PORTRAIT), FR.FacePlan)
    assert FR.MIN_FACE_PX == 40


def test_a_reference_face_too_small_to_copy_is_refused(tmp_path):
    far = _on_canvas(tmp_path, "far_ref.png", (900, 900), 0.25, (380, 300))
    assert FR.plan(SCENE, far) == "the face in the other picture is too small to copy"


def test_a_close_up_in_a_wide_photo_is_still_a_close_up(tmp_path):
    # the square is measured against the SHORTER side: 450 px of a 480 px tall photo, however wide it is
    wide = _on_canvas(tmp_path, "wide.png", (1600, 480), 1.0, (560, 0), src=PORTRAIT, colour=(10, 30, 70))
    assert "already fills" in FR.plan(wide, SCENE)
    assert FR.MAX_REGION_SHARE == 0.85


def test_a_see_through_photo_is_planned_on_white_not_black(tmp_path):
    rgba = Image.open(SCENE).convert("RGBA")
    alpha = Image.new("L", rgba.size, 255)
    alpha.paste(0, (0, 500, 600, 816))                      # the lower part is transparent
    rgba.putalpha(alpha)
    p = tmp_path / "cutout.png"
    rgba.save(p)
    plan = FR.plan(p, PORTRAIT)
    assert isinstance(plan, FR.FacePlan)
    assert plan.scene.getpixel((300, 700)) == (255, 255, 255)


def test_the_strip_is_not_a_coarse_copy_of_the_photo():
    # the node draws the new head from these pixels: a heavily compressed strip costs detail
    plan = FR.plan(SCENE, PORTRAIT)
    strip = Image.open(io.BytesIO(plan.strip)).convert("RGB")
    want = np.asarray(plan.scene.crop(plan.box).resize((1024, 1024), Image.Resampling.LANCZOS), np.int16)
    got = np.asarray(strip.crop((0, 0, 1024, 1024)), np.int16)
    assert np.abs(want - got).mean() < 1.6


def test_a_large_photo_is_worked_on_at_the_cap_and_a_small_one_is_not_enlarged(tmp_path):
    big = tmp_path / "big.jpg"
    Image.open(SCENE).resize((2400, 3264)).save(big, quality=90)
    plan = FR.plan(big, PORTRAIT)
    assert plan.scene.size == (round(2400 * FR.MAX_SIDE / 3264), FR.MAX_SIDE) == (1506, 2048)
    assert FR.plan(SCENE, PORTRAIT).scene.size == (600, 816)


def test_a_turned_phone_photo_is_not_called_reduced(tmp_path):
    sideways = Image.open(SCENE).rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    p = tmp_path / "phone.jpg"
    sideways.save(p, quality=92, exif=exif)
    assert FR.plan(p, PORTRAIT).reduced_from is None
    big = tmp_path / "big.jpg"
    Image.open(SCENE).resize((2400, 3264)).rotate(90, expand=True).save(big, quality=90, exif=exif)
    assert FR.plan(big, PORTRAIT).reduced_from == (2400, 3264)             # its size as it LOOKS, before the cap


def test_the_reference_face_limit_reads_the_longer_side_too(tmp_path):
    ref = _on_canvas(tmp_path, "ref.png", (900, 900), 0.36, (300, 250))
    face = FR.main_face(FR.find_faces(Image.open(ref)), alone=False)
    assert min(face[3], face[4]) < FR.MIN_FACE_PX <= max(face[3], face[4]), face
    assert isinstance(FR.plan(SCENE, ref), FR.FacePlan)


def test_a_16_bit_photo_is_searched_as_it_looks():
    deep = Image.open(SCENE).convert("L").convert("I;16").point(lambda v: v * 256)
    assert FR.find_faces(deep), "a 16-bit photo read as 8-bit is all white: no face"


def test_a_phone_photo_is_planned_the_way_it_looks(tmp_path):
    # EXIF orientation 6: stored sideways, shown upright — the face must be found upright
    sideways = Image.open(SCENE).rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    p = tmp_path / "phone.jpg"
    sideways.save(p, quality=92, exif=exif)
    plan = FR.plan(p, PORTRAIT)
    assert isinstance(plan, FR.FacePlan) and plan.scene.size == (600, 816)
    assert abs(plan.face[1] - SCENE_FACE[0]) < 10 and abs(plan.face[2] - SCENE_FACE[1]) < 10


# ── putting it back ──────────────────────────────────────────────────────────

def test_the_soft_edge_is_full_inside_and_nothing_at_the_border():
    m = np.asarray(FR.feather_mask(200, (False, False, False, False)))
    ramp = round(200 * FR.FEATHER_SHARE)
    assert ramp == 20
    assert m[100, 100] == 255 and (m[ramp:200 - ramp, ramp:200 - ramp] == 255).all()
    assert m[0, 100] < 8 and m[199, 100] < 8 and m[100, 0] < 8 and m[100, 199] < 8
    row = m[100, :ramp + 1].astype(int)
    assert (np.diff(row) >= 0).all() and row[-1] == 255                    # rises, never dips
    assert (m == m.T).all()                                                # same on both axes


def test_an_edge_on_the_pictures_own_border_stays_full():
    m = np.asarray(FR.feather_mask(200, (True, False, False, True)))       # left and bottom are flush
    assert m[100, 0] == 255 and m[199, 100] == 255
    assert m[0, 100] < 8 and m[100, 199] < 8


def test_the_head_goes_back_and_nothing_else_moves():
    plan = FR.plan(SCENE, PORTRAIT)
    out = Image.open(io.BytesIO(FR.paste_back(plan, _png(Image.new("RGB", (760, 768), GREEN))))).convert("RGB")
    before = np.asarray(plan.scene)
    after = np.asarray(out)
    assert out.size == plan.scene.size
    l, t, r, b = plan.box
    outside = np.ones(before.shape[:2], bool)
    outside[t:b, l:r] = False
    assert (after[outside] == before[outside]).all()                       # every pixel outside is the original
    ramp = round((r - l) * FR.FEATHER_SHARE)
    assert _near(out.getpixel(((l + r) // 2, (t + b) // 2)), GREEN, 6)
    assert (np.abs(after[t + ramp:b - ramp, l + ramp:r - ramp].astype(int) - GREEN) < 6).all()
    # the edge of the square is the original, not a hard line of the new picture
    assert (np.abs(after[t, l:r].astype(int) - before[t, l:r].astype(int)) < 12).all()


def test_a_square_against_the_border_is_pasted_right_up_to_it():
    scene = Image.open(SCENE).convert("RGB")
    plan = FR.FacePlan(scene, (0, 0, 300, 300), b"", (0.5, 0.0, 1.0, 0.01), (0.9, 100, 100, 100, 100))
    out = Image.open(io.BytesIO(FR.paste_back(plan, _png(Image.new("RGB", (300, 300), GREEN))))).convert("RGB")
    assert _near(out.getpixel((0, 150)), GREEN, 6) and _near(out.getpixel((150, 0)), GREEN, 6)
    assert not _near(out.getpixel((299, 150)), GREEN, 60)                  # the inner edges still fade


@pytest.mark.parametrize("box, inside, fades", [
    ((260, 100, 600, 440), (599, 270), (260, 270)),         # flush with the right border of a 600 x 816 photo
    ((100, 476, 440, 816), (270, 815), (270, 476)),         # flush with the bottom border
])
def test_flush_edges_are_read_per_side_on_a_photo_that_is_not_square(box, inside, fades):
    scene = Image.open(SCENE).convert("RGB")
    plan = FR.FacePlan(scene, box, b"", (0.5, 0.0, 1.0, 0.01), (0.9, 300, 300, 100, 100))
    out = Image.open(io.BytesIO(FR.paste_back(plan, _png(Image.new("RGB", (340, 340), GREEN))))).convert("RGB")
    assert _near(out.getpixel(inside), GREEN, 6)
    assert not _near(out.getpixel(fades), GREEN, 60)


def test_pasting_leaves_the_plan_as_it_was():
    plan = FR.plan(SCENE, PORTRAIT)
    before = plan.scene.tobytes()
    first = FR.paste_back(plan, _png(Image.new("RGB", (340, 340), GREEN)))
    assert plan.scene.tobytes() == before
    assert FR.paste_back(plan, _png(Image.new("RGB", (340, 340), GREEN))) == first      # a second render pastes the same


def test_the_change_is_measured_inside_and_outside_the_face():
    plan = FR.plan(SCENE, PORTRAIT)
    same = plan.scene.crop(plan.box)
    inside, outside = FR.face_change(plan, _png(same))
    assert inside < 0.5 and outside < 0.5
    l, t, _, _ = plan.box
    _, fx, fy, fw, fh = plan.face
    swapped = same.copy()
    swapped.paste(Image.new("RGB", (round(fw), round(fh)), (0, 0, 0)), (round(fx - l), round(fy - t)))
    inside, outside = FR.face_change(plan, _png(swapped))
    assert inside > 60 and outside < 2
    # the render is another size than the square: it is measured at the square's size
    inside2, outside2 = FR.face_change(plan, _png(swapped.resize((760, 768))))
    assert inside2 > 55 and outside2 < 6
    assert FR.face_change(plan, b"not a picture") is None


# ── through the tool ─────────────────────────────────────────────────────────

async def _swap(tmp_path, llm=None, **kw):
    _copy(tmp_path, SCENE, "scene.jpg")
    _copy(tmp_path, PORTRAIT, "face.jpg")
    llm = llm or _llm()
    args = {"prompt": "put the right face on the left man", "reference_images": ["scene.jpg", "face.jpg"],
            "face_only": True, **kw}
    return await tool_generate_image(llm_client=llm, sandbox_dir=tmp_path, **args), llm


async def test_a_face_swap_renders_the_head_and_returns_the_whole_photo(tmp_path):
    out, llm = await _swap(tmp_path, keep_first=True)
    assert out.startswith("SUCCESS"), out
    plan = FR.plan(SCENE, PORTRAIT)
    ref = _sent_ref(llm)
    assert ref.size == STRIP
    got = _saved(out, tmp_path)
    assert got.size == (600, 816)                                          # the photo's own size, not the panel's
    before, after = np.asarray(Image.open(SCENE).convert("RGB")), np.asarray(got)
    l, t, r, b = plan.box
    outside = np.ones(before.shape[:2], bool)
    outside[t:b, l:r] = False
    assert (after[outside] == before[outside]).all()
    assert _near(got.getpixel(((l + r) // 2, (t + b) // 2)), GREEN)
    assert "Rendered at 600x816" in out
    assert "only its head area redrawn" in out and "the rest of the picture is the original" in out
    assert "cut back to the first picture" not in out
    assert "`face_only` was not possible" not in out
    # the measured wording that makes the change, and no size sent (the node takes the strip's shape)
    sent = llm.generate_image.call_args_list[0].args[0]
    assert sent["prompt"].startswith("This image is 2 pictures side by side")
    assert sent["prompt"].endswith("put the right face on the left man")
    assert "width" not in sent and "height" not in sent
    assert llm.generate_image.await_count == 1


async def test_face_only_alone_means_edit_the_first_picture(tmp_path):
    # without `keep_first` the call used to be a NEW scene of both people: two panels, 20 minutes (live slack-31)
    out, llm = await _swap(tmp_path)
    assert _saved(out, tmp_path).size == (600, 816)
    assert llm.generate_image.call_args_list[0].args[0]["prompt"].startswith("This image is 2 pictures side by side")
    assert llm.generate_image.await_count == 1                             # no panel ladder


async def test_the_whole_render_is_kept_and_the_visual_check_gets_the_first_file(tmp_path):
    out, _ = await _swap(tmp_path)
    joined = [p for p in tmp_path.iterdir() if p.name.startswith("joined_")]
    assert len(joined) == 1 and joined[0].name in out
    assert Image.open(joined[0]).size[0] == 1152
    turn = [{"name": "image_generation", "content": out}]
    assert _turn_edit_reference(turn) == "scene.jpg" and _turn_edit_was_joined(turn)


async def test_no_face_in_the_picture_falls_back_to_the_whole_picture_edit_and_says_so(tmp_path):
    _plain(tmp_path, "scene.jpg")
    _copy(tmp_path, PORTRAIT, "face.jpg")
    llm = _llm(lambda p, **k: _render(p, left=None))
    out = await tool_generate_image(prompt="c", reference_images=["scene.jpg", "face.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS"), out
    assert "`face_only` was not possible (in the picture to edit no face was found)" in out
    assert "whole first picture was edited instead" in out
    assert "cut back to the first picture" in out and "head area" not in out
    # the strip is the ordinary keep-first one: the whole first picture on the left
    whole_first, _box = SP.combine_keep_first([tmp_path / "scene.jpg", tmp_path / "face.jpg"])
    assert _sent_ref(llm).size == Image.open(io.BytesIO(whole_first)).size


async def test_the_fallback_is_a_keep_first_edit_even_when_only_face_only_was_set(tmp_path):
    _copy(tmp_path, PORTRAIT, "scene.jpg")          # a close-up: the head cannot be edited alone
    _copy(tmp_path, PORTRAIT, "face.jpg")
    _copy(tmp_path, SCENE, "face.jpg")
    llm = _llm(lambda p, **k: _render(p, left=None))
    out = await tool_generate_image(prompt="c", reference_images=["scene.jpg", "face.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert "already fills most of the picture" in out and "cut back to the first picture" in out
    assert llm.generate_image.await_count == 1


async def test_three_pictures_cannot_be_a_face_swap(tmp_path):
    _copy(tmp_path, SCENE, "a.jpg"), _copy(tmp_path, PORTRAIT, "b.jpg"), _copy(tmp_path, PORTRAIT, "c.jpg")
    (tmp_path / "c.jpg").write_bytes(_png(Image.new("RGB", (300, 400), (1, 2, 3))))
    llm = _llm(lambda p, **k: _render(p, left=None))
    out = await tool_generate_image(prompt="c", reference_images=["a.jpg", "b.jpg", "c.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert "`face_only` needs exactly two pictures" in out and "head area" not in out
    assert out.startswith("ERROR") and llm.generate_image.await_count == 0        # §4VQ-b r1: refused, not rendered


async def test_one_picture_with_face_only_is_refused_before_the_node(tmp_path):
    """§4VQ-b r1 world: with `face_only` the prompt is only what to keep; a one-picture edit from it
    could swap nothing and cost the node ~6 minutes (it was a plain edit with a note before)."""
    _copy(tmp_path, SCENE, "a.jpg")
    llm = _llm(lambda p, **k: {"data": [{"b64_json": base64.b64encode(_png(Image.new("RGB", (64, 64)))).decode()}]})
    out = await tool_generate_image(prompt="the cap and the glasses", reference_images=["a.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("ERROR: `face_only` needs exactly two pictures") and "Nothing was rendered" in out
    assert llm.generate_image.await_count == 0


async def test_a_broken_detector_costs_the_detail_not_the_edit(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no onnxruntime here")
    monkeypatch.setattr(FR, "plan", boom)
    out, llm = await _swap(tmp_path, llm=_llm(lambda p, **k: _render(p, left=None)))
    assert out.startswith("SUCCESS"), out
    assert "`face_only` was not possible (the face detector could not run)" in out
    assert llm.generate_image.await_count == 1


def _sequence(*renders):
    """A node that answers each call with the next render kind."""
    left = list(renders)

    def render(p, **k):
        kind = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(kind, BaseException):
            raise kind
        if kind == "empty":
            return {"data": [{"b64_json": ""}]}
        return _render(p, **kind)
    return render


#: what the node gives back: the old face / the new face / the left picture redrawn narrower
MISS, HIT, MOVED = {"left": None}, {"left": GREEN}, {"left": None, "squeeze": 0.95}
STOP = "Do NOT call image_generation again for this swap in this turn"
INVITE = "you may re-attempt AT MOST ONCE"
CAVEAT = "tell the user the face swap may not have applied — the tool measured little change in the face"
FAILED = "ERROR: the face swap did not work this time."


def _one_story(out, *, picture):
    """Every result tells the model ONE thing to do (review: display it, look at it and say it failed, at once)."""
    assert (INVITE in out) + (STOP in out) <= 1
    assert ("![generated image]" in out) is picture
    if CAVEAT in out or not picture:            # (a fallback's ordinary closing may still offer a look: that is no render)
        for clash in ("vision_analysis", "write nothing after the markdown line", "WHAT THE PICTURE SHOWS",
                      "telling the user what you ASKED"):
            assert clash not in out, clash


def _plan_box():
    return FR.plan(SCENE, PORTRAIT).box


async def test_a_swap_that_missed_is_rendered_once_more_and_the_hit_is_kept(tmp_path):
    # live: 3 of 12 renders came back with the old face; the model spent its turn checking and retrying
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, HIT)), seed=11, negative_prompt="blurry")
    assert llm.generate_image.await_count == 2
    first, second = (c.args[0] for c in llm.generate_image.call_args_list)
    assert {k: v for k, v in first.items() if k != "seed"} == second and first["seed"] == 11   # the same seed would miss again
    assert second.get("negative_prompt") == "blurry"
    l, t, r, b = _plan_box()
    assert _near(_saved(out, tmp_path).getpixel(((l + r) // 2, (t + b) // 2)), GREEN)
    assert CAVEAT not in out and INVITE in out and STOP not in out
    _one_story(out, picture=True)
    # the render kept beside it is the one that was used
    joined = next(p for p in tmp_path.iterdir() if p.name.startswith("joined_"))
    assert _near(Image.open(joined).convert("RGB").getpixel((_edge_px() // 2, 380)), GREEN)


async def test_two_renders_that_changed_the_face_little_show_the_picture_with_one_caveat(tmp_path):
    # review: returned as an error, a measured "old face" hid good swaps between similar faces — the measure
    # was calibrated on a beard. The picture is shown; the model adds one sentence and stops.
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, MISS)))
    assert llm.generate_image.await_count == 2 and IG.FACE_RETRIES == 1    # never a third
    assert out.startswith("SUCCESS") and "only its head area redrawn" in out
    assert _saved(out, tmp_path).size == (600, 816)
    assert CAVEAT + ", in both of its renders" in out and STOP in out
    assert out.rstrip().endswith("(each try takes about 6 minutes).")      # the caveat is the closing instruction
    _one_story(out, picture=True)


async def test_the_look_owned_closing_is_replaced_by_the_caveat(tmp_path, monkeypatch):
    # production runs with the look on: its "write nothing after the markdown line" must not follow a caveat
    monkeypatch.setattr(IG, "render_look_enabled", lambda: True)
    monkeypatch.setattr(IG, "look_owned_enabled", lambda: True)

    async def look(*a, **k):
        IG.RECENT_LOOK_SECONDS.append(1.0)
        return "a man in a cap holds a glass of beer"
    monkeypatch.setattr(IG, "scene_look", look)
    out, _ = await _swap(tmp_path, llm=_llm(_sequence(MISS, MISS)))
    assert CAVEAT in out
    _one_story(out, picture=True)
    hit, _ = await _swap(tmp_path)
    assert "a man in a cap holds a glass of beer" in hit and CAVEAT not in hit   # an applied swap keeps the look


@pytest.mark.parametrize("ratios, kept_is_second", [(((10.0, 10.0), (13.0, 10.0)), True),
                                                    (((13.0, 10.0), (10.0, 10.0)), False),
                                                    (((14.0, 10.0), (20.0, 20.0)), False),      # 1.4 beats 1.0: the ratio, not the amount
                                                    (((12.0, 10.0), (12.0, 10.0)), False)])     # equal: the first stays
async def test_of_two_uncertain_renders_the_one_whose_face_changed_more_is_kept(tmp_path, monkeypatch, ratios, kept_is_second):
    measured = list(ratios)
    monkeypatch.setattr(FR, "face_change", lambda plan, head: measured.pop(0))
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, {"left": None, "mark": True})))
    assert llm.generate_image.await_count == 2 and CAVEAT in out
    joined = next(p for p in tmp_path.iterdir() if p.name.startswith("joined_"))
    marked = _near(Image.open(joined).convert("RGB").getpixel((1140, 10)), (255, 0, 255), 30)
    assert marked is kept_is_second


async def test_an_uncertain_render_is_kept_over_one_that_does_not_line_up(tmp_path):
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, MOVED)))
    assert llm.generate_image.await_count == 2
    assert out.startswith("SUCCESS") and _saved(out, tmp_path).size == (600, 816)
    # only ONE render was measured as little change: "both" would be false (review)
    assert CAVEAT in out and "both of its renders" not in out
    _one_story(out, picture=True)


@pytest.mark.parametrize("second", [RuntimeError("node 503"), "empty"])
async def test_a_failed_second_render_leaves_the_first_standing(tmp_path, second):
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, second)))
    assert out.startswith("SUCCESS") and _saved(out, tmp_path).size == (600, 816)
    assert CAVEAT in out and "both of its renders" not in out
    _one_story(out, picture=True)


async def test_the_record_is_the_kept_renders_own(tmp_path):
    # the second render replaced the first: its steps are the ones reported
    def render(p, **k):
        first = render.calls == 0
        render.calls += 1
        return {**_render(p, left=None if first else GREEN), "steps": 12 if first else 9}
    render.calls = 0
    out, _ = await _swap(tmp_path, llm=_llm(render))
    assert "Rendered at 600x816 in 9 steps" in out


async def test_both_renders_are_booked_as_edits(tmp_path):
    IG.RECENT_RENDER_SECONDS["edit"].clear(), IG.RECENT_RENDER_SECONDS["generate"].clear()
    await _swap(tmp_path, llm=_llm(_sequence(MISS, HIT)))
    assert len(IG.RECENT_RENDER_SECONDS["edit"]) == 2 and not IG.RECENT_RENDER_SECONDS["generate"]


# ── a head that does not line up: once more, then a plain failure ────────────

@pytest.mark.parametrize("first", [MOVED, {"left": None, "shift": 0.06}, {"left": None, "keep_layout": False}, "junk"])
async def test_a_head_that_does_not_line_up_is_rendered_once_more(tmp_path, first):
    # operator 2026-11-27, after a live probe: the second render is a HEAD render again. (It had been the
    # whole-picture edit; that came back with the old face, unchecked, as a success, and the model spent a
    # third render on it.) A miss is mostly the seed.
    calls = []

    def render(p, **k):
        calls.append(p)
        if len(calls) == 1:
            if first == "junk":
                return {"data": [{"b64_json": base64.b64encode(b"not a picture at all").decode()}]}
            return _render(p, **first)
        return _render(p)
    out, llm = await _swap(tmp_path, llm=_llm(render), seed=11, negative_prompt="blurry")
    assert len(calls) == 2
    assert {k: v for k, v in calls[0].items() if k != "seed"} == calls[1] and calls[0]["seed"] == 11
    assert _sent_ref(llm, 1).size == STRIP                                  # the head strip again, not the whole picture
    assert out.startswith("SUCCESS") and "only its head area redrawn" in out and CAVEAT not in out
    l, t, r, b = _plan_box()
    assert _near(_saved(out, tmp_path).getpixel(((l + r) // 2, (t + b) // 2)), GREEN)
    assert "cut back to the first picture" not in out
    _one_story(out, picture=True)


async def test_a_head_that_lines_up_only_the_second_time_with_little_change_gets_the_caveat(tmp_path):
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MOVED, MISS)))
    assert llm.generate_image.await_count == 2 and out.startswith("SUCCESS")
    assert _saved(out, tmp_path).size == (600, 816)
    # ONE render was measured as little change: "both" would be false
    assert CAVEAT in out and "both of its renders" not in out
    _one_story(out, picture=True)


async def test_a_head_that_never_lines_up_is_one_plain_failure_and_the_render_is_kept(tmp_path):
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MOVED, MOVED)))
    assert llm.generate_image.await_count == 2                              # never a third
    assert out.startswith(FAILED) and out.index(STOP) < 80
    assert "did not line up with the photo in either of the tool's two renders, so it could not be put back" in out
    assert "There is NO finished picture to show" in out and "it is not the result and must not be shown as one" in out
    assert "the call without `face_only` edits the whole picture, at a smaller size" in out
    assert "no time left" not in out and "switched off" not in out and "second render failed" not in out
    _one_story(out, picture=False)
    pngs = sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".png")
    assert len(pngs) == 1 and pngs[0].startswith("joined_") and pngs[0] in out
    assert Image.open(tmp_path / pngs[0]).size[0] == 1152                   # the raw render, for the record


@pytest.mark.parametrize("second", [RuntimeError("node 503 timeout"), "empty"])
async def test_a_second_render_that_fails_after_a_head_that_did_not_line_up(tmp_path, second):
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MOVED, second)))
    assert llm.generate_image.await_count == 2
    assert out.startswith(FAILED) and "so it could not be put back, and the second render failed." in out
    assert "two renders" not in out and "node 503" not in out               # one render counted; no inner advice quoted
    _one_story(out, picture=False)
    assert [p.name[:7] for p in tmp_path.iterdir() if p.suffix == ".png"] == ["joined_"]


async def test_no_time_for_a_second_render(tmp_path, monkeypatch):
    # the second render needs its own time AND the look that follows it
    need = IG._single_render_seconds("edit") + IG._look_seconds()
    assert IG._look_seconds() > 0
    monkeypatch.setattr(IG, "_request_time_left", lambda: need - 1)
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, HIT)))
    assert llm.generate_image.await_count == 1 and out.startswith("SUCCESS") and CAVEAT in out
    _one_story(out, picture=True)
    moved, llm = await _swap(tmp_path, llm=_llm(_sequence(MOVED, HIT)))
    assert llm.generate_image.await_count == 1
    assert moved.startswith(FAILED) and moved.index(STOP) < 80
    assert "did not line up with the photo, so it could not be put back, and the request had no time left" in moved
    assert "There is NO finished picture to show" in moved
    _one_story(moved, picture=False)
    named = [p.name for p in tmp_path.iterdir() if p.name.startswith("joined_") and p.name in moved]
    assert len(named) == 1 and Image.open(tmp_path / named[0]).size[0] == 1152
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("gen_") and p.name in moved]
    monkeypatch.setattr(IG, "_request_time_left", lambda: need + 1)
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, HIT)))
    assert llm.generate_image.await_count == 2 and CAVEAT not in out


async def test_second_renders_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setattr(IG, "FACE_RETRIES", 0)
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, HIT)))
    assert llm.generate_image.await_count == 1 and CAVEAT in out
    moved, llm = await _swap(tmp_path, llm=_llm(_sequence(MOVED, HIT)))
    assert llm.generate_image.await_count == 1 and moved.startswith(FAILED)
    assert "second renders are switched off" in moved and "no time left" not in moved


async def test_no_measurement_is_no_verdict(tmp_path, monkeypatch):
    # the face box fell outside the square, an unreadable cut: nothing says the swap missed
    monkeypatch.setattr(FR, "face_change", lambda plan, head: None)
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, HIT)))
    assert llm.generate_image.await_count == 1 and out.startswith("SUCCESS") and CAVEAT not in out


async def test_a_swap_that_applied_is_not_rendered_again_and_carries_no_warning(tmp_path):
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(HIT, MISS)))
    assert llm.generate_image.await_count == 1 and CAVEAT not in out and INVITE in out
    _one_story(out, picture=True)


# ── a render that is paid for is never lost ──────────────────────────────────

async def test_a_cancel_during_the_second_render_keeps_the_first_and_still_cancels(tmp_path):
    import asyncio
    with pytest.raises(asyncio.CancelledError):
        await _swap(tmp_path, llm=_llm(_sequence(MISS, asyncio.CancelledError())))
    kept = [p for p in tmp_path.iterdir() if p.name.startswith("gen_")]
    assert len(kept) == 1 and Image.open(kept[0]).size == (600, 816)       # the photo with the first head put back


async def test_a_cancel_during_the_second_render_after_a_moved_first_keeps_the_raw_render(tmp_path):
    import asyncio
    with pytest.raises(asyncio.CancelledError):
        await _swap(tmp_path, llm=_llm(_sequence(MOVED, asyncio.CancelledError())))
    assert sorted(p.name[:7] for p in tmp_path.iterdir() if p.suffix == ".png") == ["joined_"]


async def test_a_cancel_is_never_replaced_by_a_failure_to_save(tmp_path, monkeypatch):
    import asyncio
    real = Path.write_bytes

    def refuse(self, data):
        if self.name.startswith(("gen_", "joined_")):
            raise OSError("disk full")
        return real(self, data)
    monkeypatch.setattr(Path, "write_bytes", refuse)
    with pytest.raises(asyncio.CancelledError):
        await _swap(tmp_path, llm=_llm(_sequence(MISS, asyncio.CancelledError())))


@pytest.mark.parametrize("where", ["take_head", "paste_back"])
async def test_a_cancel_right_after_a_render_keeps_it_too(tmp_path, monkeypatch, where):
    # review: only the second render call was covered; a cancel during the check or the paste lost the render
    import asyncio
    real, calls = getattr(FR, where), []

    def once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise asyncio.CancelledError()
        return real(*a, **k)
    monkeypatch.setattr(FR, where, once)
    with pytest.raises(asyncio.CancelledError):
        await _swap(tmp_path)
    kept = [p.name[:4] for p in tmp_path.iterdir() if p.suffix == ".png"]
    assert kept == (["join"] if where == "take_head" else ["gen_"])


async def test_a_fault_after_the_render_keeps_it_and_is_a_tool_error(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise ValueError("boom")
    monkeypatch.setattr(FR, "face_change", broken)
    out, _ = await _swap(tmp_path)
    assert out.startswith("ERROR generating image: boom")
    assert [p.name[:4] for p in tmp_path.iterdir() if p.suffix == ".png"] == ["join"]      # the raw render: no head was cut yet


async def test_what_is_kept_after_a_failure_is_recorded_like_any_render(tmp_path, monkeypatch):
    import ghost_agent.tools.file_system as FS
    noted, prepared = [], []
    monkeypatch.setattr(FS, "note_project_write_hook", lambda d, path, **k: noted.append(Path(path).name))
    monkeypatch.setattr(FS, "prepare_project_write_hook", lambda d, *paths: prepared.extend(Path(x).name for x in paths))
    monkeypatch.setattr(IG, "_request_time_left", lambda: 5.0)
    out, _ = await _swap(tmp_path, llm=_llm(_sequence(MOVED, HIT)))
    assert out.startswith(FAILED) and len(noted) == 1 and noted[0].startswith("joined_") and prepared == noted


async def test_a_photo_that_was_reduced_is_not_said_to_keep_its_size(tmp_path):
    Image.open(SCENE).resize((2400, 3264)).save(tmp_path / "scene.jpg", quality=90)
    _copy(tmp_path, PORTRAIT, "face.jpg")
    out = await tool_generate_image(prompt="c", reference_images=["scene.jpg", "face.jpg"], face_only=True,
                                    llm_client=_llm(), sandbox_dir=tmp_path)
    assert "the rest of the picture is the original, reduced to 1506x2048 from 2400x3264" in out
    assert "at its own size" not in out and _saved(out, tmp_path).size == (1506, 2048)
    small, _ = await _swap(tmp_path)
    assert "the rest of the picture is the original, at its own size" in small


async def test_a_face_named_in_subjects_swaps_the_same_way(tmp_path, monkeypatch):
    async def fetch(subject, folder, proxy, is_image=None):
        p = Path(folder) / "subject.jpg"
        shutil.copyfile(PORTRAIT, p)
        return (p,)
    monkeypatch.setattr(SP, "fetch_subject_photo", fetch)
    _copy(tmp_path, SCENE, "scene.jpg")
    llm = _llm()
    out = await tool_generate_image(prompt="c", reference_images=["scene.jpg"], subjects=["Elena Markou"],
                                    face_only=True, llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS") and "only its head area redrawn" in out
    assert "`face_only` was ignored" not in out and _sent_ref(llm).size == STRIP
    assert _saved(out, tmp_path).size == (600, 816)


async def test_face_only_with_names_but_no_picture_to_edit_is_said(tmp_path, monkeypatch):
    async def fetch(subject, folder, proxy, is_image=None):
        p = Path(folder) / f"{subject[:3]}.jpg"
        shutil.copyfile(PORTRAIT, p)
        return (p,)
    monkeypatch.setattr(SP, "fetch_subject_photo", fetch)
    llm = _llm(lambda p, **k: _render(p, left=None))
    out = await tool_generate_image(prompt="c", subjects=["Elena Markou", "Markos Elenis"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    # §4VQ-b r1: refused before the node (it rendered a new scene of both from a keep list before)
    assert out.startswith("ERROR: `face_only` needs exactly two pictures: the picture to edit in `reference_images`")
    assert "0 different file(s)" in out and "and 2 name(s)" in out and llm.generate_image.await_count == 0


async def test_a_refused_face_swap_is_refused_whatever_else_was_asked(tmp_path):
    _copy(tmp_path, SCENE, "a.jpg")
    llm = _llm(lambda p, **k: {"data": [{"b64_json": base64.b64encode(_png(Image.new("RGB", (64, 64)))).decode()}]})
    out = await tool_generate_image(prompt="c", reference_images=["a.jpg"], face_only=True, size="banana",
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("ERROR: `face_only` needs exactly two pictures") and llm.generate_image.await_count == 0


async def test_the_flag_never_ends_up_in_the_prompt(tmp_path):
    out, llm = await _swap(tmp_path, face_only="true")
    sent = llm.generate_image.call_args_list[0].args[0]["prompt"]
    assert sent.endswith("put the right face on the left man") and "face_only" not in sent


@pytest.mark.parametrize("flag, head", [("true", True), ("True", True), ("1", True), ("false", False), ("", False),
                                        (False, False), (None, False)])
async def test_the_flag_arrives_as_text_too(tmp_path, flag, head):
    out, llm = await _swap(tmp_path, face_only=flag, keep_first=True)
    assert ("only its head area redrawn" in out) is head
    assert (_sent_ref(llm).size == STRIP) is head


async def test_a_size_asked_with_a_face_swap_is_dropped_and_said(tmp_path):
    out, llm = await _swap(tmp_path, width=1024, height=1024)
    assert "the requested size was ignored" in out
    assert "width" not in llm.generate_image.call_args_list[0].args[0]


@pytest.mark.parametrize("args, expect", [
    ({"prompt": "p", "reference_images": ["a", "b"], "face_only": True}, "single"),
    ({"prompt": "p", "reference_images": ["a", "b"], "face_only": "true"}, "single"),
    ({"prompt": "p", "reference_images": ["a", "b"]}, "ladder"),
    ({"prompt": "p", "reference_images": ["a", "b"], "face_only": False}, "ladder"),
])
def test_the_time_estimate_is_one_render_for_a_face_swap(args, expect, monkeypatch):
    monkeypatch.setattr(IG, "render_look_enabled", lambda: False)
    single = IG._single_render_seconds("edit")
    got = expected_render_seconds(args)
    assert (got == single) if expect == "single" else (got > single * 1.5)


# ── what the model and a member can reach ────────────────────────────────────

def _image_tool():
    from unittest.mock import MagicMock
    ctx = MagicMock()
    ctx.llm_client.image_gen_clients = ["http://gpu"]
    return next(t["function"] for t in get_active_tool_definitions(ctx) if t["function"]["name"] == "image_generation")


def test_the_argument_is_in_the_schema_and_a_member_may_send_it():
    props = _image_tool()["parameters"]["properties"]
    assert props["face_only"]["type"] == "boolean"
    assert "face_only" in GhostAgent._MEMBER_IMAGE_KEYS
    # every argument the schema shows a member is one the member check lets through
    assert set(props) - {"size"} <= GhostAgent._MEMBER_IMAGE_KEYS | {"size"}


def test_loading_the_module_does_not_load_the_detector_runtime():
    # onnxruntime is heavy; it loads at the first face swap, never at import
    code = ("import sys; import ghost_agent.tools.image_gen, ghost_agent.tools.face_region; "
            "print('onnxruntime' in sys.modules)")
    src = str(Path(__file__).resolve().parents[1] / "src")
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env={**__import__("os").environ, "PYTHONPATH": src})
    assert got.stdout.strip() == "False", got.stdout + got.stderr


# ── §4VQ-b: the tool writes the swap sentence ───────────────────────────────

async def test_the_swap_sentence_is_the_tools_and_the_request_is_what_to_keep(tmp_path):
    """§4VQ-b world: the model's own phrasing ("…with the bearded man's face…") applied 2 of 5 on
    the node; the tool's sentence with a generic keep list swapped 5 of 5 but lost the cap or the
    glasses on 4. The tool writes the swap; the model's prompt is the photo's own items to keep."""
    out, llm = await _swap(tmp_path)
    assert out.startswith("SUCCESS"), out
    sent = llm.generate_image.call_args_list[0].args[0]["prompt"]
    assert sent.startswith("This image is 2 pictures side by side")
    assert sent.count(IG.FACE_SWAP_SENTENCE) == 1
    assert sent.endswith("The change to the left picture: " + IG.FACE_SWAP_SENTENCE
                         + " Keep everything else in the left picture exactly the same: "
                         + "put the right face on the left man")
    assert "the face of the person in the right picture" in IG.FACE_SWAP_SENTENCE


async def test_the_second_render_carries_the_same_sentence(tmp_path):
    out, llm = await _swap(tmp_path, llm=_llm(_sequence(MISS, HIT)), seed=11)
    assert llm.generate_image.await_count == 2
    assert all(c.args[0]["prompt"].count(IG.FACE_SWAP_SENTENCE) == 1 for c in llm.generate_image.call_args_list)


async def test_a_whole_picture_fallback_still_carries_the_swap_sentence(tmp_path):
    """r1 world: no face to work on → the whole-picture edit was sent the keep list alone as "the
    change" (no word of a face). It is still a swap: the same sentence, the whole picture."""
    _plain(tmp_path, "scene.jpg")
    _copy(tmp_path, PORTRAIT, "face.jpg")
    llm = _llm(lambda p, **k: _render(p, left=None))
    out = await tool_generate_image(prompt="c", reference_images=["scene.jpg", "face.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert "`face_only` was not possible" in out
    sent = llm.generate_image.call_args_list[0].args[0]["prompt"]
    assert sent.endswith("The change to the left picture: " + IG.FACE_SWAP_SENTENCE + IG.FACE_SWAP_KEEP + "c")


async def test_a_plain_keep_first_edit_is_not_told_to_swap_a_face(tmp_path):
    _copy(tmp_path, SCENE, "scene.jpg")
    _copy(tmp_path, PORTRAIT, "face.jpg")
    llm = _llm()
    await tool_generate_image(prompt="make the cap red", reference_images=["scene.jpg", "face.jpg"],
                              keep_first=True, llm_client=llm, sandbox_dir=tmp_path)
    assert IG.FACE_SWAP_SENTENCE not in llm.generate_image.call_args_list[0].args[0]["prompt"]


def test_the_tool_description_asks_for_the_items_to_keep():
    desc = _image_tool()["parameters"]["properties"]["face_only"]["description"]
    assert "the tool writes the swap instruction itself" in desc and "list of what in the first photo stays" in desc
    assert "glasses" in desc and "hat" in desc


def test_the_main_description_no_longer_asks_for_the_new_face_in_words():
    """r1 world: the main description still said "in that prompt say what the new face has (beard,
    eyebrows …)" beside the new keep-list rule — the arm measured no better than today."""
    desc = _image_tool()["description"]
    assert "say what the new face has" not in desc
    assert "the prompt is ONLY what in the first photo stays" in desc


async def test_a_swap_that_applied_asks_for_a_fuller_keep_list_not_new_wording(tmp_path):
    out, _ = await _swap(tmp_path)
    assert "differently-worded instruction" not in out
    assert "re-attempt AT MOST ONCE with a fuller list of what must stay" in out


async def test_the_whole_picture_fallback_asks_for_a_fuller_keep_list_too(tmp_path):
    _plain(tmp_path, "scene.jpg")
    _copy(tmp_path, PORTRAIT, "face.jpg")
    llm = _llm(lambda p, **k: _render(p, left=None))
    out = await tool_generate_image(prompt="the cap", reference_images=["scene.jpg", "face.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert "fuller list of what must stay" in out and "differently-worded instruction" not in out


async def test_a_plain_edit_keeps_the_old_retry_advice(tmp_path):
    _copy(tmp_path, SCENE, "scene.jpg")
    _copy(tmp_path, PORTRAIT, "face.jpg")
    llm = _llm()
    out = await tool_generate_image(prompt="make the cap red", reference_images=["scene.jpg", "face.jpg"],
                                    keep_first=True, llm_client=llm, sandbox_dir=tmp_path)
    assert "differently-worded instruction" in out


def test_exact_mode_names_the_face_swap_exception():
    from ghost_agent.core import prompts as P
    tool = _image_tool()
    assert "not with `face_only`: there the prompt is only what stays" in tool["description"]
    assert "With `face_only` the prompt is ONLY the list" in tool["parameters"]["properties"]["prompt"]["description"]
    assert any("A face swap with `face_only` is the one exception" in str(v) for v in vars(P).values()
               if isinstance(v, str))


async def test_a_file_named_twice_is_said_to_count_once(tmp_path):
    _copy(tmp_path, SCENE, "scene.jpg")
    llm = _llm()
    out = await tool_generate_image(prompt="the cap", reference_images=["scene.jpg", "scene.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("ERROR") and "the same file twice counts once" in out


async def test_two_people_in_the_picture_to_edit_are_refused_with_the_way_to_name_one(tmp_path):
    """§4VQ-b r3 world: the whole-picture fallback was told "replace the face of THE person" in a
    group photo, and the prompt (only a keep list) could not say which — the node chose."""
    _two_people(tmp_path, "scene.jpg")
    _copy(tmp_path, PORTRAIT, "face.jpg")
    llm = _llm()
    out = await tool_generate_image(prompt="the grey jacket, the background", reference_images=["scene.jpg", "face.jpg"],
                                    face_only=True, llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("ERROR: `face_only` cannot be used on this picture (") and "two or more faces" in out
    assert "WITHOUT `face_only`" in out and "names the person" in out and "Nothing was rendered" in out
    assert llm.generate_image.await_count == 0
