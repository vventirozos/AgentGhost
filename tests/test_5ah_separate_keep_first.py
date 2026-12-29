"""§5AH (operator, 2026-12-26): on the node that takes several references, an edit of one picture
from another still went out as one joined strip with "This image is 2 pictures side by side …
Edit ONLY the LEFT picture". Only the photos of a NEW scene had moved to separate references (§4ZU).

With `GHOST_IMAGE_NODE_REFERENCES` 2 or 3 a `keep_first` edit sends the picture to edit as
"image 1" and the others as "image 2" (and 3), asks for the first picture's shape and cuts nothing
out of the render. A `face_only` edit sends the head square and the face the same way, and the
render IS the head square. With nothing set the joined strip goes out as before.
"""
import base64
import io
import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from PIL import Image

import ghost_agent.tools.face_region as FR
import ghost_agent.tools.image_gen as IG
from ghost_agent.core.agent import _turn_edit_reference
from ghost_agent.tools.image_gen import tool_generate_image
from ghost_agent.tools.registry import get_active_tool_definitions
from ghost_agent.utils import image_node

RED, BLUE, GREEN = (200, 20, 20), (20, 20, 200), (20, 200, 20)
FACES = Path(__file__).parent / "fixtures" / "faces"
SCENE, PORTRAIT = FACES / "scene.jpg", FACES / "portrait.jpg"


def _png(im) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg(w, h, colour) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _answer(im):
    return {"data": [{"b64_json": base64.b64encode(_png(im)).decode()}], "width": im.width, "height": im.height,
            "seed": 7}


def _llm(render=None):
    llm = AsyncMock()
    llm.image_gen_clients = [{"model": "Nova"}]
    llm.generate_image.side_effect = render or (lambda p, **k: _answer(Image.new("RGB", (832, 1088), GREEN)))
    llm.chat_completion.return_value = {"choices": [{"message": {"content": json.dumps(
        {"collage": "NO", "confidence": 0.9, "evidence": "e", "scene": "a scene"})}}]}
    return llm


def _files(d):
    (Path(d) / "a.jpg").write_bytes(_jpeg(300, 400, RED))
    (Path(d) / "b.jpg").write_bytes(_jpeg(500, 320, BLUE))
    (Path(d) / "c.jpg").write_bytes(_jpeg(320, 320, GREEN))


def _sent(llm, n=0):
    sent = llm.generate_image.call_args_list[n].args[0]
    return sent, [Image.open(io.BytesIO(base64.b64decode(r))).convert("RGB") for r in sent["reference_images"]]


def _saved(out, d):
    name = out.split("/api/download/")[1].split(")")[0]
    return Image.open(Path(d) / name).convert("RGB")


def _near(px, colour, tol=45):
    return all(abs(int(a) - int(b)) < tol for a, b in zip(px, colour))


@pytest.fixture
def three(monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")


# ── an edit of the first picture ─────────────────────────────────────────────────────────────

async def test_the_picture_to_edit_and_the_other_go_as_two_references(tmp_path, three):
    _files(tmp_path)
    llm = _llm()
    out = await tool_generate_image(prompt="put the hat on", reference_images=["a.jpg", "b.jpg"], keep_first=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS"), out
    sent, refs = _sent(llm)
    assert [r.size for r in refs] == [(300, 400), (500, 320)]          # each in its own shape, the edited one first
    assert _near(refs[0].getpixel((150, 200)), RED) and _near(refs[1].getpixel((250, 160)), BLUE)
    assert sent["prompt"] == ("Edit image 1. Image 2 only shows what to use. Keep the framing, the background and "
                              "everything in image 1 that the change does not name. The change to image 1: "
                              "put the hat on")
    assert llm.generate_image.await_count == 1


async def test_the_strip_wording_is_not_sent(tmp_path, three):
    _files(tmp_path)
    llm = _llm()
    await tool_generate_image(prompt="put the hat on", reference_images=["a.jpg", "b.jpg"], keep_first=True,
                              llm_client=llm, sandbox_dir=tmp_path)
    p = _sent(llm)[0]["prompt"]
    for old in ("side by side", "LEFT picture", "RIGHT picture", "left picture", "right picture", "gap between"):
        assert old not in p


async def test_the_render_is_asked_in_the_first_pictures_shape_and_is_not_cut(tmp_path, three):
    _files(tmp_path)
    llm = _llm()
    out = await tool_generate_image(prompt="c", reference_images=["a.jpg", "b.jpg"], keep_first=True, width=1024,
                                    height=512, llm_client=llm, sandbox_dir=tmp_path)
    sent, _ = _sent(llm)
    assert (sent["width"], sent["height"]) == (300, 400)               # a shape: the node picks the legal size
    assert _saved(out, tmp_path).size == (832, 1088)                   # the render as it came
    assert "Rendered at 832x1088" in out
    assert "cut back" not in out and "could not confirm" not in out and "you asked for" not in out
    assert "the requested size was ignored" in out
    assert not list(tmp_path.glob("joined_*"))


async def test_the_result_says_what_the_model_saw_and_the_checks_read_it(tmp_path, three):
    _files(tmp_path)
    out = await tool_generate_image(prompt="c", reference_images=["a.jpg", "b.jpg"], keep_first=True,
                                    llm_client=_llm(), sandbox_dir=tmp_path)
    assert ("REFERENCE: the model saw these pictures as separate references, the first one the picture it "
            "edited: a.jpg, b.jpg.") in out
    assert "edited from the first picture, with the other pictures as separate references" in out
    assert "joined" not in out
    turn = [{"name": "image_generation", "content": out}]
    assert _turn_edit_reference(turn) == "a.jpg"


async def test_three_pictures_are_images_one_to_three(tmp_path, three):
    _files(tmp_path)
    llm = _llm()
    await tool_generate_image(prompt="c", reference_images=["a.jpg", "b.jpg", "c.jpg"], keep_first=True,
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _sent(llm)
    assert [r.size for r in refs] == [(300, 400), (500, 320), (320, 320)]
    assert sent["prompt"].startswith("Edit image 1. Images 2 and 3 only show what to use. Keep the framing")


async def test_a_looked_up_subject_is_named_by_its_image_number(tmp_path, three, monkeypatch):
    import ghost_agent.tools.subject_photos as SP

    async def fetch(subject, folder, proxy, is_image=None):
        p = Path(folder) / "ref_albert_einstein.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_jpeg(300, 400, BLUE))
        return (p,)
    monkeypatch.setattr(SP, "fetch_subject_photo", fetch)
    _files(tmp_path)
    llm = _llm()
    out = await tool_generate_image(prompt="c", reference_images=["a.jpg"], subjects=["Albert Einstein"],
                                    keep_first=True, llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS"), out
    sent, refs = _sent(llm)
    assert len(refs) == 2
    assert sent["prompt"].startswith("Edit image 1. Image 2 only shows what to use: image 2 shows Albert Einstein. ")
    assert "the picture to edit" not in sent["prompt"]


async def test_a_node_limit_of_two_keeps_three_pictures_on_the_strip(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "2")
    _files(tmp_path)
    llm = _llm()
    await tool_generate_image(prompt="c", reference_images=["a.jpg", "b.jpg", "c.jpg"], keep_first=True,
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _sent(llm)
    assert len(refs) == 1 and "Edit ONLY the LEFT picture" in sent["prompt"] and "width" not in sent
    # the model was told to write "image 1 … image 3" on this node: the strip says which panel each is
    assert ("In the change below, image 1 is the left picture and images 2 and 3 are the others, left to right. "
            "The change to the left picture: c") in sent["prompt"]


async def test_unset_the_strip_goes_out_as_before(tmp_path, monkeypatch):
    monkeypatch.delenv("GHOST_IMAGE_NODE_REFERENCES", raising=False)
    _files(tmp_path)
    llm = _llm()
    out = await tool_generate_image(prompt="c", reference_images=["a.jpg", "b.jpg"], keep_first=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _sent(llm)
    assert len(refs) == 1 and refs[0].width > refs[0].height
    assert sent["prompt"].startswith("This image is 2 pictures side by side with a gap between them. Edit ONLY the LEFT")
    assert "width" not in sent and "image 1" not in sent["prompt"]
    assert "REFERENCE: the model saw these pictures joined left to right: a.jpg, b.jpg." in out


async def test_a_picture_the_node_cannot_read_alone_keeps_the_strip(tmp_path, three):
    _files(tmp_path)
    (Path(tmp_path) / "icon.jpg").write_bytes(_jpeg(48, 48, BLUE))     # under 64 px a side
    llm = _llm()
    await tool_generate_image(prompt="c", reference_images=["a.jpg", "icon.jpg"], keep_first=True,
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _sent(llm)
    assert len(refs) == 1 and "Edit ONLY the LEFT picture" in sent["prompt"] and "width" not in sent
    assert sent["prompt"].endswith("In the change below, image 1 is the left picture and image 2 is the right "
                                   "picture. The change to the left picture: c")


async def test_a_picture_over_the_nodes_byte_limit_is_made_smaller_and_goes_alone(tmp_path, three, monkeypatch):
    import ghost_agent.tools.subject_photos as SP
    _files(tmp_path)
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (1600, 1600, 3), dtype=np.uint8)).save(Path(tmp_path) / "noise.jpg", quality=40)
    alone = len(SP.pad_photo(Path(tmp_path) / "noise.jpg", None))       # sent at quality 90: larger than the file
    assert (Path(tmp_path) / "noise.jpg").stat().st_size < alone - 1
    monkeypatch.setattr(IG, "MAX_REFERENCE_BYTES", alone - 1)          # as a reference of its own it is too large
    llm = _llm()
    await tool_generate_image(prompt="c", reference_images=["a.jpg", "noise.jpg"], keep_first=True,
                              llm_client=llm, sandbox_dir=tmp_path)
    # (§5BG: it used to fall back to the joined strip, which this node copies)
    sent, refs = _sent(llm)
    assert len(refs) == 2 and "Edit image 1." in sent["prompt"]
    assert all(len(base64.b64decode(r)) <= alone - 1 for r in sent["reference_images"])


async def test_a_refused_long_prompt_is_cut_for_the_strip_and_the_result_says_so(tmp_path, three):
    _files(tmp_path)
    prompts = []

    def render(payload, **k):
        prompts.append(payload["prompt"])                    # (the tool reuses the payload object)
        if len(payload["reference_images"]) > 1:
            raise RuntimeError("at most 1 reference images (got 2)")
        ref = Image.open(io.BytesIO(base64.b64decode(payload["reference_images"][0]))).convert("RGB")
        return _answer(ref.resize((736, round(ref.height * 736 / ref.width))))
    llm = _llm(render)
    lead = len("Edit image 1. Image 2 only shows what to use. Keep the framing, the background and everything in "
               "image 1 that the change does not name. The change to image 1: ")
    long = ("x" * (IG.MAX_PROMPT_CHARS - lead - 4)) + " END"            # fits the separate lead exactly
    out = await tool_generate_image(prompt=long, reference_images=["a.jpg", "b.jpg"], keep_first=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    first, second = prompts
    assert first.endswith(" END") and len(first) == IG.MAX_PROMPT_CHARS
    assert len(second) == IG.MAX_PROMPT_CHARS and not second.endswith(" END")     # the strip's lead is longer
    assert "NOTE: the prompt was truncated" in out


async def test_a_node_that_refuses_them_gets_the_strip_with_its_own_wording_and_no_size(tmp_path, three):
    _files(tmp_path)
    calls = []

    def render(payload, **k):
        calls.append(payload)
        if len(payload["reference_images"]) > 1:
            raise RuntimeError("HTTP 400: at most 1 reference images (got 2)")
        ref = Image.open(io.BytesIO(base64.b64decode(payload["reference_images"][0]))).convert("RGB")
        return _answer(ref.resize((736, round(ref.height * 736 / ref.width))))
    llm = _llm(render)
    out = await tool_generate_image(prompt="put the hat on", reference_images=["a.jpg", "b.jpg"], keep_first=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS"), out
    assert len(calls) == 2
    second, refs = _sent(llm, 1)
    assert len(refs) == 1 and refs[0].width > refs[0].height
    assert second["prompt"] == ("This image is 2 pictures side by side with a gap between them. Edit ONLY the LEFT "
                                "picture. Keep the RIGHT picture exactly as it is: it only shows what to use. Keep "
                                "the pictures side by side in the same places. In the change below, image 1 is "
                                "the left picture and image 2 is the right picture. The change to the left "
                                "picture: put the hat on")
    assert "width" not in second and "height" not in second
    assert "prompt was truncated" not in out
    # the first picture is cut out of the strip's render again, and the result says what was sent
    got = _saved(out, tmp_path)
    assert got.width < got.height and _near(got.getpixel((got.width // 2, got.height // 2)), RED)
    assert "cut back to the first picture" in out
    assert "joined left to right: a.jpg, b.jpg" in out and "separate references" not in out
    assert "using the others joined beside it" in out


async def test_another_fault_of_the_node_is_not_sent_again(tmp_path, three):
    _files(tmp_path)

    def render(payload, **k):
        raise RuntimeError("HTTP 503: the node is loading")
    llm = _llm(render)
    out = await tool_generate_image(prompt="c", reference_images=["a.jpg", "b.jpg"], keep_first=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert not out.startswith("SUCCESS") and llm.generate_image.await_count == 1


async def test_a_new_scene_from_several_photos_is_unchanged(tmp_path, three):
    _files(tmp_path)
    llm = _llm()
    await tool_generate_image(prompt="they have tea", reference_images=["a.jpg", "b.jpg"],
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _sent(llm)
    assert len(refs) == 2 and sent["prompt"].startswith("A new picture of this scene: they have tea. image 1 shows")
    assert (sent["width"], sent["height"]) == (1152, 768)


# ── a face swap: the head square and the face ────────────────────────────────────────────────

def _head_render(payload, side=928, paint=GREEN, shift=0.0, size=None):
    """What the node does with the head square as image 1: the same square at its own size, the
    middle repainted (the new face) and the border kept. ``shift``: moved sideways by that share."""
    head = Image.open(io.BytesIO(base64.b64decode(payload["reference_images"][0]))).convert("RGB")
    out = head.resize(size or (side, side))
    w, h = out.size
    if paint is not None:
        out.paste(Image.new("RGB", (round(w * 0.6), round(h * 0.6)), paint), (round(w * 0.2), round(h * 0.2)))
    if shift:
        moved = Image.new("RGB", (w, h), (255, 255, 255))
        moved.paste(out, (round(shift * w), 0))
        out = moved
    return _answer(out)


async def _swap(tmp_path, llm=None, **kw):
    shutil.copyfile(SCENE, Path(tmp_path) / "scene.jpg")
    shutil.copyfile(PORTRAIT, Path(tmp_path) / "face.jpg")
    llm = llm or _llm(_head_render)
    args = {"prompt": "the blue shirt, the brick wall.", "reference_images": ["scene.jpg", "face.jpg"],
            "face_only": True, **kw}
    return await tool_generate_image(llm_client=llm, sandbox_dir=tmp_path, **args), llm


def test_the_plan_carries_the_two_panels_as_pictures_of_their_own():
    plan = FR.plan(SCENE, PORTRAIT)
    head, other = (Image.open(io.BytesIO(b)).convert("RGB") for b in (plan.head, plan.other))
    strip = Image.open(io.BytesIO(plan.strip)).convert("RGB")
    assert head.size == (1024, 1024) and other.size == (strip.width - 1024 - 16, 1024)
    # the same pixels as the strip's panels (the strip is a JPEG of them)
    for one, at in ((head, 0), (other, 1024 + 16)):
        panel = strip.crop((at, 0, at + one.width, 1024))
        assert np.abs(np.asarray(one, np.int16) - np.asarray(panel, np.int16)).mean() < 3


async def test_a_face_swap_sends_the_head_and_the_face_and_puts_the_head_back(tmp_path, three):
    out, llm = await _swap(tmp_path)
    assert out.startswith("SUCCESS"), out
    sent, refs = _sent(llm)
    plan = FR.plan(SCENE, PORTRAIT)
    assert [r.size for r in refs] == [(1024, 1024), Image.open(io.BytesIO(plan.other)).size]
    assert (sent["width"], sent["height"]) == (1024, 1024)             # a square: the head square's shape
    assert sent["prompt"] == (
        "Edit image 1. Replace the face of the person in image 1 with the face of the person in image 2, keeping "
        "the facial characteristics of the person in image 2: the face shape, eyes, eyebrows, nose, mouth, any "
        "beard or mustache, skin and age. Keep everything else in image 1 exactly the same: the blue shirt, the "
        "brick wall. Keep the framing of image 1; image 2 only shows the face to use.")
    got = _saved(out, tmp_path)
    assert got.size == (600, 816)                                      # the photo's own size
    before, after = np.asarray(Image.open(SCENE).convert("RGB")), np.asarray(got)
    l, t, r, b = plan.box
    outside = np.ones(before.shape[:2], bool)
    outside[t:b, l:r] = False
    assert (after[outside] == before[outside]).all()
    assert _near(got.getpixel(((l + r) // 2, (t + b) // 2)), GREEN)
    assert "Rendered at 600x816" in out and "only its head area redrawn" in out
    assert "The render of the head area on its own is joined_" in out and "beside the face it was given" not in out
    assert llm.generate_image.await_count == 1
    turn = [{"name": "image_generation", "content": out}]
    assert _turn_edit_reference(turn) == "scene.jpg"


async def test_a_head_that_moved_is_rendered_once_more_and_never_pasted(tmp_path, three):
    llm = _llm(lambda p, **k: _head_render(p, shift=0.12))
    out, llm = await _swap(tmp_path, llm)
    assert out.startswith("ERROR: the face swap did not work this time"), out
    assert llm.generate_image.await_count == 2
    assert "did not line up with the photo in either of the tool's two renders" in out
    assert "The raw render (the head area, enlarged) is kept as joined_" in out and "beside the other face" not in out
    # the way out it names is worded for this node
    assert "in image 1 with the face of the person in image 2" in out and "left picture" not in out
    assert not list(tmp_path.glob("gen_*"))


async def test_a_swap_that_missed_gets_a_second_render_and_the_better_one_is_kept(tmp_path, three):
    n = []

    def render(payload, **k):
        n.append(1)
        return _head_render(payload, paint=None if len(n) == 1 else GREEN)      # first: the old face back
    out, llm = await _swap(tmp_path, _llm(render))
    assert out.startswith("SUCCESS"), out
    assert llm.generate_image.await_count == 2
    second = llm.generate_image.call_args_list[1].args[0]
    assert len(second["reference_images"]) == 2 and second["prompt"].startswith("Edit image 1. Replace the face")
    plan = FR.plan(SCENE, PORTRAIT)
    l, t, r, b = plan.box
    assert _near(_saved(out, tmp_path).getpixel(((l + r) // 2, (t + b) // 2)), GREEN)
    assert "may not have applied" not in out


async def test_a_refused_face_swap_falls_back_to_the_strip_and_its_cut(tmp_path, three):
    def render(payload, **k):
        if len(payload["reference_images"]) > 1:
            raise RuntimeError("at most 1 reference images (got 2)")
        ref = Image.open(io.BytesIO(base64.b64decode(payload["reference_images"][0]))).convert("RGB")
        out = ref.resize((1152, round(ref.height * 1152 / ref.width)))
        edge = round(1152 * 1024 / ref.width)
        out.paste(Image.new("RGB", (round(edge * 0.6), round(out.height * 0.6)), GREEN),
                  (round(edge * 0.2), round(out.height * 0.2)))
        return _answer(out)
    out, llm = await _swap(tmp_path, _llm(render))
    assert out.startswith("SUCCESS"), out
    second, refs = _sent(llm, 1)
    assert len(refs) == 1 and refs[0].size == (1552, 1024) and "width" not in second
    assert second["prompt"].startswith("This image is 2 pictures side by side") and "image 1" not in second["prompt"]
    assert _saved(out, tmp_path).size == (600, 816)
    assert "beside the face it was given" in out and "joined left to right" in out


async def test_without_a_face_plan_the_whole_picture_swap_is_worded_for_separate_pictures(tmp_path, three):
    Image.new("RGB", (600, 800), (120, 90, 60)).save(Path(tmp_path) / "scene.jpg", quality=95)
    shutil.copyfile(PORTRAIT, Path(tmp_path) / "face.jpg")
    llm = _llm()
    out = await tool_generate_image(prompt="the hat", reference_images=["scene.jpg", "face.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS"), out
    assert "`face_only` was not possible (in the picture to edit no face was found)" in out
    assert "the whole first picture was edited instead. " in out and "smaller" not in out
    sent, refs = _sent(llm)
    assert len(refs) == 2 and refs[0].size == (600, 800)
    assert sent["prompt"] == (
        "Edit image 1. Image 2 only shows what to use. Keep the framing, the background and everything in image 1 "
        "that the change does not name. The change to image 1: " + IG.FACE_SWAP_SENTENCE_SEPARATE
        + IG.FACE_SWAP_KEEP_SEPARATE + "the hat" + IG.FACE_SWAP_TAIL_SEPARATE)
    assert "left picture" not in sent["prompt"] and "right picture" not in sent["prompt"]


async def test_two_people_in_the_picture_are_refused_in_this_nodes_words(tmp_path, three):
    one = Image.open(PORTRAIT).convert("RGB")
    both = Image.new("RGB", (one.width * 2, one.height * 2), (40, 40, 40))
    both.paste(one, (0, one.height // 2))
    both.paste(one, (one.width, one.height // 2))
    both.save(Path(tmp_path) / "scene.jpg", quality=92)
    shutil.copyfile(PORTRAIT, Path(tmp_path) / "face.jpg")
    llm = _llm()
    out = await tool_generate_image(prompt="c", reference_images=["scene.jpg", "face.jpg"], face_only=True,
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("ERROR") and llm.generate_image.await_count == 0
    assert "in image 1 with the face of the person in image 2" in out and "left picture" not in out


# ── the check of a head square rendered alone ────────────────────────────────────────────────

def _square(plan, side=928):
    return plan.scene.crop(plan.box).resize((side, side))


def test_a_head_square_in_place_is_taken_whole():
    plan = FR.plan(SCENE, PORTRAIT)
    sq = _square(plan)
    sq.paste(Image.new("RGB", (500, 500), GREEN), (214, 214))          # the middle redrawn, the border kept
    got = FR.take_whole(plan, _png(sq))
    assert got is not None and Image.open(io.BytesIO(got)).size == (928, 928)


@pytest.mark.parametrize("shift", [0.05, 0.12, -0.08])
def test_a_head_square_that_moved_is_not_taken(shift):
    plan = FR.plan(SCENE, PORTRAIT)
    sq = _square(plan)
    moved = Image.new("RGB", sq.size, (255, 255, 255))
    moved.paste(sq, (round(shift * sq.width), 0))
    assert FR.take_whole(plan, _png(moved)) is None


def test_a_rescaled_head_is_not_taken():
    plan = FR.plan(SCENE, PORTRAIT)
    sq = _square(plan)
    small = Image.new("RGB", sq.size, (255, 255, 255))
    small.paste(sq.resize((760, 760)), (84, 84))
    assert FR.take_whole(plan, _png(small)) is None


@pytest.mark.parametrize("size,taken", [((928, 928), True), ((928, 912), True), ((928, 896), False),
                                        ((1152, 768), False), ((768, 1152), False), ((8, 8), False)])
def test_only_a_square_render_is_the_head_square(size, taken):
    plan = FR.plan(SCENE, PORTRAIT)
    assert (FR.take_whole(plan, _png(plan.scene.crop(plan.box).resize(size))) is not None) is taken


def test_another_picture_or_no_picture_is_not_taken():
    plan = FR.plan(SCENE, PORTRAIT)
    assert FR.take_whole(plan, _png(Image.new("RGB", (928, 928), GREEN))) is None       # a flat band: no evidence
    assert FR.take_whole(plan, _png(_square(plan).transpose(Image.Transpose.FLIP_TOP_BOTTOM))) is None
    assert FR.take_whole(plan, b"not a picture") is None


async def test_a_render_that_is_not_square_is_never_pasted(tmp_path, three):
    llm = _llm(lambda p, **k: _head_render(p, size=(1152, 768)))
    out, llm = await _swap(tmp_path, llm)
    assert out.startswith("ERROR: the face swap did not work this time"), out


# ── what the model is told ───────────────────────────────────────────────────────────────────

def _description():
    from unittest.mock import MagicMock
    ctx = MagicMock()
    ctx.llm_client.image_gen_clients = ["http://gpu"]
    return next(t["function"] for t in get_active_tool_definitions(ctx)
                if t["function"]["name"] == "image_generation")["description"]


def test_the_tool_description_names_the_pictures_as_this_node_reads_them(monkeypatch):
    monkeypatch.delenv("GHOST_IMAGE_NODE_REFERENCES", raising=False)
    assert 'call them "the left picture" and "the right picture"' in _description()
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    d = _description()
    assert 'call them "image 1" (the picture being changed) and "image 2" (a third one is "image 3")' in d
    assert "the left picture" not in d and "the right picture" not in d


def test_the_description_does_not_promise_a_smaller_cut_picture_where_nothing_is_cut(monkeypatch):
    from unittest.mock import MagicMock
    ctx = MagicMock()
    ctx.llm_client.image_gen_clients = ["http://gpu"]

    def props():
        tool = next(t["function"] for t in get_active_tool_definitions(ctx)
                    if t["function"]["name"] == "image_generation")
        return tool["parameters"]["properties"]
    monkeypatch.delenv("GHOST_IMAGE_NODE_REFERENCES", raising=False)
    p = props()
    assert "at a smaller size than a normal render" in p["keep_first"]["description"]
    assert "instead (smaller) and says so" in p["face_only"]["description"]
    assert IG._smaller_words() == ", at a smaller size"
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    p = props()
    assert "smaller" not in p["keep_first"]["description"] and "The result is that picture alone." in p["keep_first"]["description"]
    assert "(smaller)" not in p["face_only"]["description"] and "instead and says so" in p["face_only"]["description"]
    assert IG._smaller_words() == ""


def test_the_words_follow_the_setting(monkeypatch):
    monkeypatch.delenv("GHOST_IMAGE_NODE_REFERENCES", raising=False)
    assert IG._pair_words() == ("the left picture", "the right picture")
    text = 'in the prompt call them "the left picture" and "the right picture".'
    assert image_node.node_words(text) == text
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "2")
    assert IG._pair_words() == ("image 1", "image 2")
    assert image_node.node_words(text) == ('in the prompt call them "image 1" (the picture being changed) and '
                                           '"image 2" (a third one is "image 3").')


def test_the_separate_swap_sentence_is_the_measured_one_renamed():
    assert "left" not in IG.FACE_SWAP_SENTENCE_SEPARATE and "right" not in IG.FACE_SWAP_SENTENCE_SEPARATE
    assert IG.FACE_SWAP_SENTENCE_SEPARATE.replace("image 1", "the left picture").replace(
        "image 2", "the right picture") == IG.FACE_SWAP_SENTENCE
