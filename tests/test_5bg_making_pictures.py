"""§5BG: the way of a picture request, from the owner's words to the image node and back.

A review ran the tool against the real node server with a stand-in for the model. What it found: the node
deleted brackets and times from text meant for the picture, something added to an earlier picture still went
as one joined strip, large photos were refused, names with spaces broke the before/after check, and some
results left out what the owner would want to know."""
import base64
import io
import json
import shlex
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from ghost_agent.core import agent as A
from ghost_agent.tools import image_gen as IG
from ghost_agent.tools import subject_photos as SP
from ghost_agent.tools.image_gen import tool_generate_image
from tests.test_nova_image_node import _load as _load_nova

RED, BLUE, GREEN = (200, 20, 20), (20, 20, 200), (20, 200, 20)
P1, P2 = "0123456789ab", "0123456789cd"
TEXT = 'A poster that reads "Party (Saturday 20:00) [free entry]", 16:9 (v:1.2.3) \\(x\\)'


def _bytes(im, fmt="JPEG", **k) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **k)
    return buf.getvalue()


def _flat(w, h, colour=RED, fmt="JPEG", **k):
    return _bytes(Image.new("RGB", (w, h), colour), fmt, **k)


def _llm(verdict="NO"):
    llm = AsyncMock()
    llm.image_gen_clients = [{"model": "Nova"}]
    llm.generate_image.side_effect = lambda p, **k: {
        "data": [{"b64_json": base64.b64encode(_flat(96, 64, GREEN, "PNG")).decode()}], "width": 96, "height": 64, "seed": 7}
    llm.chat_completion.return_value = {"choices": [{"message": {"content": json.dumps(
        {"collage": verdict, "confidence": 0.9, "evidence": "e", "scene": "a scene"})}}]}
    return llm


async def _go(tmp_path, llm=None, **k):
    llm = llm or _llm()
    out = await tool_generate_image(llm_client=llm, sandbox_dir=tmp_path, **k)
    sent = llm.generate_image.call_args_list[0].args[0] if llm.generate_image.call_args_list else None
    return str(out), sent


def _refs(sent):
    return [Image.open(io.BytesIO(base64.b64decode(r))) for r in sent["reference_images"]]


@pytest.fixture
def nova(monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")


@pytest.fixture
def jetson(monkeypatch):
    monkeypatch.delenv("GHOST_IMAGE_NODE_REFERENCES", raising=False)


# ── 1. the prompt as written ────────────────────────────────────────────────────────────────

def test_the_live_node_gives_the_model_the_prompt_as_written(monkeypatch):
    """Fails where the node takes "(Saturday 20:00)" for a weight: the poster says "Saturday 20", and
    "(v:1.2.3)" is an HTTP 500."""
    from starlette.testclient import TestClient
    m = _load_nova(monkeypatch)
    seen = []

    def render(prompt, *a, **k):
        seen.append(prompt)
        return _flat(8, 8, fmt="PNG")
    monkeypatch.setattr(m._engine, "render", render)
    m._ready, m._load_error = True, None
    c = TestClient(m.app)
    head = {"X-Ghost-Key": "test-key"}
    r = c.post("/generate", json={"prompt": "  " + TEXT.replace(" [", "\n [")}, headers=head)
    assert r.status_code == 200, r.text
    assert seen == [TEXT]
    assert c.post("/generate", json={"prompt": " \n\t"}, headers=head).status_code == 400


async def test_the_tool_sends_quoted_text_untouched(tmp_path, nova):
    """Fails where anything on the agent's side rewrites brackets or times inside the owner's words."""
    _, sent = await _go(tmp_path, prompt=TEXT)
    assert sent["prompt"] == TEXT


# ── 2. adding to an earlier picture ─────────────────────────────────────────────────────────

async def test_an_addition_to_an_earlier_picture_goes_as_two_references(tmp_path, nova):
    """Fails where "now add my dog" is sent as one joined strip, which this node copies: two panels,
    three renders. (Until §5BG this was pinned as the strip.)"""
    (tmp_path / "gen_0a1b2c3d.png").write_bytes(_flat(600, 400, GREEN, "PNG"))
    (tmp_path / "dog.jpg").write_bytes(_flat(300, 400, RED))
    out, sent = await _go(tmp_path, prompt="add the dog on the left.", reference_images=["gen_0a1b2c3d.png", "dog.jpg"])
    assert out.startswith("SUCCESS"), out
    assert [r.size for r in _refs(sent)] == [(600, 400), (300, 400)]
    p = sent["prompt"]
    assert p.startswith("Edit image 1. The change to image 1: add the dog on the left. Image 1 is the scene to keep")
    assert "Image 2 is the uploaded photo. Take from image 2 what the change asks for" in p
    for bad in ("person", "same face", "exactly as in", "side by side", "image 3"):
        assert bad not in p, bad
    assert (sent["width"], sent["height"]) == (600, 400)            # the scene keeps its shape
    assert "joined" not in out.split("REFERENCE PHOTO")[0]


async def test_a_looked_up_person_added_to_an_earlier_picture_keeps_the_name(tmp_path, nova, monkeypatch):
    """Fails where the sentence that names image 2 loses the capitals of the person's name, or two
    additions share one number."""
    async def fetch(subject, folder, proxy, is_image=None):
        f = Path(folder) / "ref_curie.jpg"
        f.write_bytes(_flat(300, 400, BLUE))
        return (f,)
    monkeypatch.setattr(SP, "fetch_subject_photo", fetch)
    (tmp_path / "gen_0a1b2c3d.png").write_bytes(_flat(600, 400, GREEN, "PNG"))
    (tmp_path / "dog.jpg").write_bytes(_flat(300, 400, RED))
    _, sent = await _go(tmp_path, prompt="add them", reference_images=["gen_0a1b2c3d.png", "dog.jpg"], subjects=["Marie Curie"])
    assert "Image 2 shows Marie Curie, image 3 is the uploaded photo. Take from images 2 and 3 what the change asks for" in sent["prompt"]
    assert len(sent["reference_images"]) == 3


async def test_an_upload_can_be_a_place_or_a_style(tmp_path, nova):
    """Fails where "move the scene to the beach in the uploaded photo" tells the model to draw the photo's
    main subject and never to copy its background, which is the thing asked for."""
    (tmp_path / "gen_0a1b2c3d.png").write_bytes(_flat(600, 400, GREEN, "PNG"))
    (tmp_path / "beach.jpg").write_bytes(_flat(400, 300, BLUE))
    _, sent = await _go(tmp_path, prompt="Move the scene to the beach in the uploaded photo",
                        reference_images=["gen_0a1b2c3d.png", "beach.jpg"])
    p = sent["prompt"]
    assert "main subject" not in p and "be it a thing, a place or a style" in p
    assert "When a thing is added, do not copy the background around it" in p and p.count("background") == 2
    assert "everything in it that the change does not name" in p


async def test_a_generated_logo_listed_after_an_uploaded_photo_changes_the_photo(tmp_path, nova):
    """Fails where the logo becomes the scene, or where a new scene is asked for and the photo of the shirt is
    drawn afresh. The photo keeps its shape."""
    (tmp_path / "shirt.jpg").write_bytes(_flat(600, 400, RED))
    (tmp_path / "gen_0a1b2c3d.png").write_bytes(_flat(300, 300, GREEN, "PNG"))
    _, sent = await _go(tmp_path, prompt="print the logo on the shirt", reference_images=["shirt.jpg", "gen_0a1b2c3d.png"])
    assert [r.size for r in _refs(sent)] == [(600, 400), (300, 300)]
    p = sent["prompt"]
    assert p.startswith("Edit image 1. The change to image 1: print the logo on the shirt. Image 1 is the scene to keep")
    assert "Image 2 is another generated picture." in p and "new poses" not in p
    assert (sent["width"], sent["height"]) == (600, 400)


async def test_a_photo_taken_on_its_side_stays_upright_when_a_logo_is_added(tmp_path, nova):
    """Fails where the camera's rotation is not looked at: a portrait photo comes back as a landscape."""
    exif = Image.Exif()
    exif[0x0112] = 6
    (tmp_path / "shirt.jpg").write_bytes(_flat(600, 400, RED, "JPEG", exif=exif))
    (tmp_path / "gen_0a1b2c3d.png").write_bytes(_flat(300, 300, GREEN, "PNG"))
    _, sent = await _go(tmp_path, prompt="print the logo on the shirt", reference_images=["shirt.jpg", "gen_0a1b2c3d.png"])
    assert (sent["width"], sent["height"]) == (400, 600)


async def test_two_uploaded_photos_are_still_a_new_scene(tmp_path, nova):
    """Fails where any two pictures count as a change of the first: "the two of them at the beach" would keep the
    background of the first photo."""
    for n, c in (("anna.jpg", RED), ("ben.jpg", BLUE)):
        (tmp_path / n).write_bytes(_flat(300, 400, c))
    _, sent = await _go(tmp_path, prompt="the two of them at the beach", reference_images=["anna.jpg", "ben.jpg"])
    assert len(sent["reference_images"]) == 2 and "scene to keep" not in sent["prompt"]


def test_the_tool_text_says_that_the_existing_picture_is_listed_first():
    """Fails where the order decides which picture is kept and the model is never told so."""
    from types import SimpleNamespace
    from ghost_agent.tools.registry import get_active_tool_definitions
    ctx = SimpleNamespace(llm_client=SimpleNamespace(image_gen_clients=[{"model": "n"}]), args=SimpleNamespace())
    tool = next(t["function"] for t in get_active_tool_definitions(ctx) if t["function"]["name"] == "image_generation")
    assert "existing picture is listed FIRST" in tool["parameters"]["properties"]["reference_images"]["description"]


async def test_two_uploads_added_at_once_are_not_numbered_twice(tmp_path, nova):
    """Fails where the model reads "image 2 shows uploaded picture 1": two numberings of the same pictures."""
    (tmp_path / "gen_0a1b2c3d.png").write_bytes(_flat(600, 400, GREEN, "PNG"))
    (tmp_path / "dog.jpg").write_bytes(_flat(300, 400, RED))
    (tmp_path / "kite.jpg").write_bytes(_flat(300, 400, BLUE))
    _, sent = await _go(tmp_path, prompt="add both", reference_images=["gen_0a1b2c3d.png", "dog.jpg", "kite.jpg"])
    assert "Image 2 is an uploaded photo, image 3 is an uploaded photo. Take from" in sent["prompt"]


async def test_a_node_that_refuses_them_gets_the_strip_with_its_own_wording(tmp_path, nova):
    """Fails where the pool moved to a one-reference node and the addition is an error, or the strip goes
    out with the words written for separate pictures."""
    (tmp_path / "gen_0a1b2c3d.png").write_bytes(_flat(600, 400, GREEN, "PNG"))
    (tmp_path / "dog.jpg").write_bytes(_flat(300, 400, RED))
    llm = _llm()
    good = llm.generate_image.side_effect

    def render(p, **k):
        if len(p["reference_images"]) > 1:
            raise Exception("Image generation failed: at most 1 reference images (got 2)")
        return good(p)
    llm.generate_image.side_effect = render
    out, _ = await _go(tmp_path, llm, prompt="add the dog", reference_images=["gen_0a1b2c3d.png", "dog.jpg"])
    assert out.startswith("SUCCESS"), out
    second = llm.generate_image.call_args_list[1].args[0]
    assert len(second["reference_images"]) == 1 and "side by side; left to right: the existing picture, " in second["prompt"]
    assert second["prompt"].endswith("The change: add the dog") and "same face," not in second["prompt"]


# ── 3. names with spaces, and the record of what was edited ─────────────────────────────────

@pytest.mark.parametrize("name", ["my photo.jpg", "IMG_1 (1).jpg", "Screenshot 2026-12-29 at 2.22.01 PM.jpg", "ok.jpg"])
async def test_the_check_compares_with_the_file_that_was_edited(tmp_path, nova, name):
    """Fails where the record of "my photo.jpg" cannot be read back, and an unrelated "photo.jpg" is taken
    for the picture before the edit."""
    (tmp_path / name).write_bytes(_flat(300, 200))
    (tmp_path / "photo.jpg").write_bytes(_flat(300, 200, BLUE))
    out, _ = await _go(tmp_path, prompt="brighter", reference_images=[name])
    rows = [{"name": "image_generation", "content": out}]
    before, who = A.GhostAgent._likeness_evidence(rows, tmp_path, str(tmp_path / "photo.jpg"))
    assert Path(before).name == name and who is None
    from ghost_agent.core.render_budget import _base, spent
    assert list(spent([out])[1]) == [_base(name)]                   # the render budget reads the same line


def _edit_row(name, source=""):
    head = f"EDITED FROM: {source}\n" if source else ""
    return {"name": "image_generation", "content":
            f"SUCCESS: Image generated and saved to sandbox. x\n{head}\n![generated image](/api/download/{name})\n"}


@pytest.mark.parametrize("rows,before", [
    ([("gen_1.png", "my%20photo.jpg"), ("gen_2.png", "gen_1.png")], "my photo.jpg"),
    ([("projects/p/gen_1.png", "a.jpg"), ("gen_2.png", "gen_1.png"), ("gen_3.png", "projects/p/gen_2.png")], "a.jpg"),
    ([("gen_1.png", ""), ("gen_2.png", "gen_1.png")], "gen_1.png"),            # drawn new, then changed
    ([("gen_1.png", "a.jpg"), ("gen_2.png", "a.jpg")], "a.jpg"),               # a second try
    ([("gen_1.png", "gen_2.png"), ("gen_2.png", "gen_1.png")], None)])         # a circle ends
def test_two_edits_in_one_request_are_compared_with_the_picture_before_both(tmp_path, rows, before):
    """Fails where "brighter, and remove the lamp" is made in two steps and the check compares the result
    with the first step: the brightness then looks like a change that is missing."""
    rows = [_edit_row(*r) for r in rows]
    for n in ("my photo.jpg", "a.jpg", "gen_1.png"):
        (tmp_path / n).write_bytes(_flat(8, 8))
    got, _ = A.GhostAgent._likeness_evidence(rows, tmp_path, None)
    assert before is None or Path(got).name == before


# ── 4. a see-through picture ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
async def test_an_edit_of_a_sticker_says_the_transparency_is_gone(tmp_path, nova, fmt):
    """Fails where "make it blue" on a transparent sticker returns an opaque picture without a word."""
    im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    im.paste((200, 30, 30, 255), (50, 50, 150, 150))
    (tmp_path / "st.img").write_bytes(_bytes(im, fmt))
    out, _ = await _go(tmp_path, prompt="make it blue", reference_images=["st.img"])
    assert "has a transparent background; the result does not" in out
    (tmp_path / "plain.png").write_bytes(_flat(200, 200, fmt="PNG"))
    out, _ = await _go(tmp_path, prompt="make it blue", reference_images=["plain.png"])
    assert "transparent" not in out


@pytest.mark.parametrize("files,k", [(["gen_0a1b2c3d.png", "dog.jpg"], {}),
                                     (["sticker.png", "dog.jpg"], {"keep_first": True})])
async def test_adding_to_a_sticker_says_the_transparency_is_gone(tmp_path, nova, files, k):
    """Fails where only a one-picture edit says it, and "add the dog" to a transparent sticker does not."""
    im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    im.paste((200, 30, 30, 255), (50, 50, 150, 150))
    (tmp_path / files[0]).write_bytes(_bytes(im, "PNG"))
    (tmp_path / "dog.jpg").write_bytes(_flat(300, 400))
    out, _ = await _go(tmp_path, prompt="add the dog", reference_images=files, **k)
    assert out.startswith("SUCCESS") and "has a transparent background; the result does not" in out


# ── 5. large photos ─────────────────────────────────────────────────────────────────────────

def _phone_photo(w, h, over_mb=0, exif=6) -> bytes:
    """A JPEG on its side as a phone stores it: red at the stored top left, which is the shown top right."""
    im = Image.new("RGB", (w, h), BLUE)
    im.paste(RED, (0, 0, w // 4, h // 4))
    e = Image.Exif()
    e[0x0112] = exif
    data = _bytes(im, exif=e)
    return data + b"\0" * max(0, over_mb * 1024 * 1024 - len(data))


@pytest.mark.parametrize("size", [(4000, 3000), (8064, 6048)])          # 12 and 48 megapixels
async def test_a_photo_over_the_nodes_limit_is_made_smaller_and_stays_upright(tmp_path, nova, size):
    """Fails where a 13 MB photo is refused, where a 48-megapixel one cannot be decoded at all, or where
    the smaller copy lies on its side."""
    (tmp_path / "big.jpg").write_bytes(_phone_photo(*size, over_mb=13))
    out, sent = await _go(tmp_path, prompt="brighter", reference_images=["big.jpg"])
    assert out.startswith("SUCCESS"), out
    raw = base64.b64decode(sent["reference_images"][0])
    im = Image.open(io.BytesIO(raw))
    assert len(raw) <= IG.MAX_REFERENCE_BYTES and im.getexif().get(0x0112, 1) == 1
    assert im.size == (2304, 3072)                                      # upright, more than the node reads
    assert im.getpixel((2200, 50))[0] > 150 and im.getpixel((50, 50))[2] > 150


async def test_a_photo_that_fits_is_sent_as_it_is(tmp_path, nova):
    """Fails where every photo is written again and loses a little for nothing."""
    data = _phone_photo(400, 300)
    (tmp_path / "p.jpg").write_bytes(data)
    _, sent = await _go(tmp_path, prompt="brighter", reference_images=["p.jpg"])
    assert base64.b64decode(sent["reference_images"][0]) == data


async def test_two_48_megapixel_photos_go_as_separate_references(tmp_path, nova):
    """Fails where the photo's own opener refuses its pixels, and a call with two pictures is an error."""
    (tmp_path / "a.jpg").write_bytes(_phone_photo(8064, 6048))
    (tmp_path / "b.jpg").write_bytes(_flat(300, 400))
    out, sent = await _go(tmp_path, prompt="together", reference_images=["a.jpg", "b.jpg"])
    assert out.startswith("SUCCESS"), out
    w, h = _refs(sent)[0].size
    assert w < h and min(w, h) >= 1024


def test_a_face_edit_of_a_48_megapixel_photo_reads_its_full_working_size(tmp_path):
    """Fails where the photo to change is refused, where the result says a wrong original size, or where a
    copy already made small for the node is what the head is cut from."""
    from ghost_agent.tools import face_region
    f = tmp_path / "a.jpg"
    f.write_bytes(_phone_photo(8064, 6048))
    im, full = face_region._open(f, sandbox_dir=tmp_path)
    assert full == (6048, 8064) and max(im.size) == face_region.MAX_SIDE and im.height > im.width


async def test_a_face_edit_takes_a_photo_over_the_nodes_limit_from_its_own_file(tmp_path, nova, monkeypatch):
    """Fails where the face edit of a 13 MB photo is refused, or where it is given the copy made small for
    the node instead of the owner's file. (Plain pictures: no face is in them, and the result says so.)"""
    from ghost_agent.tools import face_region
    seen = []
    real = face_region._open
    monkeypatch.setattr(face_region, "_open", lambda p, *a, **k: (seen.append((Path(p).name, Path(p).stat().st_size)), real(p, *a, **k))[1])
    big = _phone_photo(4000, 3000, over_mb=13)
    (tmp_path / "big.jpg").write_bytes(big)
    (tmp_path / "other.jpg").write_bytes(_flat(300, 400))
    out, sent = await _go(tmp_path, prompt="the hat stays", reference_images=["big.jpg", "other.jpg"], face_only=True)
    assert out.startswith("SUCCESS") and "no face was found" in out, out
    assert ("big.jpg", len(big)) in seen
    assert all(len(base64.b64decode(r)) <= IG.MAX_REFERENCE_BYTES for r in sent["reference_images"])


async def test_a_photo_past_the_read_limit_or_damaged_is_an_error(tmp_path, nova, monkeypatch):
    """Fails where a file that cannot be made smaller goes to the node all the same."""
    (tmp_path / "bad.jpg").write_bytes(b"\xff\xd8\xff" + b"\0" * (IG.MAX_REFERENCE_BYTES + 1))
    out, sent = await _go(tmp_path, prompt="x", reference_images=["bad.jpg"])
    assert out.startswith("ERROR") and "could not be made smaller" in out and sent is None
    monkeypatch.setattr(SP, "PHOTO_READ_CAP", 1024)
    (tmp_path / "big.jpg").write_bytes(b"\xff\xd8\xff" + b"\0" * 2000)
    out, sent = await _go(tmp_path, prompt="x", reference_images=["big.jpg"])
    assert out.startswith("ERROR") and "is over" in out and sent is None


# ── 6, 7. finding the file ──────────────────────────────────────────────────────────────────

def _project_render(root, pid, name="gen_0a1b2c3d.png"):
    d = root / "projects" / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(_flat(8, 8, fmt="PNG"))
    return (d / name).resolve()


def test_a_projects_render_is_found_by_its_bare_name_after_the_project_closed(tmp_path):
    """Fails where the name the tool itself gave the picture is "not found" once the project is closed or
    another one is open."""
    f = _project_render(tmp_path, P1)
    (tmp_path / "projects" / P2).mkdir()
    for scope in (tmp_path, tmp_path / "projects" / P2):
        for name in ("gen_0a1b2c3d.png", "/api/download/gen_0a1b2c3d.png"):
            assert IG._resolve_reference(name, scope) == f


def test_a_name_in_two_projects_or_of_another_kind_is_not_guessed(tmp_path):
    """Fails where one of two files of a name is picked, or a project's own "logo.png" is taken from
    outside it."""
    _project_render(tmp_path, P1)
    _project_render(tmp_path, P2)
    with pytest.raises(ValueError, match="several places: projects/0"):
        IG._resolve_reference("gen_0a1b2c3d.png", tmp_path)
    _project_render(tmp_path, P1, "logo.png")
    with pytest.raises(ValueError, match="not found"):
        IG._resolve_reference("logo.png", tmp_path)


def test_a_member_does_not_find_a_render_in_the_owners_projects(tmp_path):
    """Fails where a member who knows or guesses a name reaches a picture inside a project."""
    from ghost_agent.utils.logging import REQUESTER_MEMBER, requester_role_context
    _project_render(tmp_path, P1)
    tok = requester_role_context.set(REQUESTER_MEMBER)
    try:
        with pytest.raises(ValueError, match="not found in the sandbox$"):
            IG._resolve_reference("gen_0a1b2c3d.png", tmp_path)
    finally:
        requester_role_context.reset(tok)


SHOT = "Screenshot 2026-12-29 at 2.22.01\u202fPM.png"


def test_a_screenshot_is_found_when_the_name_is_typed_with_a_plain_space(tmp_path):
    """Fails where macOS's narrow no-break space before "PM" makes the typed name "not found"; and where
    one of two files that differ only in a space is guessed."""
    (tmp_path / SHOT).write_bytes(_flat(8, 8, fmt="PNG"))
    for name in (SHOT, SHOT.replace("\u202f", " "), SHOT.replace("\u202f", "%20").replace(" ", "%20")):
        assert IG._resolve_reference(name, tmp_path).name == SHOT
    (tmp_path / SHOT.replace("\u202f", "\u00a0")).write_bytes(_flat(8, 8, fmt="PNG"))
    with pytest.raises(ValueError, match="not found"):
        IG._resolve_reference(SHOT.replace("\u202f", " "), tmp_path)


async def test_the_looking_tool_opens_the_same_names(tmp_path):
    """Fails where the picture that can be edited by a name cannot be looked at by it."""
    from ghost_agent.tools.vision import tool_vision_analysis
    (tmp_path / SHOT).write_bytes(_flat(64, 64, fmt="PNG"))
    _project_render(tmp_path, P1)
    for name in (SHOT.replace("\u202f", " "), "gen_0a1b2c3d.png"):
        llm = AsyncMock()
        llm.vision_clients = [{"model": "v"}]
        llm.chat_completion.return_value = {"choices": [{"message": {"content": "a red square"}}]}
        out = await tool_vision_analysis(action="describe_picture", target=name, llm_client=llm, sandbox_dir=tmp_path)
        assert "not found" not in str(out) and llm.chat_completion.await_count >= 1, out


# ── 9. pictures left out of the reply ───────────────────────────────────────────────────────

def _row(name, head=""):
    return {"name": "image_generation", "content":
            f"SUCCESS: Image generated and saved to sandbox. {head}\n\n![generated image](/api/download/{name})\n\nThe scene: gen_ffffffff.png"}


def test_pictures_the_reply_leaves_out_are_named():
    """Fails where three pictures are made, one is shown and nothing says that two more exist."""
    rows = [_row("gen_00000001.png"), _row("projects/0123456789ab/gen_00000002.png"), _row("gen_00000003.png")]
    note = A._unshown_image_note("![x](/api/download/gen_00000003.png)", rows)
    assert "[gen_00000001.png](/api/download/gen_00000001.png), [gen_00000002.png](/api/download/projects/0123456789ab/gen_00000002.png)" in note
    assert "Earlier versions or other pictures from this request: " in note
    assert "gen_00000003" not in note and "![" not in note
    everything = "".join(f"![x](/api/download/gen_0000000{i}.png)" for i in (1, 2, 3))
    assert A._unshown_image_note(everything, rows) == ""
    assert A._unshown_image_note("![x](/api/download/gen_00000003.png) Others: gen_00000001.png, gen_00000002.png", rows) == ""


def test_a_step_on_the_way_and_a_deleted_picture_are_not_listed(tmp_path):
    """Fails where an edit of a fresh picture tells the owner that the picture before the edit was left out."""
    rows = [_row("gen_00000001.png"), _row("gen_00000002.png", "EDITED FROM: gen_00000001.png")]
    assert A._unshown_image_note("![x](/api/download/gen_00000002.png)", rows) == ""
    rows = [_row("gen_00000001.png"), _row("gen_00000002.png")]
    (tmp_path / "gen_00000002.png").write_bytes(b"x")
    assert A._unshown_image_note("![x](/api/download/gen_00000002.png)", rows, tmp_path) == ""


# ── missing use cases ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("have,want,frame,where", [
    ((1152, 768), (1600, 600), "wider", "goes on to its left and right up to the edges"),
    ((768, 768), (1152, 768), "wider", "goes on to its left and right up to the edges"),
    ((1152, 768), (600, 1200), "taller", "goes on above and below it up to the edges"),
    ((1600, 900), (1024, 1024), "taller", "goes on above and below it up to the edges")])     # "make it square"
async def test_an_edit_into_another_shape_asks_for_the_scene_in_that_frame(tmp_path, nova, have, want, frame, where):
    """Fails where "make it wider" says nothing about the new space, or calls it white areas to fill: the
    node kept the white bars for both. A wide picture made square is kept whole too."""
    (tmp_path / "a.png").write_bytes(_flat(*have, fmt="PNG"))
    _, sent = await _go(tmp_path, prompt="change its shape", reference_images=["a.png"], width=want[0], height=want[1])
    p = sent["prompt"]
    assert p.startswith("change its shape. Unless the change asks for a crop, a border or a plain background there, ")
    assert f"in a {frame} frame: what is in image 1 stays in the middle" in p and where in p
    assert "white" not in p and p.count("Unless") == 1 and p.rstrip(".").count(". ") == 1    # the exception covers it all
    assert [r.size for r in _refs(sent)] == [have] and (sent["width"], sent["height"]) == want


async def test_no_word_about_new_space_when_no_bars_are_added(tmp_path, nova):
    """Fails where an edit at the picture's own shape, a phone photo on its side, a new picture or a scene
    of several pictures is told to go on past edges that do not move."""
    (tmp_path / "a.png").write_bytes(_flat(1152, 768, fmt="PNG"))
    (tmp_path / "phone.jpg").write_bytes(_phone_photo(1200, 900))
    (tmp_path / "gen_0a1b2c3d.png").write_bytes(_flat(600, 400, fmt="PNG"))
    for k in (dict(reference_images=["a.png"], width=768, height=512), dict(reference_images=["a.png"]),
              dict(reference_images=["phone.jpg"], width=900, height=1200), dict(width=1600, height=600),
              dict(reference_images=["gen_0a1b2c3d.png", "a.png"], width=1600, height=600),
              dict(reference_images=["a.png", "phone.jpg"], keep_first=True, width=1600, height=600)):
        _, sent = await _go(tmp_path, prompt="x", **k)
        assert "frame:" not in sent["prompt"], k


async def test_a_long_prompt_keeps_the_sentence_about_the_new_space(tmp_path, nova):
    """Fails where an 8000-character prompt plus the sentence is over the node's limit: HTTP 400."""
    (tmp_path / "a.png").write_bytes(_flat(1152, 768, fmt="PNG"))
    out, sent = await _go(tmp_path, prompt="word " * 1600, reference_images=["a.png"], width=1600, height=600)
    assert len(sent["prompt"]) <= IG.MAX_PROMPT_CHARS and sent["prompt"].endswith("ONE continuous picture without borders.") and "truncated" in out


HEIC = b"\0\0\0\x18ftypheic" + b"\0" * 400


@pytest.mark.parametrize("name,data,command", [
    ("it's x.HEIC", HEIC, ["convert", "it's x.HEIC", "-auto-orient", "-quality", "95", "it's x_converted.jpg"]),
    ("a b.gif", None, ["convert", "a b.gif[0]", "a b_converted.png"]),
    ("-t.tiff", b"II*\0" + b"\0" * 40, ["convert", "./-t.tiff", "-auto-orient", "-quality", "95", "./-t_converted.jpg"])])
async def test_a_format_the_node_does_not_take_comes_with_the_command(tmp_path, nova, name, data, command):
    """Fails where an iPhone photo is called "empty or not a PNG/JPEG/WEBP" and nothing says what to do, or
    the command names the file in a way the shell reads differently."""
    (tmp_path / name).write_bytes(data or _flat(20, 20, fmt="GIF"))
    out, sent = await _go(tmp_path, prompt="x", reference_images=[name])
    assert out.startswith("ERROR") and sent is None
    line = next(x for x in out.splitlines() if x.startswith("convert "))
    # (the "./" of a leading dash is lost by Path on the output name: both forms name the same file)
    assert [w.removeprefix("./") for w in shlex.split(line)] == [w.removeprefix("./") for w in command]
    assert shlex.split(line)[1] == command[1]


async def test_the_command_names_a_root_file_by_its_container_path_while_a_project_is_open(tmp_path, nova):
    """Fails where the command is run in the project's folder and does not find the upload above it."""
    scope = tmp_path / "projects" / P1
    scope.mkdir(parents=True)
    (tmp_path / "x.heic").write_bytes(HEIC)
    out, _ = await _go(scope, prompt="x", reference_images=["x.heic"])
    assert "convert /workspace/x.heic -auto-orient -quality 95 /workspace/x_converted.jpg" in out
    (scope / "y.heic").write_bytes(HEIC)
    out, _ = await _go(scope, prompt="x", reference_images=["y.heic"])
    assert "convert y.heic -auto-orient -quality 95 y_converted.jpg" in out


async def test_an_animated_webp_says_that_one_frame_was_used(tmp_path, nova):
    """Fails where a moving picture comes back still without a word; and where a phone's JPEG, which holds
    a second small picture, is called animated."""
    frames = [Image.new("RGB", (80, 80), c) for c in (RED, BLUE)]
    (tmp_path / "a.webp").write_bytes(_bytes(frames[0], "WEBP", save_all=True, append_images=frames[1:]))
    (tmp_path / "still.webp").write_bytes(_flat(80, 80, fmt="WEBP"))
    (tmp_path / "phone.jpg").write_bytes(_bytes(frames[0], "MPO", save_all=True, append_images=frames[1:]))
    out, _ = await _go(tmp_path, prompt="x", reference_images=["a.webp"])
    assert "a.webp is animated; only one frame of it was used" in out
    for still in ("still.webp", "phone.jpg"):
        out, _ = await _go(tmp_path, prompt="x", reference_images=[still])
        assert out.startswith("SUCCESS") and "animated" not in out


# ── what is sent where ──────────────────────────────────────────────────────────────────────

async def test_the_negative_prompt_goes_only_to_the_node_that_takes_one_reference(tmp_path, monkeypatch):
    """Fails where the live node is sent a field it throws away, or the other server no longer gets it."""
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _, sent = await _go(tmp_path, prompt="x", negative_prompt="blur")
    assert "negative_prompt" not in sent
    monkeypatch.delenv("GHOST_IMAGE_NODE_REFERENCES")
    _, sent = await _go(tmp_path, prompt="x", negative_prompt="blur")
    assert sent["negative_prompt"] == "blur"


def test_the_system_prompt_and_the_tool_agree_on_edits_of_edits():
    """Fails where one text says "do not chain more than one edit" and the other tells the model to edit
    the last result: in a long chain the earlier changes are lost."""
    from ghost_agent.core.prompts import SYSTEM_PROMPT
    assert "do not chain" not in SYSTEM_PROMPT and "starts from that edit's result" in SYSTEM_PROMPT
