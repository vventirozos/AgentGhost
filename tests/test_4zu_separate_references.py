"""§4ZU (req 08420b28, 2026-12-24): "Einstein and Marie Curie having tea" came back three times
as the two looked-up portraits side by side. The image node on nova (Qwen-Image-2.1 Turbo through
mflux) copies a joined strip; given the same photos as separate references it draws one scene.

`GHOST_IMAGE_NODE_REFERENCES` says how many references the node takes. With 2 or 3 the photos of
a new scene go as separate references, each in its own shape, and the prompt names them
"image 1", "image 2". With nothing set (the default, 1) the joined strip is sent as before.
"""
import base64
import io
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from ghost_agent.tools.image_gen import tool_generate_image
from ghost_agent.utils import image_node

RED, BLUE, GREEN = (200, 20, 20), (20, 20, 200), (20, 200, 20)


def _jpeg(w, h, colour) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _render(payload):
    buf = io.BytesIO()
    Image.new("RGB", (768, 512), GREEN).save(buf, format="PNG")
    return {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}], "width": 768, "height": 512, "seed": 7}


def _llm():
    llm = AsyncMock()
    llm.image_gen_clients = [{"model": "Nova"}]
    llm.generate_image.side_effect = lambda p, **k: _render(p)
    llm.chat_completion.return_value = {"choices": [{"message": {"content": json.dumps(
        {"collage": "NO", "confidence": 0.9, "evidence": "e", "scene": "a scene"})}}]}
    return llm


def _files(d):
    (Path(d) / "a.jpg").write_bytes(_jpeg(300, 400, RED))
    (Path(d) / "b.jpg").write_bytes(_jpeg(500, 320, BLUE))
    (Path(d) / "c.jpg").write_bytes(_jpeg(320, 320, GREEN))


def _refs(llm):
    sent = llm.generate_image.call_args_list[0].args[0]
    return sent, [Image.open(io.BytesIO(base64.b64decode(r))).convert("RGB") for r in sent["reference_images"]]


def _near(px, colour, tol=45):
    return all(abs(a - b) < tol for a, b in zip(px, colour))


@pytest.mark.parametrize("value,expected", [(None, 1), ("", 1), ("1", 1), ("2", 2), ("3", 3), ("9", 3),
                                            ("0", 1), ("-2", 1), ("two", 1), (" 2 ", 2)])
def test_the_setting_is_one_to_three_and_one_when_unset_or_unreadable(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("GHOST_IMAGE_NODE_REFERENCES", raising=False)
    else:
        monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", value)
    assert image_node.references() == expected


async def test_unset_the_photos_are_joined_into_one_reference_as_before(tmp_path, monkeypatch):
    monkeypatch.delenv("GHOST_IMAGE_NODE_REFERENCES", raising=False)
    _files(tmp_path)
    llm = _llm()
    out = await tool_generate_image(prompt="they have tea", reference_images=["a.jpg", "b.jpg"],
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS")
    sent, refs = _refs(llm)
    assert len(refs) == 1
    assert "2 separate photos side by side" in sent["prompt"]
    assert "image 1 shows" not in sent["prompt"]


async def test_two_photos_go_as_two_references_each_in_its_own_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    llm = _llm()
    out = await tool_generate_image(prompt="they have tea", reference_images=["a.jpg", "b.jpg"],
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS")
    sent, refs = _refs(llm)
    assert [r.size for r in refs] == [(300, 400), (500, 320)]          # own shape: not padded, not joined
    assert _near(refs[0].getpixel((150, 200)), RED) and _near(refs[1].getpixel((250, 160)), BLUE)
    p = sent["prompt"]
    assert p.startswith("A new picture of this scene: they have tea. image 1 shows ")   # the scene comes first
    assert "image 2 shows " in p and "image 3 shows" not in p
    assert "side by side" not in p                                     # the strip's wording is not sent
    assert "looking exactly as in their photo" not in p               # that wording split 3 of 3 on the node
    assert "new poses inside ONE shared place with ONE continuous background" in p
    assert p.endswith("Do not copy the backgrounds, framing or borders of the reference photos.")
    assert (sent["width"], sent["height"]) == (1152, 768)              # the size the tool asks for a scene


async def test_three_photos_go_as_three_and_two_do_not_fit_a_node_that_takes_two(tmp_path, monkeypatch):
    _files(tmp_path)
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    llm = _llm()
    await tool_generate_image(prompt="a walk", reference_images=["a.jpg", "b.jpg", "c.jpg"],
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _refs(llm)
    assert len(refs) == 3 and "image 3 shows " in sent["prompt"]
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "2")
    llm = _llm()
    await tool_generate_image(prompt="a walk", reference_images=["a.jpg", "b.jpg", "c.jpg"],
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _refs(llm)
    assert len(refs) == 1 and "3 separate photos side by side" in sent["prompt"]


async def test_the_result_still_names_the_joined_file_the_check_compares_with(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    out = await tool_generate_image(prompt="they have tea", reference_images=["a.jpg", "b.jpg"],
                                    llm_client=_llm(), sandbox_dir=tmp_path)
    assert "REFERENCE PHOTO: subject_photos/ref_combined_" in out
    name = out.split("REFERENCE PHOTO: ")[1].split(" ")[0]
    strip = Image.open(Path(tmp_path) / name)
    assert strip.width > strip.height                                  # both photos are in it


async def test_an_edit_of_the_first_picture_and_a_kept_scene_stay_on_the_joined_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    llm = _llm()
    await tool_generate_image(prompt="put the hat on", reference_images=["a.jpg", "b.jpg"], keep_first=True,
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _refs(llm)
    assert len(refs) == 1 and "Edit ONLY the LEFT picture" in sent["prompt"]
    (Path(tmp_path) / "gen_scene.png").write_bytes(_jpeg(600, 400, GREEN))
    llm = _llm()
    await tool_generate_image(prompt="add them", reference_images=["gen_scene.png", "a.jpg"],
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _refs(llm)
    assert len(refs) == 1 and "The existing picture is the scene to keep" in sent["prompt"]


# ── review round: the request that failed, the re-render, the fallbacks ─────────────────────

def _subject_photos(monkeypatch, tmp_path):
    import ghost_agent.tools.subject_photos as SP
    colours = {"Albert Einstein": RED, "Marie Curie": BLUE}

    async def fetch(subject, folder, proxy, is_image=None):
        p = Path(folder) / ("ref_" + subject.lower().replace(" ", "_") + ".jpg")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_jpeg(300, 400, colours[subject]))
        return (p,)
    monkeypatch.setattr(SP, "fetch_subject_photo", fetch)


async def test_looked_up_subjects_are_named_by_image_number(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _subject_photos(monkeypatch, tmp_path)
    llm = _llm()
    out = await tool_generate_image(prompt="Albert Einstein and Marie Curie having tea together",
                                    subjects=["Albert Einstein", "Marie Curie"], llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS")
    sent, refs = _refs(llm)
    assert len(refs) == 2
    assert _near(refs[0].getpixel((150, 200)), RED) and _near(refs[1].getpixel((150, 200)), BLUE)
    assert sent["prompt"].startswith("A new picture of this scene: Albert Einstein and Marie Curie having tea "
                                     "together. image 1 shows Albert Einstein, image 2 shows Marie Curie. Keep ")
    assert "built from the subjects' photos" in out


async def test_a_subject_and_an_upload_go_separately_too(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "2")
    _subject_photos(monkeypatch, tmp_path)
    _files(tmp_path)
    llm = _llm()
    await tool_generate_image(prompt="they shake hands", subjects=["Marie Curie"], reference_images=["a.jpg"],
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _refs(llm)
    assert len(refs) == 2
    assert "image 1 shows Marie Curie, image 2 shows the person in the uploaded photo." in sent["prompt"]


async def test_a_re_render_after_a_two_panel_verdict_sends_the_same_references(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    llm = _llm()
    llm.chat_completion.return_value = {"choices": [{"message": {"content": json.dumps(
        {"collage": "YES", "confidence": 0.9, "evidence": "a seam", "scene": "two panels"})}}]}
    await tool_generate_image(prompt="they have tea", reference_images=["a.jpg", "b.jpg"],
                              llm_client=llm, sandbox_dir=tmp_path)
    calls = [c.args[0] for c in llm.generate_image.call_args_list]
    assert len(calls) >= 2
    assert all(len(c["reference_images"]) == 2 and c["prompt"] == calls[0]["prompt"] for c in calls)


@pytest.mark.parametrize("size", [(40, 300), (900, 200), (48, 48)])
async def test_an_icon_or_a_banner_keeps_the_joined_strip(tmp_path, monkeypatch, size):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    (Path(tmp_path) / "odd.jpg").write_bytes(_jpeg(size[0], size[1], GREEN))
    llm = _llm()
    await tool_generate_image(prompt="together", reference_images=["a.jpg", "odd.jpg"],
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _refs(llm)
    assert len(refs) == 1 and "2 separate photos side by side" in sent["prompt"]


async def test_a_photo_too_large_to_send_alone_keeps_the_joined_strip(tmp_path, monkeypatch):
    import ghost_agent.tools.image_gen as IG
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    import ghost_agent.tools.subject_photos as SP
    monkeypatch.setattr(SP, "pad_photo", lambda p, aspect: b"\xff" * (IG.MAX_REFERENCE_BYTES + 1))
    llm = _llm()
    await tool_generate_image(prompt="together", reference_images=["a.jpg", "b.jpg"],
                              llm_client=llm, sandbox_dir=tmp_path)
    sent, refs = _refs(llm)
    assert len(refs) == 1 and "2 separate photos side by side" in sent["prompt"]


async def test_a_node_that_refuses_several_references_gets_the_joined_strip(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    llm = _llm()

    def render(payload, **k):
        if len(payload["reference_images"]) > 1:
            raise Exception("Image node error: at most 1 reference images (got 2)")
        return _render(payload)
    llm.generate_image.side_effect = render
    out = await tool_generate_image(prompt="they have tea", reference_images=["a.jpg", "b.jpg"],
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("SUCCESS")
    second = llm.generate_image.call_args_list[1].args[0]
    assert len(second["reference_images"]) == 1
    strip = Image.open(io.BytesIO(base64.b64decode(second["reference_images"][0])))
    assert strip.width > strip.height
    assert "2 separate photos side by side" in second["prompt"] and second["prompt"].endswith("they have tea")
    assert "image 1 shows" not in second["prompt"]


async def test_another_node_error_is_not_retried_with_the_strip(tmp_path, monkeypatch):
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    llm = _llm()
    llm.generate_image.side_effect = Exception("Image node error: out of memory for this render")
    out = await tool_generate_image(prompt="they have tea", reference_images=["a.jpg", "b.jpg"],
                                    llm_client=llm, sandbox_dir=tmp_path)
    assert out.startswith("ERROR") and llm.generate_image.call_count == 1


async def test_a_prompt_too_long_keeps_the_closing_sentences(tmp_path, monkeypatch):
    import ghost_agent.tools.image_gen as IG
    monkeypatch.setenv("GHOST_IMAGE_NODE_REFERENCES", "3")
    _files(tmp_path)
    llm = _llm()
    out = await tool_generate_image(prompt="tea " * 3000, reference_images=["a.jpg", "b.jpg"],
                                    llm_client=llm, sandbox_dir=tmp_path)
    sent, _ = _refs(llm)
    assert len(sent["prompt"]) <= IG.MAX_PROMPT_CHARS
    assert sent["prompt"].endswith("Do not copy the backgrounds, framing or borders of the reference photos.")
    assert "truncated" in out
