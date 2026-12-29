"""§5BG: scanned PDFs read to the end, a refused picture with its reason, formats and sizes, parts and strips, several
pictures in one look, a project's picture by its name, the names of attached pictures. Pictures are shapes made here;
the vision node is a fake with Splash 1.9.3's rules."""
import asyncio
import base64
import io
import json
import re
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image, ImageDraw

from ghost_agent.core import llm as L
from ghost_agent.tools import vision as V
from ghost_agent.tools.file_system import tool_read_document_chunked
from ghost_agent.utils import picture_files as PF
from ghost_agent.utils import provenance as P
from ghost_agent.utils.logging import requester_role_context


def _bytes(img, fmt="PNG", **kw):
    b = io.BytesIO()
    img.save(b, fmt, **kw)
    return b.getvalue()


def _quadrants(w=800, h=600):
    """Red top left, green top right, blue bottom left, yellow bottom right."""
    img = Image.new("RGB", (w, h), "red")
    d = ImageDraw.Draw(img)
    d.rectangle((w // 2, 0, w, h // 2 - 1), fill="lime")
    d.rectangle((0, h // 2, w // 2 - 1, h), fill="blue")
    d.rectangle((w // 2, h // 2, w, h), fill="yellow")
    return img


def _pdf(pages, w=595, h=842, words=()):
    import pymupdf
    doc = pymupdf.open()
    for i in range(1, pages + 1):
        page = doc.new_page(width=w, height=h)
        page.insert_image(pymupdf.Rect(20, 20, 120, 120), stream=_bytes(Image.new("RGB", (20, 20), "red")))
        page.draw_rect(pymupdf.Rect(0, h / 2, w, h), fill=(0, 0, 1))
        if i in words:
            page.insert_text((50, 50), f"typed words {i}")
    return doc.tobytes()


class Node:
    """Answers ``say`` (a text, or a function of the payload), keeps the payloads."""
    def __init__(self, say="a shape", finish="stop"):
        self.say, self.finish, self.payloads = say, finish, []

    async def chat_completion(self, payload, **kw):
        self.payloads.append(payload)
        say, finish = self.say(payload) if callable(self.say) else (self.say, self.finish)
        return {"choices": [{"message": {"content": say}, "finish_reason": finish}]}

    def pictures(self, i=-1):
        return [Image.open(io.BytesIO(base64.b64decode(c["image_url"]["url"].split(",", 1)[1])))
                for c in self.payloads[i]["messages"][1]["content"] if c["type"] == "image_url"]

    def texts(self, i=-1):
        return [c["text"] for c in self.payloads[i]["messages"][1]["content"] if c["type"] == "text"]


async def _look(box, target, node=None, action="describe_picture", **kw):
    node = node or Node()
    return await V.tool_vision_analysis(action=action, target=target, llm_client=node, sandbox_dir=box, **kw), node


def _call_in(text):
    """The arguments of the first vision_analysis call that ``text`` names."""
    m = re.search(r"vision_analysis\((.*?)\)", text)
    return eval(f"dict({m.group(1)})") if m else None     # noqa: S307 — our own text


# ── 1: a scanned PDF is read to the end ──────────────────────────────────────

def _reader(fits):
    """A model that writes a marker and a page for each picture and is cut after ``fits`` pages (and a bit)."""
    def say(payload):
        marks = [c["text"] for c in payload["messages"][1]["content"] if c["type"] == "text" and c["text"].startswith("[Page")]
        whole = marks[:fits]
        text = "\n".join(f"{m}\nwords of {m}" for m in whole)
        return (text + "\n" + marks[fits] + "\nwor", "length") if len(marks) > fits else (text, "stop")
    return say


@pytest.mark.parametrize("fits", [99, 3, 1])
async def test_following_the_notes_reads_every_page_of_a_long_scan(tmp_path, fits):
    """Fails where a scan of more pages than one look has no next call (it named `read_chunked`, which named the first
    pages again), or where a cut answer does not say from which page to go on."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(25))
    node, args, whole, looks = Node(_reader(fits)), {"action": "extract_text_pdf", "target": "scan.pdf"}, set(), 0
    while args:
        looks += 1
        assert looks < 40, "a loop"
        out = str(await V.tool_vision_analysis(llm_client=node, sandbox_dir=tmp_path, **args))
        whole |= {int(n) for n in re.findall(r"^words of \[Page (\d+)\]", out, re.M)}
        args = _call_in(out)
    assert whole == set(range(1, 26))
    assert "last page" in out and "25" in out


async def test_both_pdf_notes_name_the_page_itself(tmp_path):
    """Fails where `read_chunked` on page 11 of a scan names a call that reads page 1."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(12))
    args = _call_in(str(await tool_read_document_chunked("scan.pdf", tmp_path, page=11)))
    assert args == {"action": "extract_text_pdf", "target": "scan.pdf", "page": 11}
    _out, node = await _look(tmp_path, "scan.pdf", **{k: v for k, v in args.items() if k != "target"})
    assert node.texts()[1:] == ["[Page 11]", "[Page 12]"]


async def test_a_page_that_is_longer_than_an_answer_is_read_in_two_parts(tmp_path):
    """Fails where one page alone is cut and the note names the same call again (a loop)."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(3))
    out, _ = await _look(tmp_path, "scan.pdf", Node("[Page 2]\nwords", "length"), "extract_text_pdf", page=2, pages=1)
    args = _call_in(str(out))
    assert args["page"] == 2 and args["region"] == "top half" and "bottom half" in out and "page=3" in out
    out, node = await _look(tmp_path, "scan.pdf", Node("x"), **{k: v for k, v in args.items() if k != "target"})
    assert len(node.pictures()) == 1
    lower, node = await _look(tmp_path, "scan.pdf", Node("x"), "extract_text_pdf", page=2, region="bottom half")
    r, g, b = node.pictures()[0].convert("RGB").getpixel((20, node.pictures()[0].size[1] - 20))
    assert b > 200 and r < 60, "the lower half of the page is blue"
    cut, _ = await _look(tmp_path, "scan.pdf", Node("x", "length"), "extract_text_pdf", page=2, region="top half")
    assert _call_in(str(cut))["region"] != "top half"


async def test_a_cut_answer_without_page_marks_asks_for_fewer_pages(tmp_path):
    """Fails where the model wrote no page line and the note sends it to the same pages again; and where a page that
    prints "[Page 4]" itself makes pages 2 and 3 count as read."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(25))
    for answer in ("words without a mark", "[Page 1]\nsee\n[Page 4]\nof the book"):
        out, _ = await _look(tmp_path, "scan.pdf", Node(answer, "length"), "extract_text_pdf")
        assert _call_in(str(out)) == {"action": "extract_text_pdf", "target": "scan.pdf", "page": 1, "pages": 2}


async def test_the_answer_has_room_for_the_pages_of_one_look(tmp_path):
    """Fails where dense pages share too small an answer: 1,650 tokens each (measured, 9-point print)."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(25))
    _out, node = await _look(tmp_path, "scan.pdf", action="extract_text_pdf")
    assert node.payloads[0]["max_tokens"] >= 1650 * len(node.pictures()) and len(node.pictures()) >= 4
    _out, node = await _look(tmp_path, "scan.pdf", prompt="what is it about?")
    assert len(node.pictures()) == 10


async def test_pages_that_are_not_there(tmp_path):
    """Fails where page 30 of 3, page -1 or a protected file ends in an answer about nothing or a raw error."""
    import pymupdf
    (tmp_path / "scan.pdf").write_bytes(_pdf(3))
    out, node = await _look(tmp_path, "scan.pdf", action="extract_text_pdf", page=30)
    assert "only 3 page" in out and not node.payloads
    out, node = await _look(tmp_path, "scan.pdf", action="extract_text_pdf", page="-1")
    assert out.startswith("Error") and not node.payloads
    out, node = await _look(tmp_path, "scan.pdf", action="extract_text_pdf", page="2", pages="1")
    assert node.texts()[1:] == ["[Page 2]"]
    doc = pymupdf.open(stream=_pdf(2), filetype="pdf")
    (tmp_path / "shut.pdf").write_bytes(doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b"))
    out, node = await _look(tmp_path, "shut.pdf", action="extract_text_pdf")
    assert "password" in out and not node.payloads


async def test_a_page_with_real_text_points_at_the_exact_reader(tmp_path):
    """Fails where the next page of an ordinary PDF is only offered as a picture, or a scan is sent to the text reader."""
    (tmp_path / "a.pdf").write_bytes(_pdf(8, words=(6,)))
    (tmp_path / "scan.pdf").write_bytes(_pdf(8))
    out, _ = await _look(tmp_path, "a.pdf", action="extract_text_pdf")
    assert "read_chunked" in out and "page=6" in out
    out, _ = await _look(tmp_path, "scan.pdf", action="extract_text_pdf")
    assert "read_chunked" not in out and "page=6" in out


async def test_a_scan_in_one_tiff_is_read_page_by_page(tmp_path):
    """Fails where a scanner's TIFF of three pages is read as its first page and nothing says there are more."""
    pages = [Image.new("1" if i == 2 else "RGB", (60 + i, 40), 1 if i == 2 else "white") for i in (1, 2, 3)]
    (tmp_path / "scan.tif").write_bytes(_bytes(pages[0], "TIFF", save_all=True, append_images=pages[1:]))
    args, seen = {"action": "extract_text_picture", "target": "scan.tif"}, []
    while args:
        out, node = await _look(tmp_path, args.pop("target"), **args)
        seen.append(node.pictures()[0].size[0])
        assert len(seen) < 9, "a loop"
        args = _call_in(str(out))
    assert seen == [61, 62, 63] and "last page" in out
    out, node = await _look(tmp_path, "scan.tif", page=4)
    assert "only 3 page" in out and not node.payloads


async def test_a_one_page_pdf_and_a_plain_picture_are_asked_as_before(tmp_path):
    """Fails where the ordinary call grows labels or notes."""
    (tmp_path / "one.pdf").write_bytes(_pdf(1))
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants()))
    for name in ("one.pdf", "a.png"):
        out, node = await _look(tmp_path, name, prompt="what?")
        assert [t.split("\n\n/no_think")[0] for t in node.texts()] == ["what?"] and "NOTE" not in out


# ── 2: a refused picture ─────────────────────────────────────────────────────

def _client(answers):
    """The real client with one vision node; each answer: (status, body) or an exception."""
    c = L.LLMClient("http://127.0.0.1:9", visual_nodes=[{"url": "http://127.0.0.1:9", "model": "Eva"}])
    calls = []

    async def post(url, **kw):
        calls.append(kw)
        a = answers[min(len(calls) - 1, len(answers) - 1)]
        if isinstance(a, Exception):
            raise a
        return httpx.Response(a[0], request=httpx.Request("POST", "http://127.0.0.1:9" + url),
                              **({"json": a[1]} if isinstance(a[1], dict) else {"text": a[1]}))
    c.vision_clients[0]["client"] = SimpleNamespace(post=post)
    return c, calls


@pytest.mark.parametrize("body, reason", [
    ({"error": {"message": "Could not process image", "type": "invalid_request_error"}}, "Could not process image"),
    ({"error": "too narrow"}, "too narrow"), ("plain words", "plain words"), ("", "no reason given")])
async def test_a_refused_picture_says_why(tmp_path, body, reason):
    """Fails where the node's 400 is told as "offline" and its reason stays in the log."""
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants()))
    c, _ = _client([(400, body)])
    out = await V.tool_vision_analysis(action="describe_picture", target="a.png", llm_client=c, sandbox_dir=tmp_path)
    assert out.is_failure and out.reason_code == "vision_refused" and reason in out and "NOT READ: a.png" in out
    assert "do NOT retry" in out and "offline" not in out and "does not support" not in out


@pytest.mark.parametrize("answer, said", [((500, "boom"), "HTTP 500"), ((429, "slow down"), "HTTP 429"),
                                          ((404, "no such model"), "HTTP 404"), (httpx.ConnectError("x"), "ConnectError")])
async def test_a_node_that_fails_is_not_a_refused_picture(tmp_path, answer, said):
    """Fails where a down or busy server is told as a damaged picture ("do NOT retry"), or without what happened."""
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants()))
    c, _ = _client([answer])
    out = await V.tool_vision_analysis(action="describe_picture", target="a.png", llm_client=c, sandbox_dir=tmp_path)
    assert out.reason_code == "vision_call_failed" and said in out
    assert "do NOT retry" not in out and "does not support" not in out


async def test_every_caller_of_the_vision_pool_gets_the_reason():
    """Fails where a caller other than the tool (the checker, the look at a render) still gets "offline"."""
    c, _ = _client([(400, {"error": {"message": "source image exceeds the pixel limit"}})])
    with pytest.raises(L.PictureRefused, match="exceeds the pixel limit"):
        await c.chat_completion({"messages": [{"role": "user", "content": "x"}]}, use_vision=True)


# ── 3, 4: formats, sizes, turned pictures ────────────────────────────────────

def _splash_takes(raw):
    """Splash 1.9.3 `server/images.py`: four formats, 64 Mi pixels, 32 MiB."""
    old, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    try:
        img = Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP", "GIF"))
        return img.size[0] * img.size[1] <= 64 * 1024 * 1024 and len(raw) <= 32 * 1024 * 1024
    finally:
        Image.MAX_IMAGE_PIXELS = old


@pytest.fixture(scope="module")
def huge():
    old, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    try:
        img = Image.new("L", (9000, 8000), 90)
        img.paste(200, (4500, 0, 9000, 8000))
        return {"big.jpg": _bytes(img, "JPEG", quality=30), "big.png": _bytes(img)}
    finally:
        Image.MAX_IMAGE_PIXELS = old


@pytest.mark.parametrize("name", ["big.jpg", "big.png"])
async def test_a_picture_over_the_nodes_pixel_limit_is_shrunk(tmp_path, huge, name):
    """Fails where a 72-megapixel panorama goes out as it is and is refused, or cannot be opened here at all."""
    (tmp_path / name).write_bytes(huge[name])
    assert not _splash_takes(huge[name])
    out, node = await _look(tmp_path, name)
    got = node.pictures()[0]
    assert "a shape" in out and got.size[0] * got.size[1] <= 4_000_000 and abs(got.size[0] / got.size[1] - 9 / 8) < .01
    assert got.convert("L").getpixel((10, 10)) < 120 < got.convert("L").getpixel((got.size[0] - 10, 10))
    share = int(re.search(r"region='0,0,(\d+),", out)[1])
    assert "%" in out and 18 <= share <= 24, "the part it names is seen at full size"
    out, node = await _look(tmp_path, name, region=f"0,0,{share},{share}")
    assert "NOTE" not in out


async def test_a_bmp_and_a_heavy_file_go_in_a_form_the_node_takes(tmp_path, monkeypatch):
    """Fails where a BMP goes as BMP (Splash takes none), or a file over the byte limit goes as it is."""
    (tmp_path / "x.bmp").write_bytes(_bytes(_quadrants(), "BMP"))
    _out, node = await _look(tmp_path, "x.bmp")
    assert node.pictures()[0].format == "PNG" and node.pictures()[0].size == (800, 600)
    raw = _bytes(Image.effect_noise((900, 900), 80).convert("RGB"), compress_level=0)
    (tmp_path / "heavy.png").write_bytes(raw)
    monkeypatch.setattr(V, "_NODE_MAX_BYTES", len(raw) - 1)
    out, mime = V._prepare_picture("image/png", raw, max_bytes=len(raw) - 1)["pieces"][0][::-1]
    assert out != raw and mime.startswith("image/")
    _out, node = await _look(tmp_path, "heavy.png")
    assert node.payloads[0]["messages"][1]["content"][1]["image_url"]["url"].count(base64.b64encode(raw).decode()) == 0


async def test_several_heavy_pictures_share_what_one_request_may_carry(tmp_path, monkeypatch):
    """Fails where eight 30 MB pictures go out as they are and the server refuses the request as too large."""
    raw = _bytes(_quadrants(), compress_level=0)
    for n in "ab":
        (tmp_path / f"{n}.png").write_bytes(raw)
    monkeypatch.setattr(V, "_REQUEST_BYTES", int(len(raw) * 1.5))
    _out, node = await _look(tmp_path, "a.png, b.png")
    assert len(json.dumps(node.payloads[0])) < len(raw) and len(node.pictures()) == 2
    _out, node = await _look(tmp_path, "a.png")
    assert len(json.dumps(node.payloads[0])) > len(raw), "one alone goes untouched"


def test_a_photo_too_heavy_as_png_goes_as_jpeg():
    """Fails where the re-made copies of eight large photos do not fit into one request (128 MB)."""
    img = Image.merge("RGB", [Image.effect_noise((2000, 2000), 90) for _ in range(3)])
    mime, raw = V._encoded(img)
    assert mime == "image/jpeg" and len(raw) * V.MAX_PICTURES * 4 / 3 < 128 * 1024 * 1024
    assert V._encoded(_quadrants())[0] == "image/png"


@pytest.mark.parametrize("region", [None, "0,0,100,99"])
async def test_a_black_and_white_scan_keeps_its_thin_lines(tmp_path, region):
    """Fails where a fax-like TIFF is made smaller by dropping pixels: one-pixel lines vanish; or 16-bit grey turns white."""
    img = Image.new("1", (4000, 3000), 1)
    d = ImageDraw.Draw(img)
    for x in range(0, 4000, 10):
        d.line((x, 0, x, 2999), fill=0)
    (tmp_path / "fax.tif").write_bytes(_bytes(img, "TIFF", compression="group4"))
    _out, node = await _look(tmp_path, "fax.tif", region=region)
    got = node.pictures()[0].convert("L")
    row = got.crop((0, 500, got.size[0], 501)).tobytes()
    assert got.size[0] < 4000 and all(min(row[i:i + 7]) < 215 for i in range(0, len(row) - 7, 7)), "a line in every ten pixels"
    (tmp_path / "grey.tif").write_bytes(_bytes(Image.new("I;16", (60, 40), 64 * 256), "TIFF"))
    _out, node = await _look(tmp_path, "grey.tif", region=region)
    assert 60 <= node.pictures()[0].convert("L").getpixel((5, 5)) <= 68


@pytest.mark.parametrize("fmt", ["WEBP", "PNG", "TIFF"])
async def test_a_turned_photo_is_upright_after_the_conversion(tmp_path, fmt):
    """Fails where the conversion to PNG drops the "turn me" tag and the model gets the photo sideways."""
    upright = _quadrants().convert("RGBA" if fmt == "PNG" else "RGB")
    if fmt == "PNG":
        upright.putpixel((0, 0), (0, 0, 0, 0))                     # transparency: the way to the conversion
    stored = upright.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6
    (tmp_path / "p").write_bytes(_bytes(stored, fmt, exif=exif, **({"lossless": True} if fmt == "WEBP" else {})))
    _out, node = await _look(tmp_path, "p")
    got = node.pictures()[0].convert("RGB")
    assert got.size == (800, 600) == V._upright_size((tmp_path / "p").read_bytes())
    assert got.getpixel((100, 100)) == (255, 0, 0) and got.getpixel((700, 100)) == (0, 255, 0)


@pytest.mark.parametrize("o", range(1, 9))
def test_every_orientation_is_turned_as_pillow_does(o):
    """Fails where one of the eight orientations is mirrored or turned the wrong way."""
    from PIL import ImageOps
    img = _quadrants(80, 60)
    exif = Image.Exif()
    exif[0x0112] = o
    raw = _bytes(img, "WEBP", exif=exif, lossless=True)
    want = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
    got = Image.open(io.BytesIO(V._normalize_for_node("image/webp", raw)[1]))
    assert got.size == want.size == V._upright_size(raw) and got.convert("RGB").tobytes() == want.convert("RGB").tobytes()


# ── 5: tall pictures, parts ──────────────────────────────────────────────────

def _tall(w, h):
    """Each row of pixels says its own height: red = y // 256, green = y % 256."""
    img = Image.new("RGB", (1, h))
    img.putdata([(y // 256, y % 256, 0) for y in range(h)])
    return img.resize((w, h), Image.Resampling.NEAREST)


async def test_a_full_page_screenshot_goes_in_strips_at_full_size(tmp_path):
    """Fails where a 1280x12000 page is shrunk to 46% without a word, a row of it is in no strip, or the strips are not
    in order."""
    (tmp_path / "page.png").write_bytes(_bytes(_tall(1280, 12000)))
    out, node = await _look(tmp_path, "page.png", prompt="what?")
    strips = node.pictures()
    rows = [[p.convert("RGB").getpixel((5, y)) for y in (0, p.size[1] - 1)] for p in strips]
    spans = [(a[0] * 256 + a[1], b[0] * 256 + b[1]) for a, b in rows]
    assert spans[0][0] == 0 and spans[-1][1] == 11999 and len(strips) == 5
    assert all(p.size[0] == 1280 and p.size[0] * p.size[1] <= 4096 * 28 * 28 for p in strips)
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert 40 <= end - start <= 200, "a small overlap"
    assert node.texts()[1:] == [f"[Strip {i} of 5]" for i in range(1, 6)] and "5 strips" in node.texts()[0]
    assert "5 strips" in out and "%" not in out


async def test_a_page_too_long_for_the_strips_says_at_what_scale_it_was_seen(tmp_path):
    """Fails where the number of strips has no limit, or the loss is not told."""
    (tmp_path / "page.png").write_bytes(_bytes(Image.new("L", (1000, 90000))))
    out, node = await _look(tmp_path, "page.png")
    assert len(node.pictures()) == V._MAX_STRIPS and "strips" in out
    boxes = V._strip_boxes(1000, 90000)
    assert boxes[0][0] == 0 and boxes[-1][1] == 90000 and all(b[0] < a[1] for a, b in zip(boxes, boxes[1:]))
    (tmp_path / "wide.png").write_bytes(_bytes(Image.new("L", (9000, 3000))))
    out, node = await _look(tmp_path, "wide.png")
    assert len(node.pictures()) == 1 and "34%" in out
    (tmp_path / "photo.png").write_bytes(_bytes(Image.new("L", (3000, 3500))))
    out, node = await _look(tmp_path, "photo.png")
    assert len(node.pictures()) == 1 and "NOTE" not in out


@pytest.mark.parametrize("region, colour", [
    ("top left", (255, 0, 0)), ("Top-Right corner", (0, 255, 0)), ("bottom_left", (0, 0, 255)), ("right lower", (255, 255, 0)),
    ("60,0,100,30", (0, 255, 0)), ("0, 0.6, 0.4, 1", (0, 0, 255)), ([60, 60, 90, 90], (255, 255, 0)),
    ({"left": 0, "top": 0, "right": 30, "bottom": 30}, (255, 0, 0))])
async def test_a_part_is_cut_from_the_full_size_picture(tmp_path, region, colour):
    """Fails where the part is another one, or is cut from a copy that was made smaller first."""
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants(4000, 3000)))
    out, node = await _look(tmp_path, "a.png", region=region)
    got = node.pictures()[0].convert("RGB")
    assert got.getpixel((got.size[0] // 2, got.size[1] // 2)) == colour and got.size[0] in range(1200, 2200)
    assert "one part" in node.texts()[0]


def test_the_words_for_a_part():
    """Fails where a word for a part means another part, or nonsense is taken for one."""
    ok = {"top half": (0, 0, 100, 52), "the bottom half": (0, 48, 100, 100), "left": (0, 0, 52, 100), "right side": (48, 0, 100, 100),
          "center": (25, 25, 75, 75), "middle": (25, 25, 75, 75), "middle third": (0, 32, 100, 68), "centre": (25, 25, 75, 75),
          "bottom third": (0, 65, 100, 100), "upper left": (0, 0, 52, 52)}
    assert {k: V._region_box(k) for k in ok} == ok
    for bad in ("the signature", "50,50,20,80", "0,0,200,100", "1,2,3", "top bottom", "left left", "center left", "κάτω μισό", "?"):
        assert V._region_box(bad) is None and not V._no_region(bad), bad


async def test_a_part_nobody_can_mean_is_refused_with_the_forms(tmp_path):
    """Fails where a region that is not understood is dropped and the whole picture is described as the part."""
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants()))
    out, node = await _look(tmp_path, "a.png", region="the signature")
    assert out.startswith("Error") and "top half" in out and not node.payloads
    (tmp_path / "bad.png").write_bytes(_bytes(_quadrants())[:300])
    out, node = await _look(tmp_path, "bad.png", region="top half")
    assert "damaged" in out and not node.payloads


async def test_a_cut_answer_about_a_picture_names_the_parts(tmp_path):
    """Fails where the answer is "cut" and nothing says how to get the rest."""
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants()))
    out, _ = await _look(tmp_path, "a.png", Node("text", "length"), "extract_text_picture")
    assert "region='top half'" in out and "region='bottom half'" in out
    out, _ = await _look(tmp_path, "a.png", Node("text", "length"), "extract_text_picture", region="top half")
    assert "region='0,0,100,28'" in out and "region='0,24,100,52'" in out
    out, _ = await _look(tmp_path, "a.png", Node("text", "length"), "extract_text_picture", region="0,0,100,28")
    assert "region=" not in out and "do NOT read it again" in out


# ── 6: the names of attached pictures ────────────────────────────────────────

async def test_a_condensed_conversation_keeps_the_names_of_its_pictures(monkeypatch, tmp_path):
    """Fails where the condensed row says "passed to vision node" without a name (and nobody had looked), so that "what
    was written in the first one?" has no file to look at."""
    from tests.test_4kv_slack12_fixes import _recording_agent
    agent, ctx, _ = _recording_agent(monkeypatch, tmp_path)
    ctx.sandbox_dir, ctx.current_project_id = tmp_path / "box", None
    ctx.sandbox_dir.mkdir()
    sent = []

    async def chat(payload, *a, **k):
        sent.append(payload)
        return {"choices": [{"message": {"content": "SUMMARY"}, "finish_reason": "stop"}]}
    ctx.llm_client.chat_completion = chat
    ctx.llm_client.vision_clients = [{"url": "http://127.0.0.1:1", "model": "E"}]
    raw = _bytes(_quadrants())
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode()}}
    from ghost_agent.core.agent import _attachment_filename
    name = _attachment_filename(raw)
    ask = {"role": "user", "content": [part, {"type": "text", "text": "What is this?"}]}
    rows = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello " + "w " * 50}, ask]
    for i in range(20):
        rows += [{"role": "assistant", "content": f"a{i} " + "word " * 400}, {"role": "user", "content": f"q{i} " + "word " * 400}]
    await agent._prune_context(rows, max_tokens=6000)
    assert f"'{name}'" in str(sent) and "passed to vision" not in str(sent) and "base64," not in str(sent)
    assert [p.read_bytes() for p in tmp_path.rglob(name)] == [raw]
    # few rows: the pending question itself is condensed, before anything has saved its picture
    for p in tmp_path.rglob(name):
        p.unlink()
    out = await agent._prune_context([rows[0], {**ask, "_request": True}, {"role": "tool", "content": "z " * 9000}], max_tokens=3000)
    text = json.dumps(out)
    assert f"target='{name}'" in text and "base64," not in text and [p.read_bytes() for p in tmp_path.rglob(name)] == [raw]


# ── 7: HEIC ──────────────────────────────────────────────────────────────────

HEIC = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 64


@pytest.mark.parametrize("name", ["IMG 1.HEIC", "photo.jpg"])
async def test_an_iphone_photo_gets_the_command_with_its_own_name(tmp_path, name):
    """Fails where the advice shows an SVG example, a name with a space breaks the command, the PNG would replace a
    picture that is there, or a HEIC named .jpg is sent and refused."""
    import shlex
    (tmp_path / name).write_bytes(HEIC)
    out, node = await _look(tmp_path, name)
    assert not node.payloads and "svg" not in out.lower() and "Do NOT retry" in out
    command = eval(re.search(r"execute\(command=(.*?)\) and then", out)[1])     # noqa: S307 — our own text
    stem = name.rsplit(".", 1)[0]
    assert shlex.split(command) == ["convert", f"/workspace/{name}[0]", "-strip", f"/workspace/{stem}.png"]
    target = eval(re.search(r"target=(.*)$", out)[1])                           # noqa: S307
    (tmp_path / f"{stem}.png").write_bytes(_bytes(_quadrants()))                # as the command would
    got, _ = await _look(tmp_path, target)
    assert "a shape" in got
    out, _ = await _look(tmp_path, name)
    assert f"{stem}.png" not in out.split("-strip")[1].split("and then")[0], "it would replace the picture made before"


async def test_a_damaged_bmp_is_not_told_to_convert(tmp_path):
    """Fails where a format that is read here gets "convert it to PNG" although the file is broken."""
    (tmp_path / "x.bmp").write_bytes(b"BM" + b"\x00" * 40)
    out, node = await _look(tmp_path, "x.bmp")
    assert "damaged" in out and "convert" not in out and not node.payloads


# ── several pictures in one look ─────────────────────────────────────────────

@pytest.mark.parametrize("target", ["b.png, a.png", "b.png,a.png", ["b.png", "a.png"], '["b.png", "a.png"]', "b.png\na.png"])
async def test_several_pictures_go_in_one_look_in_order_with_names(tmp_path, target):
    """Fails where "which is sharper" needs two looks, or the pictures lose their order or names."""
    (tmp_path / "a.png").write_bytes(_bytes(Image.new("RGB", (50, 40), "red")))
    (tmp_path / "b.png").write_bytes(_bytes(Image.new("RGB", (70, 40), "blue")))
    out, node = await _look(tmp_path, target, prompt="which is wider?")
    assert "a shape" in out and [p.size for p in node.pictures()] == [(70, 40), (50, 40)]
    kinds = [c.get("text") or "PICTURE" for c in node.payloads[0]["messages"][1]["content"]]
    assert kinds[1:] == ["[Picture 1: b.png]", "PICTURE", "[Picture 2: a.png]", "PICTURE"]
    assert kinds[0].startswith("which is wider?") and "2 pictures" in kinds[0]


async def test_one_bad_picture_of_several_is_named_and_nothing_is_looked_at(tmp_path):
    """Fails where a comparison goes on with one picture missing, with no limit, or with a PDF among them."""
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants()))
    (tmp_path / "s.pdf").write_bytes(_pdf(2))
    for target, words in (("a.png, gone.png", "'gone.png' not found"), ("a.png, s.pdf", "a PDF goes alone"),
                          (["a.png"] * (V.MAX_PICTURES + 1), f"at most {V.MAX_PICTURES}")):
        out, node = await _look(tmp_path, target)
        assert words in out and not node.payloads
    out, node = await _look(tmp_path, ["a.png"] * V.MAX_PICTURES)
    assert len(node.pictures()) == V.MAX_PICTURES


def test_a_name_with_a_comma_stays_one_name():
    """Fails where "Kos, beach.png" is read as two files."""
    T = PF.picture_targets
    assert T("Kos, beach.png") == ["Kos, beach.png"] and T("a.png, Kos, beach.png") == ["a.png", "Kos, beach.png"]
    assert T("https://example.org/w_1,h_2/a.png") == ["https://example.org/w_1,h_2/a.png"]
    assert T("https://example.org/a.png,b.png") == ["https://example.org/a.png,b.png"]
    assert T("https://example.org/a.png?x=1, b.jpg") == ["https://example.org/a.png?x=1", "b.jpg"]
    assert T("a.png, notes") == ["a.png, notes"] and T("[draft].png") == ["[draft].png"] and T(None) == [] and T(" a.png ") == ["a.png"]
    assert T("[1]") == ["[1]"]


def test_a_member_may_only_name_member_files_in_a_list(monkeypatch, tmp_path):
    """Fails where the check reads the list as one name and the tool as several: the owner's picture beside a member's."""
    from tests.test_4kv_slack12_fixes import _recording_agent
    agent, _ctx, _ = _recording_agent(monkeypatch, tmp_path)
    monkeypatch.setattr(agent, "_member_files", lambda *a, **k: {"gen_1.png", "gen_2.png"})

    def refused(**args):
        return agent._member_tool_refusal("vision_analysis", json.dumps({"action": "describe_picture", **args}), [])
    assert refused(target="gen_1.png, gen_2.png") is None and refused(target=["gen_1.png", "/gen_2.png"]) is None
    assert refused(target="gen_1.png", region="top half", page=2, pages=1) is None
    assert refused(target=["gen_1.png", None, ""]) is None and refused(target="['gen_1.png', 'gen_2.png']") is None
    for bad in ("gen_1.png, passport.png", ["gen_1.png", "passport.png"], '["gen_1.png", "passport.png"]', "gen_1.png\npassport.png",
                "passport.png", " gen_1.png", "['gen_1.png', 'passport.png']", "passport.png,", ["", "passport.png"], [], ["passport.png"], "gen_1.png, https://example.org/../x.png"):
        assert refused(target=bad), bad


def test_a_look_at_several_pictures_counts_for_each():
    """Fails where a render that was looked at beside another one counts as never seen."""
    from ghost_agent.core.agent import _images_inspected_this_turn
    rows = [{"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "vision_analysis", "arguments": json.dumps(
        {"action": "describe_picture", "target": "/gen_1.png, x/gen_2.png"})}}]},
        {"role": "tool", "tool_call_id": "1", "content": "VISION ANALYSIS RESULT:\nx"}]
    assert _images_inspected_this_turn(rows) == {"gen_1.png", "gen_2.png"}


# ── a picture of a project by its name ───────────────────────────────────────

P1, P2 = "a" * 12, "b" * 12


def _project(box, pid, name="photo.png"):
    d = box / "projects" / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(_bytes(_quadrants()))
    return d


async def test_the_owner_finds_a_projects_picture_by_its_name(tmp_path):
    """Fails where a picture uploaded in a project is "not found" from outside it, or one of two is picked silently."""
    other = _project(tmp_path, P1)
    _project(tmp_path / "projects" / P1 / ".trash", "x", "old.png")
    out, node = await _look(tmp_path, "photo.png")
    assert "a shape" in out and "/projects/aaaaaaaaaaaa/photo.png" in out
    out, _ = await _look(_project(tmp_path, "cccccccccccc", "else.png"), "photo.png")
    assert "a shape" in out and "/projects/aaaaaaaaaaaa/photo.png" in out, "from inside another project"
    assert "not found" in (await _look(tmp_path, "old.png"))[0], "a hidden folder is not searched"
    assert "not found" in (await _look(tmp_path, "sub/photo.png"))[0], "a path is not a bare name"
    _project(tmp_path, P2)
    out, node = await _look(tmp_path, "photo.png")
    assert not node.payloads and "/projects/aaaaaaaaaaaa/photo.png" in out and "/projects/bbbbbbbbbbbb/photo.png" in out
    out, _ = await _look(tmp_path, "/projects/bbbbbbbbbbbb/photo.png")
    assert "a shape" in out and other.exists()


async def test_a_member_never_finds_a_projects_picture(tmp_path):
    """Fails where the search by name opens the owner's project files to a channel member."""
    _project(tmp_path, P1)
    tok = requester_role_context.set("member")
    try:
        out, node = await _look(tmp_path, "photo.png")
    finally:
        requester_role_context.reset(tok)
    assert "not found" in out and P1 not in out and not node.payloads


def test_the_file_ledger_reads_the_target_as_the_tool_does(monkeypatch, tmp_path):
    """Fails where the owner's own pictures count as outside content because the call named two of them, or named one of
    a project; or where an unknown file among them counts as the owner's."""
    d = _project(tmp_path, P1)
    (tmp_path / "a.png").write_bytes(b"a")
    (tmp_path / "b.png").write_bytes(b"b")
    monkeypatch.setattr(P, "_scope_roots", lambda: [str(tmp_path)])
    own = {str(tmp_path / "a.png"), str(tmp_path / "b.png"), str(d / "photo.png")}
    monkeypatch.setattr(P, "_content_hash", lambda p, r: "h" if str(p) in own else "")
    monkeypatch.setattr(P, "_owner_files", lambda: {"files": {"h": 1}, "documents": {}})
    monkeypatch.setattr(P, "_READING", set())

    def origin(t):
        return P._origin_of("vision_analysis", {"action": "describe_picture", "target": t})
    assert origin("a.png, b.png") == "own" and origin("photo.png") == "own" and origin("a.png") == "own"
    (tmp_path / "web.png").write_bytes(b"w")
    assert origin("a.png, web.png") == "foreign" and origin("https://example.org/a.png") == "foreign"
    assert P._read_nothing("vision_analysis", {"target": "gone.png"}) and not P._read_nothing("vision_analysis", {"target": "photo.png"})


def test_a_malformed_call_keeps_its_page_and_part():
    """Fails where a broken call for page 6 is repaired into one for page 1: the scan is read from the start again."""
    from ghost_agent.core.agent import _salvage_vision_args
    got = _salvage_vision_args('{"action": "extract_text_pdf", "target": "scan.pdf", "page": 6, "pages": 2, "region": "top half"')
    assert got == {"action": "extract_text_pdf", "target": "scan.pdf", "page": "6", "pages": "2", "region": "top half"}


def test_the_tool_offers_what_it_takes():
    """Fails where the model is never told of the page, the part or several pictures."""
    from ghost_agent.tools.registry import get_active_tool_definitions
    fn = next(t["function"] for t in get_active_tool_definitions(None) if t["function"]["name"] == "vision_analysis")
    props = fn["parameters"]["properties"]
    assert props["page"]["type"] == props["pages"]["type"] == "integer" and "several pictures" in fn["description"]
    for form in re.findall(r"'([^']+)'", props["region"]["description"]):
        assert form == "left,top,right,bottom" or V._region_box(form), form


# ── the reader's findings ────────────────────────────────────────────────────

EMPTY = [None, 0, "0", 0.0, "", " ", "none", "None", "null", "NULL", "all", "full", "[]", "{}", [], {}, False, "false", "False", '""', "'none'"]


@pytest.mark.parametrize("empty", EMPTY, ids=repr)
@pytest.mark.parametrize("name", ["a.png", "scan.pdf"])
async def test_a_filled_in_empty_argument_never_refuses_an_ordinary_look(tmp_path, name, empty):
    """Fails where a model that writes page=0 or region="none" for "nothing" gets a refusal, or another look than the one
    without the argument."""
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants()))
    (tmp_path / "scan.pdf").write_bytes(_pdf(7))
    for action in ("describe_picture", "extract_text_pdf"):
        plain, want = await _look(tmp_path, name, action=action)
        for key in ("page", "pages", "region", "prompt", "question", None):
            args = {key: empty} if key else dict.fromkeys(("page", "pages", "region", "prompt"), empty)
            out, node = await _look(tmp_path, name, action=action, **args)
            assert str(out) == str(plain) and node.payloads == want.payloads, (action, args)
        for target in ([name, empty], [empty, name], json.dumps([name, empty]), repr([name, empty])):
            out, node = await _look(tmp_path, target, action=action)
            assert str(out) == str(plain) and node.payloads == want.payloads, target
    out, node = await _look(tmp_path, empty)
    assert "MANDATORY" in out and not node.payloads


@pytest.mark.parametrize("region", ["the whole picture", "entire page", "full image", "0,0,100,100", [0, 0, 0, 0], "0,0,1,1",
                                    {"left": 0, "top": 0, "right": 100, "bottom": 100}])
async def test_the_whole_picture_is_no_part(tmp_path, region):
    """Fails where region="full page" is refused, or makes a look at a PDF one page long."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(7))
    _out, node = await _look(tmp_path, "scan.pdf", action="extract_text_pdf", region=region)
    assert len(node.pictures()) == 5 and "one part" not in node.texts()[0]


async def test_a_range_of_pages_and_a_number_that_is_none(tmp_path):
    """Fails where pages="6-10" is refused, or page="inf" raises out of the tool."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(12))
    for args in ({"pages": "6-10"}, {"page": "6-10"}, {"page": 6, "pages": "6 to 10"}, {"page": "6", "pages": "5"}):
        _out, node = await _look(tmp_path, "scan.pdf", action="extract_text_pdf", **args)
        assert node.texts()[1:] == [f"[Page {n}]" for n in range(6, 11)], args
    for zero in ("0.0", "00"):
        _out, node = await _look(tmp_path, "scan.pdf", action="extract_text_pdf", page=zero, pages=zero)
        assert node.texts()[1:] == [f"[Page {n}]" for n in range(1, 6)], zero
    for bad in ("inf", "nan", "-3", "ten", "9-6"):
        out, node = await _look(tmp_path, "scan.pdf", action="extract_text_pdf", page=bad)
        assert out.startswith("Error") and not node.payloads, bad


async def test_ever_smaller_parts_come_to_an_end(tmp_path):
    """Fails where a cut part names itself again, or a cut "bottom half" sends the reader back to the top."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(3))
    for start, low, high in (("top half", 0, 52), ("bottom half", 48, 100), ("left half", 0, 100)):
        args, seen = {"page": 2, "region": start}, []
        while args:
            out, _ = await _look(tmp_path, "scan.pdf", Node("x", "length"), "extract_text_pdf", page=args["page"], region=args["region"])
            for r in re.findall(r"region='([\d.]+,[\d.]+,[\d.]+,[\d.]+)'", str(out)):
                _l, t, _r, b = map(float, r.split(","))
                assert low <= t < b <= high and r not in seen
                seen.append(r)
            assert "page=3" in out
            args = _call_in(str(out))
        assert seen and "do NOT read it again" in out


async def test_a_refused_list_says_how_to_find_the_bad_picture(tmp_path):
    """Fails where one damaged picture of three makes all three "NOT READ, do NOT retry"."""
    for n in "abc":
        (tmp_path / f"{n}.png").write_bytes(_bytes(_quadrants()))
    c, _ = _client([(400, {"error": {"message": "Could not process image"}})])
    out = await V.tool_vision_analysis(action="describe_picture", target="a.png, b.png, c.png", llm_client=c, sandbox_dir=tmp_path)
    assert "one at a time" in out and "Could not process image" in out and out.reason_code == "vision_refused"


async def test_the_next_call_keeps_the_prompt(tmp_path):
    """Fails where "translate to English" is lost after a cut answer: the named call has no word of it."""
    (tmp_path / "scan.pdf").write_bytes(_pdf(9))
    (tmp_path / "a.png").write_bytes(_bytes(_quadrants()))
    looks = [("scan.pdf", "[Page 1]\nx\n[Page 2]\ny", {}), ("scan.pdf", "x", {}), ("scan.pdf", "x", {"page": 2, "pages": 1}),
             ("scan.pdf", "x", {"page": 2, "region": "top half"}), ("a.png", "x", {}), ("a.png", "x", {"region": "top half"})]
    for name, say, args in looks:
        out, _ = await _look(tmp_path, name, Node(say, "length"), "extract_text_pdf", prompt="Translate to English", **args)
        assert "same prompt" in out, args
        out, _ = await _look(tmp_path, name, Node(say, "length"), "extract_text_pdf", **args)
        assert "same prompt" not in out, args


async def test_a_tiff_of_several_pages_in_a_list_says_so(tmp_path):
    """Fails where only page 1 of a scanner's file is compared and nothing says that it has more."""
    page = Image.new("RGB", (60, 40), "white")
    (tmp_path / "scan.tif").write_bytes(_bytes(page, "TIFF", save_all=True, append_images=[page]))
    (tmp_path / "a.png").write_bytes(_bytes(page))
    out, _ = await _look(tmp_path, "a.png, scan.tif")
    assert "'scan.tif' has 2 pages" in out and _call_in(str(out))["page"] == 2


def test_a_list_in_pythons_spelling():
    """Fails where "['a.png', 'b.png']" is one file name that nobody has."""
    T = PF.picture_targets
    assert T("['a.png', 'b.png']") == ["a.png", "b.png"] and T("['a.png']") == ["a.png"] and T("a.png, ") == ["a.png"]
    assert T("[__import__('os')]") == ["[__import__('os')]"]


@pytest.mark.parametrize("window", [65536, 200000])
async def test_a_long_scan_answer_is_not_condensed(monkeypatch, tmp_path, window):
    """Fails where five pages of text become a 300-token summary at a small window and the next call is gone."""
    from unittest.mock import AsyncMock
    from ghost_agent.core import agent as A
    from ghost_agent.tools.outcome import ToolOutcome
    from tests.test_4kv_slack12_fixes import _drive
    big = "VISION ANALYSIS RESULT:\n" + "word abc " * 4400 + "\nNOTE: For the next pages: page=6"
    real = A.GhostAgent.handle_chat

    async def small(self, *a, **k):
        self.context.args.max_context = window
        self.context.llm_client.chat_completion = Node("SHORT SUMMARY").chat_completion
        self.available_tools["vision_analysis"] = AsyncMock(return_value=ToolOutcome.ok(big, world_changed=False))
        return await real(self, *a, **k)
    monkeypatch.setattr(A.GhostAgent, "handle_chat", small)
    _f, model, *_ = await _drive(monkeypatch, tmp_path, [("call", "vision_analysis", {"action": "extract_text_pdf", "target": "s.pdf"}),
                                                         ("say", "done")], tools=("vision_analysis",), request="Read s.pdf")
    sent = json.dumps(model.payloads[1]["messages"])
    assert "next pages: page=6" in sent and "EDGE CONDENSED" not in sent


async def test_the_strips_model_is_told_about_the_repeated_lines(tmp_path):
    """Fails where the rows in the overlap are written or counted twice because nothing says they repeat."""
    (tmp_path / "page.png").write_bytes(_bytes(_tall(1280, 12000)))
    _out, node = await _look(tmp_path, "page.png")
    said = node.texts()[0]
    assert "last lines of the strip before it" in said and "do not count or write those twice" in said


def test_each_strip_stays_inside_what_the_model_sees():
    """Fails where a strip is sent larger than the model's 3.2 million pixels and is shrunk again there, unsaid."""
    got = V._prepare_picture("image/png", _bytes(Image.new("L", (1000, 90000))))
    sizes = [Image.open(io.BytesIO(raw)).size for _m, raw in got["pieces"]]
    assert len(sizes) == V._MAX_STRIPS and all(3_000_000 < w * h <= V._SEEN_PIXELS for w, h in sizes)


def test_a_part_of_a_jpeg_that_was_decoded_smaller_is_the_right_part(monkeypatch):
    """Fails where a JPEG above the size opened whole is decoded at a half and cut with the coordinates of the full one."""
    monkeypatch.setattr(V, "_OPEN_MAX_PIXELS", 4_000_000)
    raw = _bytes(_quadrants(4000, 3000), "JPEG", quality=95)
    got = V._prepare_picture("image/jpeg", raw, box=(60, 60, 90, 90))
    img = Image.open(io.BytesIO(got["pieces"][0][1])).convert("RGB")
    assert img.size[0] < 1200 and abs(img.size[0] / img.size[1] - 4 / 3) < .02
    for x, y in ((3, 3), (img.size[0] - 3, img.size[1] - 3)):
        r, g, b = img.getpixel((x, y))
        assert r > 200 and g > 200 and b < 60, "yellow, the lower right"
