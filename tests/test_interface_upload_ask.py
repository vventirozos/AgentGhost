"""Ask-about-this-file on upload (2026-09-05, operator):

    "when i click upload and i take a picture, the picture gets uploaded
     but in order to ask something about the picture i have to type the
     filename (image.jpg) — can we have a window that will include a
     request? like 'what do you see', or 'what kind of car is that'?"

Choosing a file now opens a sheet (preview for images, the stored name, a
question box). "Upload & ask" uploads, then sends question + stored
filename as ONE chat message through the ordinary send path; "Upload
only" keeps the old behaviour. iOS names every camera capture image.jpg,
so generic capture names get a timestamp (a second photo no longer
overwrites the first).

Pure helpers are EXECUTED under node; the sheet's geometry is RENDERED in
WebKit at phone width with the real markup + CSS; the wiring is text.
"""

import re
from pathlib import Path

import pytest

from tests.helpers import eval_js, extract_js_function, strip_js_comments

_STATIC = Path(__file__).resolve().parent.parent / "interface" / "static"


def _raw(name):
    return (_STATIC / name).read_text(encoding="utf-8")


def _js(name):
    return strip_js_comments(_raw(name))


class TestHelpers:

    @pytest.fixture(scope="class")
    def app_js(self):
        return _js("dash/shared.js")

    def test_compose_puts_the_question_first_and_names_the_stored_file(self, app_js):
        fn = extract_js_function(app_js, "composeUploadRequest")
        out = eval_js(fn, "composeUploadRequest('  What kind of car is that?  ', 'photo-20260905-094012.jpg')")
        assert out == "What kind of car is that?\n\n(File just uploaded to the sandbox: photo-20260905-094012.jpg)"
        assert out.index("What kind of car") < out.index("photo-20260905")

    def test_an_empty_question_composes_nothing(self, app_js):
        fn = extract_js_function(app_js, "composeUploadRequest")
        for q in ("''", "'   '", "null", "undefined"):
            assert eval_js(fn, f"composeUploadRequest({q}, 'a.jpg')") == "", q

    def test_generic_camera_names_get_a_timestamp_others_keep_theirs(self, app_js):
        src = ("const _GENERIC_CAPTURE_NAMES = " + re.search(r"const _GENERIC_CAPTURE_NAMES = (/.*?/i);", app_js).group(1) + ";\n"
               + extract_js_function(app_js, "uploadNameFor"))
        clock = "new Date(2026, 8, 5, 9, 40, 12)"
        cases = {
            "image.jpg": "photo-20260905-094012.jpg",
            "IMAGE.JPEG": "photo-20260905-094012.jpeg",
            "image.png": "photo-20260905-094012.png",
            # A Photos-library pick (IMG_0042) is already unique: kept.
            "IMG_0042.HEIC": "IMG_0042.HEIC",
            "IMG42.heic": "IMG42.heic",
            "capture7.JPG": "photo-20260905-094012.jpg",
            "photo.webp": "photo-20260905-094012.webp",
            "holiday-car.jpg": "holiday-car.jpg",
            "report.pdf": "report.pdf",
            "image.txt": "image.txt",
            "my image.jpg": "my image.jpg",
        }
        for name, want in cases.items():
            got = eval_js(src, f"uploadNameFor({{name: {name!r}}}, {clock})")
            assert got == want, f"{name} -> {got!r}, want {want!r}"
        assert eval_js(src, "uploadNameFor({}, " + clock + ")") == "upload"


