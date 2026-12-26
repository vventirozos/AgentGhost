"""What the texts say about the image node (§4ZS).

The image tool's description, the system prompt and the tool's own results name the node's
model, how long a picture takes and that it can make a transparent background. Those were
written for the node of 2026-09 (Qwen-Image-2.1, about 4 and 6 minutes, real transparency)
and became false when the pool moved to a faster model without transparency (2026-12-23).

The source texts keep the 2026-09 wording. `node_words` rewrites exactly those phrases for
the node the launcher describes:

  GHOST_IMAGE_NODE_MODEL        the model's name               (default Qwen-Image-2.1)
  GHOST_IMAGE_GENERATE_SECONDS  a new picture, in seconds      (default 245)
  GHOST_IMAGE_EDIT_SECONDS      an edit / a render from photos (default 375)
  GHOST_IMAGE_TRANSPARENT       0 = the model has no transparent background (default 1)

With nothing set every text is returned as it is written.

One more setting says what the node ACCEPTS, not what the texts say (§4ZU):

  GHOST_IMAGE_NODE_REFERENCES   how many reference pictures one request may carry (default 1)

With 2 or 3 the image tool sends the photos of several subjects as separate references
instead of one joined strip (`references`), and an edit of one picture from another the same
way (§5AH): the prompt then names them "image 1" and "image 2", not left and right.
"""
import os
import re

DEFAULT_MODEL = "Qwen-Image-2.1"
DEFAULT_SECONDS = {"generate": 245.0, "edit": 375.0}
_ENV = {"generate": "GHOST_IMAGE_GENERATE_SECONDS", "edit": "GHOST_IMAGE_EDIT_SECONDS"}

#: the two sentences that promise transparency -> what is true on a node without it
_OPAQUE = (
    ("set `transparent` to true — the result is a PNG whose background is really transparent; describe only the subject",
     "set `transparent` to true and describe only the subject — this node's model cannot make a transparent "
     "background: the picture comes back opaque and the result says so, so tell the user and do not render "
     "again for it"),
    ("true = a PNG with a REALLY transparent background (alpha channel) around the subject",
     "true = asks for the subject alone (this node's model has no real transparency: the PNG comes back "
     "opaque and the result says so)"),
    # the old model had a transparency recipe the node added to the prompt; this one has none
    (" Describe the subject only; the tool adds the model's own transparency wording.", " Describe the subject only."),
    ("; NOTE: the node returned an OPAQUE image although a transparent background was asked for — tell the user",
     "; NOTE: the image is OPAQUE — this node's model cannot make a transparent background, and another render "
     "will not either. Tell the user"),
)


#: §5AH: how a prompt names the pictures of a `keep_first` edit -> on a node that takes them
#: as separate references (there is no left or right picture there)
_SEPARATE = (
    ('in the prompt call them "the left picture" and "the right picture"',
     'in the prompt call them "image 1" (the picture being changed) and "image 2" (a third one is "image 3")'),
    # nothing is cut out of a strip there, so the result is not smaller
    (" The result is normally that picture alone, at a smaller size than a normal render (the tool says if it "
     "could not cut it).", " The result is that picture alone."),
    ("it edits the whole picture instead (smaller) and says so", "it edits the whole picture instead and says so"),
)


def model_name() -> str:
    return (os.environ.get("GHOST_IMAGE_NODE_MODEL") or "").strip()[:60] or DEFAULT_MODEL


def seconds(kind: str) -> float:
    """A first estimate of one render of `kind` ('generate' or 'edit'), before any was timed."""
    try:
        v = float(os.environ.get(_ENV[kind], ""))
    except (TypeError, ValueError):
        return DEFAULT_SECONDS[kind]
    return v if 5.0 <= v <= 3600.0 else DEFAULT_SECONDS[kind]


def transparent() -> bool:
    return (os.environ.get("GHOST_IMAGE_TRANSPARENT") or "1").strip().lower() not in ("0", "false", "no", "off")


def references() -> int:
    """How many reference pictures the node takes in one request: 1 (the default) to 3."""
    try:
        v = int((os.environ.get("GHOST_IMAGE_NODE_REFERENCES") or "1").strip())
    except (TypeError, ValueError):
        return 1
    return max(1, min(3, v))


def about(secs: float) -> str:
    """'about 6 minutes', 'about a minute and a half', 'under a minute' — no false precision."""
    if secs < 50:
        return "under a minute"
    if secs < 76:
        return "about a minute"
    if secs < 106:
        return "about a minute and a half"
    return f"about {max(2, int(secs / 60 + 0.5))} minutes"          # half a minute rounds up, never to even


def node_words(text: str) -> str:
    """`text` with the 2026-09 node's phrases replaced by this node's. Unchanged with nothing set."""
    if not isinstance(text, str) or not text:
        return text
    gen, edit = seconds("generate"), seconds("edit")
    if (gen, edit) != (DEFAULT_SECONDS["generate"], DEFAULT_SECONDS["edit"]):
        g, e = about(gen), about(edit)
        _most = about(3.2 * edit)
        table = {
            "about 13 with the second render": f"{about(2 * edit + 30)} with the second render",
            "up to ~20 when the layout check re-renders":
                (f"up to {_most.removeprefix('about ')}" if _most.startswith("about ") else _most)
                + " when the layout check re-renders",
            "(about 6 with ": f"({e} with ",
            "about 4 MINUTES": g, "about 6 MINUTES": e,          # no capitals: "under A MINUTE" stressed the article
            "the image node for minutes": f"the image node for {e}",
            "about 4 minutes": g, "about 6 minutes": e,
            "~4 min": g, "~6 min": e,
        }
        # ONE pass: a phrase just written ("about 4 minutes with the second render") is not read again
        text = re.sub("|".join(re.escape(k) for k in table), lambda m: table[m.group(0)], text)
    if model_name() != DEFAULT_MODEL:
        text = text.replace(DEFAULT_MODEL, model_name())
    if not transparent():
        for old, new in _OPAQUE:
            text = text.replace(old, new)
    if references() > 1:
        for old, new in _SEPARATE:
            text = text.replace(old, new)
    return text
