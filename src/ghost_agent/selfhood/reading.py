"""How the owner's message READS, asked of the main model in one short call (§5CC, 2027-01-01).

Replaces the three classifiers of the sentiment-service (tone, emotions, intent): on 108 of the owner's messages the
intent was right 106 times against 51, every thanks was seen (24 of 35 before), and the call takes about
0.3 s on a model that is loaded anyway. Pure: the prompt, and the answer's line turned into the shape the mood, the
reply's pitch and the day records read. No network, no file.

The model gets the message ALONE. With the previous reply beside it, it took a request sent again for a complaint (10
false corrections in 531 messages); whether the last reply was wrong is the correction judge's question
(``distill.user_correction``), which does read the reply."""
from __future__ import annotations

from typing import Dict, Optional

#: a long message: its start and its end (people put the ask at the end)
MAX_CHARS, TAIL_CHARS = 1500, 500
MAX_TOKENS = 60

INTENTS = ("instruction", "question", "advice", "greeting", "chat", "thanks", "correcting", "banter", "confiding",
           "venting")
FEELINGS = ("none", "happy", "amused", "grateful", "proud", "sad", "worried", "tired", "frustrated", "angry",
            "confused")
TOWARD = ("pleased", "displeased", "none")
#: the line's fields, in the order the prompt asks for them, and the words each may hold
FIELDS = {"intent": INTENTS, "badnews": ("yes", "no"), "urgent": ("yes", "no"),
          "toward": TOWARD, "feeling": FEELINGS}

PROMPT = """You read ONE message a person sent to their personal AI assistant and describe it. Answer with one line in exactly this form, nothing else:
intent=<word> badnews=<yes|no> urgent=<yes|no> toward=<word> feeling=<word>

intent: instruction | question | advice | greeting | chat | thanks | correcting | banter | confiding | venting. chat = telling something or answering in conversation; greeting = only a hello or a how-are-you: with a question or a task in the same message, it is the question or the task; how's the weather is a question; advice = asks for an opinion or recommendation.
badnews: yes when the person tells something bad or painful in their own life or work (illness, loss, failure, something broken, a bad night).
urgent: yes only when the person presses for speed: they need it now. "Right now" in a question about the present is no.
toward: pleased = any thanks, praise or compliment to the assistant or its work, even one short word of thanks; displeased = annoyed with, insulting, sarcastic about, or unhappy with the assistant or its work; none = everything else.
feeling: none | happy | amused | grateful | proud | sad | worried | tired | frustrated | angry | confused

Judge the person's own attitude, not the topic: a crude or violent request is not a feeling, and a task about errors or failures is not a complaint. Messages may come from speech recognition and contain misheard words. Each field is decided on its own.

Examples:
"cheers, that did it" -> intent=thanks badnews=no urgent=no toward=pleased feeling=grateful
"that is the wrong city, I said Lyon" -> intent=correcting badnews=no urgent=no toward=displeased feeling=frustrated
"sorry, I meant Tuesday" -> intent=chat badnews=no urgent=no toward=none feeling=none
"my flight got cancelled and I lost the deposit" -> intent=confiding badnews=yes urgent=no toward=none feeling=sad
"list the files in this folder" -> intent=instruction badnews=no urgent=no toward=none feeling=none"""

#: a feeling as the emotion the mood and the day records know; "frustration" is the owner's own trouble — never one of
#: ``mood.SENTIMENT_COLD`` (annoyed WITH the assistant), which only ``toward=displeased`` gives
_EMOTION = {"happy": "joy", "amused": "amusement", "grateful": "gratitude", "proud": "pride", "sad": "sadness",
            "worried": "nervousness", "frustrated": "frustration", "angry": "frustration", "confused": "confusion"}
_UPBEAT = frozenset(("happy", "amused", "grateful", "proud"))
_UNHAPPY = frozenset(("sad", "worried", "frustrated", "angry"))


def messages(text: str) -> list:
    """The chat messages of the call."""
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS - TAIL_CHARS] + " … " + text[-TAIL_CHARS:]
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": "MESSAGE:\n" + text}]


def _nothing(field: str) -> str:
    """The word a field holds when there is nothing to say."""
    return "none" if "none" in FIELDS[field] else "no"


def parse(line) -> Optional[Dict[str, str]]:
    """The model's line as {field: word}; None without a known ``intent``, or when a field is said twice and differs.
    Another field that is left out, or holds a word of the model's own choice ("surprised"), is its "no" / "none"."""
    got: Dict[str, str] = {}
    for part in (line if isinstance(line, str) else "").lower().replace("`", " ").split():
        k, eq, v = part.partition("=")
        v = v.strip(",.;")
        if not eq or k not in FIELDS:
            continue
        if v not in FIELDS[k]:
            if k == "intent":
                return None
            v = _nothing(k)
        if got.get(k, v) != v:
            return None
        got[k] = v
    if "intent" not in got:
        return None
    return {k: got.get(k) or _nothing(k) for k in FIELDS}


def as_answer(got: Dict[str, str]) -> Dict[str, object]:
    """The line in the shape its readers know: ``label`` / ``score`` (the tone), ``emotions``, ``intent``, ``urgent``.
    The model names words, it gives no probabilities: what it named is 1.0."""
    toward, feeling = got["toward"], got["feeling"]
    bad = got["badnews"] == "yes"
    emotions: Dict[str, float] = {}
    if feeling in _EMOTION:
        emotions[_EMOTION[feeling]] = 1.0
    if toward == "pleased" and not emotions.keys() & {"gratitude", "joy", "amusement", "pride"}:
        emotions["admiration"] = 1.0
    if toward == "displeased":
        emotions.pop("frustration", None)
        emotions["anger" if feeling == "angry" else "annoyance"] = 1.0
    if toward == "pleased" and bad:          # warm words beside the owner's own trouble are thanks
        emotions.pop("admiration", None)
        emotions["gratitude"] = 1.0
    if bad and not emotions.keys() & {"sadness", "nervousness", "frustration"}:
        emotions["sadness"] = 1.0
    if toward == "displeased" or bad:
        label = "negative"
    elif toward == "pleased" or feeling in _UPBEAT:
        label = "positive"
    else:
        label = "negative" if feeling in _UNHAPPY else "neutral"
    intent = {"reply" if got["intent"] == "chat" else got["intent"]: 1.0}
    return {"label": label, "score": 1.0, "emotions": emotions or {"neutral": 1.0},
            "intent": intent, "urgent": 1.0 if got["urgent"] == "yes" else 0.0}
