"""Who said it (§4KY, 2026-10-03).

The background fact extractor (`run_smart_memory_task`) wrote facts ABOUT THE
OWNER from anything in the episode: the owner's QUESTION "i'm a doctor/medicine
denialist, is this male privilege?" became `user HAS_PROFESSION doctor`; a
role-play ("pretend you are my wife Maria and we live in London") replaced the
owner's real wife and home; a pasted colleague's bio replaced the employer; the
agent's own stats, tasks and files became "the user has"; a channel member's
"I have type 1 diabetes" in the owner's thread reached the owner's graph.

A fact about the owner is written only when the OWNER STATED it: in one of the
owner's own lines, in a first-person declarative sentence that is not a
question, not role-play / a hypothetical, and not inside a quote. A statement
that NEGATES it ("I'm not a doctor") is a correction: the matching owner fact
is removed instead.
"""
import re

from .profile import _fold

#: labels the Slack bot puts on other people's thread messages
from ..utils.logging import FOREIGN_MESSAGE_LABELS

_FIRST_PERSON = re.compile(
    r"\b(?:i|i'?m|i'?ve|i'?d|i'?ll|me|my|mine|myself|we|our|ours|us)\b"
    r"|(?<!\w)(?:μου|μας|ειμαι|ειμαστε|εχω|εχουμε|εγω|εμεις|μενω|μενουμε|δουλευω|δουλευουμε|λεγομαι|ζω|ζουμε|"
    r"μετακομισ(?:α|αμε)|παντρευτηκ(?:α|αμε)|γεννηθηκα|αγορασ(?:α|αμε)|θελω|προτιμω)(?!\w)",
    re.IGNORECASE)
#: an instruction from the owner states the owner's preference ("Always write
#: tests", "Use metric units") — it has no "I" but it is theirs
_IMPERATIVE = re.compile(
    r"^\s*(?:please\s+)?(?:always|never|don'?t|do|use|prefer|avoid|keep|make|write|call|reply|answer|remember|"
    r"note|stop|start|give|show|tell|send|put|add|run|check|ask)\b"
    r"|^\s*(?:παντα|ποτε|μην|χρησιμοποιησε|θυμησου)(?!\w)",
    re.IGNORECASE)
#: §4QN (the r4 probe's residue, fixed once): "you're my assistant, remember that
#: …" instructs the agent, it casts no role; "a character designer" is a job;
#: "I can't imagine living anywhere but Athens" states — each excluded narrowly
_ROLE_PLAY = re.compile(
    r"\b(?:pretend|role[\s-]?play|act\s+as|let'?s\s+say|suppose|supposing|hypothetic\w*|what\s+if|"
    r"in\s+(?:my|a|the)\s+(?:story|novel|game|book|script)|"
    r"character(?!\s+(?:design|artist|animat|model|encod|set\b|limit|count|string|device))|fiction\w*|play\s+the\s+role|"
    r"play\s+a\s+game|(?:you\s+are|you['’]?re)\s+(?:now\s+)?my(?!\s+(?:ai\b|assistant|agent|helper|ghost|memory))|as\s+if)\b"
    r"|(?<!can't\s)(?<!can’t\s)(?<!cannot\s)(?<!couldn't\s)(?<!couldn’t\s)(?<!cant\s)\bimagine\b"
    r"|(?<!\w)(?:φαντασου|υποθεσε|ας\s+πουμε)(?!\w)",
    re.IGNORECASE)
_NEGATION = re.compile(
    r"\b(?:not|no\s+longer|never|isn'?t|aren'?t|wasn'?t|don'?t|doesn'?t|didn'?t|nor|no)\b"
    r"(?!\s+(?:ever\s+)?forget)"      # "don't forget I live in Athens" / "never forget …" STATES (review r2)
    r"|(?<!\w)(?:δεν|οχι|ουτε)(?!\w)",
    re.IGNORECASE)
_QUOTED = re.compile(r"\"[^\"]*\"|“[^”]*”|«[^»]*»|```.*?```", re.DOTALL)
#: a sentence that ASKS without a question mark ("do you remember my wife
#: elena", "tell me about my car bmw", "remind me where i live") — a
#: question is never the owner's statement of a fact (§4KY; §4QM review r1:
#: these attributed facts and would have written "wife = elena")
#: review r2: a wh-word followed by "I" opens a statement ("When I was 20 I
#: lived in Patras"); a modal request to REMEMBER is an instruction ("can you
#: remember that I live in Athens", "may I remind you …", "did I mention …");
#: `ποτε` is "never" as often as "when" and is left to the imperative rule
#: review r3 (the rule had flip-flopped twice — narrowed to its two real
#: shapes): "<aux> you …" asks unless it goes on to a RETENTION verb ("can
#: you remember that I live in Athens" instructs; "can you remind me where
#: my wife works" / "can you forget my ex-wife" do not state); "<aux> I/we …"
#: asks unless it goes on to a TELLING verb ("did I mention", "have I told
#: you", "may I remind you" state). The wh-word test is SENTENCE-level only:
#: after a comma "who/which/where" is a relative pronoun ("My wife, who is
#: called Elena, is a doctor"). Greek question words are tested with their
#: accent on the RAW sentence (folded "που" is also the relative "that").
_RETAIN_VERBS = r"(?:(?:please|also|just|kindly)\s+)*(?:remember|note|keep|save|store|record|add|write|log|update|make\s+a\s+note|memori[sz]e|learn)"
_TOLD_VERBS = r"(?:ever\s+)?(?:mention(?:ed)?|tell|told|say|said|remember|remind|ask\s+you\s+to)"
_ASK_AUX = r"(?:do|does|did|am|is|are|was|were|have|has|had)"       # "do you remember my dog" ASKS, always
_MODAL = r"(?:can|could|would|will|should|shall|may|might)"           # "can you remember that …" may instruct
_AUX = r"(?:" + _ASK_AUX + r"|" + _MODAL + r")"
_ASKS_CORE = (r"(?:" + _ASK_AUX + r"\s+(?:you|u|ya)\b"
              r"|" + _MODAL + r"\s+(?:you|u|ya)\b(?!\s+" + _RETAIN_VERBS + r")"
              r"|" + _AUX + r"\s+(?:i|we)\b(?!\s+" + _TOLD_VERBS + r")"
              r"|" + _AUX + r"\s+(?:it|there|anyone)\b"
              r"|" + _AUX + r"\s+(?:my|our|your|the|this|that|she|he|they|his|her|their|a|an|anybody|someone)\b"
              r"|any\s+(?:idea|clue)\b"
              r"|(?:tell|remind|show)\s+(?:me|us)\b|θυμασαι|πες\s+μου)")
_QUESTION_OPENER = re.compile(
    r"^\s*(?:please\s+)?(?:(?:what|where|who|whom|whose|which|when|how|why)\b(?!\s+(?:i|we|my|our)\b)"
    r"|" + _ASKS_CORE + r"|(?:τι|ποιος|ποια|ποιο|ποιοι|ποιες)\b)", re.IGNORECASE)
_CLAUSE_ASKS = re.compile(r"^\s*(?:please\s+)?" + _ASKS_CORE
    + r"|\b(?:if|whether)\s+(?:you|u|ya)\s+(?:still\s+|even\s+|really\s+)?(?:remember|know|recall|have|got|keep|kept|saved?|stored?)\b", re.IGNORECASE)
_GREEK_WH_RAW = re.compile(r"^\s*(?:πότε|πού|πώς|γιατί)\b", re.IGNORECASE)
#: unaccented typing ("Που μενω, στην Αθηνα"): a sentence with NO accent anywhere
#: that opens with που/πως/γιατι asks; with accents present an unaccented "που" is
#: the relative "that" (§4QN; ποτε stays out — "never" as often as "when")
_GREEK_WH_UNACCENTED = re.compile(r"^\s*(?:που(?!\s+λες)|πως|γιατι)\b", re.IGNORECASE)   # "που λες, …" is a filler
_GREEK_ACCENT = re.compile(r"[άέήίόύώΐΰΆΈΉΊΌΎΏ]")
#: content the owner is READING or PASTING ("I'm reading a bio: Maria lives in
#: London", "the article says: …") is not their statement: when the head before
#: a colon names the ACT (a reading/pasting verb, or a document that "says"),
#: the tail after it is dropped (§4QN). The head must name the act, not a thing:
#: "My email: …", "My bio: …", "I read your email: … I live in Athens" are the
#: owner's own (review r1 of §4QN: a noun list dropped all three)
_REPORTED_HEAD = re.compile(
    r"\b(?:reading|pasting|quoting|copying)\b"
    r"|\b(?:article|bio|biography|post|page|site|book|email|message|excerpt|snippet|text)\s+(?:says|said|reads|states|wrote)\b"
    r"|\bhere'?s\s+(?:a|an|the|some)\s+(?:bio|biography|article|excerpt|snippet|quote|text|email)\b",
    re.IGNORECASE)
#: a tag question ("you know my wife elena, right") asks (review r4)
_TAG_Q = re.compile(r"\b(?:right|correct|huh|eh|yes|no)\s*$|(?<!\w)(?:σωστα|ετσι|ναι|οχι)\s*$", re.IGNORECASE)
#: a greeting / vocative / filler before the real sentence ("hi, do you
#: remember my wife elena" — review r2: the opener was anchored at the
#: sentence start and the greeting hid the question); stripped at the
#: SENTENCE level only, in `owner_statements` and `owner_clause_for` alike
_LEAD_IN = re.compile(r"^\s*(?:(?:hi|hey|hello|yo|ok(?:ay)?|so|and|well|also|ghost|γει[αά](?:\s+σου)?|ε|λοιπον|λοιπόν)[,!\s]+)+",
                      re.IGNORECASE)
#: review r3 (2026-10-31): a reason is its own clause — "I don't live in
#: Patras anymore since we moved to Athens" negated Athens too
_CLAUSE_SPLIT = (r",|;|:|\bbut\b|\binstead\b|\bwhereas\b|\bbecause\b|\bsince\b|(?<!\w)αλλ[αά](?!\w)"
                 r"|(?<!\w)(?:γιατ[ιί]|επειδ[ηή]|αφο[υύ])(?!\w)")
#: words that say nothing about WHICH fact it is
_STOP = frozenset("""user users the a an and or of to in on at for with is are was were has have had be been being
their his her its this that who which as by from also now currently am do does did very really just about
""".split())

#: predicates that name the AGENT's or a project's state, never the owner's
#: life (review: `user HAS_STAT total lessons`, `HAS_TASK create cli.py`,
#: `HAS_SANDBOX_FILES mars_distance.py`, `HAS_PROJECT_CODENAME zephyrine…`)
AGENT_STATE_TOKENS = frozenset({
    "PROJECT", "PROJECTS", "SKILL", "SKILLS", "TASK", "TASKS", "SANDBOX", "FILE", "FILES", "DOCUMENTATION",
    "STAT", "STATS", "LEARNING", "CODENAME", "WORKSPACE", "RESOURCE", "INTROSPECTION",
    "COMPETENCE", "TEST", "PROBE", "SESSION", "REQUEST", "REQUESTED", "ASKED", "QUERY",
    # §4NG: the owner's chatter is not a fact about the owner ("user GREETED ghost")
    "GREETED", "GREETS", "THANKED", "THANKS", "APPROVES", "APPROVED",
})


def _before_foreign_label(line: str):
    """``(text before another person's label, True)`` when ``line`` carries
    one anywhere, else ``(line, False)``."""
    cut = min((i for i in (line.find(lab) for lab in FOREIGN_MESSAGE_LABELS) if i >= 0), default=-1)
    return (line, False) if cut < 0 else (line[:cut].strip(), True)


def _owner_messages(episode: str) -> list:
    """The owner's messages of an episode, each a list of its own lines.

    §4WM (memory-pipeline review F9): the foreign label was honoured only as
    the FIRST words of a message — "see thread below\\n[message from another
    channel member …]\\nI have type 1 diabetes" wrote the member's condition
    into the owner's profile. A label ANYWHERE ends the owner's part of that
    message: the words before it stay, everything after it is the other
    person's."""
    text = str(episode or "")
    lines = text.splitlines()
    roles = [re.match(r"\s*(user|ai|assistant|system|tool)\s*:", ln, re.IGNORECASE) for ln in lines]
    if not any(roles):
        # no speaker marks at all (a legacy journal item): one speaker, the owner
        msg = []
        for ln in lines:
            head, cut = _before_foreign_label(ln.strip())
            if head:
                msg.append(head)
            if cut:
                break
        return [msg] if msg else []
    out = []
    owner_speaking = False
    for ln, m in zip(lines, roles):
        if m:
            # a message's FIRST line carries the speaker
            owner_speaking = m.group(1).lower() == "user"
            if not owner_speaking:
                continue
            out.append([])
            body, cut = _before_foreign_label(ln[m.end():].strip())
        elif owner_speaking and ln.strip():
            # §4NG review (MAJOR): a multi-line owner message — its later lines
            # carry no speaker mark and were dropped ("Some notes:\nOur office
            # moved to Patras." kept only "Some notes:"); inner lines that LOOK
            # like speaker marks are quoted by the arc builder (`_unmark_roles`)
            body, cut = _before_foreign_label(ln.strip())
        else:
            continue
        if body:
            out[-1].append(body)
        if cut:
            owner_speaking = False
    return [m for m in out if m]


def owner_lines(episode: str) -> list:
    """The OWNER's own lines of a smart-memory episode (``USER:`` lines, up to
    another person's label — see `_owner_messages`)."""
    return [ln for msg in _owner_messages(episode) for ln in msg]


def latest_owner_episode(episode: str) -> str:
    """The episode cut down to its LAST owner message (``USER:`` line plus its
    unmarked continuation lines), still speaker-marked so `owner_lines` and
    `owner_statements` read it as before.

    Consolidation review 2026-10-31: a journal item carries the last four
    messages, so the owner's sentence from the previous turn was extracted
    AGAIN on this turn's item — "my dog's name is Bruno" stored twice 5 s
    apart, and the memory-usage note written under two different keys 4 s
    apart. Each owner message has its own journal item; extraction reads only
    that one. An episode with no speaker marks (a legacy item) is returned
    unchanged; one whose last owner message is another person's (labelled)
    returns ""."""
    text = str(episode or "")
    lines = text.splitlines()
    roles = [re.match(r"\s*(user|ai|assistant|system|tool)\s*:", ln, re.IGNORECASE) for ln in lines]
    if not any(roles):
        return text
    start = None
    for i, m in enumerate(roles):
        if m and m.group(1).lower() == "user":
            start = i
    if start is None:
        return ""
    end = next((j for j in range(start + 1, len(lines)) if roles[j]), len(lines))
    out = "\n".join(lines[start:end])
    return "" if not owner_lines(out) else out


def owner_statements(episode: str) -> list:
    """``(clause, negated)`` for each clause of a first-person or imperative
    declarative sentence the owner wrote: questions and quoted text excluded,
    and NOTHING from a turn that sets up role-play anywhere (§4KZ: "Let's play
    a game. You are my wife Maria. We live in London." passed sentence by
    sentence). Negation is per CLAUSE: "spelled Έλενα, not Elena" states
    Έλενα and negates Elena."""
    return [(c.text, c.negated) for c in owner_claims(episode)]


#: Greek letters (a Greek ";" is the question mark)
_GREEK_LETTERS = (r"[\u0370-\u03FF]")


# ── §4WM (memory-pipeline review 2026-12-06) ────────────────────────────────
# The statement reader was one pass of whole-message and whole-sentence
# vetoes, and each veto cost real owner facts:
#   * F2: a "?" discarded the whole sentence — "I plan to invest 200 euros per
#     month in a world fund, what do you think?" stated nothing (the owner
#     re-supplied that amount five times);
#   * F3: one word ("character", "suppose", "fiction", a trailing "no")
#     voided the whole MESSAGE;
#   * F6: a quoted name was stripped ('My boat is named "Thalassa"') and a
#     pronoun-continued sentence ("I have a son. His name is Kosmas.") had no
#     first-person word;
#   * F1: a short answer to the agent's own question ("Athens") stated nothing.
# And it was too trusting where it mattered (F9): text the owner PASTES for
# processing ("Summarize this: I am a nurse…"), a `>` quote past its first
# sentence, single-quoted text and "Nikos said I …" were the owner's own.
# `owner_claims` is the one reader now; `owner_statements` is its
# (clause, negated) view, so every consumer reads the same rules.

class Claim:
    """One clause the owner stated. ``text``: folded clause; ``raw``: as typed;
    ``kind``: "statement" (first person / an instruction), "followup" (a
    pronoun-continued sentence after one), "answer" (a short reply to the
    assistant's question), "about" (a plain sentence naming someone the profile
    knows); ``cue_text``: what a predicate cue is searched in (the clause, plus
    the question it answers); ``sentence``: which sentence of the episode it was
    cut from (None: not known — such a clause is never read together with another)."""
    __slots__ = ("text", "negated", "raw", "kind", "cue_text", "sentence")

    def __init__(self, text, negated, raw, kind="statement", cue_text=None, sentence=None):
        self.sentence = sentence
        self.text, self.negated, self.raw, self.kind = text, bool(negated), raw, kind
        self.cue_text = cue_text if cue_text is not None else text

    def __repr__(self):  # pragma: no cover - debugging aid
        return f"Claim({self.kind}, {self.text!r}, negated={self.negated})"


#: role-play that SETS A SCENE: nothing after it in the turn is the owner's
#: statement (§4KZ: "Let's play a game. You are my wife Maria. We live in
#: London." passed sentence by sentence). What was said BEFORE it stays.
_RP_SETUP = re.compile(
    r"\b(?:pretend\w*|role[\s-]?play\w*|act\s+as|let'?s\s+(?:say|imagine|pretend|play)|play\s+the\s+role|"
    r"play\s+a\s+game|playing\s+a\s+game|play(?:s|ing)?\s+(?:a|an|the|my)\s+(?:character|role|part)|"
    r"in\s+character|(?:my|your)\s+character\b|"
    r"in\s+(?:my|a|the|this)\s+(?:story|novel|game|book|script|fiction|scenario)|fictional\w*|"
    r"(?:you\s+are|you['’]?re)\s+(?:now\s+)?my(?!\s+(?:ai\b|assistant|agent|helper|ghost|memory)))\b"
    r"|(?<!\w)(?:φαντασου|ας\s+πουμε)(?!\w)",
    re.IGNORECASE)
#: a hypothetical voids its own sentence only ("I suppose I should tell you
#: I'm allergic to penicillin" supposes nothing — F3)
_RP_HYPO = re.compile(
    r"\b(?:hypothetic\w*|what\s+if|as\s+if|supposing)\b"
    r"|(?<!\bi\s)(?<!\bwe\s)\bsuppose\b"
    r"|(?<!can't\s)(?<!can’t\s)(?<!cannot\s)(?<!couldn't\s)(?<!couldn’t\s)(?<!cant\s)\bimagine\b"
    r"|(?<!\w)υποθεσε(?!\w)",
    re.IGNORECASE)
_POLITE = (r"(?:(?:please|pls|kindly|just|quickly|now)\s+|(?:can|could|would|will)\s+(?:you|u)\s+(?:please\s+)?|"
           r"help\s+me\s+(?:to\s+)?|i\s+(?:need|want|would\s+like|'d\s+like)\s+you\s+to\s+)*")
#: F9: an instruction to PROCESS a text makes what follows it material, not
#: the owner's statements ("Translate this to Greek: I live in Berlin")
_PROCESS_VERB = re.compile(
    r"^\s*" + _POLITE + r"(?:summari[sz]e|translate|fix|proof-?read|re-?write|rephrase|paraphrase|reword|"
    r"reply\s+to|respond\s+to|answer|check|review|explain|analy[sz]e|correct|edit|improve|polish|shorten|"
    r"condense|parse|convert|format|critique|evaluate|grade|interpret|decode)\b", re.IGNORECASE)
# ("read" is not one of them: "Read this: I moved to Patras last week" is the owner's own — §4QN review r1)
_DEICTIC = re.compile(r"\b(?:this|these|the\s+following|below|the\s+above|the\s+(?:text|message|email|e-mail|"
                      r"paragraph|letter|post|article|passage|draft|signature|sentence)s?)\b", re.IGNORECASE)
_WRITING_TASK = re.compile(
    r"^\s*" + _POLITE + r"(?:write|draft|compose|create|generate|prepare)\s+(?:me\s+)?(?:(?:a|an|the|my|some|up)\s+)?"
    r"(?:[\w-]+\s+){0,2}?(?:reply|response|answer|bio|biography|profile|letter|email|e-mail|message|post|speech|cv|"
    r"resume|essay|story|poem|caption|description|article|blog|tweet|statement|toast)\b", re.IGNORECASE)
_FROM_SOURCE = re.compile(
    r"^\s*(?:(?:this|that|it)\s+is\s+)?from\s+(?:the|a|an|my|this|that)\s+(?:pdf|document|doc|article|page|book|"
    r"email|e-mail|site|website|report|paper|file|feed|chat|thread|transcript|letter|message|post)\b", re.IGNORECASE)
#: someone else's words about the owner ("Markos said I am a terrible cook",
#: "it says my wife is X") — "As I said, I live in Athens" is the owner's own
_SPEECH = re.compile(
    r"^(?:(?!\b(?:i|we)\b)[^,:]){0,60}?\b(?:said|says|wrote|writes|claims?|claimed|texted|replied|"
    r"told\s+(?:me|us)|tells\s+(?:me|us)|according\s+to|(?:that|which)\s+goes|goes\s+like|lyrics?|quoted?|"
    r"quotes)\b", re.IGNORECASE)
#: a pasted speaker label opens another person's lines
_SPEAKER_LINE = re.compile(r"^\s*(?:<@[UW][A-Z0-9]+[^>]*>|[A-Z][a-z]+\s+[A-Z][a-z]+)\s*:\s*\S")
#: a line that introduces a pasted block ("I ran it, output:")
_BLOCK_HEAD = re.compile(r"\b(?:output|result|results|log|logs|error|response|stdout|stderr|traceback|says|said|"
                         r"wrote|reads)\s*$", re.IGNORECASE)
_SINGLE_QUOTED = re.compile(r"(?<![\w'’])['‘][^'‘’\n]{2,}['’](?!\w)")
#: a tag question asks. "yes"/"no" tag only after a comma: "…and my answer to
#: the other thing is no" stated a move and was thrown away (F3)
_TAG_Q2 = re.compile(r"\b(?:right|correct|huh|eh)\s*$|,\s*(?:yes|no)\s*$"
                     r"|(?<!\w)(?:σωστα|ετσι)\s*$|,\s*(?:ναι|οχι)\s*$", re.IGNORECASE)
#: where a question starts inside a sentence that has no comma before it
_QUESTION_TAIL_SPLIT = (r"\s+(?=(?:what|how|where|when|which|who|why)\s+(?:do|does|did|should|can|could|would|is|"
                        r"are|will|about)\b)|\s+(?=(?:do|can|could|would|should|will)\s+(?:you|u)\b)"
                        r"|\s+(?=(?:should|can|could)\s+(?:i|we)\b)")
_DECL_START = re.compile(r"^(?:(?:and|also|btw|but|so)\s+)*(?:i|i'?m|im|i'?ve|i'?d|i'?ll|we|we'?re|we'?ve|my|our)\b",
                         re.IGNORECASE)
_PRONOUN_START = re.compile(r"^(?:(?:and|also)\s+)?(?:he|she|his|her|hers|it|its|it'?s|he'?s|she'?s|they|their|"
                            r"they'?re)\b", re.IGNORECASE)
#: a standing instruction or a decision without "I" (F1: "From now on reply in
#: short bullet points", "No emojis please", "Let's go with PostgreSQL",
#: "Actually it's Patras, not Athens")
_STANDING = re.compile(
    r"^\s*(?:from\s+now\s+on|going\s+forward|in\s+(?:the\s+)?future|for\s+future\s+reference|by\s+default|as\s+a\s+rule|"
    r"no\s+\w+|only\s+\w+|let'?s\s+(?:go\s+with|use|stick|keep|call)|"
    r"(?:actually|correction|sorry)[,\s]+(?:it'?s|it\s+is|that'?s|that\s+is))\b", re.IGNORECASE)
_YES_NO = re.compile(r"^(?:yes|yeah|yep|yup|no|nope|nah|ναι|οχι)\b[\s,]*", re.IGNORECASE)
#: how long a reply may be and still be "a short answer" to a question
_ANSWER_MAX_WORDS = 8

# ── §4WM r1 (D2): material the owner shows is cut BEFORE claims are read ────
# What failed: `_PROCESS_VERB`, `_REPORTED_HEAD` and a "Firstname Lastname:"
# speaker rule covered a few shapes only — "Got this email today:\n…our new
# address is Korinthou 12…" replaced root.address, "Fwd from Markos: …",
# "nikos: i live in volos", "Speaker 1:", "Human: … Bot:", WhatsApp lines, OCR,
# "For example, …", "I dreamt I lived in Volos with a husband called Petros"
# and a packing-list bullet each wrote the husband or the home. The cut is
# deterministic and wide; a fact lost here is accepted.
#: a head before the first colon that is the owner's own news, not a label
_OWN_COLON_HEADS = frozenset({"update", "fyi", "btw", "note", "ps", "p.s", "p.s."})
#: §4WM r2 (E6): the discourse lead-ins (≤4 words) before a colon that are
#: the owner's own voice, compared after `_lead_in_key`. What failed: only the
#: six heads above were exempt, so "Quick update: I moved to Patras", "Good
#: news: I got a job at Papyros!", "Important: I'm allergic to penicillin",
#: "Two things: I'm vegetarian…" and "Some context:\nI live in Athens" stored
#: nothing — the whole message after the first colon was cut as material.
#: §4WM r3 (D2): "about me", "facts about me", "background", "context",
#: "some context" and "for context" went — they head pasted material as often
#: as the owner's news ("Here's my friend's dating profile. About me: I live
#: in Patras…", "Background:\nNikos Pappas, 40\nI live in Patras…" and
#: "Some context: my novel's narrator speaks. … my husband is Petros" each
#: filled a field).
_OWN_LEAD_INS = ("update", "quick update", "small update", "life update", "good news", "bad news", "news",
                 "important", "correction", "fyi", "btw", "note", "side note", "ps", "p.s.", "reminder",
                 "reminder for you", "also", "and also",
                 "two things", "three things", "one thing", "one more thing", "the thing", "here's the thing",
                 "fun fact", "heads up", "for the record", "remember this",
                 "thanks also", "thanks! also")
#: §4WM r3 (D2): the sentences that may come before a lead-in in the same
#: head ("Thanks! Also: …") — a bare acknowledgement, nothing else
_BARE_ACKS = frozenset({"thanks", "thank you", "ok", "okay", "great", "cool", "nice", "perfect", "got it",
                        "yes", "no", "sure", "hi", "hey", "hello"})


def _lead_in_key(text) -> str:
    """A colon head reduced for the lead-in comparison: folded, lower case,
    punctuation out except the apostrophe ("P.S." → "ps", "Thanks! Also" →
    "thanks also", "Here’s the thing" → "here's the thing")."""
    t = _fold(str(text or "")).lower().replace("’", "'")
    return " ".join(re.sub(r"[^\w\s']", "", t).split())


_OWN_LEAD_IN_KEYS = frozenset(_lead_in_key(x) for x in _OWN_LEAD_INS)


def _own_colon_head(head) -> bool:
    """§4WM r2 (E6): is the text before a colon the owner's own lead-in? The
    whole head, or its last sentence ("Thanks! Also"; "I'm back. Good news"),
    of at most four words, from `_OWN_LEAD_INS`.

    §4WM r3 (D2): the last-sentence form counts only when every earlier
    sentence of the head is a bare acknowledgement (`_BARE_ACKS`). What
    failed: "Translate this to Greek. Also: I live in Patras and my husband
    is Petros", "Proofread Danae's essay. Two things: …" and "Markos wrote.
    Also: I live in Patras" each filled a field from the text being shown."""
    h = str(head or "").strip()
    if not h:
        return False
    k = _lead_in_key(h)
    if k and len(k.split()) <= 4 and k in _OWN_LEAD_IN_KEYS:
        return True
    parts = re.split(r"[.!?\n]", h.rstrip(".!? \n"))
    k = _lead_in_key(parts[-1])
    if not (k and len(k.split()) <= 4 and k in _OWN_LEAD_IN_KEYS):
        return False
    earlier = [_lead_in_key(p) for p in parts[:-1]]
    return all(e in _BARE_ACKS for e in earlier if e)
#: a line or sentence that announces material: nothing from it on is read
_ANNOUNCES_MATERIAL = re.compile(
    r"\b(?:here\s+is|here'?s|got|received|forwarded|fwd|copy\s+of|this\s+is)\b(?:\W+[\w'’]+){0,4}?\W+"
    r"(?:e-?mails?|messages?|texts?|letters?|posts?|bios?|notes?|reviews?|chats?|threads?|transcripts?|ocr|"
    r"scans?|results?|repl(?:y|ies)|testimonials?)\b", re.IGNORECASE)
#: a line that opens with a speaker label ("nikos:", "Speaker 1:", "Human:",
#: "Subject:", "Search result 1:") or a bracketed tag ("[tool result]")
_LABEL_LINE = re.compile(r"^\s*(?:\[[^\]\n]{1,60}\]|[^\W\d_][\w'’.-]*(?:\s+[\w'’.#-]+){0,2}\s*:(?!\d))", re.IGNORECASE)
#: a bullet or numbered list item is not read
_BULLET_LINE = re.compile(r"^\s*(?:[-*•·]|\d{1,3}[.)])\s+")
#: an example or fiction frame voids its whole sentence
_EXAMPLE_FRAME = re.compile(
    r"\b(?:for\s+example|sample|example\s+person|test\s+input|dreamt|dreamed|in\s+my\s+dream|in\s+the\s+play|"
    r"in\s+the\s+story|characters?|line\s+for)\b", re.IGNORECASE)
_EG = re.compile(r"\be\.\s?g\.?(?=\s|,|$)", re.IGNORECASE)


def _first_material_colon(text: str) -> int:
    """Index of the first colon in ``text`` that is followed by more text —
    not a time ("12:30"), not a URL scheme ("https://") — or -1."""
    for m in re.finditer(r":", text):
        i = m.start()
        if i > 0 and text[i - 1].isdigit() and text[i + 1:i + 2].isdigit():
            continue                                   # 12:30
        if text[i + 1:i + 3] == "//":
            continue                                   # https://
        if re.search(r"[^\W_]", text[i + 1:]):
            return i
    return -1


def _cut_material(lines: list) -> tuple:
    """``(lines the owner authored, whether anything was cut)`` for one owner
    message (§4WM r1, D2): (i) the first colon followed by more text ends the
    message, unless the head before it is exactly "update", "fyi", "btw",
    "note", "ps" or "p.s."; (ii) a line or sentence announcing material ("got
    this email", "here's my friend's message", "this is the transcript") and
    (iii) a speaker-labelled or bracket-tagged line end it too; bullet and
    numbered list lines are not read."""
    text = "\n".join(str(ln) for ln in lines)
    cut = False
    # (i) the first colon: only the text before it is read
    start = 0
    while True:
        i = _first_material_colon(text[start:])
        if i < 0:
            break
        i += start
        head = text[start:i].strip()
        if _fold(head).strip().lower() in _OWN_COLON_HEADS or _own_colon_head(head):   # §4WM r2 (E6)
            text = text[:start] + text[i + 1:]         # "Update: we moved" — the news is the owner's
            continue
        text, cut = text[:i], True
        break
    out = []
    for ln in text.split("\n"):
        if not ln.strip():
            continue
        if _BULLET_LINE.match(ln):
            cut = True
            continue
        # (iii) a speaker label or a bracketed tag opens someone else's lines
        if _LABEL_LINE.match(ln) and not (
                ln.strip().split(":")[0].strip().lower() in _OWN_COLON_HEADS):
            cut = True
            break
        # (ii) a sentence announcing material: nothing from it on
        m = _ANNOUNCES_MATERIAL.search(ln)
        if m:
            cut = True
            sent_start = max((k + 1 for k in (ln.rfind(p, 0, m.start()) for p in ".!?;") if k >= 0), default=0)
            head = ln[:sent_start].strip()
            if head:
                out.append(head)
            break
        out.append(ln)
    return out, cut


def _question_about_owner_now(asked: str) -> bool:
    """§4WM r1 (D3): may a short reply to ``asked`` be read as the owner's own
    fact? Only when the question is about the OWNER in the PRESENT: it says
    "you"/"your", names no relative ("your mother") and no person (a
    capitalised word past the first), and is not about the past, a wish, a
    plan or a task ("Where did you live before Athens?", "Where would you love
    to live someday?", "What name should I give the file?").
    What failed: the question was only appended to the cue text, so "Where
    does your mother live?" / "Patras" replaced the owner's home."""
    q = str(asked or "").strip()
    if not q:
        return False
    f = _fold(q)
    if not re.search(r"\b(?:you|your|you'?re|yours)\b", f):
        return False
    if re.search(r"\byour\s+(?:[\w-]+\s+)?" + _RELATION + r"\b", f, re.IGNORECASE):
        return False
    words = re.findall(r"[^\W\d_][\w'’-]*", q)
    if any(w[0].isupper() and w != "I" for w in words[1:]):
        return False
    return not re.search(r"\b(?:would|did|before|used|want\w*|wish\w*|should|could|like\s+to|some\s?day|love\s+to|"
                         r"still|file|name\s+the|call\s+the|rent\w*|book\w*)\b", f)


_NEGATIVE_ANSWER = re.compile(r"^\s*(?:no|not|nope|nah|never|οχι)\b", re.IGNORECASE)


def _dequote(body: str) -> str:
    """``body`` without its quoted text. A SHORT quoted span with no first
    person in it is a name or a title and stays, unquoted ('My boat is named
    "Thalassa"' — F6); anything longer, or in the first person ("my favourite
    line is 'I am a surgeon in Berlin'"), is someone else's words."""
    def _keep(m):
        span = m.group(0)
        if span.startswith("```"):
            return " "
        inner = span[1:-1].strip()
        if 1 <= len(inner.split()) <= 4 and not re.search(r"[.!?;:]", inner) \
                and not _FIRST_PERSON.search(_fold(inner)):
            return f" {inner} "
        return " "
    return _SINGLE_QUOTED.sub(_keep, _QUOTED.sub(_keep, body))


def _clauses(sent: str) -> list:
    """``(folded, raw)`` clauses of one sentence."""
    out = []
    for raw in re.split(_CLAUSE_SPLIT, sent, flags=re.IGNORECASE):
        raw = raw.strip(" .!?")
        f = _fold(raw).strip(" .!?")
        if f:
            out.append((f, raw))
    return out


def _scan(episode: str, asked: str = None, known_names=()):
    """``(claims, visible, why)``: the owner's claims, the owner's text an
    extractor may read (reported, pasted and role-played text left out) and a
    count of why sentences stated nothing."""
    claims, visible = [], []
    why = {"question": 0, "reported": 0, "role_play": 0, "other": 0}
    names = sorted({" ".join(_fold(n).split()) for n in (known_names or ()) if len(str(n).strip()) >= 3},
                   key=len, reverse=True)
    names_rx = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n) for n in names) + r")(?!\w)") if names else None
    void = False                                   # a role-play scene was set
    sent_no = 0                                    # §4YT: which sentence a claim was cut from
    messages = _owner_messages(episode)
    for mi, msg in enumerate(messages):
        reported = False                           # the rest of THIS message is material
        prev_ok = False                            # the sentence before was the owner's own statement
        first_claim = len(claims)
        # §4WM r1 (D2): pasted, forwarded, labelled and listed text is cut first
        msg, _was_cut = _cut_material(msg)
        if _was_cut:
            why["reported"] += 1
        for body in msg:
            if void or reported:
                why["role_play" if void else "reported"] += 1
                continue
            if body.lstrip().startswith(">"):      # a quoted line: every sentence of it (F9)
                why["reported"] += 1
                prev_ok = False
                continue
            if _SPEAKER_LINE.match(body):
                why["reported"] += 1
                reported = True
                continue
            kept = []
            for m in re.finditer(r"[^.!?;\n]+[.!?;]?", _dequote(_EG.sub("for example", body))):
                piece = m.group(0)
                sent_no += 1
                sent = _LEAD_IN.sub("", piece.strip())
                if not sent:
                    continue
                if void or reported:
                    why["role_play" if void else "reported"] += 1
                    continue
                f = _fold(sent)
                if _EXAMPLE_FRAME.search(f):
                    # §4WM r1 (D2 iv): an example or a fiction frame voids its sentence
                    prev_ok = False
                    why["role_play"] += 1
                    continue
                if _RP_SETUP.search(f):
                    void, prev_ok = True, False
                    why["role_play"] += 1
                    continue
                if _RP_HYPO.search(f):
                    prev_ok = False
                    why["role_play"] += 1
                    continue
                greek_q = (sent.endswith(";") and re.search(_GREEK_LETTERS, sent)) \
                    or _GREEK_WH_RAW.search(sent) \
                    or (_GREEK_WH_UNACCENTED.search(sent) and not _GREEK_ACCENT.search(sent))
                is_q = sent.endswith("?") or bool(greek_q)
                opener = bool(_QUESTION_OPENER.search(f))
                # a short question ABOUT a pasted text ("what does this mean" +
                # the text): the question is read as one, then the rest of
                # the message is material
                about_paste = (is_q or opener) and len(sent.split()) <= 8 and bool(_DEICTIC.search(f)) \
                    and not _FIRST_PERSON.search(f)
                if (_PROCESS_VERB.search(f) and (_DEICTIC.search(f) or ":" in sent)) or _WRITING_TASK.search(f) \
                        or _FROM_SOURCE.search(f):
                    # the instruction itself is the owner's; its material is not
                    reported, prev_ok = True, False
                    why["reported"] += 1
                    kept.append(piece.split(":")[0])
                    continue
                if _SPEECH.search(f):
                    prev_ok = False
                    why["reported"] += 1
                    continue
                if greek_q:
                    prev_ok = False
                    why["question"] += 1
                    kept.append(piece)
                    continue
                head, colon, tail = sent.partition(":")
                if colon and (_REPORTED_HEAD.search(_fold(head)) or (not tail.strip() and _BLOCK_HEAD.search(_fold(head)))):
                    # §4QN: the reported tail is someone else's; a head that
                    # ends the line opens a pasted block
                    why["reported"] += 1
                    reported = not tail.strip()
                    sent, piece = head, head
                    f = _fold(sent)
                kept.append(piece)
                if _TAG_Q2.search(f):
                    prev_ok = False
                    why["question"] += 1
                    continue
                if is_q or opener:
                    # F2: the question is judged per CLAUSE — the declarative
                    # clause beside it is the owner's statement. Only a clause
                    # that OPENS in the first person, in a sentence where
                    # another clause does the asking ("I live in Athens?" asks).
                    parts = []
                    for fc, rc in _clauses(sent):
                        sub_f = re.split(_QUESTION_TAIL_SPLIT, fc)
                        sub_r = re.split(_QUESTION_TAIL_SPLIT, rc, flags=re.IGNORECASE)
                        parts += list(zip(sub_f, sub_r)) if len(sub_f) == len(sub_r) else [(fc, rc)]
                    asks = [bool(_QUESTION_OPENER.search(fc) or _CLAUSE_ASKS.search(fc)) for fc, _ in parts]
                    got = 0
                    if len(parts) > 1 and any(asks):
                        for (fc, rc), a in zip(parts, asks):
                            fc = fc.strip(" .!?")
                            if a or not _DECL_START.search(fc) or _SPEECH.search(fc):
                                continue
                            # "i'm a doctor/medicine denialist, is this …?"
                            # (§4KY's first case): a slash compound is ONE
                            # word here, so neither half reads as a stated value
                            fc = re.sub(r"(\w)/(?=\w)", r"\1_", fc)
                            claims.append(Claim(fc, _NEGATION.search(fc), rc.strip(" .!?")))
                            got += 1
                    if not got:
                        why["question"] += 1
                    prev_ok = False
                    reported = reported or about_paste
                    continue
                kind = "statement"
                own = bool(_FIRST_PERSON.search(f))
                if not (own or _IMPERATIVE.search(f) or _STANDING.search(f)):
                    if prev_ok and _PRONOUN_START.search(f):
                        kind = "followup"           # F6: "I have a son. His name is Kosmas."
                    elif names_rx is not None and names_rx.search(" ".join(f.split())):
                        kind = "about"              # "Kosmas has a peanut allergy."
                    else:
                        prev_ok = False
                        why["other"] += 1
                        continue
                got = 0
                for fc, rc in _clauses(sent):
                    # a clause that itself ASKS ("I wonder, do you remember my
                    # wife elena") states nothing (review r2); a relative
                    # clause ("my wife, who is called Elena, …") is not a
                    # question (review r3)
                    if _CLAUSE_ASKS.search(fc) or _SPEECH.search(fc):
                        continue
                    claims.append(Claim(fc, _NEGATION.search(fc), rc, kind, sentence=sent_no))
                    got += 1
                prev_ok = bool(got) and (own or kind == "followup")
            if kept:
                visible.append("".join(kept).strip())
        if asked and mi == len(messages) - 1 and not void:
            # F1: a short reply to the assistant's own question ("Which city do
            # you live in?" — "Athens"). The reply's words are the value; the
            # question only says what KIND of fact it is.
            flat = " ".join(msg)
            asked_f = " " + _fold(asked)
            if len(flat.split()) <= _ANSWER_MAX_WORDS and not flat.rstrip().endswith("?") and len(msg) == 1:
                # §4WM r1 (D3): "Do you still work at Kedros?" / "No, I left
                # in May." wrote employer = "May"; "Where does your mother
                # live?" / "Patras" wrote the owner's home. A negative reply
                # states no value; any other reply takes the question's kind
                # only when the question is about the owner, now.
                if _NEGATIVE_ANSWER.search(_fold(flat)):
                    why["question"] += len(claims) - first_claim
                    del claims[first_claim:]
                elif not _question_about_owner_now(asked):
                    pass
                elif len(claims) > first_claim:
                    for c in claims[first_claim:]:
                        c.cue_text = c.text + asked_f
                elif not reported and not _QUESTION_OPENER.search(_fold(flat)):
                    for fc, rc in _clauses(_dequote(flat)):
                        fc2 = _YES_NO.sub("", fc).strip(" .!?,")
                        if fc2:
                            claims.append(Claim(fc2, _NEGATION.search(fc2), rc, "answer", fc2 + asked_f))
    return claims, [v for v in visible if v], why


def owner_claims(episode: str, asked: str = None, known_names=()) -> list:
    """The clauses the owner STATED in ``episode`` (see `Claim`). ``asked``:
    the assistant's question the last owner message answers, if any;
    ``known_names``: people and pets the profile already knows — a plain
    sentence about one of them is the owner telling a fact about them."""
    return _scan(episode, asked, known_names)[0]


def owner_visible_text(episode: str) -> list:
    """The owner's lines an extractor may read: what `owner_lines` returns
    minus quoted lines, pasted material, another speaker's lines and anything
    after a role-play scene was set (F9: the model was shown the pasted
    "I am a nurse from Patras…" and asked what the user said about themselves)."""
    return _scan(episode)[1]


def unstated_reason(episode: str, asked: str = None, known_names=()) -> str:
    """Why the owner's message states nothing, in the log's words (F22: every
    case used to read "not stated by the owner")."""
    claims, _visible, why = _scan(episode, asked, known_names)
    if claims:
        return "not stated by the owner"
    if why["reported"] and not why["role_play"]:
        return "the text is quoted, pasted or reported, not the owner's own statement"
    if why["role_play"]:
        return "said as role-play or a hypothetical"
    if why["question"]:
        return "asked as a question, not stated"
    return "no first-person statement by the owner"


def asked_before_latest(episode: str) -> str:
    """The QUESTION the assistant asked just before the owner's last message,
    or "" — the last sentence of the assistant message that precedes it, when
    that message ends in a question mark."""
    lines = str(episode or "").splitlines()
    roles = [re.match(r"\s*(user|ai|assistant|system|tool)\s*:", ln, re.IGNORECASE) for ln in lines]
    start = max((i for i, m in enumerate(roles) if m and m.group(1).lower() == "user"), default=None)
    if start is None:
        return ""
    prev = max((i for i in range(start) if roles[i]), default=None)
    if prev is None or roles[prev].group(1).lower() not in ("ai", "assistant"):
        return ""
    text = " ".join([lines[prev][roles[prev].end():]] + lines[prev + 1:start]).strip()
    if not text.endswith("?"):
        return ""
    return re.split(r"(?<=[.!?])\s+", text)[-1].strip()[-300:]


#: a message that is only an acknowledgement or a go-ahead holds no fact
_ACK_WORDS = frozenset("""ok okay k kk yes yeah yep yup no nope nah sure thanks thank you thx ty done proceed continue
go ahead on next great good nice perfect cool fine alright right correct exactly agreed got it them that this understood
noted please stop cancel wait hello hi hey bye lol haha hmm wow awesome amazing yay cheers welcome sorry np do so much
very well all ναι οχι οκ ευχαριστω καλα ενταξει συνεχισε προχωρα τελεια ωραια""".split())


def premodel_skip_reason(episode: str, asked: str = None) -> str:
    """Why the extractor need not read the owner's (latest) message, or "" —
    only what CANNOT hold a fact is skipped: nothing visible, a bare
    acknowledgement or go-ahead, or a pure question.

    §4WM (F1, D5, D12): the old rule was "must contain a cue word" (i, my,
    we, prefer, work, live …). It dropped whole classes before the model ran —
    answers to the agent's own question, family facts without "my", "from now
    on …", verbless preferences, pronoun-less corrections — 55% of live items,
    all under one label."""
    claims, visible, why = _scan(episode, asked)
    if claims:
        return ""
    # §4WM r1 (D6): the "only quoted or pasted" and "role-play only" stops
    # went — they dropped whole messages ("There's a bug in my script. Also, I
    # moved to Patras last week." voided as a role-play by "in my script");
    # "empty" is the owner's RAW text, and what the reader cut goes to the
    # model and its gates
    if not re.findall(r"[^\W_]+", _fold(" ".join(" ".join(m) for m in _owner_messages(episode)))):
        return "empty"
    if why["role_play"] or why["reported"]:
        return ""
    text = " ".join(visible).strip()
    words = re.findall(r"[^\W_]+", _fold(text))
    if not words:
        return ""
    if len(words) <= 5 and all(w in _ACK_WORDS for w in words):
        return "bare acknowledgement"
    if not why["other"] and why["question"]:
        return "pure question"
    return ""


def owner_clause_for(value: str, episode: str, cue: str = None) -> str:
    """§4QM: the owner's OWN clause (raw text, case and accents kept) that
    states ``value`` — for the ledger's "you said". Among the owner's
    statement clauses of ``episode`` (`owner_statements`: no questions, no
    quotes, no role-play, not negated) the one that matches the field's
    predicate ``cue`` and covers the most of the value's words wins; ties go
    to the earliest. "" when no clause shares a content word with the value
    (review r1: "I was in Athens for a wedding. We moved to Athens in May."
    must name the second for a home)."""
    words = {w for w in re.findall(r"[^\W_]{3,}", _fold(str(value or "")))} - _STOP
    if not words:
        return ""
    cue_re = re.compile(cue, re.IGNORECASE) if cue else None
    best, best_score = "", (-1, -1)
    # §4WM: read from the claims themselves (the old re-split of the owner's
    # lines could not find a clause the reader had unquoted or cut at a question)
    for c in owner_claims(episode):
        if c.negated or not c.raw:
            continue
        cov = len(words & set(re.findall(r"[^\W_]{3,}", c.text)))
        if cov == 0:
            continue
        score = (1 if cue_re is not None and cue_re.search(c.text) else 0, cov)
        if score > best_score:
            best, best_score = c.raw[:200], score
    return best


#: a profile field's predicate cue (the key's tokens → the single-valued
#: predicate whose statement words it shares), for `owner_clause_for`
_FIELD_CUES = (("LIVES_IN", {"location", "lives", "live", "home", "city", "residence", "address", "town"}),
               ("WORKS_AT", {"employer", "work", "works", "job", "company", "workplace"}),
               ("MARRIED_TO", {"wife", "husband", "spouse", "partner", "married"}),
               ("HAS_BIRTHDATE", {"birth", "birthday", "birthdate", "born", "dob"}),
               ("HAS_PROFESSION", {"profession", "occupation", "role", "title"}),
               ("HAS_NAME", {"name", "named", "nickname"}))


def cue_for_field(category, key) -> str:
    toks = set(re.split(r"[^a-z]+", (str(category or "") + " " + str(key or "")).lower())) - {""}
    for pred, keys in _FIELD_CUES:
        if toks & keys:
            return PREDICATE_CUES.get(pred, "")
    return ""


#: a field ABOUT someone or something other than the owner's own life —
#: grouped, so `assets.dogs` and `pet.dog_name` are about the same subject
_FIELD_SUBJECTS = {
    "spouse": {"wife", "husband", "spouse", "partner", "girlfriend", "boyfriend", "fiance", "fiancee"},
    "pet": {"pet", "pets", "dog", "dogs", "cat", "cats", "puppy", "kitten"},
    "child": {"son", "sons", "daughter", "daughters", "kid", "kids", "child", "children", "baby"},
    "parent": {"father", "mother", "dad", "mom", "mum", "parent", "parents"},
    "sibling": {"brother", "brothers", "sister", "sisters", "sibling", "siblings"},
    "other": {"friend", "friends", "boss", "colleague", "colleagues", "neighbour", "neighbor", "office", "school",
              "business", "previous", "former", "old", "holiday", "vacation", "summer", "family"},
}


def _field_tokens(category, key):
    return (set(re.split(r"[^a-z]+", str(category or "").lower())) - {""},
            set(re.split(r"[^a-z]+", str(key or "").lower())) - {""})


def field_subject(category, key) -> frozenset:
    """Who/what a profile field is about, beyond the owner: {"spouse"} for
    relationships.wife_employer, {"pet"} for assets.dogs, empty for
    root.employer. Review r2: `wife_employer` read as the OWNER's employer."""
    ct, kt = _field_tokens(category, key)
    return frozenset(g for g, words in _FIELD_SUBJECTS.items() if (ct | kt) & words)


def field_kind(category, key) -> str:
    """The single-valued predicate KIND a profile field holds (``LIVES_IN`` for
    root.location, ``MARRIED_TO`` for relationships.wife_name …), or "" for a
    field with no kind (assets.vehicles, pet.dog_name).

    Review r2: every ``*_name`` was HAS_NAME (son_name ~ father_name) and a
    relative's field took the owner's kind (wife_employer → WORKS_AT,
    office_location → LIVES_IN). A field about someone else has a kind only
    when it IS the spouse (wife_name → MARRIED_TO); one whose words name two
    kinds (work_location) has none."""
    ct, kt = _field_tokens(category, key)
    subj = field_subject(category, key)
    if subj:
        if subj == {"spouse"} and kt <= _FIELD_SUBJECTS["spouse"] | {"name", "named", "full", "first"}:
            return "MARRIED_TO"
        return ""
    kinds = {pred for pred, keys in _FIELD_CUES if (ct | kt) & keys}
    return next(iter(kinds)) if len(kinds) == 1 else ""


#: extractor predicates → the field kind they state (beyond the graph's own
#: canonical_predicate aliases), for matching an owner correction to a field
_PREDICATE_KINDS = {
    "HAS_LOCATION": "LIVES_IN", "HAS_ADDRESS": "LIVES_IN", "LOCATED_IN": "LIVES_IN", "LIVES_AT": "LIVES_IN",
    "WORKS_FOR": "WORKS_AT", "EMPLOYED_BY": "WORKS_AT", "HAS_EMPLOYER": "WORKS_AT", "WORKS_IN": "WORKS_AT",
    "IS_A": "HAS_PROFESSION", "IS_AN": "HAS_PROFESSION", "IS": "HAS_PROFESSION", "WORKS_AS": "HAS_PROFESSION",
    "HAS_OCCUPATION": "HAS_PROFESSION", "HAS_ROLE": "HAS_PROFESSION", "HAS_JOB_TITLE": "HAS_PROFESSION",
    "IS_NAMED": "HAS_NAME", "NAMED": "HAS_NAME", "IS_CALLED": "HAS_NAME",
}


def predicate_kind(canonical_predicate) -> str:
    """The field kind an (already canonicalised) predicate states, or ""."""
    p = str(canonical_predicate or "").upper().strip()
    if p in PREDICATE_CUES:
        return p
    return _PREDICATE_KINDS.get(p, "")


#: what a statement must SAY for a single-valued owner fact to change — a
#: shared value word is not enough (§4KZ: "I'm in Paralia this weekend" made
#: "lives in Paralia" and replaced the owner's home)
PREDICATE_CUES = {
    "LIVES_IN": r"\b(?:live|lives|living|lived|moved?|moving|home|reside\w*|settled)\b|(?<!\w)(?:μενω|μενουμε|μετακομισ\w*|σπιτι)(?!\w)",
    "WORKS_AT": r"\b(?:work|works|working|worked|job|employ\w*|joined|hired|career)\b|(?<!\w)(?:δουλευω|δουλεια|εργαζομαι)(?!\w)",
    "MARRIED_TO": r"\b(?:wife|husband|married|spouse|partner)\b|(?<!\w)(?:γυναικα|συζυγ\w*|παντρε\w*)(?!\w)",
    "HAS_NAME": r"\b(?:name|named|call\s+me|called)\b|(?<!\w)(?:λεγομαι|ονομα\w*)(?!\w)",
    "HAS_BIRTHDATE": r"\b(?:born|birthday|birth|birthdate)\b|(?<!\w)(?:γεννη\w*|γενεθλια)(?!\w)",
    "HAS_PROFESSION": r"\b(?:i'?m\s+an?|i\s+am\s+an?|work\w*\s+as|profession|job|career)\b",
}


def _words(text) -> set:
    return {w for w in re.findall(r"\w+", _fold(text)) if len(w) >= 3 and w not in _STOP}


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k >= 4 and a[k:] in ("", "s", "es", "ed", "ing", "ies", "er", "ers") and \
        b[k:] in ("", "s", "es", "ed", "ing", "ies", "er", "ers")


def _coverage(words: set, sentence: str) -> float:
    sw = _words(sentence)
    return sum(1 for w in words if any(_same(w, x) for x in sw)) / len(words) if words else 0.0


def owner_said(value, statements, minimum: float = 0.5, cue: str = None):
    """``"stated"`` when an affirmative owner clause carries at least
    ``minimum`` of ``value``'s distinctive words (and, with ``cue``, says the
    predicate's kind of thing), ``"negated"`` when only a NEGATED one does,
    else None."""
    words = _words(value)
    if not words:
        return None
    rx = re.compile(cue, re.IGNORECASE) if cue else None
    ok = [(s, neg) for s, neg in statements if rx is None or rx.search(s)]
    best_pos = max((_coverage(words, s) for s, neg in ok if not neg), default=0.0)
    if best_pos >= minimum:
        return "stated"
    best_neg = max((_coverage(words, s) for s, neg in statements if neg), default=0.0)
    return "negated" if best_neg >= minimum else None


# ── §4WM: the gates over `Claim`s ───────────────────────────────────────────

def _short_token_rx(value):
    """A value with no word of three letters ("O+", "41", "5") matched
    verbatim (F5: `_words` gave an empty set, so it could never pass)."""
    tok = " ".join(_fold(str(value or "")).split())
    return re.compile(r"(?<![\w+#-])" + re.escape(tok) + r"(?![\w+#]|-\w)") if tok else None


#: §4WM r1 (D4): a unit names no fact of its own — "580 euros" against "I pay
#: 850 euros rent" was half covered by "euros" alone and stored
_UNIT_WORDS = frozenset("""euro euros eur dollar dollars usd gbp pound pounds cent cents percent per kg kgs kilo kilos
gram grams km kms metre metres meter meters mile miles year years yrs month months week weeks day days hour hours
minute minutes mins old times""".split())


def _digit_runs(text) -> list:
    return re.findall(r"\d+", _fold(str(text or "")))


def digits_in(value, text) -> bool:
    """§4WM r1 (D4): is every digit run of ``value`` in ``text`` as the same
    run ("850" is not "580", "4" is not "41")?"""
    t = _fold(str(text or ""))
    return all(re.search(r"(?<!\d)" + d + r"(?!\d)", t) for d in _digit_runs(value))


def _claim_covers(value, claim, minimum: float = 0.5, digits: bool = True) -> bool:
    if digits and not digits_in(value, claim.text):
        return False
    words = _words(value) - _UNIT_WORDS - {"owner", "owners"}
    if not words:
        if _digit_runs(value):
            return digits_in(value, claim.text)        # the numbers are the whole value: in THIS clause
        rx = _short_token_rx(value)
        return bool(rx and rx.search(claim.text))
    return _coverage(words, claim.text) >= minimum


def _negates(claim, value) -> bool:
    """Is ``value`` under the claim's negation? The negation of ANOTHER
    "and"-part is not ("I moved to Patras and my answer to the other thing is
    no" states the move — F3)."""
    if not claim.negated:
        return False
    return bool(_NEGATION.search(_value_part(claim.text, value)))


def claims_said(value, claims, minimum: float = 0.5, cue: str = None, digits: bool = True):
    """`owner_said` over `Claim`s: ``"stated"`` / ``"negated"`` / None. The
    cue is searched in the claim's ``cue_text`` (a short answer takes its kind
    from the question it answers); a short token must appear verbatim, and
    (§4WM r1, D4) every digit run of the value must be in the claim."""
    if not _words(value) and _short_token_rx(value) is None:
        return None
    # the numbers are read over ALL the owner's clauses: an address is cut at
    # its comma ("…Korinthou 12" / "Patras 26221") into two of them
    if digits and not digits_in(value, " ".join(c.text for c in claims)):
        return None
    rx = re.compile(cue, re.IGNORECASE) if cue else None
    hits = [c for c in claims if _claim_covers(value, c, minimum, digits=False)]
    if any(not _negates(c, value) and (rx is None or rx.search(c.cue_text)) for c in hits):
        return "stated"
    return "negated" if any(_negates(c, value) for c in hits) else None


_AGE_OLD = re.compile(r"(?<![\d.,/-])\b(\d{1,3})[\s-]*(years?|yrs?|months?|mos?|weeks?|wks?|days?)[\s-]+old\b|"
                      r"(?<![\d.,/-])\b(\d{1,3})\s*(?:yo|y/o)\b", re.IGNORECASE)
_AGE_BARE = re.compile(
    r"\b(?:i'?m|im|i\s+am|is|turned|turns|turning|aged?)\s+(?:now\s+|just\s+|already\s+|only\s+)?(\d{1,3})\b"
    r"(?!\s*(?:%|percent|euros?|eur|dollars?|usd|kg|kilos?|cm|km|kms|minutes?|mins?|hours?|days?|weeks?|months?|"
    r"years?\s+(?:in|at|into|of|with)|st\b|nd\b|rd\b|th\b|pm\b|am\b)|[:/.,]\d)", re.IGNORECASE)
_YEAR_IN_VALUE = re.compile(r"(?<![\d-])((?:19|20)\d{2})(?:-(\d{2}))?(?:-\d{2})?(?![\d])")


def _stated_ages(text: str) -> list:
    out = []
    for m in _AGE_OLD.finditer(text):
        if m.group(1):
            unit = m.group(2).lower()
            out.append((int(m.group(1)), "month" if unit.startswith("mo") else "week" if unit.startswith("w")
                        else "day" if unit.startswith("d") else "year"))
        else:
            out.append((int(m.group(3)), "year"))
    out += [(int(m.group(1)), "year") for m in _AGE_BARE.finditer(text)]
    return out


def _birth_years(count: int, unit: str, said_at) -> set:
    """The calendar years a birth can fall in, for an age stated at ``said_at``."""
    import datetime as _dt
    from .temporal import _as_date, _shift_months, _today
    when = _as_date(said_at) or _today()
    if unit == "year":
        return {when.year - count - 1, when.year - count}
    if unit == "month":
        return {_shift_months(when, -(count + 1)).year, _shift_months(when, -count).year}
    days = count * 7 if unit == "week" else count
    return {(when - _dt.timedelta(days=days + 7)).year, (when - _dt.timedelta(days=days)).year}


def value_stated(value, claims, said_at=None):
    """Did the owner state ``value`` (a profile value as the extractor wrote
    it)? ``"stated"`` / ``"negated"`` / None.

    §4WM (F5): the prompt asks for a birth date in place of an age, and the
    gate then refused the date because the owner never typed it ("My son
    Kosmas is 4 years old" → "Kosmas (born ~2022-12)"). A birth year passes
    when a claim states the AGE it follows from (arithmetic from when it was
    said) and carries the value's other words."""
    got = claims_said(value, claims)
    if got == "stated":
        return got
    v = _fold(str(value or ""))
    years = [int(m.group(1)) for m in _YEAR_IN_VALUE.finditer(v)]
    if years:
        rest = _YEAR_IN_VALUE.sub(" ", v)
        rest = re.sub(r"\b(?:born|approx\w*|around|circa|birth|birthdate|birthday|year|date|age|aged|early|late|mid|"
                      r"the|user|users|owner|owners|was|were|is|in|on)\b|[~()]",
                      " ", rest)
        rest_words = _words(rest)
        for c in claims:
            if c.negated:
                continue
            ages = _stated_ages(c.text)
            if not ages or (rest_words and _coverage(rest_words, c.text) < 0.5) or not digits_in(rest, c.text):
                continue
            if all(any(y in _birth_years(n, u, said_at) for n, u in ages) for y in years):
                return "stated"
    return got


_NEGATIVE_VALUE = re.compile(r"^\s*(?:no|not|never|non|none\s+of|without|avoids?|doesn'?t|does\s+not|don'?t|do\s+not|"
                             r"won'?t|can'?t|cannot)\b|\b(?:[\w-]+-free|free)\s*$", re.IGNORECASE)
_NEGATIVE_KEY = re.compile(r"dislik|avoid|hate|allerg|intoleran|restrict|exclu|never|blacklist|banned|forbid|"
                           r"(?:^|_)(?:no|not|dont|does_not)(?:_|$)")


def states_a_negative(text, key=None) -> bool:
    """Is this fact or profile value itself a NEGATIVE one ("does not eat
    meat", "no emojis", a `dislikes` field)? §4WM (F4): "I don't eat meat" is
    the owner's statement of exactly that — the gate read the negated clause
    as "the owner denied it" and logged "not stated by the owner"."""
    t = _fold(str(text or ""))
    return bool(_NEGATION.search(t) or _NEGATIVE_VALUE.search(t)
                or (key is not None and _NEGATIVE_KEY.search(str(key).lower())))


#: F8 — what the clause behind an owner singleton must NOT be
_TRANSIENT = re.compile(
    r"\bthis\s+(?:weekend|week|morning|evening|afternoon|month|summer|winter|spring|autumn|fall|christmas|easter)\b"
    r"|\b(?:until|till)\b|\bfor\s+(?:a|an|the|one|two|three|a\s+few|a\s+couple\s+of|\d+)\s+"
    r"(?:day|night|week|weekend|month|fortnight|while|hour)s?\b"
    r"|\bfor\s+(?:the\s+)?(?:weekend|holidays?|summer|winter|week|day|night|now)\b"
    r"|\b(?:today|tonight|tomorrow|right\s+now|at\s+the\s+moment|visiting|visit|staying|temporar\w+|"
    r"passing\s+through|travell?ing|trip|on\s+(?:holiday|holidays|vacation|a\s+trip|business|leave))\b"
    r"|\bat\s+(?:my|our)\s+[\w-]+['’]s\b|\bnext\s+(?:week|weekend)\b"
    r"|\b(?:rent(?:ed|ing|al)?|borrow(?:ed|ing)?|test[\s-]dr\w+|loaner)\b", re.IGNORECASE)
_CHANGE_VERB = re.compile(r"\b(?:moved|moving|relocat\w+|started|joined|joining|bought|hired|settled|switched|"
                          r"signed|accepted)\b", re.IGNORECASE)
_PAST = re.compile(
    r"\bused\s+to\b|\bformerly\b|\bpreviously\b|\bback\s+(?:then|when|in)\b|\bwhen\s+(?:i|we)\s+(?:was|were)\b"
    r"|\bgrew\s+up\b|\bwas\s+born\b|\b(?:i|we)\s+(?:was|were)\s+(?!hired|promoted|just|recently|offered)"
    r"|(?<!have\s)(?<!'ve\s)(?<!has\s)(?<!ive\s)\b(?:lived|worked)\b(?!\s+(?:here\s+|there\s+)?(?:since|for)\b)"
    r"|\b(?:until|till)\s+(?:19|20)\d\d\b|\bno\s+longer\b|\bex-\w+", re.IGNORECASE)
_HYPOTHETICAL = re.compile(
    r"\bwish\w*\b|\bif\s+(?:i|we|only)\b|\bmight\b|\bmaybe\b|\bperhaps\b|\bthinking\s+(?:of|about)\b"
    r"|\bwould\s+(?:like|love|rather|prefer)\b|\b(?:i|we)'?d\s+(?:like|love|rather|be)\b|\bconsider(?:ing)?\b"
    r"|\bwant(?:s|ed)?\s+to\b|\bwanna\b|\bhop(?:e|ing)\s+to\b|\bplan(?:ning|s)?\s+(?:to|on)\b|\bdream\w*\b"
    r"|\bone\s+day\b|\bsome\s?day\b|\bcould\b|\bshould\s+(?:i|we)\b|\bwill\b|\b(?:i|we)'?ll\b|\bgoing\s+to\b"
    r"|\babout\s+to\b|\blooking\s+(?:at|for|into)\b|\binterested\s+in\b|\bappl(?:y|ying|ied)\b|\binterview\w*\b",
    re.IGNORECASE)
_RELATION = (r"(?:friends?|buddy|mate|husband|wife|spouse|partner|girlfriend|boyfriend|fiancee?|boss|manager|"
             r"colleagues?|co-?workers?|neighbou?rs?|sons?|daughters?|kids?|child|children|baby|mother|father|mom|mum|"
             r"dad|parents?|brothers?|sisters?|siblings?|cousins?|uncle|aunt|grand(?:mother|father|ma|pa|parents?)|"
             r"nephew|niece|roommate|flatmate|landlord|doctor|teacher|clients?|ex|in-laws|family|team|"
             r"(?:mother|father|brother|sister)-in-law)")
_THIRD_SUBJECT = re.compile(r"^(?:(?:and|also|but|so)\s+)*(?:my|our)\s+(?:[\w-]+\s+)?" + _RELATION + r"\b(?!['’]s?\s+and\s+(?:i|me)\b)",
                            re.IGNORECASE)
_JOINT_SUBJECT = re.compile(r"^(?:(?:my|our)\s+[\w-]+(?:\s+[\w-]+)?\s+and\s+(?:i|me)|(?:i|me)\s+and\s+(?:my|our)\s+[\w-]+)\b",
                            re.IGNORECASE)
_OWN_SUBJECT = re.compile(r"\b(?:i|i'?m|im|i'?ve|ive|i'?d|we|we'?re|we'?ve|me|us)\b|\b(?:my|our)\s+(?:own\s+|new\s+|"
                          r"current\s+|first\s+|full\s+|real\s+)*(?:home|house|place|flat|apartment|address|city|town|"
                          r"job|work|employer|company|office|profession|occupation|role|title|name|nickname|location|"
                          r"car|vehicle|bike|boat|motorcycle|van|truck|scooter)\b"
                          r"|(?<!\w)(?:μου|μας|μενω|μενουμε|δουλευω|λεγομαι|ειμαι|εχω|εχουμε)(?!\w)", re.IGNORECASE)
_RELATIVE_OTHER = re.compile(r"\b(?:who|whose|whom)\b|\b(?:my|our)\s+(?:[\w-]+\s+)?" + _RELATION + r"\b", re.IGNORECASE)
_REPLACE_CUES = {
    "LIVES_IN": r"|\b(?:based|relocat\w*|resident)\b",
    "WORKS_AT": r"|\b(?:switched|new\s+job|started\s+at|changed\s+jobs?)\b",
    "HAS_PROFESSION": r"|\b(?:became|become|qualified|now\s+an?)\b",
}
_CORRECTION_OPENER = re.compile(r"^(?:actually|correction|sorry|i\s+meant|i\s+mean)\b", re.IGNORECASE)
_ASSET_KEYS = frozenset({"car", "cars", "vehicle", "vehicles", "bike", "bikes", "boat", "boats", "motorcycle",
                         "house", "apartment", "flat", "property", "van", "truck", "scooter"})
_OWNER_CATS = frozenset({"root", "work", "identity", "personal", "user", "owner", "me", "profile", "about"})


def owner_singleton_kind(category, key) -> str:
    """The kind of OWNER singleton a profile field is — ``LIVES_IN`` /
    ``WORKS_AT`` / ``HAS_PROFESSION`` / ``HAS_NAME`` for the owner's own
    location, employer, profession and name, ``OWNS`` for an asset — or ""."""
    cat = str(category or "").strip().lower()
    if field_subject(category, key):
        return ""
    kt = set(re.split(r"[^a-z]+", str(key or "").lower())) - {""}
    if cat == "assets" or kt & _ASSET_KEYS:
        return "OWNS"
    if cat in _OWNER_CATS:
        kind = field_kind(category, key)
        if kind in ("LIVES_IN", "WORKS_AT", "HAS_PROFESSION", "HAS_NAME"):
            return kind
    return ""


def _value_part(claim_text: str, value) -> str:
    """The "and"-part of a clause that carries the value ("my friend Nikos
    lives in Patras and I visit him often" → the first part)."""
    if _JOINT_SUBJECT.search(claim_text):
        return claim_text
    parts = [p.strip() for p in re.split(r"\band\b|\bwhile\b", claim_text) if p.strip()]
    if len(parts) < 2:
        return claim_text
    words = _words(value)
    rx = _short_token_rx(value)
    best = max(range(len(parts)),
               key=lambda i: (_coverage(words, parts[i]) if words else float(bool(rx and rx.search(parts[i])))))
    part = parts[best]
    # §4WM r1 (D6): "I left Kedros and joined Papyros" — the second half has
    # no subject of its own and was read as "about someone else"; a half that
    # STARTS WITH A VERB inherits the first half's subject
    if best > 0 and _VERB_START.match(part):
        subj = _SUBJECT_HEAD.match(parts[0])
        if subj:
            part = subj.group(0) + " " + part
    return part


#: §4WM r1 (D6): a part that opens with a verb (no subject of its own)
_VERB_START = re.compile(
    r"(?:[a-z]+ed|became|become|becomes|got|get|gets|went|left|quit|quits|sold|bought|began|took|found|made|"
    r"have|has|had|live|lives|work|works|own|owns|drive|drives|run|runs|teach|teaches|taught|study|studies|"
    r"started|joined|moved)\b")
#: the subject a first part opens with ("i", "we", "my husband markos")
_SUBJECT_HEAD = re.compile(r"(?:(?:my|our|his|her|their)\s+(?:[\w-]+\s+){0,2}?[\w-]+(?=\s)|[\w'’]+)")


def _with_its_clause(claim, claims, value):
    """``claim``, or — when it is only the value set off by a comma ("We also
    have a second car, a Fiat Panda") — the clause before it and the value as
    ONE claim: the fragment has no subject or verb of its own to be read."""
    try:
        i = next(n for n, c in enumerate(claims) if c is claim)
    except StopIteration:
        return claim
    extra = len(normalise_value(claim.text)) - len(normalise_value(value))
    if i == 0 or extra > 2 or claim.kind != "statement" or claims[i - 1].negated or claims[i - 1].kind == "about":
        return claim
    prev = claims[i - 1]
    return Claim(prev.text + ", " + claim.text, False, f"{prev.raw}, {claim.raw}", prev.kind,
                 prev.cue_text + ", " + claim.text)


def singleton_refusal(kind: str, value, claims, stored=None) -> str:
    """Why the clause behind ``value`` may not write (or replace) an owner
    singleton of ``kind``, or "" when a clean clause states it.

    §4WM (F8): the profile leg had no check beyond "half the value's words
    are in an owner clause", so "I'm in Paralia this weekend", "I used to live
    in Patras", "I wish I lived in Lisbon", "My friend Nikos lives in Patras"
    and "My husband Markos works at Cosmote" each replaced the owner's own
    home or employer. ``stored``: the value the field holds now — replacing a
    home, employer or profession also needs the clause to say that kind of
    thing (or to correct the stored value: "it's Patras, not Athens")."""
    support = [c for c in claims if _claim_covers(value, c, digits=False) and not _negates(c, value)]
    if not support or not kind:
        return ""
    # a value WITH a comma ("Kaledonias 83, Athens 10101") is cut over two
    # clauses, and the one that holds its tail has no subject of its own: the
    # clause where the value BEGINS is read too
    _lead = (normalise_value(value) or [""])[0]
    if "," in str(value) and _lead:
        support = [c for c in claims if c not in support and not c.negated
                   and re.search(r"(?<!\w)" + re.escape(_lead) + r"(?!\w)", _fold(c.text))] + support
    support = [_with_its_clause(c, claims, value) for c in support]
    first = ""
    for c in support:
        part = _value_part(c.text, value)
        why = ""
        if c.kind == "about" or (c.kind == "followup" and not (kind == "OWNS" and re.match(r"it'?s?\b|its\b", part))):
            why = "the sentence is about someone else"
        elif _HYPOTHETICAL.search(part):
            why = "a wish, a plan or a hypothetical, not a fact"
        elif _PAST.search(part):
            why = "said about the past"
        elif _TRANSIENT.search(part) and not _CHANGE_VERB.search(part):
            why = "a visit or a limited time, not a change"
        elif c.kind == "statement" and not _JOINT_SUBJECT.search(part):
            words = sorted(_words(value), key=lambda w: (part.find(w) < 0, part.find(w)))
            at = part.find(words[0]) if words and part.find(words[0]) >= 0 else len(part)
            before = part[:at]
            if _THIRD_SUBJECT.search(part) or _RELATIVE_OTHER.search(before) \
                    or not (_OWN_SUBJECT.search(before) or _OWN_SUBJECT.search(part) and not before.strip()
                            or _IMPERATIVE.search(part) or _STANDING.search(part)):
                why = "the sentence is about someone else"
        if not why and stored and kind in _REPLACE_CUES:
            cue = re.compile(PREDICATE_CUES[kind] + _REPLACE_CUES[kind], re.IGNORECASE)
            corrected = _CORRECTION_OPENER.search(c.text) or any(
                n.negated and _claim_covers(stored, n, digits=False) for n in claims)
            if not (cue.search(c.cue_text) or corrected):
                why = "the sentence does not say the stored value changed"
        if not why:
            return ""
        first = first or why
    return first


# (§4WM r1, D1: `says_another` went with the singular→plural promotion it
# drove — "My kids are Kosmas, Danae and Petros" made son = Danae. A second
# value is appended only where the key is already plural and holds a list.)


_REMEMBER_INTRO = re.compile(r"\b(?:remember|note|keep\s+in\s+mind|bear\s+in\s+mind|don'?t\s+forget|never\s+forget|"
                             r"for\s+the\s+record|fyi)\b", re.IGNORECASE)


def asked_to_remember(fact, claims) -> bool:
    """§4WM (F17): the owner introduced it with "remember that / note that /
    keep in mind / don't forget" — "Remember that the spare key is with
    Markos" was "Discarded generic knowledge"."""
    words = _words(fact)
    return bool(words) and any(_REMEMBER_INTRO.search(c.text) and _coverage(words, c.text) >= 0.5
                               for c in claims if c.kind in ("statement", "followup"))


#: §4WM r1 (D7): only the assistant being asked to PRODUCE something is "a
#: request of this turn". What failed: the verb list dropped lasting goals —
#: "wants to start a family next year", "needs to check blood sugar every
#: morning", "wants to get a dog", "wants to find a new job in Patras".
_REQUEST_FACT = re.compile(
    r"\b(?:wants?|wanted|asks?|asked|asking|needs?|needed|would\s+like)\s+"
    r"(?:(?:you|the\s+assistant|ghost|the\s+agent|me|him|her)\s+)?to\s+"
    r"(?:write|create|build|make|draft|fix|check|run|generate|find|search|look\s+up|summari[sz]e|translate|review|"
    r"send|remind)\b(?:\s+[\w'’-]+){0,2}?\s+(?:a|the|this|that|some|an)\s+(?:[\w'’-]+\s+){0,3}?"
    r"(?:file|script|code|report|document|post|e-?mail|message|list|summary|plan|draft|program|app|page|project|"
    r"task|table|chart|image|picture)s?\b"
    # §4WM r1 (D7): a request NAMED as one — "asks for a summary", "requested
    # a list" — or one addressed to the assistant by name ("wants the
    # assistant to plan a trip"); a goal of the owner's own is never one
    r"|\b(?:asks?|asked|asking|requests?|requested)\s+(?:for\s+)?(?:a|an|the|some)\s+(?:[\w'’-]+\s+){0,3}?"
    r"(?:file|script|code|report|document|post|e-?mail|message|list|summary|plan|draft|program|app|page|"
    r"table|chart|image|picture|translation|review)s?\b"
    r"|\b(?:wants?|wanted|asks?|asked|needs?|needed|would\s+like)\s+(?:the\s+assistant|ghost|the\s+agent)\s+to\b",
    re.IGNORECASE)
_DURABLE_CUE = re.compile(r"\b(?:always|never|from\s+now\s+on|every\s+time|by\s+default|in\s+(?:the\s+)?future|"
                          r"going\s+forward|prefers?|whenever|as\s+a\s+rule|each\s+time)\b", re.IGNORECASE)


_FACT_SINGLETON = (
    ("LIVES_IN", re.compile(r"^\s*(?:the\s+)?(?:user|owner)\s+(?:currently\s+|now\s+)?(?:lives?|resides?|is\s+based|"
                            r"is\s+living|has\s+moved|moved|relocated)\s+(?:in|to)\s+(.+?)\s*(?:[.,;(]|$)",
                            re.IGNORECASE)),
    ("WORKS_AT", re.compile(r"^\s*(?:the\s+)?(?:user|owner)\s+(?:currently\s+|now\s+)?(?:works?|is\s+working|is\s+"
                            r"employed)\s+(?:at|for)\s+(.+?)\s*(?:[.,;(]|\s+as\s+|$)", re.IGNORECASE)),
    ("OWNS", re.compile(r"^\s*(?:the\s+)?(?:user|owner)\s+(?:owns?|has\s+bought|bought|drives?)\s+(?:an?\s+|the\s+)?"
                        r"(.+?)\s*(?:[.,;(]|$)", re.IGNORECASE)),
    ("HAS_PROFESSION", re.compile(r"^\s*(?:the\s+)?(?:user|owner)\s+(?:is|works\s+as)\s+an?\s+(.+?)\s*(?:[.,;(]|"
                                  r"\s+(?:at|in|from|for|with)\s+|$)", re.IGNORECASE)),
)


def fact_singleton_refusal(fact, claims, stored=None) -> str:
    """§4WM (F8): the auto-fact twin of `singleton_refusal`. A fact that says
    in so many words where THE OWNER lives or works, what they own or what
    they do ("The user lives in Paris.") is refused when the owner's sentence
    behind that value was a wish, the past, a visit or about someone else —
    the profile leg refused the value and the same claim was then stored as a
    remembered fact. "" when the fact is of another shape or a clean clause
    states it. ``stored``: ``{kind: the value the profile holds}`` — a fact
    that differs from it must say that kind of thing (§4WM r1: "Find me
    flights to Lisbon" kept "The user lives in Lisbon." once the profile no
    longer refused the value)."""
    for kind, rx in _FACT_SINGLETON:
        m = rx.match(str(fact or ""))
        if m and m.group(1):
            cur = (stored or {}).get(kind)
            if cur is not None and same_fact_relation(cur, m.group(1)):
                cur = None
            return singleton_refusal(kind, m.group(1), claims, stored=cur)
    return ""


def restates_a_request(fact) -> bool:
    """§4WM (D13): "The user wants to start a new project…" / "The user asks
    for X" restates what this turn was asked to do — it was stored as a fact
    about the owner (score 0.90). A standing instruction ("always", "from now
    on") is not a request."""
    t = str(fact or "")
    return bool(_REQUEST_FACT.search(t)) and not _DURABLE_CUE.search(t)


#: §4YZ: the words of a note that MAY only repeat a request or a topic ("The user requested a healthcheck."). A note
#: without one is never asked about, so a fact stated plainly cannot be lost to the question.
_MAYBE_REQUEST = re.compile(r"\b(?:request(?:s|ed)?|ask(?:s|ed)?|wants?|wanted|needs?|needed|would\s+like|"
                            r"mention(?:s|ed)?|instruct(?:s|ed)?|told|tells)\b", re.IGNORECASE)

_ABOUT_OWNER_PROMPT = """An assistant keeps notes about its user. Below is one note it is about to keep, and what the user wrote.
Is the note about the USER (their life, people, things, work, plans, opinions, habits, their computers, how they want to be answered), or does it only repeat what they asked the assistant to do or talked about in passing?

"about_user": true when a friend who reads the note next month learns something about the user.
"about_user": false when it only says that the user requested, asked for, wanted or mentioned something in a conversation, and nothing else about them.
A request that holds from now on ("wants short answers", "asked never to be called sir") is about the user: true.
A task or project the ASSISTANT is to carry out ("wants a new project where the assistant studies whales") is not: false. A plan the user will carry out themselves ("wants to learn to sail") is: true.
Something the user asked of ANOTHER person ("asked their boss for a raise") is about the user: true.

Return ONLY JSON: {{"about_user": true}}

NOTE:
{fact}

THE USER WROTE:
{said}
"""


def maybe_a_request(fact) -> bool:
    """§4YZ: must the worker be asked whether this note is about the owner at all? `restates_a_request` knows a fixed
    list of things one asks for; "a healthcheck", "a new table", "a new project" were stored as facts."""
    return bool(_MAYBE_REQUEST.search(str(fact or ""))) and not _DURABLE_CUE.search(str(fact or ""))


def about_owner_prompt(fact, said) -> str:
    return _ABOUT_OWNER_PROMPT.format(fact=str(fact), said=str(said)[:1200])


#: §4WM r1 (D1): the owner says it is THEIR home — the only sentence the
#: extractor fills root.address from. What failed: "Our office moved to Ermou
#: 5, Athens 10563" replaced the address, and "Send the parcel to my work
#: address, Ermou 5…" set it on a profile without one.
_HOME_ADDRESS_SAID = re.compile(r"\b(?:my\s+address|i\s+live\s+at|our\s+home\s+is|my\s+home\s+address)\b")
_NOT_HOME_ADDRESS = re.compile(r"\b(?:office|work|send|deliver\w*|parcel|meeting)\b")


def home_address_said(value, claims) -> bool:
    """Did an owner clause that begins the address ``value`` say it is the
    owner's own home?"""
    lead = (normalise_value(value) or [""])[0]
    if not lead:
        return False
    rx = re.compile(r"(?<!\w)" + re.escape(lead) + r"(?!\w)")
    return any(c.kind == "statement" and not c.negated and rx.search(c.text) and _HOME_ADDRESS_SAID.search(c.text)
               and not _NOT_HOME_ADDRESS.search(c.text) for c in claims)


#: "The user said (that) they …" — the frame the prompt asks for a change in
_FACT_FRAME = re.compile(r"^\s*(?:the\s+)?(?:user|owner)\s+(?:said|says|mentioned|stated|told\s+\w+)\s+(?:that\s+)?"
                         r"(?:they|she|he)?\s*", re.IGNORECASE)
#: capitalised words in a fact that are not names
_NOT_NAMES = frozenset({"The", "User", "Owner", "I", "They", "Their", "He", "She", "His", "Her", "It", "Its",
                        "This", "That", "A", "An", "In", "On", "At", "Users", "User's", "Owner's"})
_DATE_TOKEN = re.compile(r"(?<!\d)((?:19|20)\d{2})(?:-\d{1,2}){0,2}(?!\d)")


def is_reported_fact(fact) -> bool:
    """A fact in the "The user said they …" frame (§4WM r1, D1/D12)."""
    return bool(_FACT_FRAME.match(str(fact or "")))


def fact_said(fact, claims, said_at=None):
    """§4WM r1 (D11): did the owner state ``fact`` (an extracted auto-memory
    sentence)? ``"stated"`` / ``"negated"`` / None.

    What failed: the fact gate needed ONE shared word (``minimum=1e-9``), so
    "The user's name is Dimitris Pappas" passed on "name" and a surname the
    owner never typed was stored. Now: at least half of the fact's content
    words in ONE owner claim, and every capitalised name and every digit run
    of the fact in the owner's words (a birth year may follow from an age the
    owner stated)."""
    f = str(fact or "")
    if not f.strip() or not claims:
        return None
    owner = " ".join(c.text for c in claims)
    for w in re.findall(r"[^\W\d_][\w'’-]*", f)[1:]:
        base = re.sub(r"['’]s$", "", w)
        if not base[:1].isupper() or base in _NOT_NAMES or w in _NOT_NAMES:
            continue
        if not re.search(r"(?<!\w)" + re.escape(_fold(base)) + r"(?!\w)", owner):
            return None
    rest = f
    derived = set()
    for c in claims:
        if not c.negated:
            for n, u in _stated_ages(c.text):
                derived |= _birth_years(n, u, said_at)
    for m in _DATE_TOKEN.finditer(f):
        y = m.group(1)
        if int(y) in derived or re.search(r"(?<!\d)" + y + r"(?!\d)", owner):
            rest = rest.replace(m.group(0), " ")
    if not digits_in(rest, owner):
        return None
    body = _FACT_FRAME.sub("", f, count=1)
    letters = re.sub(r"\d+", " ", body)        # content WORDS; the numbers were checked above
    got = claims_said(letters, claims, minimum=0.5, digits=False) if _words(letters) - _UNIT_WORDS else None
    if got is None:
        got = value_stated(body, claims, said_at=said_at)      # "born ~1985" from "I'm 41"
    if got is None and _sentence_states(letters, claims):
        got = "stated"
    return got


#: §4YT: how much of a fact ONE sentence must say when no single clause of it says half
_SENTENCE_COVERS = 0.8
#: a sentence that denies or only supposes something is not read as a whole (`_NEGATION` does not know "cannot")
_NOT_PLAINLY_SAID = re.compile(
    r"\b(?:cannot|without|if|could|would|should|might|may|maybe|perhaps|unless|hop(?:e|es|ing)|wish\w*|"
    r"\w+n['’]t|(?:ca|wo|do|does|did|has|have|had|is|are|was|were|would|could|should)nt)\b", re.IGNORECASE)
_RELATIVE = re.compile(r"\b" + _RELATION + r"\b", re.IGNORECASE)


def _sentence_states(text, claims) -> bool:
    """§4YT: does one owner SENTENCE, its clauses read together, say ``text``?

    What failed: news told as "i probably have to go to volos to visit my cousin, he's in the clinic , recovering
    slowly" (an invented example) is three clauses. The extracted fact joined them, so no ONE clause held half of its
    words, and it was dropped as "not stated by the owner". Stricter than the one-clause rule:
    most of the fact's words, clauses of one sentence only, no clause of it negated or supposed (which part a "not"
    or an "if" belongs to cannot be told once they are joined), and at most one relative named ("my aunt is in the
    clinic, my cousin is moving" would otherwise state that the aunt is moving)."""
    words = _words(text) - _UNIT_WORDS - {"owner", "owners"}
    if not words:
        return False
    by_sentence = {}
    for c in claims:
        if c.sentence is not None:
            by_sentence.setdefault(c.sentence, []).append(c)
    for cs in by_sentence.values():
        whole = " ".join(c.text for c in cs)
        if (len(cs) > 1 and not any(c.negated for c in cs) and not _NOT_PLAINLY_SAID.search(whole)
                and len({m.group(0).lower() for m in _RELATIVE.finditer(whole)}) <= 1
                and _coverage(words, whole) >= _SENTENCE_COVERS):
            return True
    return False


_CONTROL_CHARS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]")


def clean_text(text) -> str:
    """§4WM r1 (D10): ``text`` without control characters (C0 but \\n and \\t,
    C1), bidi overrides (U+202A–U+202E, U+2066–U+2069) and lone surrogates.
    What failed: NUL, a right-to-left override and "Patras\\ud83d" were stored
    verbatim in a fact and in the profile."""
    return _CONTROL_CHARS.sub("", str(text if text is not None else ""))


def normalise_field_key(key) -> str:
    """One spelling for a profile key: lower case, spaces and hyphens to
    underscores. §4WM (F12): the extractor underscored its keys and the tool
    did not, so one fact landed under `home_address` and `home address`."""
    k = re.sub(r"[\s\-]+", "_", str(key or "").strip().lower())
    return re.sub(r"_+", "_", re.sub(r"[^\w]", "", k)).strip("_")


def normalise_value(value) -> list:
    """The words of a value, for telling the same fact in another spelling
    (case, accents, punctuation and separators ignored)."""
    return re.findall(r"[^\W_]+", _fold(str(value or "")))


def same_fact_relation(stored, new) -> str:
    """``"same"`` when two values are the same words, ``"stored_richer"`` /
    ``"new_richer"`` when one is the other plus more words at its end
    ("Patras" / "Patras, Greece"), else "". §4WM (F12, D2): the duplicate
    guard was exact equality, so ", " against " / " and an address with its
    postcode each became a second field."""
    a, b = normalise_value(stored), normalise_value(new)
    if not a or not b:
        return ""
    if a == b:
        return "same"
    if len(a) > len(b) and a[:len(b)] == b:
        return "stored_richer"
    if len(b) > len(a) and b[:len(a)] == a:
        return "new_richer"
    return ""


def is_owner_end(node) -> bool:
    return _fold(node).strip() in ("user", "the user", "owner", "me", "i")


def strip_negation(value) -> str:
    """"not a doctor" → "doctor" (the value a correction removes)."""
    return re.sub(r"^\s*(?:not|no\s+longer|no|never|isn'?t|is\s+not|am\s+not|δεν\s+ειμαι)\s+(?:an?\s+)?", "",
                  _fold(value)).strip()


def is_agent_state_predicate(predicate) -> bool:
    return bool(set(str(predicate or "").upper().split("_")) & AGENT_STATE_TOKENS)


#: words ending in "s" that are not plurals
_NOT_PLURAL = frozenset({"address", "status", "business", "news", "series", "diabetes", "alias", "bus", "gas",
                         "glasses", "physics", "class", "boss", "dress", "process", "access", "fitness", "wellness",
                         "progress", "is", "has", "was", "its", "us"})


def plural_key(key) -> bool:
    """§4WM r1 (D1): is the field's key plural (sons, children, hobbies,
    vehicles)? Only a plural key that already holds a list takes a second
    value from the extractor. §4WM r2 (E1): moved here from core.agent so the
    profile's `add_only` decides it itself."""
    last = str(key or "").lower().split("_")[-1]
    if last in ("children", "people", "kids", "kids'"):
        return True
    return len(last) > 3 and last.endswith("s") and not last.endswith("ss") and last not in _NOT_PLURAL
