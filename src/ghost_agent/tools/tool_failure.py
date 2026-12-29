"""Tool failure classification and routing.

Categorises tool execution errors into three buckets, each of which tells
the model something different — try once more, stop repeating this call,
or read the error and fix it:

* **RETRYABLE** — transient infrastructure errors (timeout, rate-limit,
  connection reset, sandbox busy). The loop should retry with exponential
  back-off (up to a cap).
* **FATAL** — permanent errors that no retry will fix (permission denied,
  invalid arguments, tool not found). The model is told "PERMANENT ERROR —
  do NOT retry this tool call" (an argument error instead names the
  argument to correct). Nothing re-plans for it.
* **DIAGNOSTIC** — errors that contain useful debugging information the LLM
  can reason about (assertion failures, runtime errors, syntax errors).
  The error message is injected into context so the LLM can self-correct.
"""

import logging
import re
from enum import Enum
from typing import Optional, Tuple

logger = logging.getLogger("GhostAgent")


class FailureClass(str, Enum):
    RETRYABLE = "retryable"
    FATAL = "fatal"
    DIAGNOSTIC = "diagnostic"
    UNKNOWN = "unknown"

    def __format__(self, spec):  # the value, on every Python (3.12+ printed "FailureClass.X" in an f-string)
        return str.__format__(self.value, spec)


# Pattern → classification mapping. Order matters: first match wins.
_RETRYABLE_PATTERNS = [
    re.compile(r"timed?\s*out", re.IGNORECASE),
    re.compile(r"timeout", re.IGNORECASE),
    re.compile(r"rate.?limit", re.IGNORECASE),
    re.compile(r"too many requests", re.IGNORECASE),
    re.compile(r"connection.?(reset|refused|error|closed)", re.IGNORECASE),
    re.compile(r"ECONNREFUSED|ECONNRESET|ETIMEDOUT", re.IGNORECASE),
    re.compile(r"sandbox.?(busy|unavailable|starting)", re.IGNORECASE),
    re.compile(r"container.?(not running|starting)", re.IGNORECASE),
    re.compile(r"\b(?:502|503|504)\b", re.IGNORECASE),
    re.compile(r"service.?unavailable", re.IGNORECASE),
    re.compile(r"temporarily unavailable", re.IGNORECASE),
]

#: §4OG-1 (i): the only transient causes inside PROGRAM output — the sandbox
#: itself was not there to run it
_SANDBOX_RETRYABLE_PATTERNS = [
    re.compile(r"sandbox.{0,12}(busy|unavailable|starting|not running)", re.IGNORECASE),
    re.compile(r"container.{0,12}(not running|starting)", re.IGNORECASE),
    # §4PH (R2-7): what the sandbox layer ACTUALLY says when it was not there
    # to run the program — the daemon wedged, the container restarted
    re.compile(r"\[SANDBOX INFRA ERROR", re.IGNORECASE),
    # §4PH (R2-2): the execute tool's own budget kill is NOT transient — its
    # hint says re-running dies the same way, and the jobs path emits 124 only
    # for a run wedged through the whole progress window. It is a strike.
]
#: a NETWORK failure inside the program (pip over Tor, git clone, curl) — the
#: network is not the code (reader M5) — but NOT inside a test-runner's output,
#: where a test that hits the network fails the same way every time (reader 2 M5)
_PROGRAM_NETWORK_PATTERNS = [
    re.compile(r"ReadTimeoutError|ConnectTimeout(?:Error)?|Connection reset by peer|Could not resolve host"
               r"|Network is unreachable|Temporary failure in name resolution|EAI_AGAIN|\bETIMEDOUT\b|\bECONNRESET\b"
               r"|Max retries exceeded with url|SOCKS5? (?:proxy|connection) (?:server )?failed", re.IGNORECASE),
]
_TEST_RUNNER_RE = re.compile(r"^(?:FAILED|ERROR) \S+::|\b\d+ (?:failed|passed)\b|\bFAILED \(failures=|Test Suites: \d+|^--- FAIL:",
                             re.IGNORECASE | re.MULTILINE)
_PROGRAM_OUTPUT_RE = re.compile(
    r"EXIT CODE:\s*[1-9]\d*\b"                       # the execute banner
    r"|^(?:FAILED|ERROR) \S+::\S+"                 # pytest names a test
    r"|\b\d+ (?:failed|errors?)\b[^\n]{0,80}\bin \d+(?:\.\d+)?s\b"   # the pytest summary line
    r"|\bFAILED \(failures=\d+"                        # unittest
    r"|^--- FAIL:|\bnpm ERR!|\bTest Suites: \d+ failed", re.IGNORECASE | re.MULTILINE)


def is_program_output(text) -> bool:
    """True when the failure text is a PROGRAM's output (an exit banner, a
    test-runner summary) rather than the tool's own error."""
    return bool(_PROGRAM_OUTPUT_RE.search(str(text or "")))


# §4LN: failures that say "timeout" or "connection refused" but that an
# identical call reproduces exactly — booked RETRYABLE, the model was told
# "will retry" (nothing does) and the same-failure stop never ran. A
# selector that never appears (21 live rows: 3 × 30 s on `#add-btn` in one
# probe), the host memo's own "will fail the same way" refusal, and a
# stopped service on the agent's own loopback.
_SAME_CALL_SAME_RESULT_PATTERNS = [
    re.compile(r"waiting for (?:locator|selector)\b", re.IGNORECASE),
    re.compile(r"\bPage\.(?:click|dblclick|fill|wait_for_selector|hover|check)\b[^\n]{0,60}Timeout", re.IGNORECASE),
    re.compile(r"selector '[^'\n]{0,200}' did not match any element", re.IGNORECASE),
    re.compile(r"will fail the same way", re.IGNORECASE),
    re.compile(r"(?:127\.0\.0\.1|localhost|\[::1\])[^\n]{0,120}ERR_CONNECTION_REFUSED"
               r"|ERR_CONNECTION_REFUSED[^\n]{0,160}(?:127\.0\.0\.1|localhost|\[::1\])", re.IGNORECASE),
]

_FATAL_PATTERNS = [
    re.compile(r"permission.?denied", re.IGNORECASE),
    re.compile(r"access.?denied", re.IGNORECASE),
    re.compile(r"not found.*tool", re.IGNORECASE),
    re.compile(r"tool.*not found", re.IGNORECASE),
    re.compile(r"MANDATORY", re.IGNORECASE),
    re.compile(r"invalid.?(arg|param|schema)", re.IGNORECASE),
    re.compile(r"authentication.?(failed|required|error)", re.IGNORECASE),
    # HTTP auth failures. Match the reason phrase, or a status code with an
    # explicit http/status context — NOT a bare "401"/"403", which as an
    # unanchored substring matched byte counts ("40301"), line numbers
    # ("line 403"), and ids, misclassifying self-correctable diagnostics as
    # PERMANENT "do not retry" errors. (The 502/503/504 pattern above is
    # already word-boundaried; this brings 401/403 in line.)
    re.compile(r"\b(?:401\s+unauthorized|403\s+forbidden)\b", re.IGNORECASE),
    re.compile(r"\b(?:https?|status)\b.{0,8}?\b(?:401|403)\b", re.IGNORECASE),
]

_DIAGNOSTIC_PATTERNS = [
    re.compile(r"AssertionError|AssertError", re.IGNORECASE),
    re.compile(r"RuntimeError", re.IGNORECASE),
    re.compile(r"SyntaxError", re.IGNORECASE),
    re.compile(r"IndentationError", re.IGNORECASE),
    re.compile(r"TypeError|ValueError|KeyError|IndexError|AttributeError", re.IGNORECASE),
    re.compile(r"NameError", re.IGNORECASE),
    re.compile(r"Traceback \(most recent call last\)", re.IGNORECASE),
    re.compile(r"EXIT CODE: [1-9]", re.IGNORECASE),
    re.compile(r"FileNotFoundError|IOError|OSError", re.IGNORECASE),
    re.compile(r"ImportError|ModuleNotFoundError", re.IGNORECASE),
    re.compile(r"ZeroDivisionError", re.IGNORECASE),
]


# Advisory blocks that tools APPEND to a failure for the model's benefit.
# They enumerate failure modes by name ("If this is a navigation timeout,
# try wait_until=..."), so classifying the raw text classifies the HINT:
# a deterministic `ValueError: selector '.frag_copy' did not match any
# element` was booked RETRYABLE on the word "timeout" three paragraphs
# below it, and charged to the transient strike budget it can never
# satisfy. Measured over the trajectory corpus, 31 of 53 hinted tool
# errors — 58.5% — change class once the advice is excluded, every one
# of them retryable→diagnostic/unknown.
#
# Header shapes in the tree (`--- HINT ---`, `--- 💡 DIAGNOSTIC HINT ---`)
# are matched generically: a dashed rule, any short label ending in
# HINT, a dashed rule. `tests/test_tool_failure_hint_stripping.py`
# enumerates every producer in src/ and fails if one is not covered.
_ADVISORY_BLOCK_RE = re.compile(
    r"\n-{2,}\s*[^\n]{0,40}?\bHINTS?\b[^\n]{0,20}?-{2,}[ \t]*\n"   # header
    r".*?"                                                          # advice
    r"(?:\n-{3,}[ \t]*(?=\n|\Z)|\Z)",                               # closing rule or EOF
    re.IGNORECASE | re.DOTALL,
)


def strip_advisory_sections(error_text: str) -> str:
    """Remove appended ``--- HINT ---`` advice from a tool failure.

    The advice is written FOR the model and names failure modes it is not
    an instance of; only the error itself may decide the failure class.
    Returns the text unchanged when no advisory block is present.
    """
    if not error_text or not isinstance(error_text, str):
        return error_text or ""
    return _ADVISORY_BLOCK_RE.sub("\n", error_text)


#: §4HN (2026-09-16): a fetch the SITE refused (a 4xx document or a bot
#: challenge, reported `STATUS: BLOCKED` by the browser tool — §4HH). A
#: declared failure for the corpus and the no-progress window, but not a
#: strike and not "the same error repeated": four paywalls in one research
#: turn are four sites' decisions, not the agent ignoring feedback. Live
#: (req a91c3e16) they cost 4 of 6 strikes and a FAILED label over a
#: verifier-confirmed reply.
_BLOCKED_HEAD_RE = re.compile(r"STATUS:\s*BLOCKED\b")


def is_blocked_page_result(text) -> bool:
    """True when a tool result's head says the site refused the fetch."""
    return bool(_BLOCKED_HEAD_RE.search(str(text or "")[:240]))


#: §4UY N18: failures whose tool DECLARED what happened (the outcome's ``reason_code``, set where the tool
#: counted it) — the class comes from that, never from the words of the message. Live, every web_search
#: transport failure was booked "(timed out)" from its own sentence "… {n} attempt(s) could not connect or
#: timed out …" with n = 0, and a dark-web count line "timed out 0" read as a timeout.
DECLARED_FAILURE_CLASS: "dict[str, Optional[FailureClass]]" = {
    "search_refused": FailureClass.RETRYABLE,             # the engines refused (403/429/challenge) — per exit
    "search_unreachable": FailureClass.RETRYABLE,         # connect errors / timeouts over Tor
    "search_proxy_down": FailureClass.RETRYABLE,          # the Tor proxy itself
    # the engines answered — the query is the cause (UNKNOWN: the class this prose had; declared, because
    # the low-relevance report lists outside page titles, and a title with "timeout" in it read as one)
    "search_zero_results": FailureClass.UNKNOWN,
    "search_weak_negative": FailureClass.RETRYABLE,       # §5BD: nothing found while engines refused — one more try
    "search_only_unreadable_hosts": FailureClass.UNKNOWN,
    "research_low_relevance": FailureClass.UNKNOWN,       # §4UY N2
    # §4UY r3: a caller's time bound cut the work — answer from what you have (not a transient fault)
    "research_time_bound": FailureClass.UNKNOWN,
    "factcheck_research_timeout": FailureClass.UNKNOWN,
    "factcheck_verify_timeout": FailureClass.UNKNOWN,
    "darkweb_research_all_sources_timed_out": FailureClass.RETRYABLE,
    "darkweb_research_all_sources_failed": FailureClass.UNKNOWN,
    # §4UY r3: every reason code the internet tools return is declared (the reverse walk pins it)
    "research_all_sources_failed": FailureClass.UNKNOWN,
    "research_sources_partial": FailureClass.UNKNOWN,
    "research_no_relevant_facts": FailureClass.UNKNOWN,
    "darkweb_research_sources_partial": FailureClass.UNKNOWN,
    "darkweb_research_no_relevant_facts": FailureClass.UNKNOWN,
    "factcheck_research_failed": FailureClass.RETRYABLE,      # no source could be fetched
    "factcheck_verify_call_failed": FailureClass.RETRYABLE,   # the verifier's model call failed
    "factcheck_verifier_empty": FailureClass.UNKNOWN,
    "factcheck_no_relevant_facts": FailureClass.UNKNOWN,
    "factcheck_partial_coverage": FailureClass.UNKNOWN,
    "browser_bad_arguments": FailureClass.FATAL,              # an argument error: fix the call
    "browser_blocked": FailureClass.UNKNOWN,                  # a wall — the page text never decides
    # one code, many causes (a runner timeout, a crash, per-action errors): declared as "the message decides"
    # (None) — the runner's message, never the page's text (stripped below)
    "browser_error": None,
    "browser_partial": FailureClass.UNKNOWN,                  # §5BD: the page is there, a file of the click is not
    "browser_interact_failed": None,
    "browser_interact_partial": None,
    "quarantine_bad_id": FailureClass.FATAL,
    "quarantine_not_darkweb": FailureClass.FATAL,
    "quarantine_owner_only": FailureClass.FATAL,
    "quarantine_missing": FailureClass.FATAL,
    "quarantine_full": FailureClass.FATAL,
    "quarantine_media_refused": FailureClass.FATAL,
    "quarantine_fetch_failed": FailureClass.RETRYABLE,
    "quarantine_inspect_timeout": FailureClass.RETRYABLE,
    "quarantine_inspect_unavailable": FailureClass.RETRYABLE,
    "quarantine_inspect_failed": FailureClass.UNKNOWN,
    "quarantine_not_the_file": FailureClass.UNKNOWN,
}


def classify_tool_failure(error_text: str, reason_code: Optional[str] = None) -> Tuple[FailureClass, str]:
    """Classify a tool error string into a failure category.

    Returns ``(FailureClass, matched_pattern_description)``. §4UY N18: a ``reason_code`` the tool declared
    (`DECLARED_FAILURE_CLASS`) decides before any pattern reads the text.
    """
    _declared = DECLARED_FAILURE_CLASS.get(str(reason_code or ""))
    if _declared is not None:
        return _declared, f"declared {reason_code}"
    if not error_text or not isinstance(error_text, str):
        return FailureClass.UNKNOWN, "empty error"
    # Classify the ERROR, never the advice appended to it.
    error_text = strip_advisory_sections(error_text)
    # …nor the PAGE TEXT a browser result carries (§4LN): an interact's
    # extract of an article about "timeouts" is not a timeout.
    if "--- BROWSER RESULT ---" in error_text:
        error_text = re.sub(r"(?m)^\s+(?:TEXT|VALUE): .*$", "", error_text)
        error_text = re.split(r"\n--- (?:PAGE )?TEXT", error_text, maxsplit=1)[0]
    if not error_text.strip():
        # A result that was NOTHING but advice. Same class as any other
        # unclassifiable text, but a distinct label: "the tool returned
        # only a hint" is precisely the situation that produced this
        # bug, and it should be legible in the strike line rather than
        # hiding under the generic "unclassified".
        return FailureClass.UNKNOWN, "advice-only failure"

    for pat in _SAME_CALL_SAME_RESULT_PATTERNS:
        m = pat.search(error_text)
        if m:
            return FailureClass.DIAGNOSTIC, m.group(0)

    # §4OG-1 (i): PROGRAM output (a non-zero exit banner, a pytest summary)
    # is deterministic — a traceback line `urlopen(req, timeout=5)` or a test
    # named `test_timeout` made 3 of 5 failing pytest runs "transient" and
    # told the model the same call may pass if re-issued (§4OF). Only the
    # sandbox's own unavailability is transient there.
    if is_program_output(error_text):
        for pat in _SANDBOX_RETRYABLE_PATTERNS:
            m = pat.search(error_text)
            if m:
                return FailureClass.RETRYABLE, m.group(0)
        if not _TEST_RUNNER_RE.search(error_text):
            for pat in _PROGRAM_NETWORK_PATTERNS:
                m = pat.search(error_text)
                if m:
                    return FailureClass.RETRYABLE, m.group(0)
        for pat in _FATAL_PATTERNS:
            m = pat.search(error_text)
            if m:
                return FailureClass.FATAL, m.group(0)
        for pat in _DIAGNOSTIC_PATTERNS:
            m = pat.search(error_text)
            if m:
                return FailureClass.DIAGNOSTIC, m.group(0)
        return FailureClass.DIAGNOSTIC, "program exited non-zero"

    for pat in _RETRYABLE_PATTERNS:
        m = pat.search(error_text)
        if m:
            return FailureClass.RETRYABLE, m.group(0)

    for pat in _FATAL_PATTERNS:
        m = pat.search(error_text)
        if m:
            return FailureClass.FATAL, m.group(0)

    for pat in _DIAGNOSTIC_PATTERNS:
        m = pat.search(error_text)
        if m:
            return FailureClass.DIAGNOSTIC, m.group(0)

    return FailureClass.UNKNOWN, "unclassified"


# Maximum retry attempts for retryable failures
MAX_RETRIES = 3


def should_retry(failure_class: FailureClass, attempt: int) -> bool:
    """Whether the agent should retry a tool call given its failure class and attempt number."""
    return failure_class == FailureClass.RETRYABLE and attempt < MAX_RETRIES


#: A failure whose cause is the CALL's arguments, not the tool. Recoverable by
#: re-issuing with a corrected argument, so it gets an instruction permitting
#: exactly that.
#:
#: Consulted for FATAL *and* UNKNOWN. Only `MANDATORY` is a FATAL pattern —
#: the other two classify UNKNOWN, so restricting the check to FATAL left two
#: thirds of this expression dead while its comment claimed they were "kept in
#: sync with the FATAL patterns". The live message it was missing is
#: `update_profile`'s "Error: 'key' is a required argument", which is exactly
#: where the knowledge_base redirect sends a model.
_ARGUMENT_ERROR = re.compile(
    r"MANDATORY|is a required argument|required parameter"
    r"|does not accept one of the arguments", re.IGNORECASE)


#: The prefixes a tool result uses to say "this failed". ONE HOME — the turn
#: loop, the foresight seeder and the tests all read it from here.
#:
#: `"Error"` is matched as a WORD, not as `"Error:"`. Nine live tool returns
#: say "Error " with a space — `tool_remember`'s "Error storing memory: …",
#: `file_system`'s "Error 404 - Failed to download …", and seven more — and a
#: colon-only gate booked every one of them as a clean SUCCESS. Measured
#: consequence: a failed `insert_fact` scored zero strikes AND had its hash
#: written to `executed_idempotent`, so the model's identical retry was
#: refused with "the intended state is already applied" and the fact was
#: never stored. A failing `file_system` download went further — booked ok,
#: it took the world-changed branch and CLEARED every recorded failure,
#: disarming the pre-flight repeat guard it should have been feeding.
#: `Error` as a WORD — `\b` so "Errors were avoided" is prose, not a failure.
_FAILURE_PREFIX_RE = re.compile(
    # `CRITICAL ERROR:` added 2026-08-29: `web_search` and `deep_research`
    # emit it (search.py 737/842/863) and NOTHING recognised it. Measured, a
    # search that never ran was a clean success to the loop and the
    # competence profile and a failure to foresight and the corpus — the two
    # halves disagreeing inside one iteration of one method. The §4DO audit
    # parsed 1,026 result heads and still missed it, which is why the pin is
    # at the producer now.
    r"\s*(?:SYSTEM ERROR|Critical Tool Error|CRITICAL ERROR|ERROR\b|Error\b)")


#: Heads a tool uses to REFUSE a call it never carried out. Distinct from a
#: failure: the tool ran, decided not to act, and CHANGED NOTHING.
#:
#: Measured, 63 live occurrences across 36 requests: `file_system`'s
#: "SYSTEM INSTRUCTION: You used operation='replace' but forgot
#: 'replace_with'" and "REPLACE REJECTED (byte-identical)" matched no
#: failure predicate, so a mutating op that did nothing was CREDITED with
#: changing the world — clearing every recorded pre-flight failure, wiping
#: the loop-breaker's memory, DECREMENTING the strike count (so a run of
#: rejected replaces erases earlier strikes and the cap can never fire),
#: marking the file modified in the work log, and teaching the foresight
#: model that the call succeeds.
#:
#: Deliberately NOT folded into `result_is_failure`: the acquired-skill
#: success_rate reader (and the composed-skill one, until §4TA removed the
#: macro engine) exempts steering SYSTEM INSTRUCTIONs
#: on purpose. This is consumed only where the question is "did this call
#: change anything?".
#: ANCHORED. The second arm used to be `\s*[^\n]*\bREJECTED\b` — any first
#: line CONTAINING the word — and it was already firing live on a successful
#: `manage_projects` call whose 1,950-char task tree quoted an earlier
#: refusal verbatim, and on a `file_system` read of a log line reading
#: "conn REJECTED by peer". A tool's own refusal always LEADS with its
#: marker; a result that merely mentions one is data.
_REJECTION_RE = re.compile(
    r"\s*(?:SYSTEM INSTRUCTION|REJECTED|SYSTEM BLOCK|PARTIAL:"
    # ...and the one refusal head that does not lead with a marker word.
    # ANCHORED like the rest: a log line that merely mentions it is data.
    r"|REPLACE REJECTED"

    # ⚠ `Security Error` — the SANDBOX CONTAINMENT REFUSAL (§4DX round 2).
    #
    # `_get_safe_path` raises `ValueError("Security Error: …")` and TWELVE
    # `file_system` handlers catch it and return the bare message as a plain
    # str (read/write/replace/delete/copy/rename/list/search/inspect/
    # download×2/read_chunked). It matched neither regex: `_FAILURE_PREFIX_RE`
    # is anchored on `ERROR\b|Error\b` and this head starts with an "S".
    #
    # Measured consequence for `file_system(operation='write',
    # path='../evil.txt')`: the operation is mutating, so the loop took the
    # world-changed branch — `_failure_guard.note_world_changed()` cleared
    # every recorded pre-flight failure, `strikes.note_world_changed()`
    # wiped the loop-breaker's memory and decayed a strike, and the project
    # work_log recorded a file that was never written. A path-traversal
    # refusal — including the guard that stops an `rmtree` of the entire
    # workspace — was booked as a successful, world-changing write.
    #
    # `core/coding_executor.py` already hand-rolled
    # `head.startswith("security error")` for its own use: two
    # implementations of one decision, and the canonical one (this module,
    # whose docstring says "ONE HOME") did not have it.
    r"|Security Error\b"

    # ⚠ `Skipped:` / `NOOP:` / `Nothing recorded` / `Nothing to diff` WERE
    # ADDED HERE AND REVERTED THE SAME DAY. Recording the mistake because
    # the reasoning that put them in is seductive and will recur.
    #
    # The argument was: the tool wrote nothing, so it must not be credited
    # with a world change. True — and the wrong lever. Classifying them as
    # REJECTIONS also sets `may_record_as_applied = False`
    # (`outcome.py`: `not is_failure`), and `agent.py`'s idempotency ledger
    # is gated on exactly that:
    #
    #     if _is_idem_setter and _outcome.may_record_as_applied:
    #         executed_idempotent.add(a_hash)
    #
    # The idempotent setters — `update_profile` and
    # `knowledge_base insert_fact` (and, until §4TD, `learn_skill`) — are PRECISELY the producers of
    # `NOOP:`. Their no-op reply means "the state you asked for is already
    # there", which is the successful end state. Marked as a rejection, the
    # DURABLE ledger was never written, the guard never armed, and the model
    # re-issued the identical call every turn: measured 3 dispatches, three
    # strikes, and the loop-breaker firing with a steer that tells the model
    # the message "names exactly what is wrong with the arguments" and to
    # re-issue the same tool — the exact 9×-in-a-row `update_profile` loop
    # the ledger was built to stop.
    #
    # `Nothing to diff` was worse still: `tool_workspace` is documented
    # read-only, and that string is its CORRECT answer for an empty
    # watchlist — which is the live state of this box. It became a failure
    # banner, a strike, and a `turn outcome: failed` label feeding the bench
    # flywheel and the competence prior. Label noise manufactured from a
    # correct read.
    #
    # A no-op is a SUCCESS that changed nothing. If `world_changed` is ever
    # wrong for these, fix it where world-change is decided — not by
    # relabelling the result a refusal.

    # Argument refusals that never reach an action.
    r"|Unknown action\b)")


def result_is_rejection(text) -> bool:
    """Did the tool refuse to act, leaving the world untouched?

    A rejection is not a success and must never be credited as a world
    change, recorded as an applied idempotent write, or allowed to decay a
    strike. It is also not necessarily a `result_is_failure` — several are
    deliberately phrased as instructions.
    """
    return bool(_REJECTION_RE.match(str(text or "")))


# ── the exit code of an execute-SHAPED result ─────────────────────────────
#
# Five readers ran an UNANCHORED `EXIT CODE:\s*(\d+)` over the whole body
# (distill/outcome_heuristics, project_advancer ×2, registry, and
# composed_skills — removed §4TA) while the turn loop's own rule (core/agent.py, the
# "Process finished successfully." fix) already demanded a LINE-ANCHORED
# banner with execution framing. Measured 2026-09-20 (R4-1): a
# `manage_projects` status payload that QUOTES a past build — one JSON line
# holding `… --- EXECUTION RESULT --- EXIT CODE: 1 STDOUT/STDERR: …` — was
# booked as a failed manage_projects call by the corpus readers (3 of 2,005
# clean rows), feeding false failures to the learners. The turn loop's rule
# read the same rows correctly. One implementation now; 711/711 genuine
# execute results in the same corpus carry the banner at the START of a
# line, so no real exit code is lost. The anchor alone is the rule — an
# execution-framing requirement was tried and dropped: a pasted log carries
# the framing too, so it excluded nothing the anchor does not, while it
# contradicted eight existing pins of the contract (`"boom\nEXIT CODE: 127"`
# IS a failure).
_EXEC_EXIT_LINE_RE = re.compile(r"(?m)^[ \t]*EXIT CODE:[ \t]*(\d+)")
#: §4PH (R2-6): the job banner is the result's FIRST line (after the turn
#: loop's failure mark, when present) — a failing result that merely QUOTES
#: one mid-text must not read as its exit code
#: r3 (reader M3): `jobs(action='collect')` puts the banner under a
#: "Collected N finished job(s)" header, so a start anchor blinded every
#: reader to a collected job's code. LINE-anchored, and the framing that
#: comes FIRST wins: an execute result that merely QUOTES a job banner has
#: its own `EXIT CODE:` line above it.
_SANDBOX_JOB_EXIT_RE = re.compile(r"(?m)^[ \t]*\[sandbox job [^\]]*EXIT CODE:[ \t]*(\d+)")
_EXEC_FRAMING = ("STDOUT/STDERR:", "--- EXECUTION RESULT ---",
                 "--- COMMAND RESULT ---")


def exec_exit_code(text, *, require_framing: bool = False):
    """The exit code (int) of an execute-shaped result, else ``None``.

    Execute-shaped = the sandbox-job form ``[sandbox job … EXIT CODE: N]``,
    or an ``EXIT CODE: N`` banner at the START of a line. A payload that
    merely quotes such a banner inside a JSON string (one line, mid-line)
    or a sentence ("the log says EXIT CODE: 3") is not an execution result
    and reads ``None`` — the caller then falls through to its other evidence.

    ``require_framing=True`` is the turn loop's stricter contract for the
    USER-FACING fallback head (§4EC `TestExitBannerShape`): a non-execute
    tool's bare ``EXIT CODE: 1`` with no execution framing must not tell the
    user the command FAILED. The corpus/registry sniffers keep the
    anchor-only rule — eight of their pins say ``"boom\nEXIT CODE: 127"`` is
    a failure, and for a label that is the right call.
    """
    s = str(text or "")
    mj = _SANDBOX_JOB_EXIT_RE.search(s)
    m = _EXEC_EXIT_LINE_RE.search(s)
    if mj is not None and (m is None or mj.start() < m.start()):
        return int(mj.group(1))
    if m is None:
        return None
    if require_framing and not any(f in s for f in _EXEC_FRAMING):
        return None
    return int(m.group(1))


def result_is_failure(text) -> bool:
    """Does this tool result read as a failure to the turn loop?

    Every caller must use THIS, not a copy of the prefix tuple. The tuple
    was inlined at four sites and copied again into a test, so the test
    agreed with the loop about a contract neither of them shared with the
    nine tools that actually produce these strings.
    """
    return bool(_FAILURE_PREFIX_RE.match(str(text or "")))


def is_argument_error(text) -> bool:
    """True when a failure is about the CALL's arguments rather than the
    tool — recoverable by re-issuing corrected. One home: `format_failure_context`
    picks its wording from this, and the turn loop sizes the mixed-turn
    preview from it, so the two cannot disagree about what an argument
    error is."""
    return bool(_ARGUMENT_ERROR.search(str(text or "")))


def format_failure_context(error_text: str, failure_class: FailureClass, tool_name: str = "") -> str:
    """Format the failure for injection into the LLM context.

    * RETRYABLE: short notice that the failure is temporary (one re-issue may pass)
    * FATAL: clear stop signal with reason
    * DIAGNOSTIC: full error for self-correction
    """
    prefix = f"[Tool: {tool_name}] " if tool_name else ""
    # Argument errors first, for every class that is not a transient retry:
    # the recovery is a corrected re-issue whether the classifier called it
    # FATAL or could not place it at all.
    # RETRYABLE keeps its short "temporary — issue it once more" notice (an
    # argument hint would send the model to change a call that may simply
    # pass on a second try); DIAGNOSTIC
    # keeps its 2000-char "analyze and fix" budget, which a traceback
    # mentioning a required parameter would otherwise trade for a 500-char
    # nudge.
    if failure_class not in (FailureClass.RETRYABLE, FailureClass.DIAGNOSTIC) \
            and is_argument_error(error_text):
        return (f"{prefix}ARGUMENT ERROR — this call cannot succeed as "
                f"issued. Do NOT repeat it unchanged; re-issue the SAME "
                f"tool with the argument the error names: {error_text[:500]}")
    if failure_class == FailureClass.RETRYABLE:
        # §4NW: nothing retries it — "(will retry)" told the model the
        # system would, and it waited on a retry that never came
        return (f"{prefix}TRANSIENT ERROR — a temporary failure; the same call may work if "
                f"you issue it once more (nothing retries it for you): {error_text[:200]}")
    elif failure_class == FailureClass.FATAL:
        # An argument error is fatal for the call AS ISSUED, but the recovery
        # is to re-issue it corrected — the opposite of "do NOT retry this
        # tool call". That advice used to be accidentally right, because
        # errors of this shape named parameters the tool would not accept, so
        # no re-issue could work (the 2026-08-28 knowledge_base forget loop).
        # Now that such an error names an accepted parameter and carries a
        # worked call, a blanket stop signal is the only thing standing
        # between the model and the fix. Handled above; the class stays FATAL
        # so it never spends the transient retry budget.
        return f"{prefix}PERMANENT ERROR — do NOT retry this tool call: {error_text[:500]}"
    elif failure_class == FailureClass.DIAGNOSTIC:
        # Give the LLM the full error for self-correction, capped at reasonable size
        return f"{prefix}DIAGNOSTIC ERROR — analyze and fix:\n{error_text[:2000]}"
    else:
        return f"{prefix}ERROR: {error_text[:500]}"


def summarize_multi_op_outcomes(op_outcomes) -> str:
    """Aggregate a turn's per-call results into one explicit summary.

    The agent emits one tool call per id, so "delete A and B" becomes two
    calls. When one succeeds and one fails, the loop used to book the whole
    turn as a single undifferentiated failure and inject a generic
    diagnostic that named only the *last* error — the model never saw a
    clean "A deleted, B not found" picture and would drift onto stale
    context. This produces that picture.

    ``op_outcomes`` is a list of dicts ``{"tool": str, "ok": bool,
    "preview": Optional[str]}``. Returns "" when there is nothing worth
    aggregating (0–1 ops, or every op the same outcome with a single op),
    so single-call failures keep their existing terse diagnostic.
    """
    if not op_outcomes or len(op_outcomes) < 2:
        return ""
    # A STILL-RUNNING call is neither. Listing it under SUCCEEDED told the
    # model "this DID take effect — do NOT retry it" about work that had not
    # happened yet, in the one message that calls itself AUTHORITATIVE.
    running_ops = [o for o in op_outcomes if o.get("unresolved")]
    # §4RZ step 5: stopped by the user — not done, not failed, not running
    stopped_ops = [o for o in op_outcomes if o.get("interrupted")]
    # §4SX D5 review r5: a job that finished with NO recorded exit code is neither — listing it under
    # SUCCEEDED told the model "do NOT report it as failed" about a build whose output showed the error
    unknown_ops = [o for o in op_outcomes if o.get("exit_unknown") and not o.get("interrupted")]
    # review 11-05 R-m11: no answer / not verified — whether it took effect is unknown, and it is NOT running work
    unanswered_ops = [o for o in op_outcomes if o.get("unanswered") and not o.get("interrupted")]
    op_outcomes = [o for o in op_outcomes if not o.get("unresolved") and not o.get("interrupted")
                   and not o.get("exit_unknown") and not o.get("unanswered")]
    stopped = ("  STOPPED BY THE USER (not done — do NOT report these as done; run them "
               "again only if the user asks): "
               + "; ".join(str(o.get("tool", "?")) for o in stopped_ops) + "\n") if stopped_ops else ""
    if unknown_ops:
        stopped += ("  FINISHED, EXIT CODE NOT RECORDED (not a verdict — judge each by its output): "
                    + "; ".join(str(o.get("tool", "?")) for o in unknown_ops) + "\n")
    if unanswered_ops:
        stopped += ("  NO ANSWER / NOT VERIFIED (it may or may not have taken effect — check its status before "
                    "repeating it; do NOT report it as done): "
                    + "; ".join(str(o.get("tool", "?")) for o in unanswered_ops) + "\n")
    ok_ops = [o for o in op_outcomes if o.get("ok")]
    failed_ops = [o for o in op_outcomes if not o.get("ok")]
    # A turn carrying in-flight work is worth summarising even when the
    # RESOLVED calls are uniform — "do NOT re-dispatch these" is the whole
    # point, and filtering them out before the mixed-outcome gate below made
    # it unreachable in 4 of 5 shapes.
    if running_ops and not (ok_ops and failed_ops):
        _r = "; ".join(str(o.get("tool", "?")) for o in running_ops)
        # review r6: an exit-unknown collect finished too (its own line below says it has no verdict)
        _done = "; ".join(str(o.get("tool", "?")) for o in op_outcomes + unknown_ops) or "none"
        return (f"MULTI-STEP OUTCOME — {len(running_ops)} call(s) STILL "
                f"RUNNING, {len(op_outcomes) + len(unknown_ops)} finished.\n"
                f"  STILL RUNNING (no verdict yet — do NOT re-dispatch, and "
                f"do NOT report these as done): {_r}\n"
                f"  FINISHED: {_done}\n{stopped}\n")
    if unanswered_ops and not (ok_ops and failed_ops):
        # review 11-05 R-m11: these were "STILL RUNNING" before — the summary still names them, truthfully
        _done = "; ".join(str(o.get("tool", "?")) for o in op_outcomes + unknown_ops) or "none"
        return (f"MULTI-STEP OUTCOME — {len(unanswered_ops)} call(s) WITHOUT AN ANSWER, "
                f"{len(op_outcomes) + len(unknown_ops)} finished.\n"
                f"  FINISHED: {_done}\n{stopped}\n")
    # Only worth a summary when the turn was MIXED — a uniform all-fail turn
    # is served fine by the normal diagnostic.
    if not ok_ops or not failed_ops:
        return ""
    succeeded = "; ".join(o.get("tool", "?") for o in ok_ops)

    def _one(o):
        text = (o.get("preview") or "failed").strip()
        # ONE budget decision, here. The turn loop sizes `preview` with the
        # same predicate, and re-cutting at a flat 140 made that widening
        # dead code: an argument error's worked call sits at the END of the
        # message, so the model still read "…filename to erase. Worked " and
        # nothing more — the exact symptom the widening was for.
        return f"{o.get('tool', '?')}: {text[:300 if is_argument_error(text) else 140]}"

    failed = "; ".join(_one(o) for o in failed_ops)
    running = ""
    if running_ops:
        running = ("  STILL RUNNING (no verdict yet — do NOT re-dispatch, "
                   "and do NOT report these as done): "
                   + "; ".join(str(o.get("tool", "?")) for o in running_ops)
                   + "\n")
    # §4WH (req 201f36c9): "Report exactly what succeeded and what failed, then stop" stood here for every
    # mixed batch — after a task_add refused for a missing argument the model spent 17 s deciding whether it
    # was allowed to send the corrected call. A refused call did nothing, so the corrected one may go.
    if any(o.get("refused") or is_argument_error(o.get("preview")) for o in failed_ops):
        ending = ("A call the tool REFUSED did nothing: when its message says what was wrong with the call "
                  "(a missing or wrong argument), send that ONE call again, corrected, and carry on. "
                  "Otherwise report exactly what succeeded and what failed, then stop.")
    else:
        ending = "Report exactly what succeeded and what failed, then stop."
    return (
        f"MULTI-STEP OUTCOME — {len(ok_ops)} of {len(op_outcomes)} call(s) "
        f"SUCCEEDED, {len(failed_ops)} FAILED.\n"
        f"  SUCCEEDED: {succeeded}\n"
        f"  FAILED: {failed}\n"
        f"{running}"
        f"{stopped}"
        "The successful operations DID take effect — do NOT retry them or "
        "report them as failed. This live outcome is AUTHORITATIVE over any "
        f"prior context, memory, or system-state hint. {ending}\n\n"
    )


# Per-tool fallback hints. Maps a (tool_name, error_pattern_substring) →
# concrete remediation hint that the agent loop can inject into context as
# a follow-up nudge after a failure. The mapping is intentionally tiny and
# specific — broad hints for everything are noise.
_FALLBACK_HINTS = {
    "execute": [
        ("ModuleNotFoundError", "If the missing module is a file of yours, do not install anything: run from its folder (`cd <folder> && python3 …`) or add that folder to sys.path — a folder whose name has a hyphen cannot be imported as a package. If it is a third-party package, install it with execute(command='pip install <pkg>')."),
        ("ImportError", "Check the spelling of the module and of the name imported from it. If it's a third-party package, install it via execute(command='pip install <pkg>')."),
        ("FORBIDDEN IMPORT", "You tried to import a Native JSON Tool as a Python module. Stop writing Python and call the JSON tool directly."),
        ("PermissionError", "The sandbox blocked this operation. Use file_system instead of raw OS calls, and avoid touching paths outside /workspace."),
        ("Syntax Error", "Re-read the script you submitted; the parser rejected it. Most common cause is unbalanced quotes/brackets or a stray markdown fence."),
        ("Kernel Timeout", "The Jupyter kernel exceeded 5 minutes. Split the work into smaller chunks or drop stateful=True for a fresh process."),
        ("command not found", "The sandbox container is minimal — that utility isn't installed. Check availability first with `command -v <tool>`, then use a built-in equivalent: a byte peek → `od -A x -t x1z <f>` (or python3 with open(...,'rb')); text processing → python3."),
    ],
    "file_system": [
        ("not found", "The path doesn't exist. Run file_system(operation='list_files') to see what IS in the sandbox before re-trying."),
        ("MANDATORY", "You omitted a required parameter. Re-read the tool schema and re-issue the call with the missing field."),
        ("binary file", "This file is binary. Use vision_analysis (for images) or download/inspect via execute() instead of read."),
        ("too large", "The file exceeds the read limit. Use operation='read_chunked' with page=1, or operation='search' to find the specific line you need."),
    ],
    # §4UY N1: NO entry for an internet tool (`link_grounding.RESEARCH_TOOLS` — their failure results name
    # their own next step; tests/test_4uy_internet.py enumerates both tables). The web_search pair matched
    # the words "captcha page" inside a TRANSPORT failure and told the model to shorten a query the
    # message had just said rewording cannot fix (10 of 10 live transport failures carried it).
    "vision_analysis": [
        # §4LM's remote-404 entry is gone (§4QE): the tool's own 404 result
        # now carries that advice, and never says "Client error" any more.
        ("error: file '", "The image path doesn't exist in the sandbox. Use file_system(operation='list_files') to verify the filename first."),
    ],
    # `system` is the synthetic tool name used when the XML/JSON tool-call
    # parser rejects the model's output. The most common root cause is a
    # `<parameter name="content">` body that itself contains literal
    # `</parameter>`, unescaped angle brackets, or embedded JSON — the
    # regex-based parser truncates early. CDATA wrapping is the cleanest
    # fix; heredoc-via-execute is the bulletproof fallback.
    "system": [
        ("invalid or contained broken JSON", "Wrap the offending parameter body in `<![CDATA[ ... ]]>` so the parser tolerates literal `</parameter>`, `<`, `>`, JSON, and quotes. If the issue persists, write the file via `execute(command=\"cat > path <<'EOF'\\n...\\nEOF\")` instead of file_system.write."),
        ("ESCAPE HATCH", "You are in a parse-error loop. Switch tool-call shape — use CDATA wrapping, a heredoc via `execute`, or split the write into multiple smaller `replace` operations."),
    ],
}


def get_fallback_hint(tool_name: str, error_text: str) -> str | None:
    """Return a concrete remediation hint for a known (tool, error) pair, or None.

    The agent loop calls this after a tool failure to enrich the context
    injection with actionable advice. Returns the FIRST matching hint
    string, or None if neither the tool nor the error pattern matches.

    Pattern match is case-insensitive substring against `error_text`.
    """
    if not tool_name or not error_text or not isinstance(error_text, str):
        return None
    hints = _FALLBACK_HINTS.get(tool_name)
    if not hints:
        return None
    et_lower = error_text.lower()
    for needle, hint in hints:
        if needle.lower() in et_lower:
            return hint
    return None
