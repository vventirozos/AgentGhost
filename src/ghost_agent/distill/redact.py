"""Trajectory redaction.

Ghost's sandbox output genuinely does contain sensitive material — API
keys, Tor circuit identifiers, absolute paths pointing at the operator's
home directory, Slack tokens. Even though the trajectory store is
local-only, redacting at write time means:

  1. The on-disk corpus is safe to hand to a future training script
     (SFT / GRPO) without re-scanning.
  2. If the trajectory store is ever accidentally copied off the box
     (backup, mis-configured sync), the blast radius is much smaller.

Patterns are opinionated but conservative: prefer false positives
(redacting something that wasn't actually a secret) over false negatives
(leaking a real one).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Pattern, Tuple, Union

from .schema import Trajectory


# Each pattern is a (name, regex, replacement) triple. `name` is used
# only for observability — counting how often each rule fires. The
# replacement is either a plain string or a match-callable (re.sub
# accepts both) — the callable form lets a rule validate the match
# before committing to the rewrite (see the Luhn-gated credit-card rule).
_BuiltinRule = Tuple[str, Pattern[str], Union[str, Callable[["re.Match[str]"], str]]]


# Words that precede a dotted-numeric run which is NOT a host. `7.2.1.2` is a
# structurally valid dotted quad, so no pattern can separate it from an
# address — the context can. These are the false-positive classes MEASURED in
# the live corpus (the PostgreSQL manual is a known RAG source), encoded the
# same way `_BENIGN_COMPOUND_KEYS` encodes its own.
# Deliberately ONLY document-structure and versioning words. `rule`, `item`,
# `step`, `table` and bare `v` were here and were removed: each doubles as a
# plausible config KEY (`rule: 10.0.0.5`), so keeping them traded a corrupted
# manual section number for a leaked host. When the two error directions
# conflict in a redactor, the leak is the one that matters.
_IPV4_NON_HOST_CUES = (
    "section", "chapter", "figure", "appendix", "clause",
    "version", "release", "rev",
)

# `Name/1.2.3.4` is a version only for these names. Everything else before a
# `/` is treated as a path segment and the quad is redacted — see
# `_ipv4_repl`. Kept short and explicit on purpose: the one measured false
# positive was a Chrome UA inside stored Python source, and guessing at the
# shape instead of the name is what leaked real hosts.
_UA_PRODUCT_TOKENS = frozenset((
    "mozilla", "chrome", "chromium", "safari", "firefox", "edge", "edg",
    "opera", "applewebkit", "gecko", "webkit", "trident", "msie",
    "curl", "wget", "python-requests", "okhttp", "httpx", "urllib",
    "postman", "insomnia", "node-fetch", "axios", "go-http-client",
))


def _ipv4_repl(m) -> str:
    """Redact a dotted quad unless the context says it is not a host.

    A quad preceded by `/` is redacted, FULL STOP, unless the token before
    the slash is a known user-agent product name. `/` must not simply be
    excluded by a lookbehind — doing that spared `http://<host>`,
    `https://<host>:8080/api` and `/var/log/<host>.log`.

    The first attempt at the exception was structural ("a product token is a
    word not itself preceded by a separator") and leaked broadly: any path
    segment containing `-`, `_`, `.` or `:` defeated it, so
    `/var/log/my-app/10.0.0.9`, `http://example.com/10.0.0.9` and
    `/opt/ghost_agent/10.0.0.9` all passed through verbatim — 36 of 83 real
    directories on the live box were leak-triggering prefixes, and a path
    segment of 39+ chars leaked regardless of content. There is no
    structural difference between `logs/10.0.0.9` and `Chrome/120.0.0.0`;
    only the NAME distinguishes them. So the exception is an explicit
    allowlist, and everything not on it is treated as a host.

    That deliberately re-corrupts nothing measured except unknown product
    tokens, and it errs toward redaction: a false positive mangles stored
    text, a false negative publishes an address.
    """
    head = m.string[:m.start()]
    # Never scan across a line break: `rstrip()` used to eat `\n`, so a
    # markdown heading ("## Section\n10.0.0.9") suppressed redaction on the
    # NEXT line. A cue only speaks for its own line.
    line = head.rsplit("\n", 1)[-1][-60:]
    if line.endswith("/"):
        stem = line[:-1]
        word = ""
        for ch in reversed(stem):
            if ch.isalnum():
                word = ch + word
            else:
                break
        return (m.group(0) if word.lower() in _UA_PRODUCT_TOKENS
                else "<REDACTED_IP>")
    # Last alphabetic token before the match, ignoring punctuation/space.
    tail = line.rstrip()
    tail = tail.rstrip(".:#§-_ \t")
    word = ""
    for ch in reversed(tail):
        if ch.isalpha():
            word = ch + word
        elif word:
            break
        else:
            break
    if word.lower() in _IPV4_NON_HOST_CUES:
        return m.group(0)
    return "<REDACTED_IP>"


def _luhn_ok(digits: str) -> bool:
    """True when `digits` passes the Luhn checksum (every real PAN does)."""
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _redact_cc_if_luhn(m: "re.Match[str]") -> str:
    """Redact a 13-19 digit run ONLY when it Luhn-validates.

    A bare digit-run rule redacted every bigint id / sequence value /
    epoch-millis literal that wandered through a trajectory, corrupting
    the stored SQL/code corpus. Real card numbers always pass Luhn;
    arbitrary numeric literals pass ~10% of the time — so this keeps
    every true positive while dropping ~90% of the false ones.
    """
    return "<REDACTED_CC>" if _luhn_ok(re.sub(r"\D", "", m.group(0))) else m.group(0)

# ── credential-bearing URL query parameters ───────────────────────────────
# `form_secret_assignment` below deliberately refuses a bare `key=` — in
# prose `key: value` is almost never a secret, and redacting it would eat
# ordinary log lines. Inside a query string that reasoning inverts: `?key=`
# is exactly how this system authenticates a browser page load, a PWA
# manifest and a WebSocket upgrade (a browser cannot set a header on a
# top-level navigation), so a bare `key` there IS the master credential.
#
# Found 2026-08-29 (§4DW): the master key stood in cleartext in four 0644
# files — 44 hits in ghost-client.err, 40 in ghost-client.log, 35 in a
# sandbox service's access log, 1 in last_config.json — every one written
# through a path that had already called redact_text. The redactor was
# running; this shape simply was not in its table.
#
# ⚠ MATCHED ON THE DECODED NAME. The first version of this rule spelled the
# names literally in the pattern, and `?%6bey=<64 chars>` sailed straight
# through it — while Starlette percent-DECODES parameter names, so that
# spelling authenticates perfectly and uvicorn logs the raw form. A guard
# that reads the name differently from the router that honours it is not a
# guard. Decoding here means every encoding of the same name is covered.
_QS_SECRET_NAMES = frozenset({
    "key", "apikey", "api_key", "accesskey", "access_key",
    "token", "accesstoken", "access_token", "auth", "authorization",
    "secret", "password", "passwd", "pwd", "sig", "signature", "session",
    "sessionid", "session_id", "credential", "credentials",
})

# One parameter of a query string: the leading `?`/`&`, the raw name, and the
# value. The value class excludes `,` and `;` as well as whitespace and
# quoting, so redacting a parameter cannot swallow the NEXT field of a
# comma-separated or repr-style log line (it used to: `?key=SEC, status=200`
# came back as `?key=<REDACTED> status=200`, losing the comma and the
# structure around it).
_QS_PARAM_RE = re.compile(r"([?&])([^=&\s\"'<>\]}]+)=([^&\s\"'<>\]},;]*)")


def _redact_qs_if_secret(m: "re.Match[str]") -> str:
    """Redact one query parameter iff its DECODED name is a credential."""
    from urllib.parse import unquote_plus
    raw_name = m.group(2)
    try:
        name = unquote_plus(raw_name).strip().lower().replace("-", "_")
    except Exception:  # noqa: BLE001 — a redactor must never raise
        name = raw_name.lower()
    if name in _QS_SECRET_NAMES or name.replace("_", "") in _QS_SECRET_NAMES:
        return f"{m.group(1)}{raw_name}=<REDACTED>"
    return m.group(0)


# Prose credentials: "the wifi password is Zebra-Qu1lt-8817", "my passphrase
# was …", "the API token: …" — the way an operator TYPES a secret into chat,
# with a word ("is", "was") where every rule above expects `=`/`:`. Measured
# 2026-09-20 (R2-7): a probe turn carrying three secrets left the two
# key-SHAPED ones redacted and the spoken one in ghost-agent.log and a
# trajectory. The name is present; only the separator was foreign to the
# table. To keep "the password is wrong" / "the token is expired" readable
# the VALUE must look like a secret: 8+ chars, at least one digit and one
# letter, and not a bare dictionary word.
_PROSE_SECRET_RE = re.compile(
    r"(?i)\b((?:pass(?:word|phrase|code)|secret|token|api[ _-]?key|"
    r"access[ _-]?key|pin[ _-]?code|credentials?)\b[ \t]+"
    r"(?:is|was|are|were|=|:)?[ \t]*[\"'`]?)([^\s\"'`,;]+)")


def _redact_prose_secret(m: "re.Match[str]") -> str:
    """Redact the value after a spoken credential name iff it has secret
    shape; leave ordinary prose ("the password is wrong") untouched."""
    value = m.group(2).rstrip(".!?)")
    trail = m.group(2)[len(value):]
    if _is_code_value(m.group(2)):                  # §4SH r2: `password = sys.argv[1]` is code
        return m.group(0)
    has_digit = any(ch.isdigit() for ch in value)
    has_alpha = any(ch.isalpha() for ch in value)
    if len(value) >= 8 and has_digit and has_alpha:
        return f"{m.group(1)}<REDACTED>{trail}"
    return m.group(0)


# §4SH (req cb27058e): in CODE the "value" after a secret-ish name is often
# code, not a secret — `case 'pwd': print('/home/ghost')` was recorded as
# `case 'pwd': <REDACTED>'/home/…')`, so the trajectory no longer held what
# was written. r2: shape rules leaked both ways (`Sunshine(Summer)!` kept,
# `sys.argv[1]` redacted), so a value is spared only as a call or index on a
# KNOWN code root, or a bare type word; anything else is redacted.
_CODE_ROOTS = frozenset({
    "print", "input", "getpass", "os", "sys", "environ", "getenv", "secrets", "base64", "hashlib",
    "hmac", "json", "uuid", "random", "crypto", "process", "self", "this", "cls", "config", "settings",
    "args", "kwargs", "request", "req", "res", "response", "params", "options", "opts", "env", "str",
    "int", "bytes", "Optional", "Union", "List", "Dict", "Literal", "Field", "SecretStr", "keyring",
    "localStorage", "sessionStorage", "document", "window", "console",
})   # no bare verbs (`get(`, `load(`): "my password is get(x7Y9z2q)" is a password
_CODE_VALUE_RE = re.compile(r"^([A-Za-z_$][\w$]*)(?:\.[A-Za-z_$][\w$]*)*[(\[]")
_TYPE_WORD_RE = re.compile(
    r"^(?:str|int|float|bool|bytes|None|null|undefined|true|false|True|False|string|number|any|SecretStr)[;)\]]*$")
#: r4: an attribute on a known root (`self.password`, `args.token`, `process.env.PW`)
_CODE_ATTR_RE = re.compile(r"^([A-Za-z_$][\w$]*)(?:\.[A-Za-z_$][\w$]*)+[;)\]]*$")


def _is_code_value(v: str) -> bool:
    if _TYPE_WORD_RE.match(v):                   # r4: before the `;` rule — `password: string;`
        return True
    if ";" in v or "=" in v:                     # r3: `env[k];secret=AbC123` carries a second pair
        return False
    m = _CODE_VALUE_RE.match(v) or _CODE_ATTR_RE.match(v)
    return bool(m and m.group(1) in _CODE_ROOTS)


def _names_itself(name_part: str, v: str) -> bool:
    """r3: `password=password`, `login(…, password=password)` — the value is
    the variable again, never a secret (they were redacted, so trajectories lost the code)."""
    name = re.sub(r"[\"'\s=:]+$", "", name_part).rsplit(".", 1)[-1].lower()
    return bool(name) and v.rstrip(")];").lower() == name


def _redact_form_secret(m: "re.Match[str]") -> str:
    """Redact the value of a `name: value` / `name=value` credential pair
    unless the value is code (a call or index on a known root, a type word)."""
    v = m.group(2)
    lead = v[:len(v) - len(v.lstrip("="))]      # r4–r6: `password==x`, `secret:=x`, `a === b` — judge x
    rest = v[len(lead):]
    if not rest:                                 # `if password == confirm`: a comparison
        return m.group(0)
    if _is_code_value(rest) or _names_itself(m.group(1), rest):
        return m.group(0)
    return f"{m.group(1)}{lead}<REDACTED>"


_BUILTIN_RULES: List[_BuiltinRule] = [
    # PEM private-key blocks (multi-line) — most specific, run first so the
    # whole block collapses before any sub-pattern nibbles at it.
    ("pem_private_key", re.compile(
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----"
        r"[\s\S]+?-----END (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----"
    ), "<REDACTED_PRIVATE_KEY>"),

    # Authorization headers (HTTP header form + JSON form). All schemes:
    # Basic carries reversible base64(user:pass), Token/Digest carry
    # credentials too — a Bearer-only rule leaked every other scheme.
    ("auth_header", re.compile(
        r"(?i)(authorization\"?\s*:\s*\"?)((?:bearer|basic|token|digest)\s+[^\s\"',]+)"
    ), r"\1<REDACTED_BEARER>"),

    # JWTs (header.payload.signature, all base64url).
    ("jwt", re.compile(
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
    ), "<REDACTED_JWT>"),

    # Anthropic keys FIRST (more specific) so they get their own label
    # before the generic openai `sk-` rule would swallow them.
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}"), "<REDACTED_API_KEY>"),
    # OpenAI / generic `sk-` (hyphen) prefixed keys.
    # §4MI: a left boundary — without it `…collaborative-ta|sks-…` and
    # `…elon-mu|sk-…` URL slugs were 5 of 7 "keys" in a week's corpus
    ("openai_key", re.compile(r"(?<![A-Za-z0-9/_.-])sk-[A-Za-z0-9_\-]{16,}"), "<REDACTED_API_KEY>"),
    # Stripe secret/restricted keys (underscore form — NOT caught by sk-).
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"), "<REDACTED_API_KEY>"),
    # Google API keys.
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "<REDACTED_API_KEY>"),

    # Slack tokens (bot/app/user/legacy).
    ("slack_bot_token", re.compile(r"xoxb-[0-9A-Za-z\-]{10,}"), "<REDACTED_SLACK_TOKEN>"),
    ("slack_app_token", re.compile(r"xapp-[0-9A-Za-z\-]{10,}"), "<REDACTED_SLACK_TOKEN>"),
    ("slack_user_token", re.compile(r"xox[pasr]-[0-9A-Za-z\-]{10,}"), "<REDACTED_SLACK_TOKEN>"),

    # GitHub tokens: classic ghp_/gho_/ghu_/ghs_ AND fine-grained github_pat_.
    ("github_finegrained_pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "<REDACTED_GITHUB_PAT>"),
    ("github_pat", re.compile(r"gh[posu]_[A-Za-z0-9]{20,}"), "<REDACTED_GITHUB_TOKEN>"),

    # AWS access key IDs.
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<REDACTED_AWS_KEY>"),

    # Credentials embedded in a DB / broker connection URI: redact only the
    # password between `user:` and `@host` (host/scheme are topology, not secret).
    # Username is OPTIONAL (`*` not `+`): the canonical Redis requirepass
    # form is `redis://:password@host` with an empty user — requiring a
    # username char leaked exactly that form.
    ("conn_uri_password", re.compile(
        r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|mssql)://[^\s:\"'/]*:)"
        # Password runs up to the `@` delimiter. The old class excluded `:`
        # and `/`, so a password CONTAINING either (`admin:aB/cD3f@host`, a
        # base64/colon-bearing password) truncated the match before `@`, the
        # rule failed to fire, and the credential leaked verbatim into the
        # corpus. Only whitespace / quotes / the `@` delimiter now terminate it.
        r"([^\s\"'@]+)(@)"
    ), r"\1<REDACTED>\3"),

    # Named secret env-var assignments (NAME=value or "NAME": "value").
    # The `\"?` BEFORE the separator is load-bearing: in the JSON form the
    # key's closing quote sits between the name and the colon, and without
    # it `{"GHOST_API_KEY": "..."}` never matched — leaking exactly the
    # named, non-self-identifying secrets (AWS secret keys have no prefix)
    # this rule exists for.
    ("env_assignment_secret", re.compile(
        r"((?:GHOST_API_KEY|SLACK_BOT_TOKEN|SLACK_APP_TOKEN|OPENAI_API_KEY|ANTHROPIC_API_KEY|HF_TOKEN|HUGGINGFACE_TOKEN|AWS_SECRET_ACCESS_KEY|GITHUB_TOKEN|GH_TOKEN|GOOGLE_API_KEY|STRIPE_SECRET_KEY)\"?\s*[=:]\s*\"?)[^\s\"',]+",
    ), r"\1<REDACTED>"),

    # Generic ALL-CAPS secret-shaped env assignment (…KEY/TOKEN/SECRET/
    # PASSWORD/PASSWD/CREDENTIAL = value). Prefers false positives.
    # Same optional closing quote before the separator as above.
    ("generic_secret_assignment", re.compile(
        r"\b([A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)S?)(\"?\s*[=:]\s*\"?)([^\s\"',]+)"
    ), r"\1\2<REDACTED>"),

    # JSON-style "api_key": "..." / "token": "...". MUST run before
    # form_secret_assignment: on a double-quoted JSON pair the form
    # rule's value charset stops at the first escaped quote
    # (`"a\"b_secret"` → redacts only `a\`, leaks the tail), while this
    # rule's escape-aware value body consumes the whole string.
    ("json_secret_field", re.compile(
        # Value body tolerates escaped quotes (`"a\"b_secret"`): the old
        # `[^"]+` stopped at the first inner quote, redacting only `a\` and
        # leaking the rest.
        r'("(?:api[_-]?key|access[_-]?token|secret[_-]?key|auth[_-]?token|password|passwd|client[_-]?secret|refresh[_-]?token)"\s*:\s*")(?:\\.|[^"\\])+(")',
        re.IGNORECASE,
    ), r"\1<REDACTED>\2"),

    # Lowercase / mixed-case secret assignments: form/query-string bodies
    # (`client_secret=…`), YAML/config style (`password: hunter2`,
    # `api_key: sk_live_…`) and spaced prose (`db_password = hunter2`).
    # OAuth token exchanges and login form posts are conventionally
    # lowercase; the ALL-CAPS rule above and the quoted-JSON rule above
    # both miss these spellings. Only names ENDING in a word from the
    # sensitive list fire — a bare `key: value` never matches. `pwd`/`auth`
    # need a `_`/`-` boundary (or to stand alone) so prose like
    # `oauth: client_credentials` isn't redacted. Separators stay on one
    # line ([ \t], not \s) so a name at end-of-line can't eat the next line.
    ("form_secret_assignment", re.compile(
        r"(?i)\b((?:[a-z0-9_\-]*"
        r"(?:password|passwd|secret|token|api_key|apikey|access_key|private_key|ghost[_\-]?key)"
        r"|(?:[a-z0-9_\-]+[_\-])?(?:pwd|auth))"
        r"[\"']?[ \t]*[=:][ \t]*[\"']?)([^\s&\"',]+)"
    ), _redact_form_secret),

    # Credential-bearing URL QUERY PARAMETERS. `form_secret_assignment`
    # above deliberately refuses a bare `key=` — in prose `key: value` is
    # almost never a secret, and redacting it would eat ordinary log lines.
    # Inside a query string that reasoning inverts: `?key=` is exactly how
    # this system authenticates a browser page load, a PWA manifest and a
    # WebSocket upgrade (a browser cannot set a header on a top-level
    # navigation), so a bare `key` there IS the master credential.
    #
    # Found 2026-08-29 (§4DW): the master key stood in cleartext in four
    # 0644 files — 44 hits in ghost-client.err, 39 in ghost-client.log, 35
    # in a sandbox service's access log, 1 in last_config.json — every one
    # of them written through a path that had already called redact_text.
    # The redactor was running; this shape simply wasn't in its table.
    # Anchored to [?&] so it can only fire inside a query string.
    ("url_query_secret", _QS_PARAM_RE, _redact_qs_if_secret),

    # Spoken form — see `_PROSE_SECRET_RE` above. Runs AFTER the
    # assignment rules so an already-`<REDACTED>` value is not re-matched
    # (the placeholder has no digit and never qualifies anyway).
    ("prose_secret", _PROSE_SECRET_RE, _redact_prose_secret),

    # .onion hostnames
    ("tor_onion", re.compile(r"\b[a-z2-7]{16,56}\.onion\b"), "<REDACTED_ONION>"),

    # Absolute /Users/<name>/ paths — replace the name segment only
    ("macos_home", re.compile(r"/Users/[^/\s\"':]+"), "/Users/<user>"),

    # Absolute /home/<name>/ paths
    ("linux_home", re.compile(r"/home/[^/\s\"':]+"), "/home/<user>"),

    # Email addresses (fairly conservative — requires real-looking TLD chars)
    ("email", re.compile(
        r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}"
    ), "<REDACTED_EMAIL>"),

    # IPv4 addresses outside loopback. Loopback is kept readable for debugging.
    #
    # STRUCTURE GUARD (added after measuring the live corpus): the sibling
    # `credit_card` rule got a Luhn check and `phone` got a separator
    # requirement precisely to stop numeric false positives corrupting stored
    # text — `ipv4` had neither, and most of the 41 live `<REDACTED_IP>` hits
    # were NOT hosts. It ate PostgreSQL manual section numbers ("see Section
    # 7.2.1"), a Chrome UA version inside stored Python source
    # ("Chrome/120.0.0.0"), part of a loopback ("127.0.0.1" -> the last octet),
    # and digits inside an opaque CDN token.
    #
    # (An earlier version of this comment said "33 of 41". Re-measured
    # 2026-08-04 by classifying every marker: the split is ~22 non-host /
    # ~19 host-shaped, and of those only one — 192.168.215.2, in the Flask
    # `* Running on` line — is a genuine host on this box; the rest are
    # synthetic fixture addresses from coding exercises. The false-positive
    # problem was real; its size was overstated.)
    #
    # The guards, all cheap and all lossless for real addresses:
    #   * not preceded by a digit or a dot — kills the tail of a longer
    #     dotted-numeric run (section numbers, version strings, and
    #     "127.0.0.1" whose 127. prefix the negative lookahead already spares).
    #     Slash and hyphen were in this class and were REMOVED: they leaked
    #     every URL host, every path-embedded address, and the second address
    #     of an "a-b" range. Those shapes are now separated by context in
    #     `_ipv4_repl`, which is where a judgement call belongs;
    #   * not followed by a dot+digit — kills "1.2.3.4.5" style enumerations;
    #   * at least one octet > 255-impossible-as-a-version, i.e. reject the
    #     all-small-numbers shape that version strings take, UNLESS it is
    #     preceded by an address-ish cue. Rather than guess, require that the
    #     match is not immediately inside a word character on either side.
    ("ipv4", re.compile(
        # No leading `\b`. `(?<![\d.])` already prevents matching the tail of
        # a longer dotted-numeric run, and the word boundary additionally
        # required a NON-word char before the first octet — which a
        # JSON-escaped newline does not provide. Measured on the live corpus:
        # `"STDOUT/STDERR:\\n10.0.0.2 12\\n10.0.0.4 11..."` left seven
        # addresses in the clear, because the `n` of the literal `\n` escape
        # is a word character. Serialized tool output is exactly where
        # addresses live.
        r"(?<![\d.])"
        r"(?!127\.)(?!0\.0\.0\.0\b)"
        r"((?:25[0-5]|2[0-4]\d|[01]?\d\d?)"
        r"(?:\.(?:25[0-5]|2[0-4]\d|[01]?\d\d?)){3})\b"
        r"(?![\d.]*\d)"
    ), _ipv4_repl),

    # IPv6 addresses: full form (>=4 hextet groups so `::1` loopback stays
    # readable) PLUS `::`-compressed forms — most real-world IPv6 is
    # compressed (`2001:db8::8a2e:370:7334`), and the full-form-only rule
    # leaked all of them. Bare `::1` still stays readable (the compressed
    # alternative needs at least one hextet before the `::`).
    ("ipv6", re.compile(
        r"\b(?:(?:[0-9A-Fa-f]{1,4}:){3,7}[0-9A-Fa-f]{1,4}"
        r"|(?:[0-9A-Fa-f]{1,4}:)+:(?:[0-9A-Fa-f]{1,4}:)*[0-9A-Fa-f]{1,4})\b"
    ), "<REDACTED_IP>"),

    # Phone numbers and credit-card numbers (ported from the selfhood diary
    # redactor so the higher-stakes corpus is at least as strict as the diary).
    # Credit cards are Luhn-gated (see _redact_cc_if_luhn) so bigint ids and
    # other long numeric literals in stored SQL/code survive intact.
    # Letter-excluding boundaries: a 13-19 digit run INSIDE a longer
    # alphanumeric token (32-hex trajectory/request ids) is an identifier,
    # not a card — Luhn alone passes ~10% of those and the redaction
    # corrupts referential ids downstream.
    # The DOT matters, but ASYMMETRICALLY. A long float in stored JSON —
    # e.g. `"ballY": 1863.6640967916142` — has a 13+ digit run after the
    # decimal point that passes Luhn ~10% of the time, and redacting it
    # corrupts the record. So a dot BEFORE the run disqualifies it.
    # After the run the guard must be `(?!\.\d)`, not `(?!\.)`: a plain
    # trailing-dot veto let a card at the end of a sentence — "my card is
    # 4111111111111111." — escape redaction ENTIRELY, which is the failure
    # direction that actually matters here. `\.\d` still vetoes the other
    # float shape (`12345678901234.5`).
    # Boundaries also exclude `-`, `_` and `|`. Luhn passes ~10% of long
    # digit runs by chance, and the corpus is full of them INSIDE delimited
    # identifiers — measured, 95 of 147 Luhn-valid runs in the live corpus
    # were redacted and NONE was a card:
    #   `unsplash.com/photo-1504567991286-3a325b4b0e98`  (53 occurrences)
    #   `1785569266492|E105|START|5`                     (epoch-millis logs)
    #   `linkedin.com/.../activity-7395082818684583936-PW89`
    # A real PAN is written after a space, `:` or start-of-line, never
    # welded into a hyphen- or pipe-delimited token. Cards written WITH
    # dashes (`4111-1111-1111-1111`) are unaffected: the separators are
    # consumed inside the match, not at its edges.
    # §4MI: not inside a web.archive.org snapshot path (`/web/2024…/`) —
    # a 14-digit timestamp Luhn-validates one time in ten
    ("credit_card", re.compile(r"(?<![0-9A-Za-z._|-])(?<!/web/)(?:\d[ -]?){13,19}(?![0-9A-Za-z_|-])(?!\.\d)"), _redact_cc_if_luhn),
    # A phone match must carry phone STRUCTURE — a leading `+`, a
    # parenthesised area code, or internal space/dash separators. The old
    # pattern's core (`\d{3}[ -]?\d{4}` with everything else optional)
    # matched any bare 7-10 digit integer, so `LIMIT 1000000` in a stored
    # SQL trajectory became `LIMIT <REDACTED_PHONE>`. Bare unseparated
    # digit runs are now left alone — code corpora are full of them and
    # an unformatted local number is not recoverable PII worth that cost.
    # Boundaries exclude letters, `_` and `-`, not just digits. A bare `\d`
    # boundary let the pattern eat a digit group out of the MIDDLE of a
    # hyphenated identifier: measured in the mined bench pool,
    # `…/renecannao_postgresql-184-1710-16…` became
    # `…/renecannao_postgresql-<REDACTED_PHONE>-16…`, corrupting a URL inside
    # a case whose `fact_swap` fault operates on exactly those digits. A real
    # phone number is not preceded or followed by `-`/`_`/a letter.
    # §4NH: the bare 3+4 local form needs a HYPHEN — "2020 - 1,100 2021 -
    # 1,343" lost "100 2021" to it, so a stored table of figures read as
    # invented numbers to a later census. (A comma/dot lookbehind was tried
    # and reverted, review r1: "Τηλ.210 555 0123", "…0123,210 555 0124" and
    # "at,555-0123" are real numbers and must stay redacted.)
    ("phone", re.compile(
        r"(?<![\dA-Za-z_-])(?:"
        # +country, optional area code, separators optional: +1 (212) 555-0123, +306912345678
        r"\+\d{1,3}[ -]?(?:\(?\d{2,4}\)?[ -]?)?\d{3}[ -]?\d{4}"
        # parenthesised area code: (212) 555-0123
        r"|\(\d{2,4}\)[ -]?\d{3}[ -]?\d{4}"
        # separator-delimited groups: 212-555-0123, 30 210 5550123
        r"|(?:\d{1,3}[ -])?\d{2,4}[ -]\d{3}[ -]?\d{4}"
        # 7-digit local WITH a hyphen: 555-0123 (a SPACE-separated 3+4 is far
        # more often a figure and a year in a table than a phone number)
        r"|\d{3}-\d{4}"
        r")(?![\dA-Za-z_-])"
    ), "<REDACTED_PHONE>"),
]


@dataclass
class RedactionConfig:
    """Tunable redaction. Defaults cover everything; callers can narrow
    or extend as needed.

    `extra_rules` are appended to built-ins and run in declaration
    order — earlier rules take priority on overlapping matches.
    """

    disabled_rules: Iterable[str] = field(default_factory=tuple)
    extra_rules: List[_BuiltinRule] = field(default_factory=list)


# ── the master key, by VALUE ──────────────────────────────────────────────
# Every other rule here is name-anchored: it recognises `GHOST_API_KEY=…`,
# `"api_key": …`, `?key=…`. None of them recognises the SECRET ITSELF, so
# these all round-tripped the live 64-char master key verbatim (verified
# 2026-08-29):
#     <the bare key>                 X-Ghost-Key: <key>
#     curl -H 'X-Ghost-Key: <key>'   str(dict(request.headers))
# — which is exactly how it reaches a durable sink that is not a URL or an
# assignment: a tool result, a shell echo, an exception repr, a header dump.
#
# Matching on the VALUE is precise where a shape rule cannot be: the key is
# 64 hex characters, indistinguishable from every SHA-256 in these logs, so
# a `[0-9a-f]{64}` rule would redact file hashes, git objects and cache keys
# wholesale. The value is already in this process's environment; reading it
# adds no exposure, and a wrong/absent value simply yields no rule.
#
# Cached, and re-read when the source changes so a rotation takes effect
# without a restart. Never raises: redaction failing open is bad, redaction
# CRASHING is worse.
_MASTER_KEY_CACHE: dict = {"source": None, "rule": None}
_MIN_KEY_LEN = 16   # below this a "secret" is too generic to match safely


def _master_key_rule():
    """A rule redacting the configured API key wherever it appears, or None."""
    try:
        import os as _os
        from pathlib import Path as _Path
        val = (_os.environ.get("GHOST_API_KEY") or "").strip()
        if not val:
            try:
                val = (_Path.home() / "Data/AI/.ghost_api_key").read_text().strip()
            except Exception:
                val = ""
        if len(val) < _MIN_KEY_LEN:
            return None
        if _MASTER_KEY_CACHE["source"] != val:
            _MASTER_KEY_CACHE["source"] = val
            _MASTER_KEY_CACHE["rule"] = (
                "ghost_master_key", re.compile(re.escape(val)),
                "<REDACTED_API_KEY>")
        return _MASTER_KEY_CACHE["rule"]
    except Exception:  # noqa: BLE001
        return None


# §4SX Phase B: the labs host's API key, by VALUE, like the master key. It
# lives in a file (`--labs-key-file`, env GHOST_LABS_KEY_FILE, default
# ~/Data/AI/.ghost_labs_key) and travels in every `lab` call's header, so an
# exception repr or a header dump can carry it into a stored row.
_LABS_KEY_CACHE: dict = {"source": None, "rule": None}


def _labs_key_rule():
    """A rule redacting the labs API key wherever it appears, or None."""
    try:
        import os as _os
        from pathlib import Path as _Path
        path = (_os.environ.get("GHOST_LABS_KEY_FILE") or "~/Data/AI/.ghost_labs_key").strip()
        try:
            val = _Path(_os.path.expanduser(path)).read_text().strip()
        except Exception:
            val = ""
        if len(val) < _MIN_KEY_LEN:
            return None
        if _LABS_KEY_CACHE["source"] != val:
            _LABS_KEY_CACHE["source"] = val
            _LABS_KEY_CACHE["rule"] = (
                "ghost_labs_key", re.compile(re.escape(val)),
                "<REDACTED_LABS_KEY>")
        return _LABS_KEY_CACHE["rule"]
    except Exception:  # noqa: BLE001
        return None


# §4TI: the portfolio service's key travels in every `portfolio` call's header, like the labs key.
_PORTFOLIO_KEY_CACHE: dict = {"source": None, "rule": None}


def _portfolio_key_rule():
    """A rule redacting the portfolio service key wherever it appears, or None."""
    try:
        import os as _os
        from pathlib import Path as _Path
        path = (_os.environ.get("GHOST_PORTFOLIO_KEY_FILE") or "~/Data/AI/.ibkr_service_key").strip()
        try:
            val = _Path(_os.path.expanduser(path)).read_text().strip()
        except Exception:
            val = ""
        if len(val) < _MIN_KEY_LEN:
            return None
        if _PORTFOLIO_KEY_CACHE["source"] != val:
            _PORTFOLIO_KEY_CACHE["source"] = val
            _PORTFOLIO_KEY_CACHE["rule"] = (
                "ibkr_service_key", re.compile(re.escape(val)),
                "<REDACTED_PORTFOLIO_KEY>")
        return _PORTFOLIO_KEY_CACHE["rule"]
    except Exception:  # noqa: BLE001
        return None


# §4TW: the sentiment service's key travels in every scored owner message's header, like the portfolio key.
_SENTIMENT_KEY_CACHE: dict = {"source": None, "rule": None}


def _sentiment_key_rule():
    """A rule redacting the sentiment service key wherever it appears, or None."""
    try:
        import os as _os
        from pathlib import Path as _Path
        path = (_os.environ.get("GHOST_SENTIMENT_KEY_FILE") or "~/Data/AI/.sentiment_service_key").strip()
        try:
            val = _Path(_os.path.expanduser(path)).read_text().strip()
        except Exception:
            val = ""
        if len(val) < _MIN_KEY_LEN:
            return None
        if _SENTIMENT_KEY_CACHE["source"] != val:
            _SENTIMENT_KEY_CACHE["source"] = val
            _SENTIMENT_KEY_CACHE["rule"] = (
                "sentiment_service_key", re.compile(re.escape(val)),
                "<REDACTED_SENTIMENT_KEY>")
        return _SENTIMENT_KEY_CACHE["rule"]
    except Exception:  # noqa: BLE001
        return None


# ── the owner's profile, by VALUE (§4MI) ─────────────────────────────────
# Every stored system prompt carries the USER PROFILE block — the owner's
# name, city, company, street address, the family's names and birth dates,
# the vehicles — and `agent.py` stores `system_prompt[:8000]` on every row.
# Measured: 82 rows in one week carried the owner's name, 50 the company and
# the address line. The docs promised "personal details are masked"; no rule
# knew a single one of them. Like the master key, the values are already in
# this process; reading them adds no exposure. Only the identity-class
# categories are redacted (not preferences or interests — those are the
# learning signal), and only values long enough not to be a common word.
_PROFILE_CATEGORIES = ("root", "relationships", "assets", "contact", "family")
_PROFILE_SKIP_KEYS = frozenset({"role", "as_of"})
_PROFILE_MIN_LEN = 4
#: placeholders and generic words a profile may hold — never a rule
#: (the stock profile's name is "User"; "none"/"unknown" are states)
_PROFILE_NEVER = frozenset({"user", "none", "null", "unknown", "n/a", "true", "false", "yes", "no",
                            "owner", "home", "work", "other"})
_PROFILE_CACHE: dict = {"mtime": None, "rule": None, "path": None}


def _profile_values(doc) -> list:
    out = []

    def _walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in _PROFILE_SKIP_KEYS:
                    continue
                _walk(v, k)
        elif isinstance(x, list):
            for v in x:
                _walk(v, key)
        elif isinstance(x, str):
            v = x.strip()
            if len(v) >= _PROFILE_MIN_LEN and v.lower() not in _PROFILE_NEVER:
                out.append(v)
    for cat in _PROFILE_CATEGORIES:
        if isinstance(doc, dict) and isinstance(doc.get(cat), dict):
            _walk(doc[cat])
    return out


def _profile_rule():
    """A rule redacting the owner's identity-class profile values wherever
    they appear, or None. Re-read when the profile file changes."""
    try:
        import os as _os
        from pathlib import Path as _Path
        home = (_os.environ.get("GHOST_HOME") or "").strip()
        if not home:
            return None
        path = _Path(home) / "system" / "memory" / "user_profile.json"
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        if _PROFILE_CACHE["mtime"] == mtime and _PROFILE_CACHE["path"] == str(path):
            return _PROFILE_CACHE["rule"]
        import json as _json
        doc = _json.loads(path.read_text(encoding="utf-8"))
        vals = sorted({v for v in _profile_values(doc)}, key=len, reverse=True)
        rule = None
        if vals:
            # whole WORDS only (fresh review C-1): a 4-letter value with no
            # boundary shredded "markdown" on "Mark", "theory" on "Theo",
            # "/Users/" on the stock name "User" — every path in the corpus.
            # A SHORT value (a first name, a city) matches as written —
            # "Nice" the city, not "nice" the word; a long one (an
            # address, a description) matches in any case.
            _short = [v for v in vals if len(v) < 8]
            _long = [v for v in vals if len(v) >= 8]
            _parts = []
            if _long:
                _parts.append("(?i:" + "|".join(re.escape(v) for v in _long) + ")")
            if _short:
                _parts.append("(?:" + "|".join(re.escape(v) for v in _short) + ")")
            rule = ("owner_profile",
                    re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(_parts) + r")(?![A-Za-z0-9_])"),
                    "<REDACTED_PROFILE>")
        _PROFILE_CACHE.update({"mtime": mtime, "rule": rule, "path": str(path)})
        return rule
    except Exception:  # noqa: BLE001
        return None


def redact_profile_values(text: str) -> str:
    """The owner's identity-class profile values → `<REDACTED_PROFILE>`.
    Applied ONLY to a stored trajectory's `system_prompt` (which carries the
    USER PROFILE block, §4MI D-6) — never to memory writers or to
    conversation text, where a placeholder is read back as a fact."""
    if not text:
        return text
    _pr = _profile_rule()
    return _pr[1].sub(_pr[2], text) if _pr is not None else text


def redact_text(text: str, config: RedactionConfig | None = None) -> str:
    if not text:
        return text
    cfg = config or RedactionConfig()
    disabled = set(cfg.disabled_rules or ())
    out = text
    # FIRST: the literal secret, before any name-anchored rule can rewrite
    # the context around it and stop it matching.
    _mk = None if "ghost_master_key" in disabled else _master_key_rule()
    if _mk is not None:
        out = _mk[1].sub(_mk[2], out)
    _lk = None if "ghost_labs_key" in disabled else _labs_key_rule()
    if _lk is not None:
        out = _lk[1].sub(_lk[2], out)
    _pk = None if "ibkr_service_key" in disabled else _portfolio_key_rule()
    if _pk is not None:
        out = _pk[1].sub(_pk[2], out)
    _sk = None if "sentiment_service_key" in disabled else _sentiment_key_rule()
    if _sk is not None:
        out = _sk[1].sub(_sk[2], out)
    # r2 review CRIT: the profile rule is NOT applied here. `redact_text`
    # also feeds the memory journal (smart-memory consolidation input) and
    # the episode store — a placeholder there became a "stated" owner fact
    # and superseded the real graph edge. See `redact_profile_values`.
    for name, rx, repl in _BUILTIN_RULES:
        if name in disabled:
            continue
        # no "@", no address: on one unbroken 64 KB line the rule tries every start (3 s on the event loop, §4ZZ)
        if name == "email" and "@" not in out:
            continue
        out = rx.sub(repl, out)
    for name, rx, repl in cfg.extra_rules:
        if name in disabled:
            continue
        out = rx.sub(repl, out)
    return out


# Dict keys whose *string* value is a secret regardless of the value's
# own shape. The standalone `redact_text` rules are self-identifying
# (they key off the value: `sk-…`, `AKIA…`, `…@…`). But a bare token
# under a telling key — `{"password": "hunter2"}`, `{"Authorization":
# "Bearer …"}` — has nothing in the *value* to match on once it's been
# split out of its surrounding JSON. Keying off the field name closes
# that gap. Compared case-insensitively with `-`/space normalised to `_`.
_SENSITIVE_KEYS = frozenset({
    "authorization", "api_key", "apikey", "access_token", "accesstoken",
    "secret_key", "secretkey", "auth_token", "authtoken", "token",
    "password", "passwd", "pwd", "secret", "cookie", "set_cookie",
    "private_key", "privatekey", "client_secret", "refresh_token",
    "session_token", "x_api_key", "credentials", "credential",
})


# Compound names that END in a secret-ish suffix but are structurally
# public/benign — redacting them would corrupt otherwise-useful tool args
# (DB column names, key-pair public halves) for no privacy gain.
_BENIGN_COMPOUND_KEYS = frozenset({
    "primary_key", "foreign_key", "sort_key", "partition_key", "row_key",
    "public_key", "ssh_public_key", "cache_key", "idempotency_key",
})

_SENSITIVE_KEY_SUFFIXES = (
    "_key", "_token", "_secret", "_password", "_passwd", "_pwd",
    "_credential", "_credentials", "apikey",
)


def _is_sensitive_key(key) -> bool:
    norm = str(key).strip().lower().replace("-", "_").replace(" ", "_")
    if norm in _SENSITIVE_KEYS:
        return True
    if norm in _BENIGN_COMPOUND_KEYS:
        return False
    # Compound env-style names (GHOST_API_KEY, DB_PASSWORD, HF_TOKEN…):
    # exact-match keying missed every one of them, so structured tool
    # args like {"env": {"GHOST_API_KEY": …}} leaked the very key this
    # agent itself uses.
    return norm.endswith(_SENSITIVE_KEY_SUFFIXES)


def _redact_subtree(value):
    """Replace EVERY string leaf under `value` with ``<REDACTED>``.

    Used when a key is sensitive (see ``_SENSITIVE_KEYS``) but its value is
    a container — e.g. ``{"credentials": ["alice", "hunter2"]}`` or
    ``{"authorization": {"value": "tok"}}`` — where the opaque secret has
    nothing in its own shape to match on. Without this, only direct string
    values under a sensitive key were redacted and the container-valued
    case leaked.
    """
    if isinstance(value, str):
        return "<REDACTED>"
    if isinstance(value, dict):
        return {k: _redact_subtree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_subtree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_subtree(v) for v in value)
    return value


def _redact_value(value, _r):
    """Recursively redact every string *leaf* inside a nested container.

    Tool-call arguments are arbitrary JSON: a secret can sit inside a
    list (``env=["OPENAI_API_KEY=sk-…"]``) or a nested dict
    (``headers={"Authorization": "Bearer …"}``). A shallow "redact only
    top-level str values" pass leaks all of those. We walk dict/list/
    tuple containers and redact each string leaf, leaving non-string
    scalars (int/float/bool/None) untouched so the structure round-trips.
    A string value under a sensitive *key* (see `_SENSITIVE_KEYS`) is
    replaced wholesale, since the value alone may not be self-identifying.
    """
    if isinstance(value, str):
        return _r(value)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if _is_sensitive_key(k):
                # Sensitive key → redact the WHOLE value (string or container).
                out[k] = "<REDACTED>" if isinstance(v, str) else _redact_subtree(v)
            else:
                out[k] = _redact_value(v, _r)
        return out
    if isinstance(value, list):
        return [_redact_value(v, _r) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(v, _r) for v in value)
    return value


def redact_trajectory(traj: Trajectory, config: RedactionConfig | None = None) -> Trajectory:
    """Return a redacted copy of `traj`. Does not mutate the input.

    Redaction applies to every free-text field: system_prompt,
    user_request, planning_output, final_response, failure_reason,
    each tool_call's arguments (string leaves at ANY nesting depth),
    result, and error, and the `extra` / `validator_signal` metadata
    dicts (both are serialized by `to_jsonl`, so a secret captured into
    a runner metric would otherwise reach the on-disk corpus unredacted).
    """
    cfg = config or RedactionConfig()
    from dataclasses import replace

    def _r(s: str) -> str:
        return redact_text(s, cfg)

    redacted_calls = []
    for tc in traj.tool_calls:
        # Pass the whole arguments dict through _redact_value so the
        # dict branch applies sensitive-key redaction to top-level keys
        # too (not just nested ones).
        new_args = _redact_value(tc.arguments, _r)
        redacted_calls.append(type(tc)(
            name=tc.name,
            arguments=new_args,
            result=_r(tc.result or ""),
            error=_r(tc.error or ""),
            duration_s=tc.duration_s,
        ))

    return replace(
        traj,
        # §4MI: the USER PROFILE block lives here, and only here
        system_prompt=redact_profile_values(_r(traj.system_prompt or "")),
        user_request=_r(traj.user_request or ""),
        planning_output=_r(traj.planning_output) if traj.planning_output is not None else None,
        final_response=_r(traj.final_response or ""),
        failure_reason=_r(traj.failure_reason or ""),
        tool_calls=redacted_calls,
        extra=_redact_value(traj.extra, _r),
        validator_signal=_redact_value(traj.validator_signal, _r),
    )
