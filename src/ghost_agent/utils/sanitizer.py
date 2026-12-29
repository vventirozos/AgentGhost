import re
import tokenize
import io
from typing import Optional, Tuple

from .pysyntax import parse_python

#: a line that is a Markdown fence: three backticks and an info string without a backtick
_FENCE_LINE_RE = re.compile(r"[ \t]*```[ \t]*([^\n`]*?)[ \t]*")
#: the language word that may open a fence with the code on the SAME line (```` ```python x = 1 ````)
_LANG_WORDS = frozenset(("python python3 py bash sh shell zsh js javascript mjs cjs node ts typescript html css json "
                         "yaml yml csv xml text txt").split())


def _after_fence(line: str) -> str:
    """What stands on the opening fence's own line after the language word ("" for an ordinary fence)."""
    info = line.strip()[3:].strip()
    word, _, rest = info.partition(" ")
    if word.lower() in _LANG_WORDS:
        return rest.strip()
    return "" if re.fullmatch(r"[\w.+-]*", info) else info


def _is_python(text: str) -> bool:
    try:
        parse_python(text)
        return True
    except (SyntaxError, ValueError):
        return False


def extract_code_from_markdown(text: str, filename: str = "") -> str:
    """The code of a content that is, as a WHOLE, one fenced block; any other text unchanged (outer whitespace
    stripped).

    §5BB: it used to take the longest fenced block found ANYWHERE. A setup script that writes a README holding a
    ```` ```bash ```` sample was saved and run as that sample alone, exit 0, the rest gone. So the wrapper is taken
    off only when the text begins with a fence and that fence closes at its end. A fence that never closes (a
    message cut off) is taken off too: a first line of three backticks is code in no language. One pass over the
    lines."""
    if not text:
        return ""
    s = text.strip()
    if not s.startswith("```"):
        return s
    first, newline, rest = s.partition("\n")
    if not newline:                                      # all on one line
        if len(s) > 6 and s.endswith("```") and "```" not in s[3:-3]:
            return _after_fence(s[:-3]).strip() or s
        word = s[3:].split(" ", 1)[0].lower()
        return _after_fence(s) or s if word in _LANG_WORDS else s
    if not _FENCE_LINE_RE.fullmatch(first):
        return s
    lead = _after_fence(first)
    body = (lead + "\n" if lead else "") + rest
    if not body.endswith("```"):
        if any(_FENCE_LINE_RE.fullmatch(ln) for ln in body.split("\n")):
            return s                                     # it closed earlier: text follows the block
        return body.strip().rstrip("`")
    body = body[:-3]
    if str(filename).rsplit(".", 1)[-1].lower() == "py" and _is_python(body):
        return body.strip()
    depth = 0
    for ln in body.split("\n"):
        m = _FENCE_LINE_RE.fullmatch(ln)
        if not m:
            continue
        if m.group(1):
            depth += 1                                   # a sample inside the block
        elif depth:
            depth -= 1
        else:
            return s                                     # the first fence closes here: several blocks
    return s if depth else body.strip()


def _repair_line(line: str) -> str:
    """
    Applies aggressive regex fixes to a single line based on common hallucinations.
    """
    # 0. Strip unexpected trailing backslash (causes: SyntaxError: unexpected character after line continuation)
    # Matches backslashes followed by optional whitespace and optional comments
    match = re.search(r'(?<!\\)(\\+)(\s*(?:#.*)?)$', line)
    if match:
        num_slashes = len(match.group(1))
        if num_slashes % 2 != 0:
            # Odd number of slashes means the last one is a continuation or dangling
            # Keep N-1 slashes, and append the trailing whitespace/comment
            line = line[:match.start()] + ('\\' * (num_slashes - 1)) + match.group(2)

    # Fix: Trailing backslash or escaped quote at EOL (keep quote if it was escaped)
    # The AST loop now handles line continuations. We should not blindly strip things here
    # UNLESS it is simply a dangling backslash which the previous regex handles.
    # We will remove the regexes that aggressively stripped escaped quotes at EOL,
    # as they can corrupt valid strings that happen to be at the end of a line being repaired.
    # e.g., print(\\'hello\\')\nprint("world") was being corrupted.
    line = line.rstrip()
     
    # Fix: hallucinated escape sequences in f-strings or prints
    # These heuristics were aggressive and breaking valid escaped quotes (\')
    # Because the AST-driven loop now handles structural issues more precisely,
    # we soften these to only target the most obvious bad patterns if needed,
    # or remove them to prevent collateral damage.
    # We will only remove trailing escaped quotes if they dangle at EOL or before a closing paren without being part of a string.
    # Actually, the previous regex `r'([fbr\(,{])\\([\'"])'` changed `print(\"` to `print("`
    # but it also unintentionally hits valid cases if the regex isn't precise enough.
    
    # Soften the replacement: only fix `print(\"` or `f\"` at the START of a literal, not anywhere.
    # For now, let's just make sure we don't break valid `\'` inside strings.
    # We will remove the regex that blindly replaced `\\\'` with `'`.
    # Original: line = re.sub(r'([fbr\(,{])\\([\'"])', r'\1\2', line)
    # Original: line = re.sub(r'(?<!\\)\\([\'"])([\),])', r'\1\2', line)
    
    # We'll rely on AST-loop for the heavy lifting and keep this fallback less destructive.
    
    # Fix: Trailing backticks at EOL (common hallucination: print("hi")`)
    line = line.rstrip('`')
    
    # Fix: Unterminated string literals (simple heuristic)
    # The AST loop now handles line continuations. Adding trailing quotes heuristically
    # here is too destructive if the line correctly ends with escaped quotes 
    # (e.g. `print(\\'hello\\')`) because `count` handles escapes poorly and `endswith` fails.
    # We will rely on AST loop instead.
    
    return line

def fix_python_syntax(code: str) -> str:
    """
    Attempts to fix common Python syntax errors using a targeted AST-driven healing loop,
    falling back to regex and tokenization checks for edge cases.
    """
    # Already-valid code passes through untouched. The brute-force strips
    # below can mutate VALID string literals — the stutter regex turns
    # `msg = "Ready?Set?Go?Now"` into `msg = "Ready"` — and because the
    # mangled result still parses, downstream verification cannot catch
    # it: the corruption is committed to disk and executed silently.
    try:
        parse_python(code)
        return code
    except SyntaxError:
        pass

    # 0. Brute-force cleanup
    code = re.sub(r'(\?[\w,]{1,3}){3,}', '', code) # Stuttering
    code = re.sub(r'(\?){3,}$', '', code) # Trailing ? sequence
    code = code.rstrip('`') # Trailing backticks at end of file
    
    # 1. Speculative Unescape for fully mashed JSON strings
    if "\\n" in code and code.count('\n') == 0:
        speculative_code = code.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\'", "'")
        try:
            parse_python(speculative_code)
            code = speculative_code
        except SyntaxError:
            pass

    # 2. AST-Driven Iterative Healing Loop
    lines = code.splitlines()
    if not lines:
        return code
    max_retries = 20
    for _ in range(max_retries):
        try:
            parse_python("\n".join(lines))
            return "\n".join(lines)
        except SyntaxError as e:
            msg = e.msg.lower() if e.msg else ""
            lineno = e.lineno
            
            if lineno is None or lineno < 1 or lineno > len(lines):
                break
                
            line_idx = lineno - 1
            line = lines[line_idx]
            
            # --- HEAL: LINE CONTINUATION ERRORS ---
            if "unexpected character after line continuation" in msg:
                col = (e.offset or 1) - 1
                idx = line.rfind('\\', 0, col + 2)
                if idx == -1: 
                    idx = line.find('\\')
                    
                if idx != -1:
                    after = line[idx+1:]
                    if after.startswith('n'):
                        # Hallucinated \n literal -> split into real lines
                        lines[line_idx] = line[:idx]
                        lines.insert(line_idx + 1, after[1:])
                    elif after.startswith('t'):
                        # Hallucinated \t literal -> swap to real tab
                        lines[line_idx] = line[:idx] + '\t' + after[1:]
                    elif after.strip().startswith('#'):
                        # Comment after continuation -> move comment above
                        comment = after.strip()
                        lines[line_idx] = line[:idx+1]
                        lines.insert(line_idx, comment)
                    elif after.strip() == "":
                        # Trailing spaces -> strip them, preserving continuation
                        if line_idx == len(lines) - 1:
                            lines[line_idx] = line[:idx] # Illegal at EOF, remove slash
                        else:
                            lines[line_idx] = line[:idx+1] # Keep the slash, drop spaces
                    else:
                        # Garbage chars (e.g. \_ or \*) -> remove the backslash entirely
                        lines[line_idx] = line[:idx] + after
                    continue
                else:
                    break
                    
            # --- HEAL: UNTERMINATED STRINGS ---
            elif "unterminated string literal" in msg or "unterminated f-string literal" in msg or "eol while scanning string literal" in msg:
                dq_count = line.count('"') - line.count('\\"')
                sq_count = line.count("'") - line.count("\\'")
                if dq_count % 2 != 0:
                    lines[line_idx] = line + '"'
                elif sq_count % 2 != 0:
                    lines[line_idx] = line + "'"
                else:
                    lines[line_idx] = line + '"'
                continue
                    
            # --- HEAL: UNMATCHED BRACKETS ---
            elif "unmatched" in msg:
                healed = False
                for char in ["}", "]", ")"]:
                    if f"unmatched '{char}'" in msg:
                        idx = line.rfind(char)
                        if idx != -1:
                            lines[line_idx] = line[:idx] + line[idx+1:]
                            healed = True
                        break
                if healed:
                    continue
                break
                    
            # --- HEAL: MISSING BRACKETS / EOF ---
            elif "eof" in msg or "was never closed" in msg or "unexpected indent" in msg:
                if "unexpected eof" in msg and lines and lines[-1].strip().endswith('\\'):
                    lines[-1] = lines[-1].rsplit('\\', 1)[0]
                    continue
                stack = []
                import tokenize, io
                try:
                    token_gen = tokenize.tokenize(io.BytesIO("\n".join(lines).encode('utf-8')).readline)
                    for token in token_gen:
                        if token.type == tokenize.OP:
                            if token.string in '([{':
                                stack.append(token.string)
                            elif token.string in ')]}':
                                if stack:
                                    stack.pop()
                except tokenize.TokenError:
                    pass
                
                mapping = {'(': ')', '[': ']', '{': '}'}
                closer = "".join([mapping.get(x, '') for x in reversed(stack)])
                
                if "triple-quoted" in msg:
                    lines.append('"""')
                elif closer:
                    lines.append(closer)
                else:
                    break
                continue
            else:
                break
                
    # 3. Fallback to Legacy Regex Heuristics
    code = "\n".join(lines)
    lines = code.splitlines()
    fixed_lines = [_repair_line(line) for line in lines]
    code = "\n".join(fixed_lines)
    try:
        parse_python(code)
        return code
    except SyntaxError:
        pass

    return code

def _strip_cdata_envelope(content: str) -> str:
    """If ``content`` is wrapped by a ``<![CDATA[...]]>`` envelope
    (fully or partially), strip it and return the inner body.
    Otherwise return ``content`` unchanged.

    Three shapes are handled:

      1. **Fully wrapped**: ``<![CDATA[ body ]]>`` — strip both
         markers, return body. No AST gate needed because the markers
         are unambiguous.
      2. **Orphan opener**: ``<![CDATA[ body`` (closer missing). The
         LLM forgot ``]]>`` but the body is still valid Python. Strip
         the opener ONLY if the result parses as Python — AST-gated
         so a legitimate string literal like ``s = "<![CDATA["``
         (improbable but defensible) is never corrupted.
      3. **Orphan closer**: ``body ]]>`` (opener missing). The
         XML-parse fallback sometimes grabs only the tail. Strip the
         closer ONLY if the result parses as Python.

    The 2026-04-24 in_gr_news skill session went through 18+ turns
    because the XML tool-call parser's CDATA regex requires both the
    ``<parameter>`` open AND close tag; any shape that broke the
    enclosing parameter tag (truncation, nested ``</parameter>`` in a
    docstring, partial stream) let the CDATA envelope through into
    ``test_skill.py``. Strict-marker-only strip caught the fully-
    wrapped case but left orphans. This wider strip + AST gate closes
    that gap without perturbing any well-formed Python.
    """
    if not content:
        return content
    stripped = content.lstrip()

    # Case 1 — fully wrapped. A CDATA section ends at the FIRST `]]>`
    # (XML semantics), so use `find`, not `rfind`. With `rfind`, a body
    # that itself contains `]]>` would leak everything up to the LAST
    # one — e.g. `<![CDATA[print('a')]]>\nprint('b')]]>` would let the
    # stray `]]>` through into the written file.
    if stripped.startswith("<![CDATA[") and "]]>" in stripped:
        end = stripped.find("]]>")
        if end > len("<![CDATA["):
            return stripped[len("<![CDATA["):end]

    # Case 2 — orphan opener.
    if stripped.startswith("<![CDATA["):
        candidate = stripped[len("<![CDATA["):]
        try:
            parse_python(candidate)
            return candidate
        except SyntaxError:
            pass

    # Case 3 — orphan closer.
    right_stripped = content.rstrip()
    if right_stripped.endswith("]]>"):
        idx = right_stripped.rfind("]]>")
        candidate = right_stripped[:idx]
        try:
            parse_python(candidate)
            return candidate
        except SyntaxError:
            pass

    return content


def _try_html_unescape_rescue(content: str, ext: str) -> str:
    """If `content` fails to parse and contains HTML entities, try
    decoding them — but only commit the decode if the decoded content
    ACTUALLY parses. The XML-leak-through case: the LLM emits
    ``&quot;`` / ``&amp;`` inside a parameter body. Tool arguments are
    otherwise passed through literally (§4RD removed the blanket
    decode that corrupted real entities), so this parse-gated rescue is
    the only decode a written .py file gets.

    Only fires for Python (``ext == "py"``) so the gate is meaningful —
    other languages have different syntactic shapes that ``ast.parse``
    can't validate.
    """
    if ext != "py":
        return content
    if "&" not in content or ";" not in content:
        return content  # quick reject: no HTML entities possible
    # Cheap parse-check first: if we ALREADY parse, don't touch.
    try:
        parse_python(content)
        return content
    except SyntaxError:
        pass
    import html as _html
    decoded = _html.unescape(content)
    if decoded == content:
        return content
    try:
        parse_python(decoded)
        return decoded
    except SyntaxError:
        return content  # decode didn't help — leave original


def cleaned_only(sent: str, saved: str, filename: str) -> bool:
    """``saved`` is ``sent`` without its wrapper (a fence, a CDATA envelope) and control characters: no syntax was
    repaired."""
    text = extract_code_from_markdown(_strip_cdata_envelope(sent), filename=filename)
    return "".join(ch for ch in text if ord(ch) >= 32 or ch in "\n\r\t").strip() == saved.strip()


def sanitize_code(content: str, filename: str) -> Tuple[str, Optional[str]]:
    """
    Sanitizes code content.
    Returns: (sanitized_code, error_message)

    Safety contract: if the healing pass produces code that STILL fails to
    parse, we return the **pre-healing** content along with the error.
    The previous version returned the partially-healed broken code, so if
    the caller ever stopped inspecting the error flag (or stripped it
    during chaining) they'd execute a half-mangled script. Returning the
    original at least preserves the model's intent.
    """
    ext = str(filename).split('.')[-1].lower()

    # 0. Defense-in-depth strips for XML tool-call parse escapes that
    # leaked through. Both are AST-gated (CDATA strip is marker-gated;
    # HTML-entity rescue only commits when ast.parse succeeds after
    # decode), so clean content is never perturbed. Ordered BEFORE
    # markdown extraction so a ``<![CDATA[ ```python\n... ``` ]]>``
    # double-wrap still reaches the fence extractor.
    content = _strip_cdata_envelope(content)
    content = _try_html_unescape_rescue(content, ext)

    # 1. Take off a Markdown fence around the WHOLE content (never a
    # block out of its middle).
    content = extract_code_from_markdown(content, filename=filename)

    # 1.5 Scrub Control Characters (Prevent ^H / Backspace injection)
    # We allow: \n (10), \r (13), \t (9) and everything >= 32 (Space)
    content = "".join(ch for ch in content if ord(ch) >= 32 or ch in "\n\r\t")

    # 2. Language specific fixes
    if ext == "py":
        pre_heal_snapshot = content
        content = fix_python_syntax(content)
        # Final Verification
        try:
            parse_python(content)
        except SyntaxError as e:
            # Compare: did the heal pass make it WORSE? If the pre-heal
            # version parses but the post-heal version doesn't, the
            # healer corrupted something — return the pre-heal version.
            try:
                parse_python(pre_heal_snapshot)
                return pre_heal_snapshot, f"SyntaxError after healing ({e}); reverted to pre-heal version"
            except SyntaxError:
                # Pre-heal was ALSO broken. Return the post-heal version
                # (it's no worse, and may have partial fixes that help
                # the model's retry) with the error flag set.
                return content, f"SyntaxError: {e}"

    return content, None
