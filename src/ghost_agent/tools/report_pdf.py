"""Native PDF report generator.

Mirrors the shape of ``tool_generate_image``: produce a binary asset
inside ``sandbox_dir`` and return a single string telling the LLM the
exact markdown to emit so the file is offered to the user via the
existing ``/api/download/<filename>`` route.

§4XS: charts (from a data file), pictures, a summary box and contents. The page is composed by
``report_layout.py``, the charts are prepared by ``report_charts.py``, and both are printed by the
sandbox's Chromium (``report_runner.py``). Without a working sandbox the basic engine below prints the
same page without charts.

Basic engine: PyMuPDF (``pymupdf``) + the pure-Python ``markdown`` library.
PyMuPDF is already a hard dependency (it backs ``vision_analysis`` /
``read_chunked``), so no new system libraries are required — unlike
WeasyPrint which would pull in Pango/Cairo. ``markdown`` is a small
pure-Python package added to ``requirements.txt``.

Input shape (defensive — see ``_normalise_sections``):

  tool_generate_pdf(
      title="Top Tech Trends 2027",
      subtitle="Market Analysis",          # optional
      author="Ghost Agent",                # optional
      sections=[
          {"heading": "Introduction",
           "body": "Markdown _body_ with **bold**, lists, etc."},
          {"heading": "Trend #1: ...",
           "body": "..."},
          ...
      ],
  )

``sections`` may also be a single markdown string — it is auto-wrapped
into a one-section report so the LLM cannot trivially mis-call the
tool.
"""

import asyncio
import html
import json
import re
import stat
import textwrap
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from ..utils.logging import Icons, pretty_log


_PAGE_W, _PAGE_H = 595, 842            # A4 portrait, points
_MARGIN = 50
_CONTENT_RECT = (_MARGIN, _MARGIN + 30, _PAGE_W - _MARGIN, _PAGE_H - _MARGIN)
_MAX_BODY_CHARS = 200_000              # ~80 pages — hard cap on a single report
#: title → when a second try was offered after a sandbox failure (one offer, not a loop)
_RETRY_OFFERED: dict = {}

_CSS = """
* { font-family: sans-serif; color: #1a1a1a; }
h1 { font-size: 22pt; color: #111; margin-bottom: 6pt; }
h2 { font-size: 16pt; color: #222; margin-top: 14pt; margin-bottom: 4pt;
     border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h3 { font-size: 13pt; color: #333; margin-top: 10pt; margin-bottom: 3pt; }
p  { font-size: 10.5pt; line-height: 1.45; margin: 4pt 0; }
li { font-size: 10.5pt; line-height: 1.4; }
code { font-family: monospace; background: #f3f3f3; padding: 0 3px; font-size: 9.5pt; }
pre  { font-family: monospace; background: #f3f3f3; padding: 6pt; font-size: 9pt;
       white-space: pre-wrap; }
blockquote { border-left: 3px solid #888; padding-left: 8pt; color: #444; }
table { border-collapse: collapse; margin: 6pt 0; }
th, td { border: 1px solid #ccc; padding: 3pt 6pt; font-size: 10pt; text-align: left; }
.subtitle { font-size: 12pt; color: #555; margin-top: -2pt; }
.meta { font-size: 9pt; color: #777; margin-bottom: 10pt; }
hr { border: 0; border-top: 1px solid #ddd; margin: 8pt 0; }
"""


def _split_markdown_into_sections(md: str) -> list[dict]:
    """Split a single markdown document into sections on its top-level
    (``#`` / ``##``) ATX headers.

    The agent frequently dumps a whole multi-part report into ONE markdown
    string (``sections="# Report\\n## Task 1 …\\n## Task 2 …"``); rendered
    as a single section that becomes a flat wall of text and reads "thin"
    even when it's long. Splitting on the top-level headers turns it into a
    properly structured multi-section PDF — one section per ``##`` — with
    no extra work from the model. Deeper headers (``###`` +) stay inside
    their parent section's body. Returns ``[]`` when there's nothing to
    split on (< 2 top-level headers), so single-section reports are left
    to the plain single-string fallback."""
    header_re = re.compile(r"^\s{0,3}(#{1,2})\s+(.+?)\s*#*\s*$")
    fence_re = re.compile(r"^\s{0,3}(`{3,}(?!.*`)|~{3,})")       # "```one line```" opens nothing (§4XS r1)
    sections: list[dict] = []
    heading = ""
    body_lines: list[str] = []

    def _flush() -> None:
        if heading or "\n".join(body_lines).strip():
            sections.append({"heading": heading, "body": "\n".join(body_lines).strip()})

    found = False
    in_fence = ""  # opening marker ("```"/"~~~") while inside a fenced block
    for ln in md.splitlines():
        # `# comment` lines inside a fenced code block are CODE, not headers —
        # splitting on them tore fences apart (comments rendered as h2s, the
        # stranded fence markers as literal text). Track fence state and only
        # match headers outside a fence.
        fm = fence_re.match(ln)
        if fm:
            marker = fm.group(1)[0] * 3
            if not in_fence:
                in_fence = marker
            elif marker == in_fence:
                in_fence = ""
            body_lines.append(ln)
            continue
        m = None if in_fence else header_re.match(ln)
        if m:
            found = True
            _flush()
            heading = m.group(2).strip()
            body_lines = []
        else:
            body_lines.append(ln)
    _flush()
    if not found or len(sections) < 2:
        return []
    return sections


_HINT_MAX_FILES = 40


def _available_files_hint(sandbox_dir: Path) -> str:
    """List the text files that DO exist, so a caller that guessed a filename
    can fix it in ONE retry instead of guessing again.

    Mirrors ``file_system._missing_file_message``, which exists for exactly
    this reason. Without it, ``report_pdf`` said only "24 source file(s) could
    not be read and were skipped: [...]" — naming the misses but never what was
    actually there. Observed live 2026-07-11: the model had invented filenames
    from task descriptions, then regenerated the PDF THREE times and listed the
    sandbox tree TWICE (~50s of a user-facing turn) to discover the real files
    lived under ``research/`` with different names. Never raises.
    """
    try:
        from ..utils.host_paths import scoped_dir_refusal, within_sandbox
        if scoped_dir_refusal(sandbox_dir):
            return ""                       # §4XC C1: never list through a project folder swapped for a link
        root = Path(sandbox_dir).resolve()
        if not root.is_dir():
            return ""
        rels = []
        # Collect matches first, sort after: sorted(root.rglob(...)) would
        # materialize EVERY path in the tree (node_modules-scale sandboxes)
        # before the 40-file break could fire.
        matches = []
        from ..utils.host_paths import walk_in_sandbox   # §4XC r2 D: listed pinned (no host names)
        for p in (Path(_d) / _n for _d, _ds, _fs in walk_in_sandbox(sandbox_dir, root) for _n in _fs):
            if len(matches) >= 10_000:  # pathological-tree scan bound
                break
            if not p.is_file() or p.suffix.lower() not in (".md", ".txt", ".rst"):
                continue
            if not within_sandbox(p, sandbox_dir):
                continue
            matches.append(p)
        for p in sorted(matches):
            if len(rels) >= _HINT_MAX_FILES:
                break
            # Check the SANDBOX-RELATIVE parts for a dot-prefix, not p.parts:
            # p.parts includes every ancestor of the sandbox, so if the
            # sandbox root itself lives under a dot-dir (e.g. ~/.ghost/…),
            # every file would match and the hint silently returned "".
            rel = p.relative_to(root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            rels.append(str(rel))
        if not rels:
            return ""
        more = ("\n  …(list truncated)" if len(rels) >= _HINT_MAX_FILES else "")
        return (
            "\n\nFILES THAT DO EXIST in this workspace (use these EXACT paths — "
            "do not guess names from task descriptions):\n  "
            + "\n  ".join(rels) + more
        )
    except Exception:  # noqa: BLE001 — a hint must never break the tool
        return ""


def _sections_from_files(sandbox_dir: Path, files: Any) -> tuple[list[dict], list[str]]:
    """Build report sections by reading sandbox markdown/text files.

    The robust path for "generate a detailed report from all the task
    files": the agent passes ``source_files=[...]`` and the bulk content
    flows file → PDF directly, instead of the model having to
    re-transcribe it into the tool-call argument — which made small models
    either summarise it down to a thin blurb or stall emitting a giant
    argument (observed repeatedly on the meta-cognitive report). Each file
    is split on its top-level headers; a header-less file becomes one
    section titled from its filename. Missing files are skipped and
    returned so the caller can surface them."""
    paths: list[str] = []
    if isinstance(files, str):
        s = files.strip()
        if s[:1] == "[":
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    paths = [str(x) for x in parsed]
            except (ValueError, TypeError):
                paths = []
        if not paths:
            paths = [p.strip() for p in re.split(r"[,\n]", s) if p.strip()]
    elif isinstance(files, (list, tuple)):
        paths = [str(x).strip() for x in files if str(x).strip()]

    out: list[dict] = []
    missing: list[str] = []
    try:
        from .file_system import _get_safe_path
    except Exception:
        _get_safe_path = None
    # (see _available_files_hint — a bare "skipped: [...]" list made the model
    # GUESS filenames across three PDF regenerations)
    _MAX_SOURCE_FILE_BYTES = 25 * 1024 * 1024  # 25 MB per source file
    _sb_root = Path(sandbox_dir).resolve()
    _acc_chars = 0
    for p in paths:
        # Stop READING once the per-report cap is already blown — without
        # this, N files x 25 MB were all buffered before the downstream cap
        # rejected the report (a transient multi-hundred-MB spike for a call
        # that then fails anyway).
        if _acc_chars > _MAX_BODY_CHARS:
            missing.append(f"{p} (skipped: {_MAX_BODY_CHARS:,}-char report cap already exceeded)")
            continue
        try:
            if _get_safe_path is not None:
                fp = _get_safe_path(Path(sandbox_dir), p)
            else:
                # Fallback containment check: without _get_safe_path (a
                # near-dead path — file_system essentially always imports),
                # still refuse a path that escapes the sandbox root.
                fp = (Path(sandbox_dir) / str(p).lstrip("/")).resolve()
                if fp != _sb_root and not str(fp).startswith(str(_sb_root) + "/"):
                    missing.append(p)
                    continue
            # §4XC r2: ONE capped read through the pinned walk from the OUTER
            # root (a parent swapped for a link after `_get_safe_path`, a
            # FIFO or /dev/zero planted at the name — all refused as missing);
            # cap+1 bytes read, so an oversized file is refused, never buffered.
            from ..utils.host_paths import read_in_sandbox
            raw = read_in_sandbox(sandbox_dir, fp, _MAX_SOURCE_FILE_BYTES + 1)
            if len(raw) > _MAX_SOURCE_FILE_BYTES:
                missing.append(f"{p} (too large, >{_MAX_SOURCE_FILE_BYTES // (1024*1024)} MB)")
                continue
            text = raw.decode("utf-8", errors="replace")
        except Exception:
            missing.append(p)
            continue
        if not text.strip():
            # §5AT (delta m6): an empty source file was skipped without a word — the report was "SUCCESS" with
            # the part the file should have filled missing
            missing.append(f"{p} (empty)")
            continue
        _acc_chars += len(text)
        split = _split_markdown_into_sections(text)
        if not split:
            stem = Path(p).stem.replace("_", " ").replace("-", " ").strip().title()
            split = [{"heading": stem, "body": text.strip()}]
        base = str(Path(p).parent)
        if base not in (".", "/", ""):
            for s in split:
                s["base"] = base             # §4XS: a picture or data file named beside the document
        out.extend(split)
    return out, missing


def _joined(text: Any) -> str:
    """A text given as a list of paragraphs or lines, as one text (`str()` printed "['one', 'two']")."""
    if not isinstance(text, (list, tuple)):
        return str(text)
    out = fence = ""
    for part in (str(p) for p in text if p is not None):
        # the lines of one code block, the rows of one table and the points of one list or quote stay together
        near = fence or any(re.match(kind, part) and re.match(kind, out.rsplit("\n", 1)[-1]) for kind in (r"\s*\|", r"\s*>", r"\s*(?:[-*+]|\d+[.)])\s"))
        out += ("" if not out else "\n" if near else "\n\n") + part
        for mark, more in re.findall(r"^\s*(`{3,}|~{3,})(.*)$", part, re.M):
            if not fence:
                fence = "" if "`" in more else mark
            elif mark.startswith(fence) and not more.strip():
                fence = ""
    return out


def _normalise_sections(sections: Any, body: Any, content: Any) -> list[dict]:
    """Coerce whatever the LLM passed into ``[{heading, body}, ...]``.

    Why so forgiving: in self-play logs the agent regularly hallucinates
    alternate parameter names (``body=``, ``content=``, ``text=``) and
    sometimes passes a single string when it should have passed a list.
    Mirrors the healing block at the top of ``tool_generate_image``.
    """
    # The section list frequently arrives as a JSON-encoded *string* rather
    # than a real list — e.g. ``sections='[{"heading": "Intro", "body": ...}]'``.
    # This happens when the model stringifies the argument, or when the XML
    # tool-call parser stores a ``<parameter name="sections">[...]</parameter>``
    # body verbatim. Without this decode the call collapses into ONE section
    # whose body is the raw JSON text — the agent then sees a 1-page report and
    # retries the call forever. Recover the structure before anything else.
    if isinstance(sections, str):
        stripped = sections.strip()
        if stripped[:1] in ("[", "{"):
            try:
                parsed = json.loads(stripped)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, list):
                sections = parsed
            elif isinstance(parsed, dict):
                sections = [parsed]

    # A native dict (single section) arrives directly under a JSON transport —
    # wrap it so it isn't rejected as "missing" when the string form is handled.
    if isinstance(sections, dict):
        sections = [sections]

    if isinstance(sections, list) and sections:
        out = []
        for i, s in enumerate(sections):
            if isinstance(s, dict):
                heading = str(s.get("heading") or s.get("title") or s.get("name") or "").strip()
                bdy = _joined(s.get("body") or s.get("content") or s.get("text") or "")
                sec = {"heading": heading, "body": bdy}
                for key, names in (("charts", ("charts", "chart", "graphs")), ("images", ("images", "image", "pictures", "figures"))):
                    val = next((s[n] for n in names if s.get(n)), None)
                    if val:
                        sec[key] = val
                out.append(sec)
            elif isinstance(s, str):
                out.append({"heading": f"Section {i+1}", "body": s})
        if out:
            return out

    # Single-string fallback: maybe the LLM passed `body=` or `content=`
    # or dumped the whole report into `sections="..."`.
    fallback = None
    for cand in (sections, body, content):
        if isinstance(cand, str) and cand.strip():
            fallback = cand
            break
    if fallback:
        # Auto-structure a whole-report-in-one-string into sections on its
        # top-level headers, so a "dumped" report still renders as a proper
        # multi-section PDF rather than one flat blob. Falls back to a
        # single section when there are no headers to split on.
        split = _split_markdown_into_sections(fallback)
        if split:
            return split
        return [{"heading": "", "body": fallback}]
    return []


def _md_to_html(md_text: str) -> str:
    """Render markdown → HTML. Degrades to ``<pre>``-wrapped escaped
    text if the ``markdown`` package isn't importable (so the tool
    still works on a minimal install — output just won't be as pretty)."""
    try:
        from .report_markdown import to_html
        return to_html(md_text)
    except ImportError:
        pass                                     # the older library is stricter about lists, but better than none
    except Exception as e:  # noqa: BLE001
        pretty_log("PDF Report", f"markdown-it failed, using the markdown library: {e}",
                   level="WARNING", icon=Icons.REPORT_PDF)
    try:
        import markdown as _md
        return _md.markdown(
            md_text,
            extensions=["extra", "sane_lists", "tables", "nl2br"],
            output_format="html5",
        )
    except ImportError:
        return f"<pre>{html.escape(md_text)}</pre>"
    except Exception as e:
        # A markdown-lib parse failure must degrade like the missing-lib
        # path (escaped <pre>), not escape the tool as a raw exception.
        pretty_log("PDF Report", f"markdown render failed, using <pre> fallback: {e}",
                   level="WARNING", icon=Icons.REPORT_PDF)
        return f"<pre>{html.escape(md_text)}</pre>"


def _render_to_pdf(full_html: str, out_path: Path, archive=None) -> "tuple[int, bool]":
    """Render ``full_html`` into a multi-page A4 PDF at ``out_path``.

    Uses ``pymupdf.Story`` + ``pymupdf.DocumentWriter`` to flow arbitrary
    HTML across as many pages as needed. Returns ``(page_count, truncated)``
    where ``truncated`` is True when the 200-page safety cap cut content off.
    Raises on a hard render failure — the caller wraps the exception
    into a SYSTEM ERROR string for the LLM."""
    import pymupdf

    mediabox = pymupdf.Rect(0, 0, _PAGE_W, _PAGE_H)
    where = pymupdf.Rect(*_CONTENT_RECT)
    story = pymupdf.Story(html=full_html, archive=archive)

    writer = pymupdf.DocumentWriter(str(out_path))
    pages = 0
    more = True
    truncated = False
    try:
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
            pages += 1
            if pages > 200:            # safety cap
                truncated = more  # content remained → the PDF is cut short
                break
    finally:
        writer.close()
    return pages, truncated


def _chart_refusal(e: Exception):
    """No PDF with a wrong or empty chart in it: every problem at once, so one corrected call is enough."""
    from .outcome import ToolOutcome
    return ToolOutcome.rejected(
        f"SYSTEM ERROR: no PDF was made, because of its charts:\n{e}\nFix this and call report_pdf again with the whole "
        "report.", world_changed=False, reason_code="report_chart_refused")


_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _sanitize_filename(raw: Optional[str]) -> Optional[str]:
    """Return a safe, sandbox-relative filename or None if invalid.

    Rules:
      * Strip whitespace; reject empty.
      * Strip any leading ``./`` and `path.basename` to defeat traversal
        like ``../etc/passwd`` or ``/tmp/x.pdf``.
      * Must match `_SAFE_FILENAME_RE`: starts alphanumeric, body
        alphanumeric / dot / underscore / dash, length ≤ 128.
      * If no `.pdf` suffix, append one (the tool only writes PDFs).
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    # Defeat traversal regardless of separator.
    s = s.replace("\\", "/").split("/")[-1]
    if not s.lower().endswith(".pdf"):
        s = f"{s}.pdf"
    if not _SAFE_FILENAME_RE.match(s):
        return None
    return s


def _keep_replaced(sandbox_dir, out_path: Path, shown: str) -> str:
    """§5AT (delta m4): the file a report is about to replace, kept in the version store; the note for the
    result ("" when nothing was there). Never raises."""
    try:
        import os
        from .file_versions import keep_previous, versions_note, writes_missing
        from ..utils.host_paths import outer_root
        if not os.path.lexists(out_path):
            writes_missing(out_path, outer_root(sandbox_dir))
            return ""
        kept, skipped = keep_previous([out_path], outer_root(sandbox_dir))
        note = versions_note(kept, skipped)
        return f"\n\n(Note: a file named {shown} was already there and this report replaced it. {note})" if note else ""
    except Exception:  # noqa: BLE001
        return ""


def _requested_folder(raw: Any, sandbox_dir: Path) -> Optional[str]:
    """§4ZE: the folder part of a requested name, as "reports/2026/" ("" = none asked for). It used to be dropped
    without a word, so "zcheck/report.pdf" landed in the main folder. None = a folder this tool does not write to:
    outside the workspace, another project's, hidden, a file or a link, or with characters a download link cannot carry."""
    s = str(raw or "").strip().replace("\\", "/")
    parts = [x for x in s.split("/")[:-1] if x not in ("", ".")]
    if parts[:1] == ["workspace"]:                        # as file_system reads it, with or without the "/"
        parts = parts[1:]
    elif s.startswith("/") and parts:
        return None
    # §5AT (delta m5): `Projects/<ID>/x.pdf` is the projects folder on a disk that folds case — read in the one
    # spelling everything below tests (it wrote into the project and skipped the project's hooks, and from
    # inside a project it passed the "another project's folder" test)
    # r2 F12: ONLY `Projects/<the id of a project folder that exists>/` — every leading `Projects/` was folded
    # (`Projects/2026/q3.pdf`, a folder of the owner's own, became `projects/2026/`)
    from ..utils.host_paths import fold_name, outer_root
    if (len(parts) > 1 and fold_name(parts[0]) == "projects" and re.fullmatch(r"[0-9a-fA-F]{12}", parts[1])
            and (outer_root(sandbox_dir) / "projects" / parts[1].lower()).is_dir()):
        parts[0], parts[1] = "projects", parts[1].lower()
    scope = Path(sandbox_dir)
    if scope.parent.name == "projects" and parts[:2] == ["projects", scope.name]:
        parts = parts[2:]
    elif scope.parent.name == "projects" and parts[:1] == ["projects"]:
        return None                                       # another project's folder
    if any(".." in x or not _SAFE_FILENAME_RE.match(x) for x in parts):       # (the download route refuses "..")
        return None
    from ..utils.host_paths import lstat_in_sandbox
    here = scope
    for x in parts:                                       # a file or a link in the way: known before the render
        here = here / x
        try:
            if not stat.S_ISDIR(lstat_in_sandbox(sandbox_dir, here).st_mode):
                return None
        except FileNotFoundError:
            break
        except (OSError, ValueError):
            return None
    return "".join(x + "/" for x in parts)


_IN_TITLE_RE = re.compile(r"\n(subtitle|author|filename|summary|sections|contents|source_files|charts|images)\s*[>:][ \t]*")


def _split_title(title: Any) -> "tuple[str, dict]":
    """A whole call typed into ``title``: "T\\nsubtitle>S\\nauthor>A\\nsections>\\n- heading: …" → ("T", the rest).

    Live 12-15: the model began all three reports this way, and each cost a retry. ``sections`` (YAML) is taken only when
    nothing in it can be lost or changed by reading it; ``unread`` names what was left out, and the call is refused then.
    """
    whole = str(title or "").strip()
    parts = _IN_TITLE_RE.split(whole)
    if len(parts) < 3:
        return whole, {}
    found: dict = {}
    for name, value in zip(parts[1::2], parts[2::2]):
        if name in found:
            return whole, {"unread": name}
        found[name] = value.strip("\n")
    out: dict = {}
    for name, value in found.items():
        if name == "sections":
            out[name] = _yaml_sections(value)
        elif name in ("subtitle", "author", "filename", "summary"):
            block = re.match(r"[|>][-+]?[ \t]*\n", value)
            value = textwrap.dedent(value[block.end():]).strip() if block else value.strip()
            quoted = re.fullmatch(r"([\"'])([^\"'\\]*)\1", value)
            out[name] = quoted.group(2) if quoted else value
        else:
            out[name] = None
        if out[name] is None:
            out["unread"] = name
    return parts[0].strip(), out


_SECTION_KEYS = frozenset(("heading", "title", "name", "body", "content", "text", "charts", "chart", "graphs",
                           "images", "image", "pictures", "figures"))


def _yaml_sections(text: str) -> Any:
    """The sections in ``text``, every value as it is written (no dates, numbers or booleans), or None when YAML would
    drop or change something: a comment, a folded text, a key written twice."""
    try:
        import yaml
    except ImportError:
        return None
    lines = text.split("\n")
    inside: set = set()

    def value(node, depth=0):
        if depth > 12:
            raise ValueError("too deep")
        if isinstance(node, yaml.ScalarNode):
            a, b = node.start_mark, node.end_mark
            if node.style == ">" or (node.style is None and b.line > a.line and "\n" in text[a.index:b.index].strip()):
                raise ValueError("folded: its lines would run together")
            if node.style is None and re.match(r"\s+#", lines[b.line][b.column:] if b.line < len(lines) else ""):
                raise ValueError("cut at a #")
            if node.style in ("|", "'", '"'):
                inside.update(range(a.line + 1, b.line + (b.column > 0)))
                if node.style != "|" and b.line > a.line:
                    raise ValueError("folded")
            return node.value
        if isinstance(node, yaml.SequenceNode):
            return [value(n, depth + 1) for n in node.value]
        out: dict = {}
        for k, v in node.value:
            name = value(k, depth + 1)
            if not isinstance(name, str) or name in out:
                raise ValueError("a key is written twice")       # YAML keeps the last one and loses the other's text
            out[name] = value(v, depth + 1)
        return out
    try:
        # "![shot](a.png)" and "&word" are read as a tag and an anchor, and vanish; an anchor used again can stand for gigabytes
        if any(getattr(e, "anchor", None) or getattr(e, "tag", None)
               for e in yaml.parse(text, Loader=yaml.SafeLoader)):
            return None
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        got = value(node) if isinstance(node, yaml.SequenceNode) else None
    except (yaml.YAMLError, ValueError, TypeError, RecursionError):
        return None
    if any(ln.lstrip().startswith("#") and i not in inside for i, ln in enumerate(lines)):
        return None
    ok = got and all(isinstance(s, dict) and set(s) <= _SECTION_KEYS and isinstance(s.get("body", ""), str)
                     and (s.get("body") or s.get("heading") or s.get("charts")) for s in got)
    return got if ok else None


#: every parameter that can be typed after the list → the other names the tool takes for it
_BESIDE_SECTIONS = {
    "title": ("name", "report_title"), "subtitle": ("subheading",), "author": ("by",),
    "filename": ("output", "path", "file"), "summary": ("abstract", "executive_summary"), "contents": (),
    "source_files": ("files", "from_files", "source_file", "source"),
    "charts": ("chart", "graphs"), "images": ("image", "pictures", "figures")}
_WORDS = ("title", "subtitle", "author", "filename", "summary")
_NOTHING = (None, "", [], {})                    # contents=False is a value
_NEXT_PARAMETER_RE = re.compile(r',\s*"\w+"\s*:')
_LIKE_SECTIONS_RE = re.compile(r"""["'](?:heading|body|content|sections)["']\s*:""")


def _once(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a name is written twice")
    return out


def _wrong_value(name: str, v: Any) -> bool:
    if name == "contents":
        return not isinstance(v, bool) and str(v).lower() not in ("true", "false")
    if name in _WORDS:
        return isinstance(v, (list, dict, bool))
    return not isinstance(v, (str, list, dict))


#: keys of a section that say how it was meant to look, not what it says
_SECTION_MARKS = frozenset(("level", "type", "kind", "id", "order", "index", "number", "style", "format",
                             "page_break"))
#: names of one thing: the page takes the first that is there
_ONE_OF = (("heading", "title", "name"), ("body", "content", "text"), ("charts", "chart", "graphs"),
           ("images", "image", "pictures", "figures"))


def _lost_in(got: Any) -> str:
    """What a section holds that the page would not show: named, never dropped."""
    for s in got if isinstance(got, list) else [got]:
        if isinstance(s, dict):
            lost = [k for k, v in s.items() if k not in _SECTION_KEYS | _SECTION_MARKS and v not in _NOTHING]
            for group in _ONE_OF:
                there = [k for k in group if s.get(k)]
                lost += [k for k in there[1:] if str(s[k]).strip() != str(s[there[0]]).strip()]
            text = next((s[k] for k in _ONE_OF[1] if s.get(k)), "")
            if isinstance(text, dict) or (isinstance(text, (list, tuple)) and any(isinstance(p, (dict, list)) for p in text)):
                return "the body of a section is not text but data; write it as markdown"
            if lost:
                return f"a section holds {', '.join(map(repr, lost))[:120]}, which would not be printed; put it in its body"
        elif s is not None and not isinstance(s, str):
            return f"{str(s)[:40]!r} is not a section"
    return ""


def _read_sections_text(text: str, depth: int = 0) -> "tuple[Any, dict, str]":
    """``sections`` typed as text → (sections, the parameters typed with them, what could not be read).

    Live 12-24/25, six calls: the list was right and the rest of the call was in the same text
    (``[{…}], "charts": […], "filename": "x.pdf"}``). It did not read as JSON, so the raw text was printed as the report
    and the charts were gone, under "SUCCESS". Text that is markdown comes back as it is.
    """
    whole = text
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n?```", text, re.S)
    text = fence.group(1).strip() if fence else text
    if re.match(r'"\w+"\s*:', text) and '"sections"' in text:
        text = "{" + text
    if text[:1] not in ("[", "{"):
        return whole, {}, ""
    # strict=False: a real line break inside a body is not a reason to lose the report
    try:
        got, end = json.JSONDecoder(strict=False, object_pairs_hook=_once).raw_decode(text)
    except (ValueError, RecursionError) as e:
        if fence and "\n```" in text:
            return whole, {}, ""                             # several blocks with prose between them
        if text[0] == "{" and '"sections"' in text and not text.endswith("}") and depth < 3:
            closed = _read_sections_text(text + "}", depth + 1)
            return (whole, {}, "") if closed[0] == text + "}" else closed        # only the last brace is missing
        if re.match(r"(?:\[\s*)?\{\s*[\"']", text) and _LIKE_SECTIONS_RE.search(text):
            return None, {}, f"it is not valid JSON ({e})"
        return whole, {}, ""
    rest = text[end:].strip()
    if fence and rest.startswith("```"):
        return whole, {}, ""                                 # the same: the first block ends here
    items = got if isinstance(got, list) else [got]
    names = {k for i in items if isinstance(i, dict) for k in i}
    glued = bool(_NEXT_PARAMETER_RE.match(rest))
    if rest not in ("", "}") and not glued:
        if names & {"heading", "sections"}:
            return None, {}, f"after the list comes {rest[:80]!r}"
        return whole, {}, ""                                 # prose that starts with a piece of JSON
    if not glued and not names & (_SECTION_KEYS | set(_BESIDE_SECTIONS) | {"sections"}):
        if names and not fence:                              # it would be an empty page
            return None, {}, f"no section has a heading or a body, only {', '.join(sorted(names))[:80]!r}"
        return whole, {}, ""
    if (fence and not glued and not names & {"heading", "sections"}
            and names - _SECTION_KEYS - set(_BESIDE_SECTIONS)):
        return whole, {}, ""                                 # a block of data shown as it is
    beside: dict = {}
    if glued:
        for candidate in ("{" + rest[1:], "{" + rest[1:] + "}"):
            try:
                beside = json.loads(candidate, strict=False, object_pairs_hook=_once)
                break
            except (ValueError, RecursionError):
                continue
        else:
            return None, {}, f"after the list comes {rest[:80]!r}"
    if isinstance(got, dict):
        # the whole call typed into it, with or without a list; or one section with parameters among its keys
        if "sections" in got:
            call = dict(got)
            got = call.pop("sections")
        else:
            section = names & {"heading", "body", "content", "text"} or not names - _SECTION_KEYS - _SECTION_MARKS
            call = {k: v for k, v in got.items() if not section or (k in _BESIDE_SECTIONS and k not in _SECTION_KEYS)}
            if section and got.get("heading") and got.get("title") not in (None, "", got["heading"]):
                call["title"] = got["title"]                 # beside a heading it is the report's own
            got = {k: v for k, v in got.items() if k not in call}
        if set(call) & set(beside):
            return None, {}, "a parameter is written twice"
        beside = {**call, **beside}
        if isinstance(got, str) and got.strip():
            got, inner, problem = _read_sections_text(got, depth + 1) if depth < 3 else (None, {}, "it is nested too deep")
            if problem or set(inner) & set(beside):
                return None, {}, problem or "a parameter is written twice"
            beside.update(inner)
    beside = {k: v for k, v in beside.items() if v not in _NOTHING}
    unknown = sorted(set(beside) - set(_BESIDE_SECTIONS))
    if unknown:
        return None, {}, f"with the list comes {', '.join(unknown)[:80]!r}, which is not a parameter"
    wrong = [k for k, v in beside.items() if _wrong_value(k, v)]
    if wrong:
        return None, {}, f"the value of {', '.join(wrong)} typed with the list has the wrong type"
    if got is not None and not isinstance(got, (list, dict, str)):
        return None, {}, "it holds no list of sections"
    return got or None, {k: str(v).strip() if k in _WORDS else v for k, v in beside.items()}, ""


async def tool_generate_pdf(
    title: str = "",
    sections: Any = None,
    subtitle: str = "",
    author: str = "",
    filename: str = "",
    sandbox_dir: Path = None,
    source_files: Any = None,
    summary: str = "",
    contents: Any = None,
    sandbox_manager: Any = None,
    **kwargs,
) -> str:
    """Native PDF report tool. See module docstring for input shape.

    Returns either:
      - ``"SUCCESS: ... [Open PDF](/api/download/report_xxx.pdf)"``
      - ``"SYSTEM ERROR: ..."``  (validation or render failure)
    """
    # --- PARAMETER HALLUCINATION HEALING (mirrors tool_generate_image) ---
    title, _inside = _split_title(title)
    if _inside.get("unread"):
        return ("SYSTEM ERROR: the whole call was typed into 'title', and its "
                f"'{_inside['unread']}' could not be read without losing something. No PDF was made. Pass every "
                "parameter on its own: title='…', subtitle='…', summary='…', sections=[{'heading': '…', 'body': '…'}].")
    if _inside:
        subtitle = subtitle or _inside.get("subtitle", "")
        author = author or _inside.get("author", "")
        filename = filename or _inside.get("filename", "")
        summary = summary or _inside.get("summary", "")
        sections = sections or _inside.get("sections")
    if isinstance(sections, (str, list, dict)) and sections:
        sections, _beside, _problem = (_read_sections_text(sections) if isinstance(sections, str) else (sections, {}, ""))
        if not _problem and isinstance(sections, (list, dict)):
            _problem = _lost_in(sections)
        _given = {"title": title, "subtitle": subtitle, "author": author, "filename": filename, "summary": summary,
                  "contents": contents, "source_files": source_files,
                  "charts": kwargs.get("charts"), "images": kwargs.get("images")}
        for k, others in _BESIDE_SECTIONS.items():
            if _given[k] in _NOTHING:
                _given[k] = next((kwargs[n] for n in others if kwargs.get(n)), _given[k])
        _twice = [k for k, v in _beside.items() if _given[k] not in _NOTHING
                  and (str(_given[k]).strip() if k in _WORDS else _given[k]) != v]
        if _twice:
            _problem = f"{', '.join(_twice)} is given both inside it and on its own, with different values"
        if _problem:
            from .outcome import ToolOutcome
            return ToolOutcome.rejected(
                f"SYSTEM ERROR: 'sections' could not be read: {_problem}. No PDF was made. Call report_pdf again with "
                "sections as a list, [{'heading': '…', 'body': '…', 'charts': […]}], and every other parameter on its own, "
                "not after the list.", world_changed=False, reason_code="report_sections_unread")
        _all = {**_given, **_beside}
        title, subtitle, author, filename, summary, contents, source_files = (
            _all[k] for k in ("title", "subtitle", "author", "filename", "summary", "contents", "source_files"))
        kwargs.update({k: _all[k] for k in ("charts", "images") if _all[k]})
        if _beside:
            pretty_log("PDF Report", f"read from the sections text: {', '.join(sorted(_beside))}", icon=Icons.REPORT_PDF)
    title = (title or kwargs.get("name") or kwargs.get("report_title") or "").strip()
    subtitle = (subtitle or kwargs.get("subheading") or "").strip()
    author = (author or kwargs.get("by") or "").strip()

    secs = _normalise_sections(
        sections,
        kwargs.get("body"),
        kwargs.get("content") or kwargs.get("markdown") or kwargs.get("text"),
    )

    summary = _joined(summary or kwargs.get("abstract") or kwargs.get("executive_summary") or "").strip()
    _extra = {k: v for k, v in (
        ("charts", kwargs.get("charts") or kwargs.get("chart") or kwargs.get("graphs")),
        ("images", kwargs.get("images") or kwargs.get("image") or kwargs.get("pictures") or kwargs.get("figures"))) if v}
    if _extra:                                   # §4XS: given beside the sections instead of inside one
        secs.append({"heading": "", "body": "", **_extra})

    # Build sections directly from sandbox source files when asked. This is
    # the scalable path for a detailed report compiled from many task
    # files: the model lists the files (cheap) and the tool reads + splits
    # them, so the full content reaches the PDF without being squeezed
    # through the model's output tokens (which produced a thin summary /
    # a stall). Any explicit sections (e.g. an intro) lead; file sections
    # follow.
    source_files = (
        source_files or kwargs.get("files") or kwargs.get("from_files")
        or kwargs.get("source_file") or kwargs.get("source")
    )
    file_missing: list[str] = []
    if source_files and sandbox_dir is not None:
        # Off the event loop: this reads up to 25 MB per file.
        file_secs, file_missing = await asyncio.to_thread(
            _sections_from_files, Path(sandbox_dir), source_files)
        secs = secs + file_secs

    if not title:
        return (
            "SYSTEM ERROR: 'title' is REQUIRED for report_pdf. Pass the "
            "report's display title as a string (e.g. title='Top 5 Tech "
            "Trends for 2027')."
        )
    if not secs:
        _miss = (f" (source_files given but none readable: {file_missing})"
                 if file_missing else "")
        # Append the files-that-DO-exist hint on THIS path too — it is the
        # exact scenario the hint was built for (the model invented all the
        # source_file names, so nothing rendered and it would otherwise
        # guess again). Previously the hint only fired on the SUCCESS path,
        # which required at least one section to have rendered.
        _exist_hint = (await asyncio.to_thread(_available_files_hint, Path(sandbox_dir))
                       if (file_missing and sandbox_dir is not None) else "")
        return (
            "SYSTEM ERROR: 'sections' is REQUIRED for report_pdf. Pass a "
            "list of {heading, body} dicts (body is markdown), a single "
            "markdown string, OR — to compile a detailed report from files "
            "you already wrote — source_files=['a.md','b.md', …] and the "
            "tool will read and section them for you." + _miss + _exist_hint
        )

    # §5AT (delta m6): sections=[{}] or [{"heading": "Findings", "body": ""}] made a one-page PDF of a title and
    # answered SUCCESS. A report with no text, no chart and no picture in any section is not a report.
    if not summary and not any(str(s.get("body") or "").strip() or s.get("charts") or s.get("images") for s in secs):
        from .outcome import ToolOutcome
        return ToolOutcome.rejected(
            "SYSTEM ERROR: the report is EMPTY — no section has any text, chart or picture"
            + (f" (source files that gave nothing: {file_missing})" if file_missing else "")
            + ". No PDF was made. Call report_pdf again with the text in each section's 'body' (markdown), or with "
            "source_files that hold it.", world_changed=False, reason_code="report_empty")

    total_chars = len(summary) + sum(len(s.get("body", "")) for s in secs)
    if total_chars > _MAX_BODY_CHARS:
        return (
            f"SYSTEM ERROR: report bodies total {total_chars:,} chars, which "
            f"exceeds the {_MAX_BODY_CHARS:,}-char per-report cap. Split the "
            "report into multiple calls or trim the bodies."
        )

    if sandbox_dir is None:
        return "SYSTEM ERROR: report_pdf requires a sandbox_dir (none was wired by the registry)."

    sandbox_dir = Path(sandbox_dir)
    from ..utils.host_paths import makedirs_in_sandbox, write_into_sandbox
    try:
        makedirs_in_sandbox(sandbox_dir)         # §4XC r2: never created through a link
    except (OSError, ValueError) as e:
        return f"SYSTEM ERROR: the workspace folder is not usable ({e})."

    # Caller may supply a `filename` (or hallucinate it as `name`/
    # `output`/`path`). Sanitize it through `_sanitize_filename` to
    # block traversal and bad shapes; if nothing usable is supplied,
    # fall back to a generated `report_<8hex>.pdf`.
    requested_name = (
        filename
        or kwargs.get("output")
        or kwargs.get("path")
        or kwargs.get("file")
    )
    safe_name = _sanitize_filename(requested_name)
    if requested_name and not safe_name:
        return (
            "SYSTEM ERROR: requested filename "
            f"{requested_name!r} is not safe — must start with "
            "alphanumeric and contain only letters/digits/./_/-"
        )
    final_name = safe_name or f"report_{uuid.uuid4().hex[:8]}.pdf"
    folder = _requested_folder(requested_name, sandbox_dir) if safe_name else ""
    _folder_note = ("" if folder is not None else
                    f"\n\n(Note: the folder in {str(requested_name)[:200]!r} cannot be used, so the report is in the main "
                    f"folder as {final_name}. Tell the user.)")
    folder = folder or ""
    out_path = sandbox_dir / folder / final_name
    # §5AT M4: a probe writes nothing of the owner's (the one rule of every file writer)
    from .file_system import probe_write_refusal
    _wall = probe_write_refusal(sandbox_dir, out_path)
    if _wall:
        from .outcome import ToolOutcome
        return ToolOutcome.rejected(_wall, world_changed=False, reason_code="not_owner_write")

    # The /api/download/<path> route resolves against the sandbox ROOT, but
    # when a project is active sandbox_dir is scoped to <root>/projects/<id>.
    # Build the download link RELATIVE TO THE ROOT so the file is reachable
    # (the route accepts a sub-path and containment-checks it).
    from .file_system import project_download_prefix
    download_rel = f"{project_download_prefix(sandbox_dir)}{folder}{final_name}"

    pretty_log("PDF Report", f"Title: {title[:60]} | sections={len(secs)}", icon=Icons.REPORT_PDF)

    try:
        # Markdown parsing over up to 200k chars, pictures and data files — off
        # the event loop, and inside the try so an unexpected failure surfaces
        # as a SYSTEM ERROR string rather than a raw exception.
        from . import report_layout as _layout
        from .report_charts import ChartError
        _toc = contents if isinstance(contents, bool) else {"true": True, "false": False}.get(str(contents).lower())
        try:
            report = await asyncio.to_thread(_layout.compose, title, subtitle, author, summary, secs, sandbox_dir,
                                             _md_to_html, _toc)
        except ChartError as e:
            return _chart_refusal(e)
        _lost: list[str] = []
        _why_basic = ""
        _pdf_bytes, pages, _pdf_truncated = None, 0, False
        if sandbox_manager is not None:
            try:
                _raw, _failed = await asyncio.to_thread(_layout.render_in_sandbox, report, sandbox_manager)
                _pdf_bytes, pages, _pdf_truncated = await asyncio.to_thread(
                    _layout.finish_pdf, _raw, report, title, author)
                _lost = [f"chart {f.get('chart', 0) + 1} could not be drawn ({f.get('why', '')})" for f in _failed]
            except Exception as e:  # noqa: BLE001 — the basic engine takes over
                _pdf_bytes = None
                _why_basic = str(e)[:200]
                pretty_log("PDF Report", f"sandbox print failed, using the basic layout: {str(e)[:200]}",
                           level="WARNING", icon=Icons.REPORT_PDF)
        _basic = _pdf_bytes is None
        # §4XC r2: pymupdf wrote `out_path` BY PATH inside the sandbox (a planted
        # link at the name or a swapped parent overwrote a host file). Render
        # into a private HOST temp folder, then write the bytes once, atomically,
        # through the pinned walk from the outer root.
        if _basic:
            import tempfile as _tf
            full_html, _archive, _no = await asyncio.to_thread(_layout.basic_html, report, _CSS)
            _lost = [f"{x} (the sandbox could not print this report{': ' + _why_basic if _why_basic else ''})" for x in _no]
            with _tf.TemporaryDirectory(prefix="ghost_pdf_") as _td:
                _tmp_out = Path(_td) / final_name
                pages, _pdf_truncated = await asyncio.to_thread(_render_to_pdf, full_html, _tmp_out, _archive)
                try:
                    _pdf_bytes = _tmp_out.read_bytes()
                except OSError as e:
                    return f"SYSTEM ERROR: PDF render reported success but the file is missing ({e})."
        _in_project = folder.startswith("projects/")      # no project active: that folder is not watched (registry)
        if _in_project:
            from .file_system import note_project_write_hook, prepare_project_write_hook
            prepare_project_write_hook(sandbox_dir, out_path)
        # §5AT (delta m4): a report written over a file of that name keeps the earlier one first, as every
        # other overwrite does — `filename="contract.pdf"` replaced the owner's own PDF and kept nothing
        from .file_versions import own_writes
        with own_writes():                                    # §5AT r2 F1
            _folder_note += await asyncio.to_thread(_keep_replaced, sandbox_dir, out_path, f"{folder}{final_name}")
            await asyncio.to_thread(write_into_sandbox, sandbox_dir, out_path, _pdf_bytes)
        if _in_project:
            _folder_note += note_project_write_hook(sandbox_dir, out_path) or ""
    except ImportError as e:
        return (
            f"SYSTEM ERROR: PDF engine unavailable ({e}). PyMuPDF is "
            "a hard dependency — reinstall via `pip install -r requirements.txt`."
        )
    except Exception as e:
        # Nothing half-written can be in the sandbox: the render goes to a
        # private temp folder and the sandbox write is atomic (§4XC r2).
        return f"SYSTEM ERROR: PDF render failed: {type(e).__name__}: {e}"

    # stat() is outside the render try/except — guard it so a "successful"
    # render that produced no file surfaces a clean error, not a raw crash.
    size_kb = len(_pdf_bytes) / 1024
    _miss_note = (
        f"\n\n(Note: {len(file_missing)} source file(s) could not be read and "
        f"were skipped: {file_missing}.)"
        + await asyncio.to_thread(_available_files_hint, Path(sandbox_dir))
        if file_missing else ""
    )
    _trunc_note = (
        "\n\n⚠️ The document exceeded the 200-page safety cap and was TRUNCATED — "
        "content is missing. Split it into multiple reports or shorten the input."
        if _pdf_truncated else ""
    )
    # live 12-15: "do not call again with the same title" made the model rename a corrected report "… · final" and leave
    # three PDFs behind
    _again = ("DO NOT REPEAT THIS CALL. Only if the PDF itself must change (a mistake, something missing), call again with "
              f"the SAME title and filename=\"{folder}{final_name}\": the new one replaces it. ")
    if not report.figures:
        _again = "It holds NO charts and NO pictures. " + _again
    _text = (
        f"SUCCESS: PDF report generated ({pages} page(s), {size_kb:.1f} KB). "
        f"{_again}Respond DIRECTLY "
        "to the user by including this exact markdown so the file is "
        f"offered for download:\n\n"
        f"[📄 {title} (PDF)](/api/download/{download_rel})"
        f"{_miss_note}{_trunc_note}{_folder_note}"
    )
    if _lost and _basic:
        if sandbox_manager is not None and time.monotonic() - _RETRY_OFFERED.get(title, -1e9) > 900:
            _RETRY_OFFERED[title] = time.monotonic()
            _text = _text.replace(_again,
                                  "The charts are missing because the sandbox failed, not the report: make the same call ONCE more. ")
        report.facts = [f for f in report.facts if " chart, " not in f.split("\n")[0]]
    if report.facts:
        _text += ("\n\nWHAT THE FIGURES SHOW (read from the files — compare with what you know; if a range is wrong, fix "
                  "the data file or the text and make the report again):\n" + "\n".join(report.facts))
    if _basic and sandbox_manager is not None:
        _text += "\n\n(Printed with the basic layout: the sandbox could not print this one.)"
    _gone = list(dict.fromkeys(report.missing)) + _lost
    if _gone or report.cut:
        _text += "\n\nNOT IN THE PDF:\n- " + "\n- ".join((_gone + report.cut)[:20])
    pretty_log("PDF Report", f"{final_name}: {pages} page(s), {report.figures} figure(s)"
               + (f", {len(_gone)} left out" if _gone else "") + (f", {len(report.cut)} table(s) cut" if report.cut else "") + (", basic layout" if _basic else ""),
               icon=Icons.REPORT_PDF)
    if file_missing or _pdf_truncated or _gone or report.cut:
        # an INCOMPLETE report is not a success (§4LZ B4): declared partial,
        # and the head says so — the user must be told what is missing
        from .outcome import ToolOutcome
        return ToolOutcome.partial(
            "PARTIAL: the PDF was generated but is INCOMPLETE — "
            + ("source files were skipped; " if file_missing else "")
            + (f"{len(_gone)} picture(s) or chart(s) are missing; " if _gone else "")
            + (f"{len(report.cut)} table(s) are cut at the right edge; " if report.cut else "")
            + ("the 200-page cap truncated it; " if _pdf_truncated else "")
            + "tell the user exactly what is missing.\n\n" + _text,
            reason_code="report_incomplete")
    return _text
