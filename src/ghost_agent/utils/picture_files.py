"""§5BG: which files a `vision_analysis` target names. One reading for the tool, the member check and the file ledger:
two readings of the same text would let a call open a file that the check never saw."""
import ast
import json
import os
import re
from pathlib import Path

FILE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff",
                 ".heic", ".heif", ".avif", ".svg", ".pdf")


_NOTHING = frozenset({"", "0", "none", "null", "nil", "undefined", "n/a", "all", "full", "false", "[]", "{}", "()"})


def nothing_said(value) -> bool:
    """An argument that a model filled in although it had nothing to say: None, 0, False, an empty list, "none", "all"."""
    if value is None or value is False or (isinstance(value, (int, float)) and value == 0):
        return True
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return str(value).strip().strip("'\"").strip().lower() in _NOTHING


def _ends_like_a_file(piece: str) -> bool:
    return piece.split("?")[0].lower().endswith(FILE_SUFFIXES)


def picture_targets(target) -> list:
    """The pictures of a target, in order: a list, a JSON list, or names separated by commas or line breaks. A comma
    splits only between two pieces that end like files ("Kos, beach.png" is one name); in an address only a comma
    with a space after it does."""
    if isinstance(target, (list, tuple)):
        return [str(t).strip() for t in target if not nothing_said(t)]
    if nothing_said(target):
        return []
    text = str(target).strip()
    if text.startswith("[") and text.endswith("]"):
        for read in (json.loads, ast.literal_eval):          # ['a.png', 'b.png'] is Python's spelling
            try:
                got = read(text)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                continue
            if isinstance(got, list) and all(isinstance(t, str) or nothing_said(t) for t in got):
                return [t.strip() for t in got if not nothing_said(t)]
            break
    text = re.sub(r"^[,\s]+|[,\s]+$", "", text)
    out, held = [], ""
    for bit in re.split(r"(,\s+|\s*\n\s*)" if "://" in text else r"(,\s*|\s*\n\s*)", text):
        if re.fullmatch(r",\s*|\s*\n\s*", bit) and _ends_like_a_file(held):
            out.append(held)
            held = ""
        else:
            held += bit
    if held:
        out.append(held)
    return [t.strip() for t in out] if len(out) > 1 and all(map(_ends_like_a_file, out)) else ([text] if text else [])


def in_projects(sandbox_dir, name, most: int = 6) -> list:
    """The regular files called ``name`` (a bare name) in the projects' folders, hidden folders skipped, at most
    ``most``. Listed without following a link."""
    from .host_paths import outer_root, regular_files_named
    import glob
    base = str(name or "").strip().lstrip("/")
    if not base or base.startswith(".") or os.path.basename(base) != base or sandbox_dir is None:
        return []
    root = outer_root(sandbox_dir)
    try:
        found = [p for p, _st in regular_files_named(root, Path(root) / "projects", glob.escape(base))
                 if not any(part.startswith(".") for part in os.path.relpath(p, root).split(os.sep))]
    except Exception:  # noqa: BLE001 — nothing to list
        return []
    return sorted(found)[:most]
