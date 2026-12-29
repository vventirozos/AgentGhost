"""§4ST: an experiment task closes DONE only on a model run that really happened.

Request b45ec99f (2026-11-01): three "Run Experiment … probe_model runs …"
tasks were built by the coding executor, which WROTE the transcripts and the
scores; all three closed DONE. The §4QA hold that should have stopped them is
decided on WORDS (does the goal / the task name a model?), and three review
rounds of §4SS showed those words flip-flop between holding ordinary work and
missing real experiments.

This gate is decided on what RAN. ``probe_model`` keeps a byte copy of every
transcript it saves OUTSIDE the sandbox (``core.probe_transcripts``); nothing
else can make one — not the coding executor, not a file write. So:

* **Trigger** (when is a task "a model experiment" at close?) — either
  - the §4QA/§4SS detector says so (`is_model_experiment`), or
  - a file the task delivers READS like model output: a transcript heading or
    label ("## Transcripts", "**Transcript:**", "Model response:"). The fake
    b45ec99f files had both. (The bare word ``probe_model`` is NOT a shape: a
    protocol that plans the runs names it too.) This half is on
    the output, so a task worded so that the detector misses it ("repeat the
    ladder on the worker node; scoring via results/analyze.py") is still
    caught once it writes transcripts.
* **Backing** — the close's own words (its ``result``) or a delivered file
  CITES a transcript kept for this project (its saved path or file name,
  `probe_transcripts.cites`), directly or through one project file it names
  (an analysis citing ``results/exp1.md``, which cites the run transcript).

A triggered task with no backing is refused (owner's ``task_update``) or not
closed (autoadvance). For a false trigger — a protocol that only *describes*
transcripts, a survey of published chatbot studies — the owner's close can
pass ``override={"model_run": "<why>"}`` (formerly ``not_model_data``); the reason is stored with the task and in
the project ledger, so a waiver is never silent.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

logger = logging.getLogger("GhostAgent")

#: a delivered file that reads like model output
_OUTPUT_SHAPE_RE = re.compile(
    r"(?im)^[ \t>]*(?:#{1,6}[^\n]*\btranscripts?\b"                       # a heading naming transcripts
    r"|[*_]{0,2}[ \t]*(?:transcript|model[ \t]+(?:response|answer|output)s?)"
    r"[ \t]*[*_]{0,2}[ \t]*:)")                                           # a "Transcript:" label
#: a file that claims to HOLD transcripts — what a refused build's
#: quarantine moves (a protocol's one worked "Model output:" example is
#: refused at close but stays where later tasks read it)
_TRANSCRIPT_CLAIM_RE = re.compile(
    r"(?im)^[ \t>]*[*_]{0,2}[ \t]*transcripts?[ \t]*[*_]{0,2}[ \t]*:")
#: r2: a LABEL only — a protocol's "## Transcripts" heading ("each run is
#: made with probe_model(save_to=…)") moved the task's own declared file
#: files the gate reads: text a write-up can be
_TEXT_SUFFIXES = (".md", ".txt", ".rst", ".csv", ".tsv", ".json", ".html", ".htm", ".tex", ".yaml", ".yml")
#: files whose SHAPE is judged — prose only (review r1 C1: a ``# load the
#: transcripts`` comment in .py, a ``transcript:`` YAML key or a typed field
#: read as a heading/label, and the build's source was quarantined)
_PROSE_SUFFIXES = (".md", ".txt", ".rst", ".html", ".htm", ".tex")
#: a "Model response:" label is model output on its own
_MODEL_LABEL_RE = re.compile(
    r"(?im)^[ \t>]*[*_]{0,2}[ \t]*model[ \t]+(?:response|answer|output)s?[ \t]*[*_]{0,2}[ \t]*:")
#: §5BH: what a write-up of model runs mentions and notes about models do not
_RUN_RE = re.compile(r"(?i)\bprompts?\b|\bprobe_model\b")
_MAX_READ = 512 * 1024
_MAX_FILES = 24
#: the shortest waiver reason the owner's close accepts
MIN_WAIVER_CHARS = 12


def _read(ws: Path, rel: str) -> Optional[str]:
    """The text of workspace file ``rel`` — never outside ``ws`` (a link out
    is not read), at most _MAX_READ bytes. None when unreadable."""
    try:
        rel = str(rel or "").strip().lstrip("/")
        if not rel or ".." in rel.split("/"):
            return None
        data = _read_ws(ws, rel, _MAX_READ)
        return None if data is None else data.decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None


def _read_ws(ws: Path, rel: str, cap: int):
    """§4XC r2: the first ``cap`` bytes of the workspace file ``rel`` — None when
    it is missing, not a regular file, or leads out. A link INSIDE the
    workspace is read like the file (delivering a link must not hide a
    write-up): it is resolved, judged inside, and then read through the pinned
    walk from the outer root at its resolved spelling, so a folder swapped for
    a link after the judgement is refused, and a FIFO cannot wedge the read."""
    from ..utils.host_paths import read_in_sandbox
    target = ws / rel
    real_ws = os.path.realpath(ws)
    real = os.path.realpath(target)
    if not real.startswith(real_ws + os.sep):
        return None
    try:
        return read_in_sandbox(ws, Path(real), cap)
    except (OSError, ValueError):
        return None


def _named_text_files(ws: Path, texts: Iterable[str]) -> List[str]:
    """Existing text files of the workspace that ``texts`` name by path or
    basename (the §4SS token rule)."""
    from .workspace_cleanup import _named_tokens
    names, paths = _named_tokens(texts)
    out: List[str] = []
    try:
        from .workspace_cleanup import _walk            # §4XC r2: listed relative to dir fds (pinned)
        for dirpath, _dirs, files in _walk(ws, topdown=True):
            if dirpath == str(ws):
                _dirs[:] = [d for d in _dirs if d != QUARANTINE_DIR]     # a quarantined run is no data
            for f in files:
                low = f.lower()
                if not low.endswith(_TEXT_SUFFIXES):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, f), ws).replace(os.sep, "/")
                if rel.lower() in paths or low in names:
                    out.append(rel)
                    if len(out) >= _MAX_FILES:
                        return out
    except OSError:
        pass
    return out


#: §4UI: a task the PLAN declared one of these is not judged a model
#: experiment by its words (a methods write-up, a research brief about
#: experiments) when it declares a PROSE deliverable — what it WRITES is still
#: judged (transcript-shaped files). A non-prose or missing file keeps the words.
#: Not "build": a declared build that runs prompts on a model is the fake the
#: gate exists for (r1 MAJOR 2's pin)
NOT_EXPERIMENT_KINDS = frozenset({"write", "research"})
#: the plain-text deliverables that exemption needs (not .html: tags hide the
#: label lines the shape check reads)
_EXEMPT_PROSE_SUFFIXES = (".md", ".txt", ".rst", ".tex")
#: a file path in a result text: a name with a slash or an extension of 2–8
#: letters/digits ("results/answers.jsonl", "out.csv")
_RESULT_PATH_RE = re.compile(r"(?<![\w./-])((?:[\w.-]+/)*[\w-]+\.[A-Za-z][A-Za-z0-9]{1,7})(?![\w/])")


def planned_kind(store, project_id: str, task_id: str, kind: str) -> str:
    """The task's kind as the gate may trust it: a kind the plan declared, or
    ``model_run`` however it was set. A non-experiment kind set LATER by
    task_update (a ``kind_changed`` event) is not trusted — r1 MAJOR 2: a
    retype must never remove the gate. Never raises ("" on error)."""
    k = str(kind or "").strip()
    if not k or k == "model_run":
        return k
    try:
        if store.latest_task_event(project_id, task_id, ("kind_changed",)):
            return ""
    except Exception:  # noqa: BLE001
        return ""
    return k


def unrun_experiment_problem(store, project_id: str, description: str, *,
                             files: Sequence[str] = (), result_text: str = "",
                             kind: str = "") -> Optional[str]:
    """Why this task may not close DONE — it is a model experiment (by its
    words or by what it wrote) and nothing it delivers cites a kept
    ``probe_model`` transcript — else None. Never raises (None on error: the
    other close gates still apply)."""
    return unrun_experiment_check(store, project_id, description, files=files,
                                  result_text=result_text, kind=kind)[0]


def unrun_experiment_check(store, project_id: str, description: str, *,
                           files: Sequence[str] = (), result_text: str = "",
                           kind: str = ""):
    """(problem, claimed files): the problem as above, and the delivered files
    that claim to hold transcripts (what `quarantine` moves). (None, []) when
    the close may stand. Never raises."""
    try:
        from . import probe_transcripts as PT
        from .project_advancer import is_model_experiment, _project_task_texts, _names_a_model
        from .task_deliverable import declared_deliverable
        ws = Path(store.ensure_workspace(project_id))
        desc = str(description or "")
        cand: List[str] = []
        # r1 C2: only files the close itself DELIVERED may be quarantined —
        # never a declared-only or result-named file (an input, the owner's)
        def _norm(r) -> str:
            r = str(r or "").strip().replace("\\", "/").lstrip("/")
            while r.startswith("./"):
                r = r[2:]
            return r
        own = {_norm(r) for r in (files or ())}
        for rel in list(files or ()) + [declared_deliverable(desc) or ""]:
            rel = _norm(rel)
            if rel and rel not in cand:
                cand.append(rel)
        # OUTPUTS only: what the close says it wrote. A file the description
        # names is often an INPUT ("Compile the PDF from research/protocol.md")
        for rel in _named_text_files(ws, [str(result_text or "")]):
            if rel not in cand:
                cand.append(rel)
        bodies = {rel: t for rel in cand[:_MAX_FILES] if (t := _read(ws, rel)) is not None}

        proj = store.get_project(project_id) or {}
        # §4SU Phase 2: a task DECLARED model_run is an experiment whatever its
        # words; another kind is still judged by them (r1 MAJOR 2: a kind
        # that removed the gate let task_update task_kind="build" skip it —
        # a false trigger has the waiver, recorded)
        # §4UI: a kind the plan declared not-an-experiment (see planned_kind —
        # callers pass the trusted kind) is not judged by its words
        # — but only when what it delivers is PROSE, where the transcript-shape
        # check below still reads it (§4UI r1 MAJOR 1: a "write" task that
        # records model answers into results/answers.json, or into nothing
        # but its result text, skipped every check)
        # (r2 m1: not .html — tags hide the line-anchored labels from the shape
        # check — and every candidate, also a file the result text names)
        _decl = _norm(declared_deliverable(desc) or "")
        # (r3 m1: and any path the result text names, whatever its suffix —
        # `_named_text_files` only collects known text suffixes that exist,
        # so "answers in results/answers.jsonl" never reached `cand`)
        _named_any = _RESULT_PATH_RE.findall(str(result_text or ""))
        _prose_only = bool(_decl) and all(
            r.lower().endswith(_EXEMPT_PROSE_SUFFIXES) for r in ([_decl] + cand + _named_any))
        _trusted_not_exp = kind in NOT_EXPERIMENT_KINDS and _prose_only
        by_words = (kind == "model_run"
                    or (not _trusted_not_exp
                        and is_model_experiment(desc, proj.get("goal"), _project_task_texts(store, project_id))))
        # r1 C1: a transcript heading/label is a MODEL's output only in a
        # file that names a model or probe_model (meeting, interview, podcast
        # and court transcripts are ordinary work); prose files only
        shaped = sorted(rel for rel, t in bodies.items()
                        if rel.lower().endswith(_PROSE_SUFFIXES)
                        and (_MODEL_LABEL_RE.search(t)
                             or (_OUTPUT_SHAPE_RE.search(t) and _names_a_model(t))))
        # §5BH: outside a model-run task the file must also tell of a run: a prompt, probe_model or a "Model response:".
        # Podcast notes that mention two models and have a "Transcript" heading were refused as a faked run
        if not (by_words or any(_RUN_RE.search(bodies[rel]) or _MODEL_LABEL_RE.search(bodies[rel]) for rel in shaped)):
            return None, []

        rec = PT.recorded(store.memory_dir, project_id)
        kept = [rel for rel, _t in rec]
        # a delivered file that IS a kept transcript (probe_model save_to)
        # backs itself — by its BYTES (r1 C3: a fake written over a kept
        # transcript's path passed on the path alone)
        if any(bodies.get(rel) == text for rel, text in rec):
            return None, []

        def _cites(text: str) -> bool:
            return any(PT.cites(text, k) for k in kept)

        if kept:
            if _cites(str(result_text or "")) or any(_cites(t) for t in bodies.values()):
                return None, []
            # one hop: a project file the deliverable names, which cites a transcript
            hop = _named_text_files(ws, list(bodies.values()) + [str(result_text or "")])
            for rel in hop:
                if rel in bodies:
                    continue
                t = _read(ws, rel)
                if t and _cites(t):
                    return None, []

        why = ("it is declared a model_run task" if kind == "model_run"
               else "its task text says a model is run" if by_words
               else f"{', '.join(shaped[:3])} reads like model output (a transcript heading or label)")
        have = (f"{len(kept)} probe transcript(s) are kept for this project, but nothing this task "
                f"delivers cites one" if kept else "no probe_model transcript has been recorded for this project")
        return (f"this looks like a model experiment ({why}) and {have}. A model's answers come only "
                "from probe_model: run the prompts with probe_model(save_to=\"results/<new>.md\"), then "
                "write the results FROM that transcript and name its path in the results file or the "
                "close's result"), sorted(rel for rel in shaped if rel in own
                                         and _TRANSCRIPT_CLAIM_RE.search(bodies[rel]))
    except Exception:  # noqa: BLE001
        # r1 M4: production logs at INFO — a debug line hid a gate that was off
        logger.warning("model run gate skipped (the close stands)", exc_info=True)
        return None, []


#: where a refused build's model-output-shaped files go (§4QA-c precedent)
QUARANTINE_DIR = "simulated"


def _holds(ws: Path, rel: str, text: str) -> bool:
    """The workspace file ``rel`` (inside ``ws``, no link out) holds exactly the kept transcript's bytes."""
    try:
        if ".." in rel.split("/"):
            return False
        data = text.encode("utf-8", errors="replace")
        got = _read_ws(ws, rel, len(data) + 1)          # §4XC r2: pinned, one byte past: a longer file differs
        return got is not None and got == data
    except (OSError, ValueError):
        return False


def _kept(store, project_id: str) -> List[tuple]:
    """(normal project-relative path, kept text) per kept transcript — the index holds `save_to` as typed
    ("./results/a.md", "projects/<id>/results/a.md"); everything else here uses the store's normal form."""
    from . import probe_transcripts as PT
    out = []
    for rel, text in PT.recorded(store.memory_dir, project_id):
        norm = store._normalize_rel_path(project_id, rel)
        if norm:
            out.append((norm, text))
    return out


def intact_transcript_paths(store, project_id: str) -> List[str]:
    """The kept transcripts whose workspace file still holds the kept bytes (a file the model wrote over a
    transcript's path is the model's work again). Never raises."""
    try:
        ws = Path(store.ensure_workspace(project_id))
        return list(dict.fromkeys(rel for rel, text in _kept(store, project_id) if _holds(ws, rel, text)))
    except Exception:  # noqa: BLE001
        return []


def kept_transcript_paths(store, project_id: str) -> List[str]:
    """§4WI: the project-relative paths `probe_model save_to` wrote and the system kept a copy of. Never raises."""
    try:
        return list(dict.fromkeys(rel for rel, _t in _kept(store, project_id)))
    except Exception:  # noqa: BLE001
        return []


def cited_transcripts(store, project_id: str, files: Sequence[str] = (), result_text: str = "") -> List[str]:
    """§4WI (req 10ead76e): the kept transcripts a close's delivered files or result text CITE (directly, or
    through one project file they name — the model-run gate's own reach), whose file on disk still holds the
    kept bytes (review: a file the model wrote over a transcript's path is not one) and that no task holds
    yet. A transcript is written by the probe tool, so no close named it: nine of them sat unregistered until
    the project's sweep "recovered" them onto the last task closed. Never raises."""
    try:
        from . import probe_transcripts as PT
        kept = _kept(store, project_id)
        if not kept:
            return []
        ws = Path(store.ensure_workspace(project_id))
        have = {str(p).lower() for p in store.list_deliverables(project_id)}
        texts = [str(result_text or "")]
        seen = set()
        for rel in list(files or ())[:_MAX_FILES]:
            rel = str(rel or "").strip().replace("\\", "/").lstrip("/")
            t = _read(ws, rel)
            if t:
                seen.add(rel)
                texts.append(t)
        # one hop — but not into ANOTHER task's deliverable (2nd reader: a summary closed first took the
        # transcripts of the experiment write-ups it names)
        for rel in _named_text_files(ws, list(texts)):
            if rel not in seen and rel.lower() not in have and (t := _read(ws, rel)):
                texts.append(t)
        out = []
        for rel, text in kept:
            if rel in out or rel.lower() in have or not _holds(ws, rel, text):
                continue
            if any(PT.cites(t, rel) for t in texts):
                out.append(rel)
        return out
    except Exception:  # noqa: BLE001
        logger.debug("cited transcripts not listed", exc_info=True)
        return []


def register_cited_transcripts(store, project_id: str, task_id: str, files: Sequence[str] = (),
                               result_text: str = "") -> List[str]:
    """§4WI: put the transcripts a DONE cites on the task that ran them. Called before the status flips (the
    project's sweep can run on that same call) by the tool's task_update, the unattended build close and the
    held-task re-check. Returns what it registered."""
    done = []
    for rel in cited_transcripts(store, project_id, files, result_text):
        try:
            store.register_file_artifact(task_id, rel, description="probe transcript (raw answers)")
            done.append(rel)
        except Exception:  # noqa: BLE001
            logger.debug("cited transcript not registered: %s", rel, exc_info=True)
    return done


def quarantine(store, project_id: str, rels: Sequence[str]) -> List[str]:
    """Move each workspace file in ``rels`` to ``simulated/<rel>`` so no later
    task reads a written-up "run" as data — nothing is deleted. Returns the
    new paths. Never raises; never follows a symlink; never leaves the
    workspace."""
    moved: List[str] = []
    try:
        ws = Path(store.ensure_workspace(project_id))
    except Exception:  # noqa: BLE001
        return moved
    for rel in rels or ():
        try:
            rel = str(rel or "").strip().lstrip("/")
            if not rel or ".." in rel.split("/") or rel.split("/")[0] == QUARANTINE_DIR:
                continue
            src = ws / rel
            from ..utils.host_paths import lstat_in_sandbox, rename_under, sandbox_boundary
            import stat as _stat

            def _there(r):
                try:
                    lstat_in_sandbox(ws, ws / r)
                    return True
                except FileNotFoundError:
                    return False
            try:
                if not _stat.S_ISREG(lstat_in_sandbox(ws, src).st_mode):
                    continue                     # a link, a folder, a FIFO: not moved
            except (OSError, ValueError):
                continue
            dest_rel = f"{QUARANTINE_DIR}/{rel}"
            n = 1
            head, _sl, base = rel.rpartition("/")
            while _there(dest_rel):
                n += 1
                # the FILE name gets the suffix (r1: "results/v1.0/notes" had
                # its folder renamed)
                stem, dot, ext = base.rpartition(".")
                nb = f"{stem}.{n}.{ext}" if dot and stem else f"{base}.{n}"
                dest_rel = f"{QUARANTINE_DIR}/{head}/{nb}" if head else f"{QUARANTINE_DIR}/{nb}"
            # §4XC r2: both parents pinned from the outer root, the quarantine
            # folders created there (never through a link), the rename
            # relative to the two fds — `mkdir` + `os.replace` by path
            # followed a folder swapped for a link
            _ob = sandbox_boundary(getattr(store, "sandbox_root", None) or ws)   # §4XC r2 D: the agent's own root
            _rel_ws = Path(os.path.realpath(ws))
            rename_under(_ob, _rel_ws / rel, _rel_ws / dest_rel)
            moved.append(dest_rel)
            # the record follows the move (audit: a stale artifact row kept
            # the fake listed as a deliverable, its manifest line as fact)
            try:
                store.unregister_file(project_id, rel)
            except Exception:  # noqa: BLE001
                logger.warning("quarantine: %s moved but its record is stale", rel, exc_info=True)
        except (OSError, ValueError):
            logger.debug("quarantine of %s skipped", rel, exc_info=True)
    return moved


__all__ = ["unrun_experiment_problem", "unrun_experiment_check", "quarantine",
           "QUARANTINE_DIR", "MIN_WAIVER_CHARS"]
