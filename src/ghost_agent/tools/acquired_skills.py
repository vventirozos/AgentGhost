import json
import logging
import re
import threading
from pathlib import Path

from ..utils.logging import pretty_log, Icons
from .file_system import write_text_nofollow as _fs_write_nofollow
from .outcome import ToolOutcome

logger = logging.getLogger("GhostAgent")


# Skill names are used as bare filenames (`<skills_dir>/<name>.py`) and
# as registry keys visible in the tool catalogue shown to the LLM. They
# must be pure identifiers — no separators, no traversal.
#
# Prior behaviour wrote `<skills_dir>/../../escaped.py` when the LLM
# hallucinated a name containing `..`, which landed the file OUTSIDE
# the sandbox. Confirmed exploitable: a `create_skill(name="../../pwn",
# python_code="...")` call would write to the sandbox's parent dir on
# disk. The validation below makes any such name raise before it
# touches the filesystem.
_SAFE_SKILL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _usage_is_bookable() -> bool:
    """§4MI: THE request populations whose acquired-skill runs are booked
    into the production skill store. Never raises (an unknown kind books,
    like before). (Moved here from the macro engine when it was removed,
    §4TA 2026-11-05 — this module was its other caller.)"""
    try:
        from ..utils.logging import request_kind
        # the populations that must NOT book — a probe, a member, a
        # background turn (sched-/sub-/sim- self-play) and a bench/replay
        # run; no request at all ("system": a script, a test) books
        from ..utils.logging import request_id_context
        _k = request_kind()
        if _k in ("probe", "member", "test"):
            return False
        if _k == "background":
            # r2 review: the owner's scheduled task (sched-) and sub-agent
            # (sub-) are the owner's work; only self-play (sim-) is not
            return not str(request_id_context.get() or "").startswith("sim-")
        return True
    except Exception:  # noqa: BLE001
        return True


class SkillNameError(ValueError):
    """Raised when a skill name fails the identifier-shape check."""


#: a skill is switched off after this many failures in a row (its status is then "degraded" in the registry)
FAILURES_TO_SWITCH_OFF = 3
#: replaced versions kept in ``retired/``: per skill, and for all skills together (older ones are deleted)
VERSIONS_PER_SKILL = 5
VERSIONS_IN_ALL = 50
#: the skill's own exit status for "a site or service I need did not answer" (sysexits.h EX_TEMPFAIL): such a
#: failure is not the skill's and is not counted
EXIT_OUTAGE = 75
_SHOW_CODE_CHARS = 20000
_JSON_TYPES = frozenset(("string", "integer", "number", "boolean", "array", "object", "null"))


#: the words of a parameter schema itself: any other key beside them was meant as an argument
_SCHEMA_WORDS = frozenset(("type", "required", "additionalProperties", "description", "title", "$schema"))


def schema_problem(schema) -> str:
    """Why ``schema`` cannot be a tool's parameters, or "". It is sent with every request of the owner, so one the
    model server refuses would break all of them (§5BH): a JSON object of type "object" whose properties are objects."""
    if not isinstance(schema, dict):
        return "it must be a JSON object"
    if schema.get("type", "object") != "object":
        return 'its "type" must be "object"'
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        return '"properties" must be a JSON object'
    if "properties" not in schema and set(schema) - _SCHEMA_WORDS:
        return 'the arguments must stand under "properties"'
    bad = [k for k, v in props.items() if not isinstance(v, dict)]
    if bad:
        return f'property {bad[0]!r} must be an object such as {{"type": "string"}}'
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
        return '"required" must be a list of names'
    return ""


def usable_schema(schema) -> dict:
    """``schema`` as it can be advertised. A skill stored before `schema_problem` was asked keeps working: what is
    malformed in its schema is repaired or left out, the rest stays."""
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except ValueError:
            schema = None
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    if schema and not schema_problem(schema):
        return schema if schema.get("type") == "object" else {"type": "object", **schema}
    raw = schema.get("properties")
    if "properties" not in schema and schema.get("type", "object") == "object":
        raw = {k: v for k, v in schema.items() if k not in _SCHEMA_WORDS}       # {"town": "string"}: the arguments, flat
    props = {str(k): (v if isinstance(v, dict) else {"type": v if isinstance(v, str) and v in _JSON_TYPES else "string"})
             for k, v in (raw.items() if isinstance(raw, dict) else ())}
    required = schema.get("required")
    out = {"type": "object", "properties": props}
    if isinstance(required, list):
        out["required"] = [r for r in required if isinstance(r, str) and r in props]
    return out


#: §4XC r2: a legacy registry / skill file read from the sandbox is capped
_LEGACY_MAX_BYTES = 2 * 1024 * 1024


def _rm_test_file(sandbox_dir, test_file) -> None:
    """§4XC r2: the TDD test file is removed through the pinned walk from the sandbox's outer root (by-path
    unlink followed a parent swapped for a link). Never raises."""
    try:
        from ..utils.host_paths import sandbox_boundary, unlink_under
        unlink_under(sandbox_boundary(sandbox_dir), Path(test_file))
    except Exception:  # noqa: BLE001
        pass


def _validate_skill_name(name: str) -> str:
    """Return `name` if it is a safe identifier; raise otherwise.

    Rules:
      * Non-empty string.
      * Starts with ASCII letter or underscore.
      * Body is ASCII alphanumerics or underscores only (no separators,
        no dots, no `..`).
      * At most 64 chars (generous but caps registry-key bloat).
    """
    if not isinstance(name, str) or not name:
        raise SkillNameError(f"skill name must be a non-empty string, got {name!r}")
    if not _SAFE_SKILL_NAME_RE.match(name):
        raise SkillNameError(
            f"skill name {name!r} rejected: must match "
            f"[A-Za-z_][A-Za-z0-9_]{{0,63}} (no slashes, no '..', no dots, "
            f"no punctuation). This guards the `<skills_dir>/<name>.py` "
            f"write path against traversal."
        )
    return name

class AcquiredSkillManager:
    """Storage-and-lifecycle manager for acquired (user-learned) skills.

    Historically this class was instantiated with the agent's
    **sandbox_dir** as its base — skill files lived at
    ``<sandbox_dir>/acquired_skills/``. That placed them inside the
    Docker-sandbox bind-mount, where a ``docker volume rm`` or a
    ``rm -rf $GHOST_SANDBOX_DIR`` during a normal cleanup would
    destroy persistently-learned tools. Acquired skills are a
    **memory** artifact — they're produced by the agent's learning
    loop and should outlive any single sandbox instance.

    Canonical path is now ``$GHOST_HOME/system/memory/acquired_skills/``.
    Callers pass ``context.memory_dir`` as ``base_dir``. The class
    itself doesn't know the difference — whatever path is passed, it
    writes ``<base_dir>/acquired_skills/`` — so existing tests that
    pass a ``tmp_path`` work unchanged.

    Execution still happens inside the sandbox (the registry's
    skill-runner closure reads the canonical file and passes
    ``content=`` to ``tool_execute``), so the "all code runs sandboxed"
    invariant is preserved.

    Set ``legacy_sandbox_dir`` to the agent's current sandbox_dir to
    trigger a ONE-TIME idempotent migration: if a legacy
    ``<legacy_sandbox_dir>/acquired_skills/`` exists and the new
    ``skills_dir`` is empty, skill files + registry are copied over
    and the legacy dir is left in place (to be cleaned up manually
    once the move is verified). The migration is a best-effort
    operation; any failure is logged but does not raise.
    """

    def __init__(self, base_dir: Path = None, memory_system=None, legacy_sandbox_dir: Path = None, *, sandbox_dir: Path = None):
        # Legacy callers used ``sandbox_dir=`` as the first positional
        # (or keyword) argument. Accept either form so existing tests
        # keep working; the stored base is just "wherever the caller
        # said to put skills". New callers pass ``base_dir=memory_dir``
        # explicitly.
        if base_dir is None:
            base_dir = sandbox_dir
        if base_dir is None:
            raise TypeError(
                "AcquiredSkillManager requires a base directory (pass "
                "memory_dir / base_dir positionally, or sandbox_dir= for "
                "legacy callers)."
            )
        # Reject a non-pathlike base (most commonly a test that passes a
        # bare MagicMock's `.memory_dir`/`.sandbox_dir`). `Path(MagicMock())`
        # does NOT raise — it stringifies the mock's repr into a real
        # relative path like `MagicMock/mock.memory_dir/<id>` and the
        # `skills_dir.mkdir()` below then splatters that tree into the CWD.
        # Fail loudly instead so the misconfiguration is caught at the call
        # site rather than accreting junk directories.
        if type(base_dir).__module__.split(".")[0] == "unittest":
            raise TypeError(
                "AcquiredSkillManager base_dir must be a real path, not a "
                f"{type(base_dir).__name__} — pass a tmp_path / temp_dirs "
                "directory in tests, not a bare mock attribute."
            )
        self.base_dir = Path(base_dir)
        # Kept for backward-compat with callers that read `.sandbox_dir`.
        # Semantically this is now "whatever base dir you gave me"; for
        # new callers that's memory_dir. For tests and legacy code that
        # still pass sandbox_dir, the attribute still reflects the
        # constructor argument.
        self.sandbox_dir = self.base_dir
        self.memory_system = memory_system
        self.skills_dir = self.base_dir / "acquired_skills"
        self.skills_dir.mkdir(parents=True, exist_ok=True)

        self.registry_path = self.skills_dir / "skills_registry.json"
        self._lock = threading.RLock()

        if not self.registry_path.exists():
            self._save_registry({})

        if legacy_sandbox_dir is not None:
            try:
                self._migrate_from_legacy_sandbox(Path(legacy_sandbox_dir))
            except Exception as e:
                logger.warning(
                    f"Acquired-skills migration failed (non-fatal): "
                    f"{type(e).__name__}: {e}"
                )

    # Process-wide shared instances, one per base directory. Every call
    # site used to construct a FRESH manager — each with its own RLock —
    # so the lock never actually serialized anything across callers and
    # two concurrent telemetry writes could interleave load→mutate→save,
    # losing a failure_count increment (§4B). Keyed by resolved base path
    # so tests with distinct tmp dirs stay isolated.
    _SHARED: dict = {}
    _SHARED_LOCK = threading.Lock()

    @classmethod
    def get_shared(cls, base_dir, memory_system=None, legacy_sandbox_dir=None):
        """Return the process-wide manager for ``base_dir`` (creating it on
        first use). A later caller supplying a real ``memory_system`` when
        the cached instance has none upgrades it in place — boot ordering
        means some early callers pass None."""
        key = str(Path(base_dir).resolve())
        with cls._SHARED_LOCK:
            inst = cls._SHARED.get(key)
            if inst is None:
                inst = cls(base_dir, memory_system,
                           legacy_sandbox_dir=legacy_sandbox_dir)
                cls._SHARED[key] = inst
            elif memory_system is not None and inst.memory_system is None:
                inst.memory_system = memory_system
            return inst

    def _migrate_from_legacy_sandbox(self, legacy_sandbox_dir: Path):  # noqa: C901
        """Move skills from ``<legacy_sandbox_dir>/acquired_skills/``
        into the new ``self.skills_dir`` if the new location is empty.

        Policy:
          * Run only when the new registry has zero skills — we never
            overwrite a populated canonical store.
          * Copy ``skills_registry.json`` first, then ``*.py`` files.
          * Leave the legacy dir intact after the copy; the sandbox
            may be recreated and the file was tiny anyway. Manual
            cleanup after the operator confirms the move.
        """
        if legacy_sandbox_dir == self.base_dir:
            return  # callers passed the same path; nothing to migrate
        legacy_skills_dir = legacy_sandbox_dir / "acquired_skills"
        if not legacy_skills_dir.is_dir():
            return
        legacy_registry = legacy_skills_dir / "skills_registry.json"
        if not legacy_registry.is_file():
            return
        try:
            current = self._load_registry()
        except Exception:
            return  # there and not readable now: not empty, never written over
        if current:
            return  # new store already populated; don't clobber

        try:
            # §4XC r2: the legacy store sits IN the sandbox — read through the pinned walk from its outer root,
            # capped, a link or FIFO refused (a by-path read followed a link to any host file)
            from ..utils.host_paths import read_in_sandbox
            legacy_data = json.loads(read_in_sandbox(legacy_sandbox_dir, legacy_registry, _LEGACY_MAX_BYTES)
                                     .decode("utf-8") or "{}")
        except Exception:
            return
        if not isinstance(legacy_data, dict) or not legacy_data:
            return

        import shutil as _shutil
        migrated_names = []
        for name in legacy_data:
            try:
                _validate_skill_name(name)
            except SkillNameError:
                # Skip any legacy skill with an unsafe name — the
                # traversal guard would reject it anyway.
                continue
            src = legacy_skills_dir / f"{name}.py"
            if not src.is_file():
                continue
            dst = self.skills_dir / f"{name}.py"
            try:
                # §4XC r2: copied as BYTES read through the pinned walk (copy2 followed a planted link)
                _data = read_in_sandbox(legacy_sandbox_dir, src, _LEGACY_MAX_BYTES + 1)
                if len(_data) > _LEGACY_MAX_BYTES:
                    raise OSError(27, "legacy skill over the size cap")
                dst.write_bytes(_data)
                migrated_names.append(name)
            except Exception as e:
                logger.warning(
                    f"Skipped legacy skill {name!r} during migration: "
                    f"{type(e).__name__}: {e}"
                )

        if not migrated_names:
            return
        # Re-write the registry under the lock; keep only the entries
        # whose .py files actually copied over.
        with self._lock:
            new_reg = {k: v for k, v in legacy_data.items() if k in migrated_names}
            self._save_registry(new_reg)

        pretty_log(
            "Skills Migrated",
            f"Moved {len(migrated_names)} acquired skill(s) from sandbox to "
            f"{self.skills_dir} ({', '.join(migrated_names)}).",
            icon=Icons.OK,
        )

    def _save_registry(self, registry: dict):
        with self._lock:
            from ..utils.json_store import write_json_atomic
            write_json_atomic(self.registry_path, registry)          # fsync (§4LZ C1)

    def _load_registry(self) -> dict:
        """The registry, {} when there is none or it is damaged (then the damaged file is set aside, §4LZ C1).
        OSError when it is there and cannot be read NOW: read as empty, the next save kept only the new skill."""
        with self._lock:
            try:
                content = self.registry_path.read_text()
                data = json.loads(content) if content else {}
                if not isinstance(data, dict):
                    raise ValueError(f"not a skill registry: a JSON {type(data).__name__}")
                return {k: v for k, v in data.items() if isinstance(v, dict)}
            except FileNotFoundError:
                return {}
            except ValueError as e:                    # JSONDecodeError and UnicodeDecodeError are ValueErrors
                from ..utils.json_store import preserve_corrupt
                preserve_corrupt(self.registry_path, e, "skills_registry.json", is_valid=lambda d: isinstance(d, dict))
                return {}

    # ── replaced versions (§5BH) ──
    def versions(self, name: str) -> list:
        """The replaced versions of ``name`` in ``retired/``, newest first: ``[(path, version dict)]``."""
        out = []
        if not _SAFE_SKILL_NAME_RE.match(str(name or "")):
            return out
        for p in sorted((self.skills_dir / "retired").glob(f"{name}.*.json"), reverse=True):
            try:
                v = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(v, dict) and v.get("python_code"):
                out.append((p, v))
        return out

    def _code_of(self, name: str) -> str:
        try:
            return (self.skills_dir / f"{name}.py").read_text(encoding="utf-8")
        except (FileNotFoundError, UnicodeDecodeError):
            return ""

    def _keep_version(self, name: str, entry: dict) -> None:
        """The skill as it is now goes to ``retired/`` before it is replaced. Raises when it cannot be written: then
        nothing is replaced."""
        code = self._code_of(name)
        if not code:
            return                                     # nothing to keep: its file is gone
        from datetime import datetime, timezone
        from ..utils.json_store import write_json_atomic
        folder = self.skills_dir / "retired"
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        write_json_atomic(folder / f"{name}.{now.strftime('%Y%m%dT%H%M%S%f')}.json", {
            "name": name, "description": entry.get("description") or "",
            "parameters_schema": entry.get("parameters_schema") or {}, "python_code": code,
            "replaced_at": now.strftime("%Y-%m-%d")})
        mine = sorted(folder.glob(f"{name}.*.json"), reverse=True)[VERSIONS_PER_SKILL:]
        everything = sorted((p for p in folder.iterdir() if p.is_file() and p not in mine),
                            key=lambda p: p.stat().st_mtime, reverse=True)[VERSIONS_IN_ALL:]
        for p in [*mine, *everything]:
            p.unlink(missing_ok=True)

    def unlisted(self) -> list:
        """Names of the skill files the registry does not know (it was damaged, or an older version of the agent
        moved a failing skill to ``retired/``): only their code is left."""
        known = self._load_registry()
        found = {p.stem for d in (self.skills_dir, self.skills_dir / "retired") for p in d.glob("*.py")}
        return sorted(n for n in found if n not in known and _SAFE_SKILL_NAME_RE.match(n))

    def restore_skill(self, name: str) -> tuple:
        """``(done, text)``: a skill that is switched off is switched on again; one that works goes back to the
        version it replaced (and the present one is kept in its place)."""
        with self._lock:
            registry = self._load_registry()
            entry = registry.get(name)
            has_code = bool(self._code_of(name))
            if has_code and entry is not None and entry.get("status", "active") != "active":
                entry.update(status="active", failure_count=0)
                entry.pop("last_error", None)
                entry.pop("switched_off_at", None)
                self._save_registry(registry)
                more = self.versions(name)
                return True, (f"Skill '{name}' is switched on again, with the same code."
                              + (" An earlier version is kept too: restore once more goes back to that one."
                                 if more else ""))
            kept = self.versions(name)
            if not kept:
                if entry is None and name in self.unlisted():
                    return False, (f"Of skill '{name}' only the code is left; its description and parameters are lost. "
                                   f"Read it with action='show' and create it again with create_skill.")
                if entry is not None and not has_code:
                    return False, (f"The code file of skill '{name}' is missing and no earlier version is kept: it cannot "
                                   f"be switched on. Create it again with create_skill, or delete it.")
                return False, (f"Skill '{name}' is not switched off and has no earlier version." if entry is not None
                               else f"Skill '{name}' not found.")
            path, old = kept[0]
            if not self.save_skill(name, old.get("description") or name, old.get("parameters_schema") or {},
                                   old["python_code"]):
                return False, f"Skill '{name}' could not be restored: the earlier version was not written."
            path.unlink(missing_ok=True)
            return True, (f"Skill '{name}' is back at the version replaced on {old.get('replaced_at') or 'an unknown day'}"
                          f" ({old.get('description') or 'no description'}). "
                          + ("The version it had until now is kept: restore again brings it back." if has_code else
                             "The code file of the version it had until now was missing."))

    def save_skill(self, name: str, description: str, parameters_schema: dict, python_code: str) -> bool:
        try:
            # Hard-fail on traversal-shaped or separator-bearing names
            # BEFORE any write. See `_validate_skill_name` for the
            # exploit this guards against.
            try:
                name = _validate_skill_name(name)
            except SkillNameError as ve:
                logger.debug(f"Rejected unsafe skill name: {ve}")
                pretty_log(
                    "Skill Rejected",
                    f"Unsafe skill name: {name!r}. Must be an identifier.",
                    level="WARNING", icon=Icons.SHIELD,
                )
                return False

            import hashlib as _hashlib
            import json as _json
            new_hash = _hashlib.md5(
                (python_code + _json.dumps(parameters_schema, sort_keys=True, default=str) + (description or "")).encode("utf-8")
            ).hexdigest()

            # 1. Write the Python code. Belt-and-braces: even with the
            # name validated above, re-confirm the resolved path sits
            # under `skills_dir` so any future widening of the name
            # regex can't accidentally re-open the traversal.
            skill_path = (self.skills_dir / f"{name}.py").resolve()
            skills_dir_resolved = self.skills_dir.resolve()
            try:
                skill_path.relative_to(skills_dir_resolved)
            except ValueError:
                logger.error(
                    f"Skill path {skill_path} escapes skills_dir {skills_dir_resolved}; refusing write"
                )
                return False
            # 2. The code and the registry entry, under one lock. The version that is replaced is kept first
            # (§5BH: a second skill under a used name erased the first, and the answer was a plain "Success").
            with self._lock:
                registry = self._load_registry()

                existing = registry.get(name, {})
                content_unchanged = existing.get("content_hash") == new_hash
                if existing and not content_unchanged:
                    self._keep_version(name, existing)
                # Atomic write (temp + os.replace): a concurrent runner reading the
                # canonical file during an overwrite must not see a partial file.
                import os as _os
                _tmp = skill_path.with_suffix(".py.tmp")
                _tmp.write_text(python_code, encoding="utf-8")
                _os.replace(_tmp, skill_path)
                registry[name] = {
                    "name": name,
                    "description": description,
                    "parameters_schema": parameters_schema,
                    "usage_count": existing.get("usage_count", 0),
                    # What reached this point passed its test just now, so it starts clean — the same code too
                    # (§5BH: a switched-off skill created again was reported LIVE and stayed off).
                    "failure_count": 0,
                    "status": "active",
                    "content_hash": new_hash,
                }

                self._save_registry(registry)

            # 3. Embed the tool description into the memory system — but ONLY
            # if the content actually changed. Re-embedding identical skill
            # text was bloating the vector store on every replan.
            if self.memory_system and not content_unchanged:
                # ⚠ ASK WHETHER THE WRITE CAN LAND BEFORE DESTROYING WHAT IT
                # REPLACES (§4GK round 6 — the same shape as `smart_update`,
                # fixed there in the same round). `ADD_REFUSALS` had been
                # wired into the REPAIR call sites (the backfill below,
                # `heal_missing_twins`) and NOT into this one, which is the
                # only one that DELETES first: the drop below ran, then
                # `add()` refused the replacement because the description's
                # exact text is already owned by another population — and
                # the skill vanished from semantic routing while this method
                # logged "SKILL ACQUIRED — Permanently learned new tool" and
                # returned True. The registry entry survives, so the skill
                # is still callable by name; it is simply unfindable by the
                # router that is supposed to suggest it.
                #
                # So probe first. A refusal keeps the OLD embedding (stale
                # text, right name — routing still reaches the skill) rather
                # than trading a working row for one that cannot be written.
                _refused = None
                _desc = description or ""
                if len(_desc) < 5:
                    # `add()`'s other refusal: too short to embed.
                    _refused = "text too short to embed"
                else:
                    _owner = None
                    try:
                        _owner = self.memory_system.stored_type(_desc)
                    except Exception:  # noqa: BLE001 — a probe (and an older
                        # store may not have one), never a gate
                        _owner = None
                    # A STRING or nothing: a stubbed memory system answers a
                    # mock, and a mock is a test asserting the delegation,
                    # not a store reporting an owner.
                    if isinstance(_owner, str) and _owner and _owner != "acquired_skill":
                        _refused = f"the text is already stored as type={_owner!r}"
                if _refused:
                    logger.debug(
                        "Skill '%s': its description will NOT embed (%s) — the "
                        "previous embedding is KEPT rather than deleted for a "
                        "replacement that cannot land; semantic routing keeps "
                        "the older description.", name, _refused)
                    pretty_log(
                        "Skill Index",
                        f"'{name}' description NOT re-embedded ({_refused}); "
                        f"the existing embedding is kept",
                        level="WARNING", icon=Icons.WARN,
                    )
                else:
                    # Drop any previous embedding for this name first — re-saving
                    # a skill with edited content used to stack a fresh embedding
                    # on top of the old one, so semantic routing counted the same
                    # skill once per historical edit. No-op for brand-new skills.
                    try:
                        self.memory_system.collection.delete(
                            where={"$and": [{"name": name}, {"type": "acquired_skill"}]}
                        )
                    except Exception as e:
                        logger.warning(f"Failed to drop stale embedding for skill '{name}': {e}")
                    from ..utils.helpers import get_utc_timestamp
                    _r = self.memory_system.add(
                        description,
                        {"type": "acquired_skill", "name": name,
                         "timestamp": get_utc_timestamp()}
                    )
                    # Belt and braces: the probe answers about the store as
                    # it was a moment ago, `add()` answers about the write
                    # that just happened.
                    _refusals = getattr(self.memory_system, "ADD_REFUSALS", ())
                    if isinstance(_refusals, (tuple, list)) and _r in _refusals:
                        logger.warning(
                            "Skill '%s': the store REFUSED the description "
                            "embedding (%s) — the skill is callable by name but "
                            "invisible to semantic routing until the colliding "
                            "row is resolved.", name, _r)


            logger.info(f"Successfully saved acquired skill: {name}")
            pretty_log("SKILL ACQUIRED", f"Permanently learned new tool: {name}", icon=Icons.MEM_SAVE)
            return True

        except Exception as e:
            logger.error(f"Failed to save acquired skill {name}: {e}")
            return False

    def get_all_skills(self) -> dict:
        """Reads and returns the active registry."""
        return self._load_registry()

    def failures_in_a_row(self, name: str) -> int:
        try:
            return int((self._load_registry().get(name) or {}).get("failure_count") or 0)
        except (OSError, TypeError, ValueError):
            return 0

    def log_telemetry(self, name: str, success: bool, error: str = "") -> bool:
        """Count one run. ``error``: one line of what went wrong, kept for `list`. True when this failure switched
        the skill off."""
        # §4MI: a self-play / probe / bench / member run must not move the
        # owner's skill telemetry (three failures in a row switch a skill off)
        if not _usage_is_bookable():
            return False
        try:
            with self._lock:
                registry = self._load_registry()
                if name not in registry:
                    logger.warning(f"Skill '{name}' not found in registry for telemetry.")
                    return False

                skill = registry[name]
                skill["usage_count"] = int(skill.get("usage_count") or 0) + 1
                switched_off = False

                if success:
                    skill["failure_count"] = 0
                    skill.pop("last_error", None)
                    # A skill switched off in this request still has its runner until the request ends: a run
                    # that succeeds switches it on again.
                    if skill.get("status") == "degraded":
                        skill["status"] = "active"
                        skill.pop("switched_off_at", None)
                        pretty_log("Skill Recovered",
                                   f"Acquired tool '{name}' succeeded — switched on again.",
                                   icon=Icons.OK)
                    logger.debug(f"Telemetry success logged for skill '{name}'")
                else:
                    skill["failure_count"] = int(skill.get("failure_count") or 0) + 1
                    if error:
                        skill["last_error"] = " ".join(str(error).split())[:200]
                    logger.warning(f"Telemetry failure logged for skill '{name}'. "
                                   f"Threshold: {skill['failure_count']}/{FAILURES_TO_SWITCH_OFF}")
                    if skill["failure_count"] >= FAILURES_TO_SWITCH_OFF and skill.get("status") != "degraded":
                        from datetime import datetime
                        skill["status"] = "degraded"
                        skill["switched_off_at"] = datetime.now().strftime("%Y-%m-%d")
                        switched_off = True
                        pretty_log("Skill Degraded", f"Acquired tool '{name}' failed "
                                   f"{skill['failure_count']} times in a row and is switched off.",
                                   level="WARNING", icon=Icons.WARN)

                self._save_registry(registry)
                return switched_off
        except Exception as e:
            logger.error(f"Failed to log telemetry for skill {name}: {e}")
            return False

    def purge_orphaned_skill_embeddings(self) -> int:
        """Remove stale acquired-skill embeddings: orphans AND duplicates.

        Two historical leak sources (both closed 2026-07-26, this sweep
        back-fills what they left behind):

        * **Orphans** — the vector-store cleanup in ``delete_skill`` and
          the former retirement of failing skills passed Chroma a flat multi-key
          ``where`` filter, which Chroma rejects, so every skill ever
          deleted or retired left its embedding behind.
        * **Duplicates** — ``save_skill`` stacked a fresh embedding on
          every content edit without dropping the previous one, so one
          skill could hold several routing slots (and the "injected N"
          log counted it N times).

        Neither can advertise phantom/double tools (routing filters
        against the live registry and the advertising loop iterates the
        registry), but both crowd the routing query's ``n_results``
        slots. Orphans are swept by id; duplicates are collapsed to one
        embedding per name — preferring the one whose document matches
        the registry's current description, else the newest insert.

        The vector store is snapshotted BEFORE the registry so a skill
        saved concurrently (registry write precedes its embed in
        ``save_skill``) is always seen as registered, never as an orphan.

        Returns the number of embeddings removed. Never raises.
        """
        if not self.memory_system:
            return 0
        try:
            res = self.memory_system.collection.get(
                where={"type": "acquired_skill"},
                include=["metadatas", "documents"],
            )
            with self._lock:
                registry = self._load_registry()
            ids = res.get("ids") or []
            # Fail-safe: an empty registry alongside existing embeddings is
            # far more likely to be a transient read failure (or a
            # mid-write file) than a genuine "every skill was deleted". With
            # no guard, that reading classifies EVERY embedding as an orphan
            # and wipes the whole routing index in one pass — unrecoverable,
            # because nothing re-embeds an unchanged skill.
            if not registry and ids:
                logger.warning(
                    "Skill-embedding sweep SKIPPED: registry read as empty "
                    "while %d embedding(s) exist — refusing to treat that as "
                    "'all skills deleted'.", len(ids))
                return 0
            metas = res.get("metadatas") or []
            docs = res.get("documents") or []
            if len(docs) < len(ids):
                docs = list(docs) + [None] * (len(ids) - len(docs))

            by_name = {}
            stale_ids = []
            for id_, meta, doc in zip(ids, metas, docs):
                skill_name = (meta or {}).get("name")
                if skill_name not in registry:
                    stale_ids.append(id_)
                else:
                    by_name.setdefault(skill_name, []).append((id_, doc))

            for skill_name, entries in by_name.items():
                if len(entries) <= 1:
                    continue
                current_desc = registry[skill_name].get("description")
                keep = next(
                    (e for e in reversed(entries) if e[1] == current_desc),
                    entries[-1],
                )
                stale_ids.extend(e[0] for e in entries if e is not keep)

            if stale_ids:
                self.memory_system.collection.delete(ids=stale_ids)
                logger.info(
                    "Purged %d stale acquired-skill embedding(s) "
                    "(orphaned or duplicate) from vector memory",
                    len(stale_ids),
                )
            return len(stale_ids)
        except Exception as e:
            logger.warning(f"Stale-skill-embedding sweep failed: {e}")
            return 0

    def backfill_missing_skill_embeddings(self) -> int:
        """Re-embed ACTIVE registry skills that have no vector entry.

        The index could previously only LOSE entries. ``save_skill`` embeds
        only when the content hash CHANGES, so once an embedding went
        missing nothing ever rebuilt it — and semantic routing filters the
        advertised tool schema by exactly that query. The skill stayed
        `active` and dispatchable while being invisible to the model: the
        "invisible-but-callable drift" the routing degrade paths elsewhere
        in this file are written to avoid, arrived at from the other side.

        Observed live 2026-07-27: 3 active skills, 1 embedding. Every
        request logged `injected 1: format_results_to_csv` regardless of the
        query, so a user asking for `news_headlines` got a model that could
        not see the tool — it called `manage_skills` twice, tried to shell
        out to an inline script, tripped the loop-breaker, and finally had
        its answer eaten by the stream scrub.

        Returns the number re-embedded. Never raises.
        """
        if not self.memory_system:
            return 0
        try:
            res = self.memory_system.collection.get(
                where={"type": "acquired_skill"}, include=["metadatas"],
            )
            embedded = {
                (m or {}).get("name")
                for m in (res.get("metadatas") or [])
                if (m or {}).get("name")
            }
            with self._lock:
                registry = self._load_registry()
            missing = [
                (n, info) for n, info in registry.items()
                if info.get("status") == "active" and n not in embedded
            ]
            if not missing:
                return 0
            from ..utils.helpers import get_utc_timestamp
            done = 0
            for name, info in missing:
                try:
                    # §4GK round 6: a refused write (a duplicate-id collision
                    # that would reclassify an existing row's type) used to be
                    # indistinguishable from a success, so `done` counted
                    # twins that never landed and the next backfill found the
                    # same ones missing again.
                    _r = self.memory_system.add(
                        info.get("description") or name,
                        {"type": "acquired_skill", "name": name,
                         "timestamp": get_utc_timestamp()},
                    )
                    _refusals = tuple(getattr(self.memory_system, "ADD_REFUSALS", None) or ())
                    if _refusals and _r in _refusals:
                        logger.warning(
                            "acquired-skill backfill: the store REFUSED the "
                            "twin for %r (%s) — not counting it done", name, _r)
                        continue
                    done += 1
                except Exception as e:  # noqa: BLE001 — per-skill isolation
                    logger.warning(
                        "Failed to backfill embedding for skill '%s': %s", name, e)
            if done:
                pretty_log(
                    "Skill Index Repair",
                    f"re-embedded {done} active skill(s) that were missing from "
                    f"semantic routing: {', '.join(n for n, _ in missing)}",
                    icon=Icons.MEM_SAVE,
                )
            return done
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Skill-embedding backfill failed: {e}")
            return 0

    def delete_skill(self, name: str) -> bool:
        """The skill, its code and its earlier versions. False when there is nothing of that name."""
        with self._lock:
            registry = self._load_registry()
            safe = bool(_SAFE_SKILL_NAME_RE.match(str(name or "")))
            files = [p for p in (self.skills_dir / f"{name}.py", self.skills_dir / "retired" / f"{name}.py")
                     if p.exists()] if safe else []
            files += [*(self.skills_dir / "retired").glob(f"{name}.*.json")] if safe else []
            if name not in registry and not files:
                return False
            if name in registry:
                del registry[name]
                self._save_registry(registry)
            for p in files:
                try:
                    p.unlink()
                except Exception as e:
                    logger.error(f"Failed to delete file {p}: {e}")

            # Delete from semantic vector memory. Chroma requires
            # multi-key filters to be wrapped in $and.
            if self.memory_system:
                try:
                    self.memory_system.collection.delete(
                        where={"$and": [{"name": name}, {"type": "acquired_skill"}]}
                    )
                except Exception as e:
                    logger.warning(f"Failed to remove skill '{name}' from vector memory: {e}")
            return True


def _summarise_tdd_failure(execution_result: str) -> str:
    """Extract a short, human-readable one-line summary from a TDD
    failure's `execution_result` string.

    `tool_execute` returns output in the shape:

        --- EXECUTION RESULT ---
        EXIT CODE: N
        STDOUT/STDERR:
        <body>

    The `<body>` is typically either (a) a Python traceback whose LAST
    non-empty line is the useful diagnosis (`ValueError: …`), (b) a
    "Syntax Error Detected: …" line from the sanitizer, or (c) the
    sentinel about no stdout. This helper picks the best line without
    exploding on unusual shapes — it is purely for log-surface polish
    and must never raise.

    Output is trimmed to 200 chars so a wall-of-stderr can't dominate
    the trace row.
    """
    if not execution_result:
        return "unknown cause"
    try:
        text = str(execution_result)

        # No-stdout sentinel — tell the operator the specific issue
        # (same advice the LLM already sees).
        if "(Process executed successfully, but no output was printed to stdout" in text:
            return "script exited 0 but printed nothing to stdout"

        # Strip the structured header if present.
        marker = "STDOUT/STDERR:"
        if marker in text:
            body = text.split(marker, 1)[1]
        else:
            body = text
        lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
        if not lines:
            return "no diagnostic output"

        # For a Python traceback, the LAST line is the exception type +
        # message — the most actionable summary. Cheap heuristic: any
        # line matching `<Word>Error: …` or `<Word>Exception: …`.
        import re as _re
        for ln in reversed(lines):
            if _re.match(r"^[A-Z]\w*(Error|Exception|Warning):\s*.+", ln):
                return ln[:200]

        # Sanitizer surface: "Syntax Error Detected: …"
        for ln in lines:
            if ln.startswith("Syntax Error Detected") or ln.startswith("SYSTEM ERROR"):
                return ln[:200]

        # Fallback: first non-empty line.
        return lines[0][:200]
    except Exception:
        return "unknown cause"


def _not_an_owner_write(probe_only: bool = False) -> bool:
    """A request that may read the skill stores but never change them
    (§4LS M4) — by the ONE shared classification (§4LZ A-F5). A `job-` wake
    resumes the owner's own work and internal code ('system') is allowed;
    ``probe_only``: only probes are refused (the dream cycle creates skills
    in the background through `create_skill`)."""
    try:
        from ..utils.logging import request_kind
        kind = request_kind()
    except Exception:  # noqa: BLE001
        return False
    if probe_only:
        return kind == "probe"
    return kind in ("probe", "background", "test", "member")


async def tool_create_skill(sandbox_dir: Path = None, memory_dir: Path = None, memory_system=None, sandbox_manager=None, name: str = None, description: str = None, parameters_schema: str = None, python_code: str = None, test_payload: str = None, **_extra):
    if _not_an_owner_write(probe_only=True):
        # probes only: the dream cycle acquires skills in the background
        # through this function, and must keep doing so
        from .outcome import ToolOutcome as _TO
        return _TO.rejected("Error: a probe request does not create skills — nothing changed. STOP: do not retry this in this turn.", world_changed=False, reason_code="not_owner_write")
    # a skill is code + a description rendered into EVERY later turn's tool
    # list: never from a turn the owner did not send (a job wake) whose
    # content came from outside (§4MB; §4YB: the owner's own turn is not
    # refused for what it read)
    from ..utils.provenance import refuse_if_untrusted
    _ref = refuse_if_untrusted("the skill")
    if _ref is not None:
        return _ref
    # Tolerate stray kwargs the LLM sometimes invents (observed: `filename`
    # when the model confuses this tool with `execute`). Without this
    # catch-all the registry's `**kwargs` pass-through would raise a
    # TypeError deep inside the tool pathway and the agent would spin
    # retrying the same wrong shape — the real error ("name is mandatory")
    # never gets surfaced. If unknown kwargs arrive, try to rescue the
    # most common confusion (filename → name) so the agent has a chance
    # to recover, and log the rest for post-mortem.
    if _extra:
        if not name and isinstance(_extra.get("filename"), str):
            candidate = _extra["filename"].strip()
            if candidate.endswith(".py"):
                candidate = candidate[:-3]
            name = candidate or None
        logger.warning(
            f"tool_create_skill received unknown kwargs {list(_extra.keys())}; "
            f"ignoring (rescued name={name!r} from filename if present)."
        )
    if not name or not description or not parameters_schema or not python_code or not test_payload:
        return "SYSTEM ERROR: 'name', 'description', 'parameters_schema', 'python_code', and 'test_payload' are MANDATORY."
    import json
    from .execute import tool_execute

    # Shadow check. A builtin-named skill is persisted fine but permanently
    # shadow-skipped on both defs and runners, while the tool reports "It is
    # now LIVE" — false. (The check against the macro registry went with the
    # macro engine, §4TA 2026-11-05: a name an old macro had is free again,
    # except `youtube_transcribe`, which is a built-in now.)
    try:
        from .registry import TOOL_DEFINITIONS as _BUILTIN_DEFS
        _builtin = {d.get("function", {}).get("name") for d in _BUILTIN_DEFS}
        if name in _builtin:
            return ToolOutcome.rejected((f"Skill creation failed: '{name}' is a BUILT-IN tool name. "
                    f"A skill with this name would never be advertised or "
                    f"dispatched. Pick a distinct name."), reason_code="skill_creation_refused")
    except Exception as _shadow_err:
        logger.debug("skill shadow check skipped: %s", _shadow_err)
    
    if isinstance(parameters_schema, dict):          # sent as an object, not as its text
        parameters_schema = json.dumps(parameters_schema)
    if isinstance(test_payload, (dict, list)):
        test_payload = json.dumps(test_payload)
    try:
        schema_dict = json.loads(parameters_schema)
    except (json.JSONDecodeError, TypeError) as e:
        return ToolOutcome.failed(f"Skill creation failed: invalid parameters_schema JSON -> {e}. Fix the schema and try again.", world_changed=False, reason_code="skill_creation_failed")
    _bad_schema = schema_problem(schema_dict)
    if _bad_schema:
        return ToolOutcome.rejected(
            f"Skill creation failed: parameters_schema is not usable — {_bad_schema}. Example: "
            '{"type": "object", "properties": {"town": {"type": "string"}}, "required": ["town"]}. Nothing was created.',
            world_changed=False, reason_code="skill_creation_failed")
    schema_dict = usable_schema(schema_dict)

    try:
        # Just to validate it's proper JSON
        json.loads(test_payload)
    except (json.JSONDecodeError, TypeError) as e:
        return ToolOutcome.failed(f"Skill creation failed: invalid test_payload JSON -> {e}. Fix the test payload and try again.", world_changed=False, reason_code="skill_creation_failed")

    # Normalize the incoming python_code at the earliest possible
    # point — BEFORE writing test_skill.py. This is defense-in-depth:
    # `tool_execute` also runs `sanitize_code` when it re-reads the
    # file, but any shape it can't heal turns into a `Syntax Error
    # Detected:` surface that the LLM then has to diagnose blind.
    # Running the same rescue here lets us (a) fix the common cases
    # (CDATA wrapper, HTML entities, escaped-newlines-in-one-line
    # JSON) silently, and (b) surface a specific actionable error if
    # the code is still unparseable. Without this step, the 2026-04-24
    # in_gr_news session burned 18+ turns because CDATA leaks from
    # the tool-call XML parser landed on disk verbatim and every
    # retry got the same generic test failure.
    from ..utils.sanitizer import sanitize_code
    normalized_code, syntax_error = sanitize_code(python_code, "test_skill.py")
    if syntax_error:
        return ToolOutcome.rejected((
            f"Skill creation failed: python_code didn't parse as valid Python "
            f"even after normalization ({syntax_error}). Common causes: XML/CDATA "
            f"wrapper that didn't strip (remove `<![CDATA[` / `]]>`), HTML entities "
            f"(`&quot;`, `&amp;`) that should be literal characters, truncated stream, "
            f"or escaped-newline confusion (pass real newlines in the JSON, not `\\\\n`). "
            f"Send the raw Python source verbatim — no wrappers."
        ), reason_code="skill_creation_refused")

    test_file = sandbox_dir / "test_skill.py"

    try:
        # ⚠ O_NOFOLLOW, not `write_text`. `test_skill.py` is a FIXED name in
        # the sandbox root, which the container bind-mounts at /workspace —
        # so the model plants `ln -s <any host file> /workspace/test_skill.py`
        # with one `execute` call and this write lands on the target with
        # fully model-authored bytes. Demonstrated end to end against the
        # agent's own source tree (§4DX round 2); the TDD failure path then
        # unlinks the symlink, so the sandbox looks untouched afterwards.
        _fs_write_nofollow(test_file, normalized_code)
    except ValueError as e:
        return ToolOutcome.rejected(
            f"Skill creation refused: {e}", world_changed=False,
            reason_code="skill_test_path_unsafe")
    except Exception as e:
        return ToolOutcome.failed(f"Skill creation failed: Could not write test file -> {e}", world_changed=False, reason_code="skill_creation_failed")
        
    logger.info(f"Starting TDD test for new skill '{name}'")
    pretty_log("TESTING SKILL", f"Running sandbox test for new skill: {name}", icon=Icons.TOOL_CODE)
        
    execution_result = await tool_execute(
        filename="test_skill.py",
        sandbox_dir=sandbox_dir,
        sandbox_manager=sandbox_manager,
        args=[test_payload]
    )
    
    # Parse the FIRST exit-code banner (the harness's own), not a substring:
    # a failing test whose stdout happens to echo "EXIT CODE: 0" (e.g. a
    # skill that wraps subprocess runs and prints their banners) passed the
    # old `"EXIT CODE: 0" in result` check despite exiting 1. Mirrors the
    # regex classification in registry._acquired_skill_result_class.
    from ..sandbox.jobs import is_promoted_result as _is_promoted
    from .tool_failure import exec_exit_code as _exec_exit_code
    # R4-1: the same anchored reading registry._acquired_skill_result_class
    # now uses — a `.group(1)`-shaped shim so the two call sites below stay.
    _exit_code = _exec_exit_code(str(execution_result))
    # A test run that outran its budget was DETACHED, not killed, and reports
    # exit 0 while STILL RUNNING (sandbox/jobs.py). Installing a skill on it
    # would gate the TDD contract on a test that never finished.
    _tdd_passed = (_exit_code == 0) and not _is_promoted(execution_result)
    if not _tdd_passed or "(Process executed successfully, but no output was printed to stdout" in execution_result:
        # …but NEVER delete the file while a promoted job is still executing
        # it (sandbox/jobs.py). The gate correctly refuses to pass on an
        # unfinished run; unlinking its script on the way out is the hazard
        # the ephemeral-cleanup path exists to avoid.
        if not _is_promoted(execution_result):
            _rm_test_file(sandbox_dir, test_file)
        # §4NV: the full test output goes to the durable record (it was a
        # logger.warning that printed the whole blob into the watched stream
        # next to the line below); the stream shows the one-line cause. The
        # LLM sees the full output in the tool result.
        pretty_log("Skill Test Output", f"'{name}': {execution_result}", icon=Icons.FAIL,
                   no_truncate=True, durable_only=True)
        _cause = _summarise_tdd_failure(execution_result)
        pretty_log(
            "TEST FAILED",
            f"Skill '{name}' failed its TDD test — {_cause}",
            level="WARNING", icon=Icons.FAIL,
        )
        
        if "(Process executed successfully, but no output was printed to stdout" in execution_result:
            return ToolOutcome.failed(f"Skill creation failed: The script executed successfully but printed absolutely NOTHING to stdout. You MUST print the final result so the system can read it, and ensure you actually parse sys.argv[1] and call your function inside an 'if __name__ == \"__main__\":' block.", world_changed=False, reason_code="skill_creation_failed")
        from .registry import _sandbox_offline
        if _exit_code == EXIT_OUTAGE or await _sandbox_offline(sandbox_manager, False):
            return ToolOutcome.failed(f"Skill not created: {execution_result}. This is an outage and says nothing against "
                                      f"the code: the site or service did not answer, or the sandbox had no network. Try "
                                      f"the same code again later.", world_changed=False, reason_code="skill_creation_failed")
        return ToolOutcome.failed(f"Skill creation failed: {execution_result}. Fix the code and try again.", world_changed=False, reason_code="skill_creation_failed")
        
    _rm_test_file(sandbox_dir, test_file)

    logger.info(f"TDD passed for '{name}'")
    pretty_log("TEST PASSED", f"Skill '{name}' successfully completed TDD verification.", icon=Icons.OK)

    # Canonical storage is `memory_dir/acquired_skills/` so skills
    # persist across sandbox wipes. Fall back to `sandbox_dir` only
    # for very old callers that never threaded `memory_dir` in — that
    # keeps legacy tests passing while new code uses the safe path.
    storage_base = Path(memory_dir) if memory_dir is not None else Path(sandbox_dir)
    mgr = AcquiredSkillManager.get_shared(storage_base, memory_system, legacy_sandbox_dir=sandbox_dir)
    # Persist the NORMALIZED body (CDATA-stripped, entities decoded)
    # rather than the raw LLM input, so the canonical .py file on
    # disk always parses. Future loaders that read the skill back
    # don't re-run the sanitizer.
    # save_skill returns False when the name was rejected or the write failed;
    # don't report a LIVE tool the model then can't actually call.
    try:
        _before = mgr.get_all_skills().get(name)
        _had_code = mgr._code_of(name)
    except OSError:
        _before = None                 # the save below refuses as well
    if not mgr.save_skill(name, description, schema_dict, normalized_code):
        return (
            f"SYSTEM ERROR: skill '{name}' passed its test run but could NOT be "
            "persisted (unsafe name or a storage error). It is NOT available as a "
            "tool. Check the name is a plain identifier and retry."
        )

    # Pair with `_RequestState.invalidate_tool_defs()` — the agent loop
    # drops its cached schema list immediately after this tool returns,
    # so the next iteration's LLM call sees `<name>` in the function
    # catalogue. The message below tells the model it's safe to call
    # `<name>` directly and warns against the pre-fix workaround of
    # `python3 acquired_skills/<name>.py` via `execute`, which fails
    # because the canonical file lives outside the sandbox.
    _replaced = None
    if _before and _had_code and (_had_code, _before.get("description"), _before.get("parameters_schema")) != (
            normalized_code, description, schema_dict):
        _replaced = _before.get("description") or "(no description)"
    return acquired_text(name, _replaced)


def acquired_text(name: str, replaced: str = None) -> str:
    """What the model is told when a skill is acquired. §4VP: a model shown its
    calls in its own format is not told about a `<tool_call>` block; Qwen reads
    the sentence it always read. ``replaced``: what the skill did that had this name until now."""
    from ..core import model_profile as _mp
    how = (f"with a tool call, name=\"{name}\"" if _mp.main().dialect.history == "native"
           else f"via a `<tool_call>` block with name=\"{name}\"")
    return (
        f"Success: Skill '{name}' acquired and tested successfully. "
        f"It is now LIVE in your tool list — invoke it directly {how} (just like any "
        f"built-in tool). DO NOT run `python3 acquired_skills/{name}.py` "
        f"or `import {name}` via `execute`; the source file lives in "
        f"$GHOST_HOME/system/memory/acquired_skills/ (outside the "
        f"sandbox) so those paths will not resolve."
        + (f" It REPLACED the skill of the same name that did: {replaced} — tell the owner if that was a different "
           f"skill. The old version is kept: manage_skills(action='restore', skill_name='{name}') brings it back."
           if replaced else "")
    )


def _status_note(name: str, info: dict, builtin) -> str:
    """What `list` and `show` say of a skill that cannot be called, "" for one that can."""
    if name in builtin:
        return " [NOT USABLE — a built-in tool has this name now. Create it again under another name]"
    if info.get("status", "active") == "active":
        return ""
    n = int(info.get("failure_count") or 0)
    when = f" on {info['switched_off_at']}" if info.get("switched_off_at") else ""
    why = f"after {n} failures in a row" if n else "after repeated failures"
    err = f"; last error, as the skill printed it: \"{info['last_error']}\"" if info.get("last_error") else ""
    return f" [SWITCHED OFF{when} {why} — not callable{err}]"


def switched_off_note(name: str) -> str:
    """Added to the result of the failure that switched the skill off."""
    return (f"\n\n[SKILL SWITCHED OFF: '{name}' has now failed {FAILURES_TO_SWITCH_OFF} times in a row and is not offered "
            f"any more. Tell the owner. To repair it: manage_skills(action='show', skill_name='{name}') gives its code, "
            f"create_skill with the same name replaces it. If the cause was outside the skill and is gone: "
            f"manage_skills(action='restore', skill_name='{name}') switches it on again.]")


async def tool_manage_skills(sandbox_dir: Path = None, memory_dir: Path = None, memory_system=None, action: str = None, skill_name: str = None, **kwargs):
    if not action:
        return "SYSTEM ERROR: The 'action' parameter is MANDATORY. You must specify it."
    action = str(action).strip().lower()
    storage_base = Path(memory_dir) if memory_dir is not None else Path(sandbox_dir)
    mgr = AcquiredSkillManager.get_shared(storage_base, memory_system, legacy_sandbox_dir=sandbox_dir)
    # (§5BH: a skill that is switched off stays in the registry. It was moved away by the next call of this tool, so
    # "list my skills" answered "No custom skills have been acquired yet".)
    # Sweep embeddings whose registry entries are gone (never from a probe or
    # background turn, §4LS m1). Self-guarding, never raises.
    if not _not_an_owner_write():
        mgr.purge_orphaned_skill_embeddings()
    # ...and the inverse: re-embed any ACTIVE skill that has no embedding.
    # Without this the index can only ever lose entries (see the method's
    # docstring for how a skill goes permanently invisible).
    mgr.backfill_missing_skill_embeddings()
    try:
        skills = mgr.get_all_skills()
        unlisted = mgr.unlisted()
    except OSError as e:
        return ToolOutcome.failed(f"Error: the list of skills is there but could not be read ({type(e).__name__}). It is "
                                  f"not known which skills exist; nothing was changed.", world_changed=False,
                                  reason_code="skill_registry_unreadable")
    try:
        from .registry import TOOL_DEFINITIONS as _defs
        builtin = {d.get("function", {}).get("name") for d in _defs} | {"manage_services", "jobs"}   # what dispatch keeps for itself
    except Exception:  # noqa: BLE001
        builtin = set()
    if action == "list":
        parts = []
        if skills:
            parts.append("Acquired skills (custom Python tools):")
            for name, info in skills.items():
                # this listing is the AUTHORITATIVE inventory the model answers from: a skill that cannot be
                # called says so, and why
                parts.append(f"- {name}{_status_note(name, info, builtin)}: {info.get('description', '')}")
            if any(i.get("status", "active") != "active" for i in skills.values()):
                parts.append("A skill that is switched off: action='show' gives its code, action='restore' switches it on "
                             "again, create_skill with the same name replaces it.")
        if unlisted:
            parts.append(f"Skill files without an entry (the list was damaged, or an older version moved them away), not "
                         f"callable: {', '.join(unlisted)}. Only their code is left: action='show' gives it, create_skill "
                         f"makes the skill again.")
        if not parts:
            body = "No custom skills have been acquired yet."
        else:
            body = "\n".join(parts)
        # Compact footer so the model answers "list all your skills" from THIS
        # authoritative call instead of re-tabulating every built-in tool from
        # its schema — which blew the token budget before it reached the custom
        # skills (2026-07-15). The built-in tools are always available; they
        # don't need enumerating with full schemas to answer this question.
        footer = ("\n\nYour BUILT-IN tools (execute, browser, file_system, "
                  "search, knowledge_base, manage_projects, …) are standing "
                  "capabilities, always available — summarise them by category "
                  "if asked; do NOT reproduce each tool's full schema.")
        return body + footer
    if action not in ("show", "restore", "delete"):
        return f"Error: Unknown action '{action}'."
    if action != "show" and _not_an_owner_write():
        return ToolOutcome.rejected(f"Error: a probe or background request does not {action} skills — nothing changed. "
                                    f"STOP: do not retry this in this turn.", world_changed=False,
                                    reason_code="not_owner_write")
    skill_name = str(skill_name or "").strip()
    if not skill_name:
        return f"Error: skill_name is required for '{action}' action."
    if action == "show":
        info = skills.get(skill_name)
        if info is None and skill_name not in unlisted:
            return f"Error: Skill '{skill_name}' not found."
        code = mgr._code_of(skill_name)
        if not code and info is None:
            code = mgr._code_of(f"retired/{skill_name}")
        cut = f"\n… (cut: {len(code)} characters in all)" if len(code) > _SHOW_CODE_CHARS else ""
        head = ([f"Skill '{skill_name}'{_status_note(skill_name, info, builtin)}", f"Description: {info.get('description', '')}",
                 f"Parameters: {json.dumps(info.get('parameters_schema') or {}, ensure_ascii=False)}",
                 f"Runs so far: {info.get('usage_count', 0)}"] if info is not None
                else [f"Skill '{skill_name}': not callable, only its code is left (no description, no parameters)."])
        kept = mgr.versions(skill_name)
        if kept:
            head.append("Earlier versions kept: " + "; ".join(
                f"replaced on {v.get('replaced_at')}: {v.get('description') or 'no description'}" for _p, v in kept)
                + " (action='restore' brings the newest of them back)")
        return "\n".join(head + ["Code (to change it, call create_skill with the same name and the whole new code):",
                                 (code[:_SHOW_CODE_CHARS] + cut) if code else "(its file is missing)"])
    if action == "restore":
        done, text = mgr.restore_skill(skill_name)
        if not done:
            return ToolOutcome.rejected(f"Error: {text} Nothing was changed.", world_changed=False,
                                        reason_code="skill_not_restored")
        pretty_log("Skill Restored", text[:160], icon=Icons.OK)
        return ToolOutcome.ok(f"Success: {text}", world_changed=True)
    if mgr.delete_skill(skill_name):
        logger.info(f"Successfully deleted acquired skill: {skill_name}")
        pretty_log("SKILL FORGOTTEN", f"Permanently deleted tool: {skill_name}", icon=Icons.MEM_WIPE)
        return f"Success: Skill '{skill_name}' has been deleted."
    return f"Error: Skill '{skill_name}' not found."
