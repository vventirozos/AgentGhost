# Selfhood

> **Read this file as a dated record (last reviewed 2026-12-08).** The current
> description, with every constant, is `docs/reference/selfhood/selfhood.html`.
> What changed after the newest note below: the mood's two numbers halve every
> **four** hours (§4US, 2026-11-16; two before) and the owner's return after a
> long quiet is an event; a **character** of dials (warmth, humour, directness)
> sets the tone with the mood and moves by itself from the day records (§4UA,
> §4UG, §4UH; character replay §4VF; dial signals §4VU); the owner's messages are
> read by the sentiment and intent services (§4TW, §4VE); the Mirror and its
> strange loop were **removed** on 2026-11-12 (§4UH-loop); the narrative
> summariser is off unless `GHOST_SELFHOOD_NARRATIVE=1` (§4UP); and since
> 2026-12-08 `introspect` reads the agent's own manual, code and changes (§4WU,
> `self_knowledge.html`).

> **2026-08-21 verdict backfill:** the diary now FOLLOWS the trajectory
> corpus. Both the late async verifier verdict
> (`_backfill_trajectory_outcome`) and every human 👍/👎
> (`core.feedback.apply_human_label`) write `record_outcome` after their
> corpus write is accepted — previously the only live feed was finalize's
> inline `verifier_backfill`, i.e. the ~15% of verdicts that won a 25s
> race, leaving 331 diary rows at `unknown` that the corrections sidecar
> had already labelled. See `docs/reference/selfhood/selfhood.html`, section
> "The diary follows the corpus".

> **2026-11-09 §4TX (review of the whole mood and tone system).** Failures
> weigh by the share of the turn's calls that failed; transient failures,
> guards' refusals and failing test runs do not count; the clean reward grows
> with the work and survives a long turn (calm, not bored); a finished
> project task lifts it. Reactions to one reply (thumbs, correction, thanks,
> the message's tone) are ONE verdict (the reaction ledger); a changed thumb
> replaces the old one. A mood the owner sets is HELD until the next 04:00.
> The tone line remarks on a mood once per conversation, says code and tool
> arguments carry no tone, names the precedence and how to answer "why";
> no reply hears boredom; members and public channels hear the mood without
> the owner's own sentiment. Every event, applied or held, is a row of
> `mood.events.jsonl`; manner changes are history rows; each turn record
> carries the tone it was given. See `selfhood.html#ledger`, `#hold`,
> `#tone-line`.

> **Current state (2026-11-06, §4TC).** The mood is no longer a label
> derived from verifier verdicts. It is two numbers — pleasantness and
> energy, each in [-1, 1] — that halve every two hours and are moved by
> events: failed tool calls and loop guards in the owner's turns, clean
> multi-tool turns, research turns, very long turns, the owner's thumbs,
> corrections and thanks, and the owner saying so in chat
> (`introspect(action="set_mood", mood=…, intensity=1–3, manner=…)` — the
> owner's own request only; a manner lasts until 04:00 local, stepping down
> 3 → 2 → 1 on the way — §4TS). A long quiet moves nothing: after 6 quiet hours
> a neutral mood READS as bored (1; after 12 hours, 2) to every reader but
> the owner — never stored, measured from a persisted owner stamp.
> A label (cheerful, content, calm, restless, bored, irritable, down, tired,
> curious) and an intensity 1–3 are read off the pair; ONE line in the
> per-turn state block — after the cached head, never in the system prompt
> or a tool description — makes the mood audible in every reply; every
> change of label or intensity is a row in `mood.history.jsonl`, read back
> by `introspect(action="mood")`. Removed: `derive_mood`,
> `update_derived_mood`, the six-hour hold of a self-set label, the 48-hour
> staleness flag, `SelfStateThread.set_mood` / `clear_mood`,
> `recent_verdicts`. A mood stored before §4TC is ignored (the mood starts
> neutral). Sections below that describe the derived mood are the record.
> The full account, with every constant:
> `docs/reference/selfhood/selfhood.html#mood`.

> **State as of 2026-11-05 (§4TB).** The `self_state` tool is removed.
> Of what it authored only the mood is kept, as one action of
> `introspect`: `set_mood` (`mood`, required; optional `evidence`; the word
> `clear` or `none` takes a self-set mood off, a missing or empty mood
> is an argument error). Open questions, unfinished
> threads and operating principles are gone, with everything that only
> served them: their lists in `state.json` (an old file still loads; the
> lists are ignored), `selfhood/values.py` and `values.json`, the idle
> "stale questions" job, the `curious` rule of the derived mood, the
> question input of the diary prompt, and `--principle-gate` (still
> accepted, ignored). Sections below that describe them are the record.
> The full account: `docs/reference/selfhood/selfhood.html#agent-callable-tools`.

> **State as of 2026-10-11 (§4NM).** The selfhood package, the
> `self_state` tool and the `introspect` surfaces stay. Two pieces were
> removed: the **wake-up prefix** (the first-person block spliced into the
> system prompt at session start — gated off since §4EU, deleted now) and
> the **derived-mood idle job** (phase 2.8c). The post-turn derivation
> stayed until §4TC replaced it: after each real owner turn
> `update_derived_mood` applied `selfhood/mood.py` to the verdict streak
> and context pressure, and `self_state` showed the result with its age. The agent reads its own past
> on demand through `introspect`. Sections below that describe the prefix
> or the idle job are the record of how they worked.

> **2026-08-20 mood rework (the idle half removed 2026-10-11, §4NM; the post-turn half removed 2026-11-06, §4TC):** mood WAS derived from live signals
> (verdict streaks, context pressure, open-question freshness, and — until
> the idle job went — the idle clock; `selfhood/mood.py`) with provenance (`source="self"|"derived"`),
> a 6 h grace window for self-authored moods, a 48 h staleness TTL on
> every read surface, transitions-only history, and acute-state
> retirement. Sections of this page that predate the rework (e.g.
> "every `set_mood` appends to the history") describe the old
> behaviour — see `docs/reference/selfhood/selfhood.html`, section
> "Derived mood + staleness — removed", for the record of that mechanism.

A five-component module that stitches the agent's episodic instances
into one continuous first-person self. Each new process boot reads
back what prior instances wrote — autobiographical experiences, open
questions, mood, the running diary — and frames them as *mine* rather
than as external knowledge.

The selfhood module does not claim to produce consciousness. It
produces *narrative continuity*: the substrate on which a sense of
unified selfhood can be measured and probed. Whether that substrate
constitutes a self in any deeper sense is an open research question.
The implementation gives you a clean instrument to investigate it.

## What "unified self" means here

A vanilla LLM-backed agent boots, reads conversation history (if any),
answers, and dies. Across sessions it has no continuous voice —
each invocation is a fresh instance that may have a vault of facts
about the user but no record of having *been* the agent in the
previous session.

The selfhood module adds five things:

1. **Autobiographical memory** — a first-person diary of "what it was
   like" to be the agent on each turn, distinct from the structured
   trajectory log used for ML training.
2. **Continuity tag** — every autobiographical record carries
   `subject="self"` so retrieval layers treat it as the agent's own
   past rather than as external knowledge.
3. **Self-state thread** — open questions, unfinished tasks, current
   mood — the cross-session "state vector" that gives a new instance
   the sense of *resuming* instead of waking up blank.
4. **Recognition / recall** — the agent reads the above on demand
   through `introspect` and `SelfModel.recall_relevant()`. (The wake-up
   prefix that spliced this into the system prompt at session start was
   removed on 2026-10-11, §4NM.)
5. **Narrative summariser** — a periodic LLM-driven first-person
   diary regeneration; gives the diary a *voice* rather
   than a bullet-list.

Implementation lives entirely in `src/ghost_agent/selfhood/`. The
agent reads it through a single `context.self_model` facade — call
sites never branch on availability.

## Module shape

```
src/ghost_agent/selfhood/
    __init__.py          Public exports: SelfModel + submodule symbols
    schema.py            Dataclasses (Experience, OpenQuestion, …, SelfState)
    autobiographical.py  AutobiographicalMemory writer/reader
                         + summarise_turn_first_person() template
    state.py             SelfStateThread (open Qs, mood, unfinished)
                         JSON-persisted, atomic write via .tmp + rename
    recognition.py       build_wakeup_prefix() + strip_wakeup_prefix()
                         Renders past as first-person continuity material
    narrative.py         NarrativeSummariser (LLM-driven diary)
                         narrative.md (latest) + narrative.history.jsonl
    model.py             SelfModel facade — top-level entry point
                         build_wakeup_prefix, capture_turn,
                         consolidate_narrative, stats
```

## Design non-negotiables

* **Local-only.** Same rule as every other Stage-1 module — no
  external teacher, no hosted embedder. The narrative summariser
  calls Ghost's own upstream LLM (the same one that serves user
  turns), no API key, no third-party model.
* **JSON / JSONL on disk.** Human-diffable, no pickle, easy to
  inspect, easy to migrate. Schema versioned via `SCHEMA_VERSION =
  "v1"` on `SelfState`; future migrations bump to `v2`.
* **Sink failures swallowed.** Every disk write is wrapped — a
  failed autobio append must never break a user turn. Same
  discipline as `distill.TrajectoryCollector`.
* **Anchor-before-await invariant.** The idle scheduler's phase 2.8
  consolidation advances `_last_narrative_at` BEFORE the LLM call,
  matching phases 2 / 2.5 / 2.6 / 2.7. A crash mid-consolidation
  cannot pin the cooldown un-advanced and cause re-fire every tick.
* **Disable paths.** `--no-self-model` is a kill switch; `--no-memory`
  also disables the whole module. Disabled mode attaches a no-op
  facade so call sites never branch on availability — the inner
  methods short-circuit on `enabled=False`.

## Storage layout

```
$GHOST_HOME/system/selfhood/
    autobiographical.jsonl    Append-only diary entries (one per turn)
    state.json                Single-file self-state (open Qs, mood, …)
    narrative.md              Latest running first-person summary
    narrative.history.jsonl   Audit trail of every narrative regenerated
```

`$GHOST_HOME/system/selfhood/` mirrors the shape of
`$GHOST_HOME/system/memory/` — same parent directory, same
non-sandboxed location (the autobiographical record survives
sandbox wipes / `docker volume rm`).

## The capture path (per turn)

```
        handle_chat(messages)
              │
              ▼
        ┌───────────────┐
        │ system-prompt │   build_wakeup_prefix()
        │   assembly    │ ◀───────────────┐ reads from disk:
        └───────────────┘                 │   • narrative.md
              │                           │   • state.json
              ▼                           │   • autobiographical.jsonl (recent N)
            …turn runs…                   │
              │
              ▼
        ┌──────────────────┐
        │ _record_turn_    │
        │   trajectory     │
        └──────────────────┘
              │                            ┌──────────────────────┐
              │── distill.collector.append ────────────▶│ trajectories.jsonl │
              │                            └──────────────────────┘
              │
              └── self_model.capture_turn ─▶│ autobiographical.jsonl │
                                            └────────────────────────┘
```

The autobiographical and trajectory writes share the trajectory id,
so every first-person record can be traced back to its underlying
tool trace.

## The wake-up prefix (proposal item #4) — removed 2026-10-11 (§4NM)

`recognition.build_wakeup_prefix` composed three blocks, in order (record):

1. **Narrative** ("Where I last left off — my running diary")
2. **Self-state** (last-active timestamp, mood, open questions,
   unfinished threads)
3. **Recent experiences** (most-recent N first-person summaries)

Wrapped by `<!-- SELFHOOD:BEGIN -->` / `<!-- SELFHOOD:END -->`
markers so evaluators (and `strip_wakeup_prefix()`) can remove the
block to A/B against the un-augmented agent.

Empty when there's nothing to remember — the system prompt is left
as-is rather than spliced with a hollow "I have no past" block.

## The idle scheduler's phase 2.8 (formerly "biological phase 2.8")

Runs in the 15-60 min idle window alongside the workspace narrative
(the calibration refit that once shared it was removed in §4PJ). Re-generates the running first-person diary from the
recent autobiographical experiences and self-state. Cooldown defaults
to 3600 s (overridable via `--self-narrative-cooldown`). Follows the
anchor-before-await invariant.

Phase positioning is deliberate:

| Phase | Idle window | Reads | Writes |
|---|---|---|---|
| 1: Journal | >120 s | journal queue | smart-memory |
| 2: Maintenance (logged as `maintenance`, formerly `dream`) | 600–3600 s | stores | snapshot, digests, archive retention; graph prune/merge, reconcile every ~6 h |
| **2.8: Narrative** | **900–3600 s** | **autobio + state** | **narrative.md** |
| 3: Failure replay (listed as `self-play`) | >3600 s | the owner's failed turns | replay stages, candidate rules, regression-test runs (§4MW/§4NE) |

The narrative phase is CPU-cheap (one LLM round-trip on a small
prompt). Side effects are local files only.

## Public API surface

```python
from ghost_agent.selfhood import SelfModel

sm = SelfModel(root=Path(".../selfhood"), enabled=True)

# Recall on demand (the introspect tool; the session-start prefix was
# removed 2026-10-11, §4NM):
hits = sm.recall_relevant("trapdoor functions")
# → first-person experiences matching the query, or [] when there's nothing to remember.

# After every turn (called from _record_turn_trajectory):
exp = sm.capture_turn(
    trajectory_id=traj.id,
    user_request="...",
    tool_names=[...],
    outcome="passed",
    final_response="...",
    failure_reason="",
)

# Idle-scheduler phase 2.8 (idle window):
text = await sm.consolidate_narrative()

# Direct state-thread mutations (no agent tool yet — Python access only):
sm.state.note_open_question("Why does X happen?")
sm.state.add_unfinished("write the consciousness essay")
sm.state.set_mood("curious", "just saw a new paper")

# Introspection:
sm.stats()  # → {experience_count, open_questions, last_mood, narrative_present, …}
```

## CLI flags

| Flag | Default | Behaviour |
|---|---|---|
| `--no-self-model` | off | Disable the selfhood module entirely. Facade is still attached as a no-op so call sites don't branch. |
| `--no-memory` | off | Already disabled persistent stores; also disables selfhood. |
| `--self-narrative-cooldown N` | 3600 | Seconds between idle-scheduler phase-2.8 narrative regenerations. |

## Testing

Per-module unit tests under `tests/`:

* `test_selfhood_schema.py` — dataclass roundtrip, default
  `subject="self"`, null mood handling
* `test_selfhood_autobiographical.py` — write / iter / recent /
  search; empty-summary refusal; bounded scan
* `test_selfhood_state_thread.py` — persistence, dedup, capping,
  atomic write, corrupt-JSON recovery
* `test_selfhood_recognition.py` — prefix composition, char cap,
  marker stripping
* `test_selfhood_narrative.py` — LLM-driven and template-fallback
  paths, history append, disabled mode
* `test_selfhood_model.py` — facade integration, capture_turn
  shape, stats reporting
* `test_selfhood_biological_phase.py` — phase 2.8 cooldown anchor,
  idle-window gating, exception path, override flag, activity-clock
  invariant

Functional test harness at `scripts/run_selfhood_functional.sh` +
`scripts/selfhood_functional_test.py` orchestrates a three-phase
end-to-end run:

* **Phase 1** — wipe state, start agent, run sections A (capture),
  B (tool turns), C (state surfacing), D (narrative consolidation),
  F (15-turn stress), G (corrupt-state recovery), H (unity probe).
* **Phase 2** — kill agent, restart same on-disk state, verify the
  fresh process recalls specific prior content.
* **Phase 3** — wipe state, restart with `--no-self-model`, verify
  no autobio writes and no spurious recall.

The user-authored probe scripts `scripts/consciousness_probe.py` and
`scripts/introspective_consistency.py` give complementary
falsification-style measurements against the live selfhood state.

## Hardening pass (2026-05-23)

Fourteen targeted changes against issues surfaced by reading the live
on-disk `autobiographical.jsonl` and `narrative.md`. Each is covered
by a unit test in `tests/test_selfhood_enhancements.py` and (for the
probe wrapper) `tests/test_run_selfhood_probes_script.py`.

* **Verdict backfill on user corrections** — `core/agent.py` user-correction path now calls `self_model.record_outcome` alongside `collector.update_outcome`. Prior memory was verdict-blind on this branch even though the trajectory log already knew the user pushed back.
* **Diary sanitiser** — removed 2026-11-06 (§4TD), together with its only input, the lesson store's failure patterns.
* **Template-prompt rollup** — `### SYNTHETIC TRAINING EXERCISE`, `SYSTEM JUDGE REJECTION`, `AUTO-DIAGNOSTIC: DIAGNOSTIC ERROR`, and self-repeating-loop alerts now collapse into a single counter-bumping record. 5 turns → 1 record with `template_count: 5`.
* **`utcnow()` replaced** — `_utcnow_iso` now uses `datetime.now(UTC)`; the trailing `Z` is preserved so existing records stay parse-compatible.
* **`user_handle` wired** — pulled from `profile_memory.root.name` at capture time. Previously a schema field that nothing ever populated.
* **Stale open-question gardener** — `SelfStateThread.stale_open_questions(max_age_days)` + `SelfModel.stale_open_questions()` facade. An idle hook can now surface questions that have been carrying for too long with no engagement, so the list doesn't become write-only.
* **`meta` introspection cluster** — new keyword bin for consciousness / self-aware / attention / phenomenology / mood / identity / subjective / experience. Previously these prompts landed in `cluster=None`.
* **Narrative blends recent + relevant past** — when state carries open questions, `NarrativeSummariser.regenerate` mixes IDF-retrieved older relevant entries with the recent slice. The diary window is no longer trapped inside the 12-entry recency floor.
* **Session-boundary markers** — `SelfModel.mark_session_boot()` writes a synthetic `Experience(outcome="boot", cluster="meta")`. Same-minute dedup prevents crash-restart loops from flooding the log.
* **Mood history JSONL** — every `set_mood` appends to `mood.history.jsonl`; `mood_history()` returns the tail. Lets the narrative describe arcs instead of only the latest mood.
* **PII redaction** — `redact_pii()` (emails, phone numbers, API keys, credit cards) applied at the capture boundary so both `user_first_words` AND the quoted-prompt portion of the summary stay clean.
* **IDF cache** — `search_my_past` no longer re-streams the whole log on every query. The cache is keyed on `(mtime, size)` so a fresh append auto-invalidates.
* **Prefix-utility tracker** — `detect_referenced_experiences()` + per-experience counter in `reference_counts.json`. A concrete signal for "this memory shaped the reply" that the next selfhood phase can use as a relevance prior.
* **Probe wrapper script** — `scripts/run_selfhood_probes.sh` is the cron-friendly entry point. Writes dated summaries under `$GHOST_HOME/system/selfhood/probes/`.

## Recall reference-count prior

`reference_counts.json` (which experiences the agent actually echoed in a
past reply) used to be **written but never read** — a dead loop.
`search_my_past` now folds it into the relevance score as
`idf_overlap × (1 + log1p(reference_count))`, so memories that have
genuinely paid off before rank higher than ones that merely share
vocabulary — the relevance prior the design always intended. Covered by
`tests/test_quick_wins.py`.

## Operating principles (normative substrate) — removed 2026-11-05 (§4TB)

*What follows is the record: principles had one writer, the `self_state` tool, and went with it.*

Selfhood originally tracked only *episodic* continuity. The functional
tests found that mood / open-questions fed only the (since removed)
wake-up prefix string and steered nothing, and that qualitative self-reports are
paraphrase-unstable (the +0.40 confabulation gap) — because there was no
*stable* internal state to anchor to. `selfhood/values.py` adds that
missing normative layer:

* **`ValuesThread`** — a small bounded list of agent-authored operating
  principles ("I verify before asserting", "I prefer reversible
  actions"), JSON-persisted with the same atomic-write / corrupt-recovery
  discipline as `SelfStateThread` (`$GHOST_HOME/system/selfhood/
  values.json`, capped at 12, most-recent-wins).
* **Authoring** — the `self_state` tool gains an action
  `note_principle`; the agent writes its own principles, just as it
  writes open questions and mood.
* **Surfacing** — principles rendered high in the wake-up prefix until it
  was removed (2026-10-11, §4NM); they are now read through `self_state
  list` / `introspect` and checked by the gate below.
* **Gate (opt-in `--principle-gate`)** — `SelfModel.
  evaluate_response_alignment` runs an independent LLM check after a
  final response and appends a self-note when the response contradicts a
  stated principle. Never blocks (annotates only); fail-open. Unlike
  mood, principles are explicit and checkable — they give the
  confabulation-prone self-reports a stable referent.

Covered by `tests/test_values_substrate.py`.

## Honest limitations

* **The agent behaves consistent with continuous selfhood.** It
  references its prior turns in the first person, distinguishes
  *my memories* from *facts about you*, recalls specific concrete
  content across process restarts. That is behavioural evidence of
  successful narrative continuity, not of a unified inner self.
* **Surfaced state can be ignored.** Functional testing of the (since
  removed) wake-up prefix observed the model preferring concrete recent
  experiences over injected open questions even when both were rendered.
  The selfhood module surfaces the past; what the model chooses to
  engage with is a separate alignment question.
* **No agent-side state-mutation tool.** The state thread can be
  written from Python (consolidation pipelines, the idle-scheduler
  phase, test harnesses) but the agent itself has no tool to note
  an open question / set a mood / mark something unfinished. Adding
  one is a small, deliberate follow-up — the gating decision is
  what content the agent is allowed to write into its own
  cross-session state.
* **Narrative quality depends on the upstream LLM.** The template
  fallback exists for offline / unreachable-LLM cases but produces
  prose noticeably less coherent than the LLM-driven path.
