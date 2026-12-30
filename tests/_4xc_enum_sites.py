"""§4XC r2 — the per-site allow-list behind `test_4xc_host_paths_enum` once it scans ALL of
src/ghost_agent (generated from the audit, then kept by hand: an entry whose call is gone fails the
staleness test). SITES: not a by-path operation on a sandbox entry, with why. OPEN: by-path operations
ON sandbox paths that round 2 did not convert — listed, not excused (reported to the coordinator)."""

SITES = {
    ('memory/origins.py', '_conn', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/origins.py', 'archive', 'os.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/audio_ingest.py', '_wav_seconds', '.open'):
        '§5BG: wave opens the BYTES ffmpeg gave back (io.BytesIO) to measure a cut window; no path',
    ('api/routes.py', '_pinned_mkdirs', 'os.open'):
        "§4XC r2: opens the walk's ROOT (the resolved sandbox root the route was handed); every folder below is created/opened O_NOFOLLOW relative to its parent's fd",
    ('api/routes.py', 'save_workspace', 'FileResponse'):
        'FileResponse of the host temp zip (agent-made spool, not a sandbox path)',
    ('api/routes.py', 'save_workspace._build_zip', 'os.unlink'):
        "a host temp zip of the agent's own (mkstemp in the system temp dir)",
    ('api/routes.py', 'save_workspace._build_zip', 'tempfile.mkstemp'):
        "a host temp zip of the agent's own (mkstemp in the system temp dir)",
    ('api/routes.py', 'save_workspace._cleanup', 'os.unlink'):
        'removes that host temp zip',
    ('api/routes.py', 'save_workspace._stream_member', '.open'):
        'zip members opened dir_fd-relative (the bare-path branch is the top folder the walk pinned)',
    ('api/routes.py', 'save_workspace._stream_member', 'os.open'):
        'zip members opened dir_fd-relative (the bare-path branch is the top folder the walk pinned)',
    ('core/agent.py', 'GhostAgent.__init__', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', 'GhostAgent._conv_restore', '.touch'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', 'GhostAgent._head_save_plan', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', 'GhostAgent._member_file_store', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', 'GhostAgent._member_file_store', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', 'GhostAgent._member_head_before', '.touch'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', 'GhostAgent._note_member_files', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', 'GhostAgent._note_member_files', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', 'GhostAgent._record_verdict_sidecar', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', '_sync_idle_anchors', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', '_sync_idle_anchors', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/agent.py', '_sync_idle_anchors', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'ActivityLog.read_since', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'ActivityLog.record', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'ActivityLog.record', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', '_read_offsets', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'load_offset', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'read_attempts', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'record_attempt', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'record_attempt', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'record_attempt', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'record_attempt', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'save_consumer_offset', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'save_offset', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/dream.py', 'Dreamer._purge_forget_archives', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/dream.py', 'Dreamer._purge_forget_archives', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/dream.py', 'Dreamer._purge_forget_archives', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', '_append_locked', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', '_append_locked', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', '_append_locked', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', '_append_locked', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_gold', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_gold', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_gold', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_gold', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_gold', 'shutil.rmtree'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_split', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_split', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_split', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_split', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'draw_split', 'shutil.rmtree'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'ingest_gold', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'ingest_split', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'ingest_split', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'ingest_split', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'write_report', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/failure_census.py', 'write_report', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', '_drop', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', '_http', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', '_secure_file', 'os.chmod (follows links)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'discard', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'has_kind', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'kind_of', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'meta_field', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'newest_head_for', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'prune', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'save', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'save', 'os.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'save', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'secure_dir', 'os.chmod (follows links)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/head_saves.py', 'stored_tokens', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/isolation.py', '_chmod_writable', 'os.chmod (follows links)'):
        'the fork copy in the host temp dir (copied without links by copytree_nofollow)',
    ('core/autonomous_activity.py', 'ActivityLog._lines', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'ActivityLog.forget', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'trim_ledger', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'trim_ledger', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'trim_ledger', '.stat (stat)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'trim_ledger', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/autonomous_activity.py', 'trim_ledger', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/forget_said.py', 'forget_said._workspace', '.glob (listing)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/forget_said.py', 'forget_said._workspace', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/forget_said.py', 'forget_said._workspace', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/forget_said.py', 'forget_said._workspace', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'sweep_corrupt_copies', '.rglob (listing)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'sweep_corrupt_copies', '.stat (stat)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'sweep_corrupt_copies', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('workspace/activity.py', 'WorkspaceActivity.forget', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('workspace/activity.py', 'WorkspaceActivity.forget', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('workspace/activity.py', 'WorkspaceActivity.forget', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('workspace/narrative.py', 'WorkspaceNarrative.forget', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/learning_health.py', '_load_json', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/learning_health.py', '_load_jsonl', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/liveness.py', '_human_labels', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/liveness.py', '_read_json', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/liveness.py', '_read_recent', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/liveness.py', '_stream_count', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/llm_recording.py', 'LLMRecorder.record', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/llm_recording.py', 'ReplayLLMClient.__init__', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/llm_recording.py', '_owner_only', 'os.chmod (follows links)'):
        'host state under GHOST_HOME (system/llm_recordings, the agent\'s own day files) — no sandbox path reaches it',
    ('core/llm_recording.py', 'prune_recordings', '.glob (listing)'):
        'host state under GHOST_HOME (system/llm_recordings, the agent\'s own day files) — no sandbox path reaches it',
    ('core/llm_recording.py', 'prune_recordings', '.stat (stat)'):
        'host state under GHOST_HOME (system/llm_recordings, the agent\'s own day files) — no sandbox path reaches it',
    ('core/llm_recording.py', 'prune_recordings', '.unlink'):
        'host state under GHOST_HOME (system/llm_recordings, the agent\'s own day files) — no sandbox path reaches it',
    ('core/model_profile.py', 'load_all', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/owner_rules.py', '_read', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/owner_rules.py', '_save', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/probe_transcripts.py', 'record', '.mkdir'):
        'transcripts kept under memory_dir (GHOST_HOME), not the sandbox',
    ('core/probe_transcripts.py', 'record', '.write_bytes'):
        'transcripts kept under memory_dir (GHOST_HOME), not the sandbox',
    ('core/probe_transcripts.py', 'record', 'open'):
        'transcripts kept under memory_dir (GHOST_HOME), not the sandbox',
    ('core/probe_transcripts.py', 'record', 'os.replace'):
        'transcripts kept under memory_dir (GHOST_HOME), not the sandbox',
    ('core/probe_transcripts.py', 'recorded', '.read_bytes'):
        'transcripts kept under memory_dir (GHOST_HOME), not the sandbox',
    ('core/probe_transcripts.py', 'recorded', '.read_text'):
        'transcripts kept under memory_dir (GHOST_HOME), not the sandbox',
    ('core/project_advancer.py', '_experiment_gate_build', '.replace'):
        'dataclasses.replace — not a file operation',
    ('core/project_advancer.py', '_finalize_coding', '.replace'):
        'dataclasses.replace — not a file operation',
    ('core/project_digest.py', 'load_watermark', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/project_digest.py', 'needs_baseline', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/project_digest.py', 'save_watermark', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/project_digest.py', 'save_watermark', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/project_digest.py', 'save_watermark', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/project_research.py', '_research_dir', '.mkdir'):
        '§4LP: the research dir is refused when linked or escaping before this mkdir of ONE component',
    ('core/project_research.py', '_sha_nofollow', 'os.open'):
        'no caller reads by it any more for the migration (pinned read); leaf O_NOFOLLOW hash primitive',
    ('core/prune_overrides.py', 'load_pruned', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/prune_overrides.py', 'save_pruned', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/prune_overrides.py', 'save_pruned', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/prune_overrides.py', 'save_pruned', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/rubric_grader.py', 'read_shadow', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/rubric_grader.py', 'record_shadow', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_StoreLock.__enter__', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_append_row', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_build_snapshot', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_build_snapshot', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_build_snapshot', '.write_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_build_snapshot', 'os.rename'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/tail_notes.py', '_diary_held', '.stat (stat)'):
        'host state under GHOST_HOME (§5BI: the size of the diary) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_build_snapshot', 'shutil.rmtree'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_code_files', 'os.walk'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_live', '.read_text'):
        "§5AD: reads the agent's own installation (interface/, CHANGELOG.md; the root is the one the boot recorded) — no sandbox path reaches it",
    ('core/self_knowledge.py', '_prune_snapshots', 'os.rename'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_prune_snapshots', 'shutil.rmtree'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_read_json', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_server_version', '.read_bytes'):
        "§5AD: reads the agent's own installation (interface/, CHANGELOG.md; the root is the one the boot recorded) — no sandbox path reaches it",
    ('core/self_knowledge.py', '_write_json_atomic', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', '_write_json_atomic', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'build_manual', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'changes_text', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'hash_pages', '.read_bytes'):
        "§5AD: reads the agent's own installation (interface/, CHANGELOG.md; the root is the one the boot recorded) — no sandbox path reaches it",
    ('core/self_knowledge.py', 'hash_pages', 'os.walk'):
        "§5AD: reads the agent's own installation (interface/, CHANGELOG.md; the root is the one the boot recorded) — no sandbox path reaches it",
    ('core/self_knowledge.py', 'read_code', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'read_code_tree', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'read_deploys', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'record_deploy', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'record_deploy', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'record_deploy', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'record_deploy', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/self_knowledge.py', 'search_code', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore._write', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore._write', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore._write', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore._evict', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore._evict', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore._foreign', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore.delete', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore.get', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore.get', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/sessions.py', 'SessionStore.list', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/staleness.py', 'read_digests', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('core/workspace_cleanup.py', '_to_project_trash', '.mkdir'):
        'the HOST project trash (beside memory_dir); the source is opened pinned, unlinked pinned',
    ('core/workspace_cleanup.py', '_to_project_trash', 'open'):
        'the HOST project trash (beside memory_dir); the source is opened pinned, unlinked pinned',
    ('core/workspace_cleanup.py', '_to_project_trash', 'os.unlink'):
        "§5AT: removes the copy THIS call just created (open 'xb') in the host trash when the move failed — a host folder the agent owns, never a sandbox path",
    ('core/workspace_cleanup.py', '_to_project_trash', 'os.rmdir'):
        "§5AT r2: removes the EMPTY folders this call made in the host trash when the move failed (rmdir, below the trash only) — never a sandbox path",
    ('core/workspace_cleanup.py', 'purge_project_trash', 'shutil.rmtree'):
        'the HOST project trash (beside memory_dir), symlinked day folders skipped',
    ('distill/collector.py', 'TrajectoryCollector._line_sources', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector._load_corrections', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector._overlay_withheld', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector._scan_for_human_label', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector.append', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector.append', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector.append_full_results', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector.count', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector.machine_and_human_outcomes', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector.record_withheld_verdict', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'TrajectoryCollector.update_outcome', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'archive_old_partitions', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'archive_old_partitions', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'archive_old_partitions', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'archive_old_partitions', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/collector.py', 'archive_old_partitions', 'shutil.rmtree'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/redact.py', '_labs_key_rule', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/redact.py', '_master_key_rule', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/redact.py', '_portfolio_key_rule', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/redact.py', '_profile_rule', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('distill/redact.py', '_sentiment_key_rule', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('eval/baseline.py', 'freeze_baseline', '.mkdir'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/baseline.py', 'freeze_baseline', '.replace'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/baseline.py', 'freeze_baseline', '.write_text'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/baseline.py', 'load_baseline', '.read_text'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/baseline.py', 'load_baseline_provenance', '.read_text'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/behavioral.py', 'EvalContext.sandbox_read', '.read_text'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/behavioral.py', 'EvalContext.trajectory_metrics', '.read_text'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/runprogress.py', 'RunProgress.__init__', '.mkdir'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/runprogress.py', 'RunProgress._write', '.write_text'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/runprogress.py', 'RunProgress._write', 'os.replace'):
        'evaluation harness: its own temp sandboxes and result files',
    ('eval/runprogress.py', 'read_progress', '.read_text'):
        'evaluation harness: its own temp sandboxes and result files',
    ('main.py', 'lifespan', '.mkdir'):
        'startup: the configured sandbox/memory ROOTS themselves and the run config (operator paths)',
    ('main.py', 'lifespan', '.write_text'):
        'startup: the configured sandbox/memory ROOTS themselves and the run config (operator paths)',
    ('main.py', 'main', '.mkdir'):
        'startup: the configured sandbox/memory ROOTS themselves and the run config (operator paths)',
    ('memory/adaptive_threshold.py', 'AdaptiveThreshold._load', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/adaptive_threshold.py', 'AdaptiveThreshold._quarantine_corrupt', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/adaptive_threshold.py', 'AdaptiveThreshold._save', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/adaptive_threshold.py', 'AdaptiveThreshold._save', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/episodes.py', 'EpisodicMemory._purge_forgotten_archive', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/episodes.py', 'EpisodicMemory._purge_forgotten_archive', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/episodes.py', 'EpisodicMemory._purge_forgotten_archive', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/experience.py', 'ExperienceMemory._init_db', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/experience.py', '_jsonl', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/fact_ledger.py', 'FactLedger._init_db', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/frontier.py', 'FrontierTracker._crossproc_lock._Ctx.__enter__', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/frontier.py', 'FrontierTracker._load', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/frontier.py', 'FrontierTracker._load', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/frontier.py', 'FrontierTracker._save', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/frontier.py', 'FrontierTracker._save', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/frontier.py', 'FrontierTracker._save', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/graph.py', 'GraphMemory._drop_rejected_pairs_locked', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/graph.py', 'GraphMemory._drop_rejected_pairs_locked', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/graph.py', 'GraphMemory._drop_rejected_pairs_locked', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/graph.py', 'GraphMemory.load_confirmed_merge_pairs', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/graph.py', 'GraphMemory.load_rejected_merge_pairs', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/graph.py', 'GraphMemory.record_rejected_merge_pairs', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/graph.py', 'GraphMemory.record_rejected_merge_pairs', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal._atomic_write', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal._atomic_write', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal._clear_inflight', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal._clear_overflow', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal._preserve_corrupt', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal.purge_old_corrupt_sidecars', '.iterdir (listing)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal.purge_old_corrupt_sidecars', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal._read_inflight', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal._read_overflow', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/journal.py', 'MemoryJournal._read_queue', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.__init__', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory._archive_removed', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.add_only', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.delete', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.drop_previous', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.drop_previous_mentioning', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.load_raw', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.load_raw', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.load_raw', 'shutil.copy2'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.on_demand_fields', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.prune_value', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.remove_item', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.stamp', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'ProfileMemory.update', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'purge_removed_archive', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'purge_removed_archive', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/profile.py', 'purge_removed_archive', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/projects.py', 'ProjectStore.__init__', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/projects.py', '_disk_ignores_case', 'os.path.exists (stat)'):
        "§5AT r2 (R2-S2): asks the disk whether the sandbox ROOT (the agent's own folder, never a name below it) answers under its other-case spelling — a look only; the answer decides how two spellings are compared, never which folder is used",
    ('memory/projects.py', '_disk_ignores_case', 'os.path.isdir (stat)'):
        "§5AT r2 (R2-S2): asks the disk whether the sandbox ROOT (the agent's own folder, never a name below it) answers under its other-case spelling — a look only; the answer decides how two spellings are compared, never which folder is used",
    ('memory/projects.py', '_names_the_folder', 'os.path.exists (stat)'):
        "§5AT r2 (R2-S2): a look only — is the row's recorded workspace_dir another spelling of projects/<id>? The answer can only REFUSE the folder; the folder used is always the spelled projects/<id> (a link there was refused before, and every write walks it pinned)",
    ('memory/projects.py', 'ProjectStore._trash_workspace', '.mkdir'):
        "§4XC r2: makes the HOST project-trash day folder (the agent's system dir, outside the sandbox bind mount; a link at the trash root is refused first)",
    ('memory/projects.py', 'ProjectStore._trash_workspace', 'os.open'):
        "§4XC r2: an fd on the HOST project-trash day folder (the agent's system dir, outside the sandbox bind mount) — the rename's destination fd; the source side is pinned from the sandbox root",
    ('memory/projects.py', 'ProjectStore.delete_project', 'shutil.rmtree'):
        "§4XC r2: removes the project's kept probe transcripts under the agent's MEMORY dir (host, outside the sandbox; a link is refused first) — the workspace itself goes through rmtree_under",
    ('memory/projects.py', '_persist', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/projects.py', '_persist', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/projects.py', '_persist', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/projects.py', '_ws_mkdir', 'os.makedirs'):
        "§4XC r2: makes the pinned walk's ROOT (the agent's own sandbox root / a host-chosen workspace parent); everything below it is created O_NOFOLLOW relative to its parent's fd",
    ('memory/projects.py', 'recover_pending_changes', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/projects.py', 'recover_pending_changes', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/recall_rules.py', '_removed', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/nul_text.py', '_read', '.read_text'):
        'the agent\'s own state files under GHOST_HOME/system, no sandbox path (§5BA)',
    ('memory/nul_text.py', 'other_ids', 'os.stat (stat)'):
        'the agent\'s own state files under GHOST_HOME/system, no sandbox path (§5BA)',
    ('memory/snapshot.py', 'failing_since', '.read_text'):
        'the agent\'s own state files under GHOST_HOME/system, no sandbox path (§5BA)',
    ('memory/snapshot.py', 'note_attempt', '.unlink'):
        'the agent\'s own state files under GHOST_HOME/system, no sandbox path (§5BA)',
    ('utils/provenance.py', '_archive_hashes', '.open'):
        'zipfile / tarfile over the uploaded bytes in memory, no path (§5BA)',
    ('utils/provenance.py', '_owner_files', 'os.stat (stat)'):
        'the agent\'s own state files under GHOST_HOME/system, no sandbox path (§5BA)',
    ('utils/provenance.py', '_owner_lists', '.read_text'):
        'the agent\'s own state files under GHOST_HOME/system, no sandbox path (§5BA)',
    ('utils/provenance.py', 'join_owner_files', '.unlink'):
        'the agent\'s own state files under GHOST_HOME/system, no sandbox path (§5BA)',
    ('utils/provenance.py', '_change_owner_files', '.mkdir'):
        'the agent\'s own state files under GHOST_HOME/system, no sandbox path (§5BA)',
    ('memory/snapshot.py', '_copy_sandbox', 'os.fwalk (listing)'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_copy_tree', '.mkdir'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_store_files', 'os.walk'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_copy_tree', 'shutil.copy2'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_make_private', 'os.fwalk (listing)'):
        'system snapshots of GHOST_HOME (§5AZ: the finished copy is closed to other accounts; links are left alone)',
    ('memory/snapshot.py', '_fill_and_publish', 'os.chmod (follows links)'):
        "§5AZ r2: the agent's own snapshot copies (GHOST_HOME backups)",
    ('memory/snapshot.py', '_lock_partial', 'os.open'):
        "§5AZ r2: the agent's own snapshot copies (GHOST_HOME backups)",
    ('memory/snapshot.py', '_rmtree._open_folders', 'os.fwalk (listing)'):
        "§5AZ r2: the agent's own snapshot copies (GHOST_HOME backups)",
    ('memory/snapshot.py', 'sweep_partials', '.iterdir (listing)'):
        "§5AZ r2: the agent's own snapshot copies (GHOST_HOME backups)",
    ('memory/snapshot.py', '_bytes_of_projects', 'os.fwalk (listing)'):
        '§5AZ r2: sizes only, for the free-space check: walked by directory handle, no link followed, nothing opened for reading',
    ('memory/snapshot.py', 'take_snapshot', 'os.chmod (follows links)'):
        'system snapshots of GHOST_HOME (§5AZ: the finished copy is closed to other accounts; links are left alone)',
    ('memory/snapshot.py', '_retire', 'os.rename'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_rmtree', 'shutil.rmtree'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_rmtree._retry', 'os.chmod (follows links)'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_rmtree._retry', 'shutil.rmtree'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_sha256', 'open'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_manifest_of', '.read_text'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_sql_count', '.stat (stat)'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', 'store_counts_of', '.read_text'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_sqlite_backup', '.mkdir'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_verify_chroma', 'shutil.copy2'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_verify_chroma', 'shutil.copytree'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', 'restore_memory', '.read_text'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', 'restore_memory', 'os.replace'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', 'restore_memory', 'shutil.copytree'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', 'restore_memory', 'shutil.rmtree'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', 'take_snapshot', '.mkdir'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', 'take_snapshot', '.rmdir'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_fill_and_publish', '.write_text'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/snapshot.py', '_fill_and_publish', 'os.replace'):
        'system snapshots of GHOST_HOME (the sandbox is copied with copytree_nofollow; these act on the snapshot copy)',
    ('memory/store_lock.py', '_holder', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/store_lock.py', 'acquire_writer_lock', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/store_lock.py', 'acquire_writer_lock', 'os.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/store_lock.py', 'lock_folder', 'os.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/store_lock.py', 'other_writer', 'os.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/store_watch.py', '_read', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/store_watch.py', 'forget_known', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/temp_documents.py', '_save', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/temp_documents.py', '_save', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/temp_documents.py', '_save', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/temp_documents.py', '_save_downloads', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/temp_documents.py', '_save_downloads', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/temp_documents.py', '_save_downloads', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.__init__', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.__init__', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._load_library', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._quarantine_corrupt', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._quarantine_corrupt', '.write_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._read_ingest_marker', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._read_outlines', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._read_outlines_for_write', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._stamp_embedder_sidecar', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._update_library_index', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._write_ingest_marker', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._write_ingest_marker', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory._write_ingest_marker', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.drop_document_outline', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.drop_document_outline', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.drop_document_text', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.get_document_text', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.set_document_outline', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.set_document_outline', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.set_document_text', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.set_document_text', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', 'VectorMemory.set_document_text', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', '_embedder_sidecar_mismatch', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/vector.py', '_embedder_sidecar_mismatch', '.rename'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/youtube_canary.py', 'load_state', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/youtube_canary.py', 'save_state', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/youtube_canary.py', 'save_state', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/youtube_canary.py', 'save_state', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/search_canary.py', 'clearnet_tally', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/search_canary.py', 'clearnet_tally', 'os.path.exists (stat)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/search_canary.py', 'clearnet_tally', 'os.path.getmtime (stat)'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/search_canary.py', 'load_state', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/search_canary.py', 'save_state', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/search_canary.py', 'save_state', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('memory/search_canary.py', 'save_state', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('optim/loader.py', '_snapshot', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('sandbox/docker.py', '_owner_boot_id', '.read_text'):
        '/proc/sys/kernel/random/boot_id',
    ('sandbox/registry_guard.py', 'registry_load_failed', 'os.replace'):
        'renames the registry entry itself (a link is renamed, never its target)',
    ('tools/image_gen.py', '_fits_alone', '.open'):
        '§4ZU: PIL opens BYTES already in memory (io.BytesIO) to read a photo\'s size; no path',
    ('tools/image_gen.py', '_is_animated', '.open'):
        '§5BG: PIL opens BYTES already in memory (io.BytesIO) to count a picture\'s frames; no path',
    ('tools/image_gen.py', '_shrink_to_cap', '.save'):
        '§5BG: PIL writes into a BytesIO; no path',
    ('tools/introspect.py', '_overview_owner', '.open'):
        'host state under GHOST_HOME (the diary, opened only to see that it can be read) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', '_file_lines', '.read_text'):
        'host state under GHOST_HOME (the diary rows, before a rewrite) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._replace_rows', '.unlink'):
        'host state under GHOST_HOME (§4YV: a forget rewrites the diary / the tone log) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._replace_rows', 'open'):
        'host state under GHOST_HOME (§4YV: a forget rewrites the diary / the tone log) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._replace_rows', 'os.replace'):
        'host state under GHOST_HOME (§4YV: a forget rewrites the diary / the tone log) — no sandbox path reaches it',
    ('selfhood/sentiment.py', 'forget_texts', 'os.open'):
        'host state under GHOST_HOME (§4YV: a forget rewrites the diary / the tone log) — no sandbox path reaches it',
    ('selfhood/sentiment.py', 'forget_texts', 'os.replace'):
        'host state under GHOST_HOME (§4YV: a forget rewrites the diary / the tone log) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._bump_template_rollup', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._load_ref_counts', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._maybe_compact_locked', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._maybe_compact_locked', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._persist_ref_counts', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._persist_ref_counts', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._persist_ref_counts', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._raw_append', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory.append', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory.iter_experiences', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory.recent', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/character.py', '_log', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/character.py', '_write', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/character.py', '_write_rows', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/character.py', 'lean', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/character.py', 'load', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/character.py', 'replay', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/days.py', '_append', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/days.py', '_append', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/days.py', '_append', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser._load_input_key', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser._maybe_compact_history_locked', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser._maybe_compact_history_locked', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser._persist', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser._persist', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser._persist', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser._remember_input_key', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser.latest', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser._history_lines', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser.forget', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser.forget', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/narrative.py', 'NarrativeSummariser.forget', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/memory.py', '_reset_document_records', '.iterdir (listing)'):
        '§5AS K5: host state under GHOST_HOME (the vector store\'s document_text/ sidecars) — no sandbox path reaches it',
    ('tools/memory.py', '_reset_document_records', '.unlink'):
        '§5AS K5: host state under GHOST_HOME (the vector store\'s document_text/ sidecars) — no sandbox path reaches it',
    ('selfhood/schema.py', 'read_jsonl_rows', '.read_bytes'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/sentiment.py', '_append_locked', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/sentiment.py', '_append_locked', 'os.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/sentiment.py', '_append_locked', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/sentiment.py', '_read_key', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/days.py', '_write_synced', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/days.py', 'fill_said', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/mood.py', 'keep_audible', '.replace'):
        'dataclasses.replace on a mood Event — no path',
    ('selfhood/shade.py', 'ShadeStore._load_locked', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/shade.py', 'ShadeStore._save_locked', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/shade.py', 'ShadeStore._log_locked', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/shade.py', 'ShadeStore._log_locked', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._as_at', '.replace'):
        'dataclasses.replace on a Mood row — no path',
    ('selfhood/state.py', 'SelfStateThread.forget_notes', '.replace'):
        'the agent\'s own store, no container mount: forget rewrites the mood journal without the matching notes (§5BH)',
    ('selfhood/state.py', 'SelfStateThread.forget_notes', '.write_text'):
        'the agent\'s own store, no container mount: forget rewrites the mood journal without the matching notes (§5BH)',
    ('selfhood/state.py', 'SelfStateThread.forget_notes', 'os.open'):
        'the agent\'s own store, no container mount: forget rewrites the mood journal without the matching notes (§5BH)',
    ('selfhood/state.py', 'SelfStateThread._append_event_locked', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._append_history_locked', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._compact_locked', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._compact_locked', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._flush', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._flush', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._flush', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._read_or_empty', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/state.py', 'SelfStateThread._unreadable', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/tastes.py', 'close_days', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('selfhood/tastes.py', 'load', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/acquired_skills.py', 'AcquiredSkillManager.__init__', '.mkdir'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager._code_of', '.read_text'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager._keep_version', '.glob (listing)'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager._keep_version', '.iterdir (listing)'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager._keep_version', '.mkdir'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager._keep_version', '.stat (stat)'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager._keep_version', '.unlink'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager.delete_skill', '.glob (listing)'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager.restore_skill', '.unlink'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager.unlisted', '.glob (listing)'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager.versions', '.glob (listing)'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager.versions', '.read_text'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager._load_registry', '.read_text'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager._migrate_from_legacy_sandbox', '.write_bytes'):
        "§4XC r2: writes into the agent's own skills store (host system dir, outside the sandbox); the bytes were read from the sandbox through the pinned walk",
    ('tools/acquired_skills.py', 'AcquiredSkillManager.delete_skill', '.unlink'):
        'the skills dir under GHOST_HOME',
    ('tools/acquired_skills.py', 'AcquiredSkillManager.save_skill', '.write_text'):
        'the skills dir under GHOST_HOME',
    ('tools/browser_runner.py', '_Watch._take', 'os.path.getsize (stat)'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_Watch._take', 'os.rename'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_Watch._take', 'os.unlink'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_dir_bytes', 'os.scandir (listing)'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_drop_half_logins', 'os.listdir (listing)'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_drop_half_logins', 'os.unlink'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_Watch.not_asked', 'os.unlink'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_empty_dir', 'os.makedirs'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_empty_dir', 'os.unlink'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_empty_dir', 'shutil.rmtree'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_read_logins', 'os.open'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_write_logins', 'os.open'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_write_logins', 'os.replace'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', '_write_logins', 'os.unlink'):
        "§5BD: runs in the container, on the browser's own profile folder (which file:// and the file tools refuse)",
    ('tools/browser_runner.py', 'op_interact.run', 'os.path.isfile (stat)'):
        "§5BD: in the container: the upload's file, vetted on the host by `browser_events.upload_source` (pinned walk)",
    ('tools/browser_runner.py', '_profile_holders', 'open'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', '_read_last_url', 'open'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', '_with_context', 'os.makedirs'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', '_write_last_url', 'open'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', '_write_last_url', 'os.makedirs'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', '_write_replacing', 'open'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', '_write_replacing', 'os.makedirs'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', '_write_replacing', 'os.replace'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', '_write_replacing', 'os.unlink'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/browser_runner.py', 'op_close', 'shutil.rmtree'):
        'runs INSIDE the sandbox container (shipped into it as a file) — not host code',
    ('tools/checklist.py', '_save', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/checklist.py', '_save', '.write_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/checklist.py', '_save', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/checklist.py', 'forget_conversation', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/checklist.py', 'load', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/checklist.py', 'load', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/face_region.py', 'face_change', '.open'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/face_region.py', 'paste_back', '.open'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/face_region.py', 'paste_back', '.save'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/face_region.py', 'plan', '.save'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/face_region.py', 'take_head', '.open'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/face_region.py', 'take_head', '.save'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/face_region.py', 'take_whole', '.open'):
        '§5AH: PIL on in-memory bytes / BytesIO (the node\'s render)',
    ('tools/face_region.py', 'take_whole', '.save'):
        '§5AH: PIL on in-memory bytes / BytesIO',
    ('tools/file_versions.py', '_copy_one', 'os.open'):
        '§4XC r2: the version DESTINATION in the HOST store (GHOST_HOME/system, outside the sandbox; created O_EXCL|O_NOFOLLOW in a folder _safe_dir built link-free); the sandbox source is opened through open_regular_under',
    ('tools/file_versions.py', '_copy_one', 'os.unlink'):
        '§4XC r2: removes a half-written version DESTINATION in the HOST store (outside the sandbox) that this call just created O_EXCL',
    ('tools/file_versions.py', '_restore_into', 'os.open'):
        "§4XC r2: reads a kept version from the HOST version store (GHOST_HOME/system, outside the sandbox bind mount, its path verified by _real_store); the workspace side is written relative to the pinned parent's fd",
    ('tools/health_internals.py', '_damaged', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/labs.py', '_archive_facts', '.open'):
        "tarfile.open on the bytes of the archive just packed (BytesIO): reads the names in it, no path",
    ('tools/labs.py', '_open_inside', 'os.open'):
        'the fd-walk primitive: the base is the resolved workspace root, every part O_NOFOLLOW dir_fd-relative',
    ('tools/labs.py', '_prune_transcripts', '.unlink'):
        "lab transcripts under GHOST_HOME / the operator's key file",
    ('tools/labs.py', '_read_deployignore', 'os.open'):
        'dir_fd-relative to the walked folder; the by-path branch runs only when no fd was given (leaf O_NOFOLLOW)',
    ('tools/labs.py', '_read_key', '.read_text'):
        "lab transcripts under GHOST_HOME / the operator's key file",
    ('tools/labs.py', '_tar_walk', '.open'):
        'tarfile on in-memory bytes; files opened O_NOFOLLOW from the walked fd',
    ('tools/labs.py', '_transcript', '.mkdir'):
        "lab transcripts under GHOST_HOME / the operator's key file",
    ('tools/labs.py', '_transcript', '.open'):
        "lab transcripts under GHOST_HOME / the operator's key file",
    ('tools/labs.py', '_ws_mkdir', 'os.open'):
        'the fd-walk primitive: the base is the resolved workspace root, every part dir_fd-relative',
    ('tools/labs.py', 'tree_entries', '.open'):
        'tarfile on in-memory bytes',
    ('tools/notify_tool.py', '_registered_consumers', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/portfolio.py', '_read_key', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/projects.py', '_remove_project_changelog', '.unlink'):
        'GHOST_HOME/workspace (workspace_model.root), not the sandbox',
    ('tools/quarantine.py', '_ensure_dir', '.mkdir'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', '_ensure_dir', 'os.chmod (follows links)'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', '_hashes', 'open'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', '_stream_download', 'open'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'delete_record', '.unlink'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'load_record', '.read_text'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'purge_expired', '.unlink'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'quarantine_download', '.unlink'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'quarantine_download', '.write_text'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'quarantine_download', 'os.chmod (follows links)'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'quarantine_download', 'os.replace'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'quarantine_download', 'tempfile.mkstemp'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/quarantine.py', 'quarantine_inspect', '.write_text'):
        'the quarantine dir under GHOST_HOME (never inside the sandbox)',
    ('tools/registry.py', 'get_available_tools.make_skill_runner._run', '.read_text'):
        "a skill's source in the GHOST_HOME skills dir",
    ('tools/report_layout.py', 'finish_pdf', 'pymupdf.open'):
        '§4XS: opens the printed PDF from IN-MEMORY bytes (stream=), read through read_in_sandbox',
    ('tools/report_layout.py', 'runner_source', '.read_text'):
        "§4XS: the agent's own source file report_runner.py — no sandbox path",
    ('tools/report_layout.py', 'shrink_picture', '.open'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/report_layout.py', 'shrink_picture', '.save'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/report_runner.py', 'main', 'open'):
        '§4XS: runs INSIDE the container (copied there and started by render_in_sandbox); it cannot name a host file',
    ('tools/report_pdf.py', '_render_to_pdf', 'pymupdf.DocumentWriter'):
        'renders into a private host temp dir (TemporaryDirectory); the bytes reach the sandbox via write_into_sandbox',
    ('tools/report_pdf.py', 'tool_generate_pdf', '.read_bytes'):
        'reads the render back from that private host temp dir',
    ('tools/search.py', '_bench_load_once', 'open'):
        'search bench/sample files under GHOST_HOME, /usr/share/dict',
    ('tools/search.py', '_bench_write', 'os.makedirs'):
        'search bench/sample files under GHOST_HOME, /usr/share/dict',
    ('tools/search.py', '_dict_words', 'open'):
        'search bench/sample files under GHOST_HOME, /usr/share/dict',
    ('tools/search.py', 'keep_empty_page_sample', 'open'):
        'search bench/sample files under GHOST_HOME, /usr/share/dict',
    ('tools/search.py', 'keep_empty_page_sample', 'os.makedirs'):
        'search bench/sample files under GHOST_HOME, /usr/share/dict',
    ('tools/subject_photos.py', 'combine_keep_first', '.save'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/subject_photos.py', 'combine_side_by_side', '.save'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/subject_photos.py', 'crop_first_panel', '.save'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/subject_photos.py', 'pad_photo', '.save'):
        'PIL on in-memory bytes / BytesIO',
    ('tools/tasks.py', '_read_task_file', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/tasks.py', '_save_task_store', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('tools/turn_scratch.py', '_load', '.read_text'):
        'the turn-scratch ledger and its trash under GHOST_HOME',
    ('tools/turn_scratch.py', '_load_shots', '.read_bytes'):
        "§5AT: the agent's screenshot record under GHOST_HOME/system (host state) — no sandbox path reaches it",
    ('tools/turn_scratch.py', '_move_to_trash', '.mkdir'):
        'the turn-scratch ledger and its trash under GHOST_HOME',
    ('tools/turn_scratch.py', '_load_shots', 'os.replace'):
        "§5AT r2: sets an unreadable screenshot record aside under a new name, beside it under GHOST_HOME",
    ('tools/turn_scratch.py', '_save', 'os.unlink'):
        "§5AT r2: removes this write's own temp file under GHOST_HOME when the write failed",
    ('tools/turn_scratch.py', '_save', '.mkdir'):
        'the turn-scratch ledger and its trash under GHOST_HOME',
    ('tools/turn_scratch.py', '_save', '.write_text'):
        'the turn-scratch ledger and its trash under GHOST_HOME',
    ('tools/turn_scratch.py', '_save', 'os.replace'):
        'the turn-scratch ledger and its trash under GHOST_HOME',
    ('tools/turn_scratch.py', 'purge_old_trash', 'shutil.rmtree'):
        'the turn-scratch ledger and its trash under GHOST_HOME',
    ('tools/vision.py', '_encoded', '.save'):
        'PIL/pymupdf on in-memory bytes',
    ('tools/vision.py', '_open_picture', '.open'):
        'PIL/pymupdf on in-memory bytes',
    ('tools/vision.py', '_pdf_pages', 'pymupdf.open'):
        'PIL/pymupdf on in-memory bytes',
    ('utils/content_check.py', 'pdf_text', 'pymupdf.open'):
        'pymupdf.open(stream=bytes) — in memory',
    ('utils/edit_ledger.py', 'read_ledger', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/edit_ledger.py', 'record_edit', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/egress_guard.py', 'direct_urlopen', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/gguf_tokenizer.py', '_prune', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/gguf_tokenizer.py', 'from_model_file', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/gguf_tokenizer.py', 'from_model_file', '.save'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/gguf_tokenizer.py', 'from_model_file', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'open_append', '.open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'preserve_corrupt', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'preserve_corrupt', '.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'sweep_orphan_temps', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'write_json_atomic', '.unlink'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'write_json_atomic', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/json_store.py', 'write_json_atomic', 'os.replace'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/logging.py', 'setup_logging', 'os.makedirs'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/provenance.py', '_read_ledger_file', '.read_text'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/provenance.py', '_update_ledger', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/provenance.py', '_update_ledger', 'open'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('utils/token_counter.py', 'load_tokenizer', '.mkdir'):
        'host state under GHOST_HOME (memory/system/workspace-state dirs) — no sandbox path reaches it',
    ('workspace/activity.py', 'WorkspaceActivity._maybe_compact_locked', '.open'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/activity.py', 'WorkspaceActivity._maybe_compact_locked', '.replace'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/activity.py', 'WorkspaceActivity.append', '.mkdir'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/activity.py', 'WorkspaceActivity.iter_events', '.open'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/model.py', 'WorkspaceModel.write_changelog', '.mkdir'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/model.py', 'WorkspaceModel.write_changelog', '.replace'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/model.py', 'WorkspaceModel.write_changelog', '.write_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/narrative.py', 'WorkspaceNarrative._load_input_key', '.read_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/narrative.py', 'WorkspaceNarrative._persist', '.mkdir'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/narrative.py', 'WorkspaceNarrative._persist', '.replace'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/narrative.py', 'WorkspaceNarrative._persist', '.write_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/narrative.py', 'WorkspaceNarrative._remember_input_key', '.write_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/narrative.py', 'WorkspaceNarrative._remember_scope', '.write_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/narrative.py', 'WorkspaceNarrative.scope', '.read_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/narrative.py', 'WorkspaceNarrative.latest', '.read_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/reactions.py', 'check_changed_python_files', '.read_bytes'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/state.py', 'WorkspaceStateThread._flush', '.mkdir'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/state.py', 'WorkspaceStateThread._flush', '.replace'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/state.py', 'WorkspaceStateThread._flush', '.write_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/state.py', 'WorkspaceStateThread._preserve_corrupt', '.replace'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('workspace/state.py', 'WorkspaceStateThread._read_or_empty', '.read_text'):
        "GHOST_HOME/workspace (the agent's workspace-state files, beside memory_dir) — not the sandbox",
    ('core/dream.py', 'Dreamer._purge_forget_archives', '.glob (listing)'):
        '§4XC r2 D listing: memory_dir (GHOST_HOME) vector-reset archives — agent data, not the sandbox',
    ('core/failure_census.py', '_full_results', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME census/gold folders — agent data, not the sandbox',
    ('core/failure_census.py', '_gold_date', '.iterdir (listing)'):
        '§4XC r2 D listing: GHOST_HOME census/gold folders — agent data, not the sandbox',
    ('core/failure_census.py', '_graded_sample_days', '.iterdir (listing)'):
        '§4XC r2 D listing: GHOST_HOME census/gold folders — agent data, not the sandbox',
    ('core/failure_census.py', 'gold_agreement', '.iterdir (listing)'):
        '§4XC r2 D listing: GHOST_HOME census/gold folders — agent data, not the sandbox',
    ('core/head_saves.py', 'has_kind', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME head-save folder — agent data, not the sandbox',
    ('core/head_saves.py', 'newest_head_for', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME head-save folder — agent data, not the sandbox',
    ('core/head_saves.py', 'prune', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME head-save folder — agent data, not the sandbox',
    ('core/isolation.py', 'sweep_fork_workspaces', '.glob (listing)'):
        '§4XC r2 D listing: system temp fork workspaces (copies of the agent repo the agent made) — not the sandbox',
    ('core/isolation.py', 'sweep_own_forks', '.glob (listing)'):
        '§4XC r2 D listing: system temp fork workspaces (copies of the agent repo the agent made) — not the sandbox',
    ('core/learning_health.py', '_optim_activation', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME optimiser outputs — agent data, not the sandbox',
    ('core/liveness.py', '_stream_count', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME logs/optimiser folders — agent data, not the sandbox',
    ('core/model_profile.py', '_profile_files', '.iterdir (listing)'):
        "§4XC r2 D listing: the agent's model-profile folder (repo/GHOST_HOME) — not the sandbox",
    ('core/self_knowledge.py', '_feature_pages', '.glob (listing)'):
        '§4XC r2 D listing: the repo docs / GHOST_HOME manual snapshots — not the sandbox',
    ('core/self_knowledge.py', '_prune_snapshots', '.iterdir (listing)'):
        '§4XC r2 D listing: the repo docs / GHOST_HOME manual snapshots — not the sandbox',
    ('core/self_knowledge.py', '_server_version', '.glob (listing)'):
        "§5AD: reads the agent's own installation (interface/, CHANGELOG.md; the root is the one the boot recorded) — no sandbox path reaches it",
    ('core/self_knowledge.py', 'build_manual', '.rglob (listing)'):
        '§4XC r2 D listing: the repo docs / GHOST_HOME manual snapshots — not the sandbox',
    ('core/self_knowledge.py', 'record_deploy', '.glob (listing)'):
        '§4XC r2 D listing: the repo docs / GHOST_HOME manual snapshots — not the sandbox',
    ('core/sessions.py', 'SessionStore._evict', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME session store — agent data, not the sandbox',
    ('core/sessions.py', 'SessionStore.list', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME session store — agent data, not the sandbox',
    ('core/workspace_cleanup.py', 'purge_project_trash', '.iterdir (listing)'):
        "§4XC r2 D listing: the project TRASH (memory_dir's parent, GHOST_HOME) — host-only; links skipped by is_symlink",
    ('distill/collector.py', 'TrajectoryCollector._line_sources', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME trajectory store — agent data, not the sandbox',
    ('distill/collector.py', 'TrajectoryCollector.corpus_fingerprint', '.rglob (listing)'):
        '§4XC r2 D listing: GHOST_HOME trajectory store — agent data, not the sandbox',
    ('distill/collector.py', 'TrajectoryCollector.count', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME trajectory store — agent data, not the sandbox',
    ('distill/collector.py', 'TrajectoryCollector.count', '.iterdir (listing)'):
        '§4XC r2 D listing: GHOST_HOME trajectory store — agent data, not the sandbox',
    ('distill/collector.py', 'TrajectoryCollector.iter_trajectories', '.iterdir (listing)'):
        '§4XC r2 D listing: GHOST_HOME trajectory store — agent data, not the sandbox',
    ('distill/collector.py', 'archive_old_partitions', '.iterdir (listing)'):
        '§4XC r2 D listing: GHOST_HOME trajectory store — agent data, not the sandbox',
    ('distill/collector.py', 'archive_old_partitions', '.rglob (listing)'):
        '§4XC r2 D listing: GHOST_HOME trajectory store — agent data, not the sandbox',
    ('eval/behavioral.py', 'EvalContext.trajectory_metrics', '.glob (listing)'):
        '§4XC r2 D listing: eval trajectory folder (GHOST_HOME) — not the sandbox',
    ('memory/experience.py', 'load_labels', '.glob (listing)'):
        '§4XC r2 D listing: memory_dir labels — agent data, not the sandbox',
    ('memory/profile.py', 'ProfileMemory.load_raw', '.glob (listing)'):
        '§4XC r2 D listing: memory_dir profile files — agent data, not the sandbox',
    ('memory/snapshot.py', '_verify_chroma', '.iterdir (listing)'):
        "§4XC r2 D listing: the agent's own snapshot COPIES (GHOST_HOME backups), never the live sandbox",
    ('memory/snapshot.py', 'latest_snapshot', '.iterdir (listing)'):
        "§4XC r2 D listing: the agent's own snapshot COPIES (GHOST_HOME backups), never the live sandbox",
    ('memory/snapshot.py', 'newest_snapshot_age', '.iterdir (listing)'):
        "§5AZ: the agent's own snapshot COPIES (GHOST_HOME backups), never the live sandbox",
    ('memory/snapshot.py', 'newest_snapshot_age', '.stat (stat)'):
        "§5AZ: the agent's own snapshot COPIES (GHOST_HOME backups), never the live sandbox",
    ('memory/snapshot.py', 'prune_snapshots', '.iterdir (listing)'):
        "§4XC r2 D listing: the agent's own snapshot COPIES (GHOST_HOME backups), never the live sandbox",
    ('memory/snapshot.py', 'verify_snapshot', 'os.walk'):
        "§4XC r2 D listing: the agent's own snapshot COPIES (GHOST_HOME backups), never the live sandbox",
    ('optim/loader.py', '_dir_stamp', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME optimiser artefacts — agent data, not the sandbox',
    ('memory/egress.py', '_only_file', 'os.walk'):
        '§5BD: names only, to see whether the workspace holds one file; nothing is opened or followed',
    ('tools/browser_runner.py', '_profile_holders', 'os.listdir (listing)'):
        '§4XC r2 D listing: /proc listing (process ids) — not a filesystem path of the sandbox',
    ('tools/file_versions.py', 'list_versions', '.iterdir (listing)'):
        '§4XC r2 D listing: the version STORE under GHOST_HOME (outside the sandbox); folder checked not-a-link by _version_folder',
    ('tools/file_versions.py', 'drop_versions', '.iterdir (listing)'):
        '§5AT listing: the version STORE under GHOST_HOME (outside the sandbox); folder checked not-a-link by _version_folder; each removal goes through unlink_under',
    ('tools/file_versions.py', 'other_spellings', '.iterdir (listing)'):
        '§5AT listing: the version STORE under GHOST_HOME (outside the sandbox); folder checked not-a-link by _version_folder; names only, nothing opened',
    ('tools/labs.py', '_prune_transcripts', '.glob (listing)'):
        '§4XC r2 D listing: memory_dir lab_transcripts (GHOST_HOME) — agent data, not the sandbox',
    ('tools/quarantine.py', 'list_records', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME quarantine records — agent data, not the sandbox',
    ('tools/quarantine.py', 'purge_expired', '.glob (listing)'):
        '§4XC r2 D listing: GHOST_HOME quarantine records — agent data, not the sandbox',
    ('tools/turn_scratch.py', 'purge_old_trash', '.iterdir (listing)'):
        '§4XC r2 D listing: host-only turn trash (GHOST_HOME); lstat-checked not-a-link, day folders is_symlink-skipped',
    ('utils/gguf_tokenizer.py', '_prune', '.glob (listing)'):
        '§4XC r2 D listing: tokenizer cache (GHOST_HOME) — not the sandbox',
    ('utils/json_store.py', 'sweep_orphan_temps', '.rglob (listing)'):
        "§4XC r2 D listing: GHOST_HOME json stores' orphan temps — agent data, not the sandbox",
    ('core/autonomous_activity.py', 'ActivityLog.current_offset', 'os.path.getsize (stat)'):
        '§4XC E stat: GHOST_HOME activity log size — agent data',
    ('core/autonomous_activity.py', 'ActivityLog.record', 'os.path.getsize (stat)'):
        '§4XC E stat: GHOST_HOME activity log size — agent data',
    ('core/dream.py', 'Dreamer._maybe_snapshot', '.stat (stat)'):
        '§4XC E stat: memory_dir snapshots / archives — agent data',
    ('core/dream.py', 'Dreamer._purge_forget_archives', '.stat (stat)'):
        '§4XC E stat: memory_dir snapshots / archives — agent data',
    ('core/failure_census.py', '_append_locked', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME census ledger — agent data',
    ('core/head_saves.py', '_last_use', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME head-save files — agent/llama-server state',
    ('core/head_saves.py', '_secure_file', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME head-save files — agent/llama-server state',
    ('core/head_saves.py', 'has_kind', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME head-save files — agent/llama-server state',
    ('core/head_saves.py', 'prune', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME head-save files — agent/llama-server state',
    ('core/head_saves.py', 'restore_timeout_s', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME head-save files — agent/llama-server state',
    ('core/head_saves.py', 'save', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME head-save files — agent/llama-server state',
    ('core/head_saves.py', 'secure_dir', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME head-save files — agent/llama-server state',
    ('core/isolation.py', '_chmod_writable', 'os.stat (stat)'):
        '§4XC E stat: system-temp fork copies the agent made (not the sandbox)',
    ('core/isolation.py', 'sweep_fork_workspaces', '.stat (stat)'):
        '§4XC E stat: system-temp fork copies the agent made (not the sandbox)',
    ('core/liveness.py', '_log_entries', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME logs/optimiser files — agent data',
    ('core/liveness.py', '_mtime_probe.probe', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME logs/optimiser files — agent data',
    ('core/liveness.py', '_read_recent', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME logs/optimiser files — agent data',
    ('core/model_boot.py', '_file_meta', 'os.stat (stat)'):
        '§4XC E stat: the model GGUF on the host (configuration)',
    ('core/model_boot.py', '_load_counting', 'os.stat (stat)'):
        '§4YP E stat: the model GGUF on the host (configuration), keying the no-rule memo',
    ('core/engine.py', '_splash_model_file', 'os.path.isfile (stat)'):
        "§4YP E stat: the model file Splash's /status names, on the host (configuration)",
    ('core/engine.py', '_splash_model_file', 'os.path.isdir (stat)'):
        "§4YP E stat: the model folder Splash's /status names, on the host (configuration)",
    ('core/engine.py', '_splash_model_file', 'os.listdir (listing)'):
        "§4YP E listing: the GGUF inside the model folder Splash's /status names (configuration)",
    ('core/model_profile.py', 'files_signature', '.stat (stat)'):
        "§4XC E stat: the agent's model-profile files",
    ('core/model_profile.py', 'load_all', '.stat (stat)'):
        "§4XC E stat: the agent's model-profile files",
    ('core/self_knowledge.py', '_prune_snapshots', '.stat (stat)'):
        '§4XC E stat: the repo build/doc folders (manual snapshots) — agent data',
    ('core/self_knowledge.py', '_written_at', '.stat (stat)'):
        "§5AD: reads the agent's own installation (interface/, CHANGELOG.md; the root is the one the boot recorded) — no sandbox path reaches it",
    ('core/sessions.py', 'SessionStore._cached_messages', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME session store',
    ('core/sessions.py', 'SessionStore._evict', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME session store',
    ('distill/collector.py', 'TrajectoryCollector._load_corrections', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME trajectory store',
    ('distill/collector.py', 'TrajectoryCollector.corpus_fingerprint', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME trajectory store',
    ('distill/collector.py', 'TrajectoryCollector.has_human_label', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME trajectory store',
    ('distill/redact.py', '_profile_rule', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME distill files',
    ('eval/behavioral.py', 'EvalContext.trajectory_metrics', '.stat (stat)'):
        '§4XC E stat: eval data (GHOST_HOME)',
    ('eval/runprogress.py', 'read_progress', '.stat (stat)'):
        '§4XC E stat: eval run files (GHOST_HOME)',
    ('memory/audio_ingest.py', 'extract_window_wav', '.stat (stat)'):
        "§4XC E stat: ffmpeg output in the agent's own temp dir / binaries on PATH — not the sandbox",
    ('memory/audio_ingest.py', 'resolve_binary', 'os.path.isfile (stat)'):
        "§4XC E stat: ffmpeg output in the agent's own temp dir / binaries on PATH — not the sandbox",
    ('memory/experience.py', 'ExperienceMemory._stamp', 'os.stat (stat)'):
        '§4XC E stat: memory_dir labels',
    ('memory/snapshot.py', '_copy_tree', '.stat (stat)'):
        "§4XC E stat: the agent's own snapshot copies (GHOST_HOME backups)",
    ('memory/snapshot.py', '_abandoned', '.stat (stat)'):
        "§4XC E stat: the agent's own snapshot copies (GHOST_HOME backups)",
    ('optim/loader.py', '_dir_stamp', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME optimiser artefacts',
    ('sandbox/docker.py', 'DockerSandbox.__init__', 'os.path.exists (stat)'):
        '§4XC E stat: docker / OrbStack socket paths on the host (configuration)',
    ('sandbox/docker.py', '_docker_endpoint_plausible', 'os.path.exists (stat)'):
        '§4XC E stat: docker / OrbStack socket paths on the host (configuration)',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._maybe_compact_locked', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME selfhood store',
    ('selfhood/autobiographical.py', 'AutobiographicalMemory._search_index', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME selfhood store',
    ('selfhood/character.py', '_file_key', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME character state',
    ('selfhood/narrative.py', 'NarrativeSummariser._maybe_compact_history_locked', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME narrative store',
    ('selfhood/narrative.py', 'NarrativeSummariser.written_on', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME narrative store',
    ('selfhood/sentiment.py', '_append_locked', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME sentiment journal',
    ('selfhood/shade.py', 'ShadeStore._log_locked', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME shades log',
    ('tools/browser_runner.py', '_read_last_url', 'os.path.isfile (stat)'):
        '§4XC E stat: runs INSIDE the sandbox container (the browser runner): its own profile dir in its own view, not a host path',
    ('tools/browser_runner.py', 'op_close', 'os.path.exists (stat)'):
        '§4XC E stat: runs INSIDE the sandbox container (the browser runner): its own profile dir in its own view, not a host path',
    ('tools/browser_runner.py', 'op_close', 'os.path.isdir (stat)'):
        '§4XC E stat: runs INSIDE the sandbox container (the browser runner): its own profile dir in its own view, not a host path',
    ('tools/file_system.py', '_disk_folds_case', 'os.stat (stat)'):
        '§5AT r2 F3: only st_dev of the folder of an already resolved path, to ask which disk it is on (no content, nothing shown)',
    ('tools/file_system.py', '_find_node', 'os.path.isfile (stat)'):
        '§4XC E stat: a node binary on the host PATH (configuration)',
    ('tools/health_internals.py', '_snapshot_time', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME health snapshot (sidecar-owned file, agent data)',
    ('tools/labs.py', '_prune_transcripts', '.stat (stat)'):
        '§4XC E stat: memory_dir lab_transcripts',
    ('tools/quarantine.py', 'docker_binary', 'os.path.isfile (stat)'):
        '§4XC E stat: GHOST_HOME quarantine records / docker binary on PATH',
    ('tools/quarantine.py', 'purge_expired', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME quarantine records / docker binary on PATH',
    ('tools/search.py', '_bench_load_once', 'os.path.getsize (stat)'):
        '§4XC E stat: the bench file under GHOST_HOME',
    ('utils/gguf_tokenizer.py', '_prune', '.stat (stat)'):
        '§4XC E stat: tokenizer cache (GHOST_HOME)',
    ('utils/gguf_tokenizer.py', 'cache_key', 'os.stat (stat)'):
        '§4XC E stat: tokenizer cache (GHOST_HOME)',
    ('utils/gguf_tokenizer.py', 'from_model_file', 'os.path.isfile (stat)'):
        '§4XC E stat: tokenizer cache (GHOST_HOME)',
    ('utils/json_store.py', 'open_append', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME json stores',
    ('utils/json_store.py', 'sweep_orphan_temps', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME json stores',
    ('utils/provenance.py', '_ledger_rows', 'os.stat (stat)'):
        '§4XC E stat: the outside-file LEDGER in GHOST_HOME (not a sandbox path)',
    ('workspace/activity.py', 'WorkspaceActivity._maybe_compact_locked', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME workspace-state files',
    ('workspace/reactions.py', 'check_changed_python_files', '.stat (stat)'):
        '§4XC E stat: GHOST_HOME workspace-state files',
    ('core/erase_all.py', '_unreadable', 'os.open'):
        'a read-only probe of a folder the erase retry names: O_DIRECTORY | O_NOFOLLOW, closed at once, nothing read or changed',
    ('core/erase_all.py', '_Eraser.inside', '.iterdir (listing)'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system, before anything runs); links are removed, not followed",
    ('core/erase_all.py', '_Eraser.remove', '.rmdir'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system, before anything runs); links are removed, not followed",
    ('core/erase_all.py', '_Eraser.remove', '.unlink'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system, before anything runs); links are removed, not followed",
    ('core/erase_all.py', '_Eraser.remove', 'os.chmod (follows links)'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system, before anything runs); links are removed, not followed (an lstat said it is a folder)",
    ('core/erase_all.py', '_Eraser.workspace', '.unlink'):
        '§4ZY: one entry directly under the sandbox root; rmtree works from open folders and refuses a link',
    ('core/erase_all.py', '_Eraser.workspace', 'os.walk'):
        '§4ZY: counts file names for the report; os.walk follows no link',
    ('core/erase_all.py', '_Eraser.workspace', 'shutil.rmtree'):
        '§4ZY: one entry directly under the sandbox root; rmtree works from open folders and refuses a link',
    ('core/erase_all.py', '_reset_offsets', '.read_text'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system, before anything runs); links are removed, not followed",
    ('core/erase_all.py', '_reset_offsets', '.unlink'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system, before anything runs); links are removed, not followed",
    ('core/erase_all.py', 'run_if_requested', '.read_text'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system, before anything runs); links are removed, not followed",
    ('core/erase_all.py', '_Eraser.listing', '.iterdir (listing)'):
        "§4ZY: the system folders, and the sandbox ROOT (its own directory entry is the host's)",
    ('core/erase_all.py', '_finish', '.unlink'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system)",
    ('core/erase_all.py', '_unlock.free', 'os.chmod (follows links)'):
        '§4ZY: at boot, only after the sandbox container is gone, so nothing can swap an entry; an lstat said it is a folder',
    ('core/erase_all.py', '_unlock', 'os.walk'):
        '§4ZY: at boot, only after the sandbox container is gone, so nothing can swap an entry; follows no link',
    ('core/erase_all.py', 'tell_owner', '.read_text'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system)",
    ('core/erase_all.py', 'tell_owner', '.unlink'):
        "§4ZY: the agent's own data folder at boot (GHOST_HOME/system)",
    ('core/erase_all.py', '_remove_change_logs', '.iterdir (listing)'):
        '§4ZY: names of the project folders only; each removal goes through unlink_under (the pinned walk)',
    ('core/erase_all.py', '_Eraser.again', 'os.path.exists (stat)'):
        '§5AS r2: asks only whether a link in the data folder points to something, for the report; the removal itself goes through pinned_parent',
    ('core/erase_all.py', '_Eraser._leads_out', 'os.path.exists (stat)'):
        '§4ZY: asks only whether a link points to something outside, for the report; nothing is opened',
    ('core/erase_all.py', '_remove_change_logs', 'os.walk'):
        "§4ZY: the agent's own version store under GHOST_HOME/system",
    ('core/erase_all.py', 'run_if_requested.container', 'os.chmod (as a callable)'):
        "§5BA: the agent's own data folder (GHOST_HOME) at boot, before anything runs",
    ('core/erased_copies.py', 'Aside.copy', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'Aside.database', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'Aside.database', '.unlink'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'Aside.database', 'os.rename'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'Aside.entry', 'os.walk'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'Aside.log', '.touch'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'Aside.take', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'Aside.take', 'os.chmod (follows links)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore._join_conversation', '.unlink'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore.join', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore.join', '.rmdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore.projects', 'shutil.rmtree'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore.put_back', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore.put_back', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore.put_back', '.rmdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore.put_back', 'os.walk'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_Restore.run', 'shutil.rmtree'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_has_files', 'os.walk'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_read', '.read_text'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', '_same_part', 'open'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'after_erase', 'shutil.rmtree'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'copies', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'join_rows', '.stat (stat)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'join_rows', '.unlink'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'join_rows', 'open'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'join_rows', 'os.chmod (follows links)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'join_rows', 'os.replace'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'move', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'move', 'os.chmod (follows links)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'move', 'os.rename'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'move', 'shutil.copy2'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'move', 'shutil.copytree'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'open_copy', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'open_copy', 'os.chmod (follows links)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'purge', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'purge', '.rename'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'purge', 'shutil.rmtree'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'request_restore', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/erased_copies.py', 'request_restore', '.unlink'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename',
    ('core/sessions.py', 'SessionStore._bury', '.mkdir'):
        "§5BA: the session store's own file under GHOST_HOME (fingerprints of deleted conversations)",
    ('core/sessions.py', 'SessionStore._bury', '.read_text'):
        "§5BA: the session store's own file under GHOST_HOME (fingerprints of deleted conversations)",
    ('core/sessions.py', 'SessionStore._bury', '.write_text'):
        "§5BA: the session store's own file under GHOST_HOME (fingerprints of deleted conversations)",
    ('core/sessions.py', 'SessionStore._bury', 'open'):
        "§5BA: the session store's own file under GHOST_HOME (fingerprints of deleted conversations)",
    ('core/sessions.py', 'SessionStore._bury', 'os.replace'):
        "§5BA: the session store's own file under GHOST_HOME (fingerprints of deleted conversations)",
    ('core/sessions.py', 'SessionStore._marks', '.read_text'):
        "§5BA: the session store's own file under GHOST_HOME (fingerprints of deleted conversations)",
    ('core/sessions.py', 'SessionStore.delete', '.read_text'):
        "§5BA: the session store's own file under GHOST_HOME (fingerprints of deleted conversations)",
    ('core/erase_all.py', '_say_settled', '.read_text'):
        "§5BA: the agent's own data folder (GHOST_HOME) at boot, before anything runs",
    ('core/erased_copies.py', 'Aside._park', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'Aside._park', '.rmdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'Aside._park', 'os.open'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'Aside.again', 'os.walk'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'Aside.log', '.stat (stat)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'Aside.stream', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'Aside.stream', 'os.stat (stat)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'Aside.take', '.mkdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_Restore.phase', 'os.replace'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_Restore.put_back', 'os.chmod (follows links)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_Restore.run', '.rmdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_copy_whole', '.unlink'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_copy_whole', 'os.rename'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_copy_whole', 'shutil.copy2'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_drop', '.unlink'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_drop', 'shutil.rmtree'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_facts', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_tell_damaged', '.touch'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_within', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'drop_request', '.glob (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'drop_request', '.unlink'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'parked', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'settle', '.rmdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'settle.up', '.iterdir (listing)'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'settle.up', '.rmdir'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', '_worth_a_try', '.read_text'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('core/erased_copies.py', 'settle', '.write_text'):
        '§5BA: the kept copy of an erase under GHOST_HOME, at boot before the stores open (or the purge of that copy); no program of the sandbox can reach it, and in the workspace an entry is moved whole by one rename, or copied once the container is gone',
    ('tools/file_system.py', '_append_file_impl._append_bytes', 'os.open (as a callable)'):
        '§5BB: the append opens the file itself, O_APPEND|O_NOFOLLOW, relative to the pinned parent (dir_fd passed through `_retry_transient`)',
    ('tools/file_versions.py', '_note_folder', 'os.open'):
        '§5BB: the list of a deleted folder in the HOST version store (outside the sandbox), O_EXCL|O_NOFOLLOW in a folder _safe_dir built link-free',
    ('tools/file_versions.py', 'folder_deletes', 'os.listdir (listing)'):
        '§5BB: names in the HOST version store (outside the sandbox), the folder verified by _real_store',
    ('workspace/state.py', '_file_snapshot', 'os.stat (stat)'):
        '§4XC E stat: GHOST_HOME workspace-state files',
}


#: §4XC r2 stage C: every OPEN site converted or moved to SITES with a reason.
OPEN = {
}
