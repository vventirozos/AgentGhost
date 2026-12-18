// The dashboard's line to the agent: which cube a tool belongs to, the steps of a turn, and the reply stream.
// No page code here; tests/test_interface_dash.py runs this file under node.
import { _httpError } from './shared.js?v=3';

/** Every registered tool -> its cube (a test walks the agent's tool list). */
export const CUBE = {
  web_search: 'Web Search', deep_research: 'Web Search', fact_check: 'Web Search',
  browser: 'Browser', youtube_transcribe: 'Browser',
  darkweb_search: 'Dark Web', darkweb_research: 'Dark Web',
  knowledge_base: 'Knowledge Base',
  recall: 'Memory', update_profile: 'Memory', scratchpad: 'Memory',
  vision_analysis: 'Vision', image_generation: 'Image Generation',
  file_system: 'Files', report_pdf: 'Files', chart: 'Files',
  manage_projects: 'Projects', checklist: 'Projects', workspace: 'Projects', workspace_track: 'Projects', lab: 'Projects',
  manage_tasks: 'Tasks', notify_operator: 'Tasks',
  system_utility: 'System', introspect: 'System', manage_skills: 'System', portfolio: 'System', abort_attempt: 'System',
  execute: 'Code Sandbox', run: 'Code Sandbox', jobs: 'Code Sandbox', manage_services: 'Code Sandbox',
  probe_model: 'Code Sandbox', create_skill: 'Code Sandbox',
};
/** The cubes of a step's `{tool.action: count}`, no repeats. A custom skill is the owner's own code: Code Sandbox. */
export function cubesOf(tools) {
  const out = [];
  for (const k of Object.keys(tools && typeof tools === 'object' ? tools : {})) {
    const c = k === 'knowledge_base.insert_fact' ? 'Memory' : CUBE[k.split('.')[0]] || 'Code Sandbox';
    if (!out.includes(c)) out.push(c);
  }
  return out;
}

/** One `ghost.progress` frame into the ordered list (core/progress.py has the protocol). Returns the step, or
 *  null when the frame is about a step never seen or one that ran nothing. A replayed frame changes nothing. */
export function mergeStep(steps, f) {
  if (!f || typeof f !== 'object' || !Number.isFinite(Number(f.seq))) return null;
  const seq = Number(f.seq), at = steps.findIndex((s) => s.seq === seq);
  if (f.gone === true) { if (at >= 0) { steps[at].gone = steps[at].done = true; return steps.splice(at, 1)[0]; } return null; }
  let s = steps[at];
  if (!s) {
    if (!f.tools && !f.summary && !f.label) return null;
    s = { seq, tools: {}, label: '', detail: '', summary: '', text: '', failed: 0, cut: false, done: false, settled: false, results: [], task: '', inside: 0, tasks: null, names: {} };
    steps.push(s); steps.sort((a, b) => a.seq - b.seq);
  }
  if (f.tools && typeof f.tools === 'object') s.tools = { ...f.tools };
  if (f.in) { s.inside = Number(f.in) || 0; s.task = String(f.task || ''); }      // a project task's step, inside step `in`
  if (f.tasks && Array.isArray(f.tasks.items)) s.tasks = { done: Number(f.tasks.done) || 0, of: Number(f.tasks.of) || 0, items: f.tasks.items.filter((t) => t && t.id).map((t) => ({ id: String(t.id), title: String(t.title || ''), state: String(t.state || '') })) };
  if (f.tasks && s.tasks) for (const t of s.tasks.items) s.names[t.id] = t.title;      // the list moves along; an earlier task keeps its name
  if (f.label) s.label = String(f.label);
  if (f.detail && !s.done) s.detail = String(f.detail);
  if (f.summary) { s.summary = String(f.summary); s.done = true; s.detail = ''; s.failed = Number(f.failed) || 0; s.cut = f.cut === true; }
  if (Array.isArray(f.results)) s.results = f.results.filter((r) => r && typeof r === 'object');
  if (f.text) { s.text = String(f.text); s.settled = true; }
  if (f.none) s.settled = true;          // no sentence will come
  return s;
}
/** The task a step worked on, as its project's latest list names it: its title, or ''. */
export const taskTitle = (steps, s) => (s.task && steps.find((x) => x.seq === s.inside)?.names[s.task]) || '';
export const stepLine = (s) => s.text || s.summary || s.detail || s.label || 'Working';

/** Reads one SSE body. `on` = {progress, retract, unparsed, text(chunk, isPrefix), error}. Resolves true when the
 *  stream said [DONE]; false when it just ended (a Stop, or a connection that was lost). */
export async function readStream(response, on) {
  const reader = response.body.getReader(), dec = new TextDecoder('utf-8');
  let buf = '', done = false, failed = false;
  const line = (raw) => {
    const l = raw.trim(); if (!l.startsWith('data: ')) return;
    const d = l.slice(6).trim(); if (d === '[DONE]') { done = true; return; }
    let j; try { j = JSON.parse(d); } catch { return; }
    const g = j.ghost || {};
    if (typeof j.id === 'string' && j.id) on.id?.(j.id.replace(/^chatcmpl-/, ''));
    if (g.labelable === false) on.unlabelable?.();      // a system answer: no turn behind it to label
    if (g.reasoning_unparsed === true) on.unparsed();
    if (g.retract === true) return on.retract();
    if (g.usage) return;
    if (g.progress) return on.progress(g.progress);
    const t = j.choices?.[0]?.delta?.content || j.message?.content;
    if (!t && j.error) {
      const e = j.error; failed = true;
      on.error(typeof e === 'object' ? (e.message || e.detail || JSON.stringify(e)) + (e.error_id ? ` (error id ${e.error_id})` : '') : String(e));
      return;
    }
    if (t && !failed) on.text(t, g.stream_prefix === true);   // after an error the agent repeats it as text: not a reply
  };
  for (;;) {
    const r = await reader.read(); if (r.done) break;
    if (on.over?.()) { reader.cancel().catch(() => {}); return false; }   // the page gave this request up
    buf += dec.decode(r.value, { stream: true });
    const ls = buf.split('\n'); buf = ls.pop(); ls.forEach(line);
  }
  if (buf) line(buf);
  return done;
}

/** Every call carries the key the server put in the page; it goes to this origin only. */
export const call = (url, init = {}) => fetch(url, { ...init, headers: { ...init.headers, 'X-Ghost-Key': globalThis.GHOST_API_KEY || '' } });
const post = (url, body) => call(url, body === undefined ? { method: 'POST' } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
const ok = async (r) => { if (!r.ok) throw await _httpError(r); return r; };
export const api = {
  chat: async (messages, session_id, effort) => ok(await post('/api/chat', { messages, session_id, stream: true, step_results: true, ...(effort ? { reasoning_effort: effort } : {}) })),
  resume: async (task) => ok(await call(`/api/chat/resume/${encodeURIComponent(task)}?offset=0`)),
  state: async (task) => (await ok(await call(`/api/chat/task/${encodeURIComponent(task)}/state`))).json(),
  stop: async (task) => (await ok(await post(`/api/chat/cancel/${encodeURIComponent(task)}`))).json(),
  ack: (task) => post(`/api/chat/ack/${encodeURIComponent(task)}`).catch(() => {}),
  session: async (id, ms) => { const r = await call(`/api/sessions/${encodeURIComponent(id)}`, ms ? { signal: AbortSignal.timeout(ms) } : {}); return r.status === 404 ? null : (await ok(r)).json(); },
  // a message for the request that is running; the agent answers what it did with it ({path: inject|status|cancel|queue})
  inbox: async (session_id, text) => (await ok(await call('/api/turn/inbox', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id, text }), signal: AbortSignal.timeout(35000) }))).json(),
  // what a finished request accepted and never read; the agent hands it out once
  leftovers: async (session_id) => { const d = await (await ok(await call('/api/turn/inbox/leftovers', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id }), signal: AbortSignal.timeout(8000) }))).json(); if (!Array.isArray(d.messages)) throw new Error('no list'); return d.messages.filter((t) => typeof t === 'string' && t.trim()); },
  sessions: async () => (await ok(await call('/api/sessions'))).json(),
  forget: async (id) => { const r = await call(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }); if (r.status !== 404) await ok(r); },
  say: async (text) => (await ok(await post('/api/tts', { text }))).arrayBuffer(),
  hear: async (blob, name) => { const f = new FormData(); f.append('file', blob, name); return (await ok(await call('/api/stt', { method: 'POST', body: f }))).json(); },
  health: async () => (await ok(await call('/api/health', { signal: AbortSignal.timeout(10000) }))).json(),
  upload: async (file, name, session_id, signal) => { const f = new FormData(); f.append('file', file, name); const d = await (await ok(await call('/api/upload?on_conflict=rename&session_id=' + encodeURIComponent(session_id), { method: 'POST', body: f, signal }))).json(); if (d.error) throw new Error(String(d.error)); return typeof d.filename === 'string' && d.filename ? d.filename : name; },
  download: async (name, session_id) => (await ok(await call('/api/download/' + encodeURIComponent(name), { headers: { 'X-Ghost-Session': session_id } }))).blob(),
  // the whole sandbox and this conversation as a zip; `missing` = files the agent could not read
  save: async (chat_history) => { const r = await ok(await post('/api/workspace/save', { chat_history })); return { blob: await r.blob(), name: /filename="?([^";]+)/.exec(r.headers.get('content-disposition') || '')?.[1] || `workspace_${new Date().toISOString().replace(/[:.]/g, '-')}.zip`, missing: Number(r.headers.get('X-Ghost-Archive-Omitted')) || 0 }; },
  load: async (file) => { const f = new FormData(); f.append('file', file); const d = await (await ok(await call('/api/workspace/load', { method: 'POST', body: f }))).json(); if (d.error) throw new Error(String(d.error)); return d; },
  label: async (request_id, signal) => (await ok(await post('/api/feedback', { request_id, signal, source: 'web' }))).json().catch(() => ({})),
  memory: async (match, replacement) => { const d = await (await ok(await post(replacement ? '/api/memory/correct' : '/api/memory/delete', replacement ? { match, replacement } : { match }))).json(); if (d.ok === false) throw new Error(String(d.error || 'It was not changed.')); },
  // each reader has its own place in the agent's notices: this one takes none from the classic page or Slack
  notices: async (who) => (await ok(await call(`/api/notifications/pending?consumer=${encodeURIComponent(who)}&limit=50`))).json(),
  noticed: async (who, watermark) => ok(await post('/api/notifications/ack', { consumer: who, watermark })),
  pushKey: async () => (await ok(await call('/api/push/vapid'))).json(),
  subscribe: async (subscription) => ok(await post('/api/push/subscribe', { subscription, page: 'dash' })),
};
