// The dashboard's line to the agent: which cube a tool belongs to, the steps of a turn, and the reply stream.
// No page code here; tests/test_interface_dash.py runs this file under node.
import { ME } from './feed.js?v=1';
import { _httpError } from './shared.js?v=8';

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
  if (f.text) { if (s.text !== String(f.text)) s.saidAt = steps.reduce((m, x) => Math.max(m, x.saidAt || 0), 0) + 1; s.text = String(f.text); s.settled = true; }
  if (typeof f.thinking === 'string' && f.thinking) s.thinking = f.thinking;      // what the model thought before the step (results clients only)
  if (f.none) s.settled = true;          // no sentence will come
  return s;
}
/** The task a step worked on, as its project's latest list names it: its title, or ''. */
export const taskTitle = (steps, s) => (s.task && steps.find((x) => x.seq === s.inside)?.names[s.task]) || '';
/** What a step did, without its sentence: the fixed summary, or while it runs its detail or label. */
export const stepHead = (s) => s.summary || s.detail || s.label || 'Working';
/** `saidStep`: the step whose sentence arrived last, or null. `lastSaid`: that sentence that arrived last (a late one for an earlier step counts as the newest), or ''.
 *  A step that ran nothing (`gone`) is no longer in the list. */
export const saidStep = (steps) => steps.filter((s) => s.text).sort((a, b) => (a.saidAt || 0) - (b.saidAt || 0)).pop() || null;
export const lastSaid = (steps) => saidStep(steps)?.text || '';

/** The agent's own shape, the Mind, for a turn `T` ({steps, answering, ended}) or none. `thinking`: the model is thinking
 *  between steps (the turn works and no step runs). `said`: the newest sentence while the turn works. `steps`: the
 *  turn's steps so far, as the list above the answer counts them. */
export function mindOf(T) {
  const works = !!T && !T.answering && !T.ended, steps = works ? T.steps : [];
  return { thinking: works && !steps.some((s) => !s.done), said: works ? lastSaid(steps) : '', steps: steps.length };
}
/** Has a sentence arrived since this was last asked of the turn, and is the turn at work? An arrival is counted once
 *  (`T.flashed`), also when it came while the answer was being written: taking the answer back shows nothing new. */
export function newlySaid(T) {
  const at = T ? saidStep(T.steps)?.saidAt || 0 : 0;
  if (!T || at <= (T.flashed || 0)) return false;
  T.flashed = at;
  return !T.answering && !T.ended;
}
/** Keeps the thinking clock of a turn as a frame `f` lands on step `s`: a step seen for the first time was thought
 *  about since `T.idle`; the end of a step (once per step: `T.clocked` has the ended ones) starts the next wait, and
 *  a step that ran nothing gives the wait back as it was. A stream read again from its start after a lost connection
 *  changes nothing for the steps seen before; one first seen after it (`T.gap`) has no time: its start was missed. */
export function clockStep(T, s, f, isNew, now) {
  const done = T.clocked ||= [];
  if (isNew) s.at = now;
  if (isNew && !s.inside) { s.from = T.idle; s.thought = T.gap ? 0 : Math.max(0, now - T.idle); }
  if (done.includes(s.seq) || !(f.summary || f.gone === true)) return;
  done.push(s.seq);
  T.idle = f.gone === true ? s.from ?? T.idle : now;
}
/** Whole seconds since step `s` was first seen, by the clock. The tile used to add up the time its frames were drawn
 *  for, at most .05 s each: a page drawn slowly, or not in front, showed 92 s for a render of five and a half minutes. */
export const runSecs = (s, now) => Math.max(0, Math.floor((now - (s?.at ?? now)) / 1000));
/** One progress frame onto a turn: the step it is about (null when there is none), its clock kept. */
export function landStep(T, f, now) {
  const known = T.steps.some((x) => x.seq === Number(f?.seq)), s = mergeStep(T.steps, f);
  if (s) clockStep(T, s, f, !known, now);
  return s;
}
/** Milliseconds a turn has spent thinking: before each step, before the answer, and (with `now`) the wait under way. */
export const thoughtMs = (T, now = 0) => T.steps.reduce((n, s) => n + (s.thought || 0), 0) + (T.lastThought || 0) + (now ? Math.max(0, now - T.idle) : 0);

/** Reads one SSE body. `on` = {progress, retract, unparsed, text(chunk, isPrefix), error}. Resolves true when the
 *  stream said [DONE]; false when it just ended (a connection that was lost) or the server said the request was
 *  stopped (a `ghost.stopped` frame, then [DONE]: what was read is not a whole reply). The server sends a ping every 15 s:
 *  a connection without a byte for `QUIET_MS` is dead though nobody closed it, and it throws an error with `quiet`. */
export const QUIET_MS = 45000;
export async function readStream(response, on, quietMs = QUIET_MS) {
  const reader = response.body.getReader(), dec = new TextDecoder('utf-8');
  let buf = '', done = false, failed = false, stopped = false;
  const line = (raw) => {
    const l = raw.trim(); if (!l.startsWith('data: ')) return;
    const d = l.slice(6).trim(); if (d === '[DONE]') { done = true; return; }
    let j; try { j = JSON.parse(d); } catch { return; }
    const g = j.ghost || {};
    if (typeof j.id === 'string' && j.id) on.id?.(j.id.replace(/^chatcmpl-/, ''));
    if (g.labelable === false) on.unlabelable?.();      // a system answer: no turn behind it to label
    if (g.reasoning_unparsed === true) on.unparsed();
    if (g.retract === true) return on.retract();
    if (g.stopped === true) { stopped = true; on.stopped?.(); return; }
    if (g.usage) { on.usage?.(g.usage); return; }
    if (g.progress) return on.progress(g.progress);
    const t = j.choices?.[0]?.delta?.content || j.message?.content;
    if (!t && j.error) {
      const e = j.error; failed = true;
      on.error(typeof e === 'object' ? (e.message || e.detail || JSON.stringify(e)) + (e.error_id ? ` (error id ${e.error_id})` : '') : String(e));
      return;
    }
    if (t && !failed) on.text(t, g.stream_prefix === true);   // after an error the agent repeats it as text: not a reply
  };
  // after a sleep the clock has run out before the waiting bytes are handed over: a last moment for them
  const next = async () => {
    let t; const silence = new Promise((_, no) => { t = setTimeout(() => { t = setTimeout(() => no(Object.assign(new Error('The connection went silent.'), { quiet: quietMs })), quietMs / 15); }, quietMs * 14 / 15); });
    try { return await Promise.race([reader.read(), silence]); } catch (e) { if (e.quiet) reader.cancel().catch(() => {}); throw e; } finally { clearTimeout(t); }
  };
  for (;;) {
    const r = await next(); if (r.done) break;
    if (on.over?.()) { reader.cancel().catch(() => {}); return false; }   // the page gave this request up
    buf += dec.decode(r.value, { stream: true });
    const ls = buf.split('\n'); buf = ls.pop(); ls.forEach(line);
  }
  if (buf) line(buf);
  return done && !stopped;
}

/** Every call carries the key the server put in the page; it goes to this origin only. */
export const call = (url, init = {}) => fetch(url, { ...init, headers: { ...init.headers, 'X-Ghost-Key': globalThis.GHOST_API_KEY || '', 'X-Ghost-Client': ME } });
const post = (url, body) => call(url, body === undefined ? { method: 'POST' } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
const ok = async (r) => { if (!r.ok) throw await _httpError(r); return r; };
/** The marks of a request sent as a channel member, not as the owner: the agent then recalls and keeps nothing of the
 *  owner's for it, and gives it only search and pictures. On the chat request only: the web server's own routes refuse a member. */
export const MEMBER = { 'X-Ghost-Requester': 'member', 'X-Ghost-Member': 'dash' };
export const api = {
  // `live`: for the other windows on this conversation ({n: messages before the question, cut: the question it replaces})
  chat: async (messages, session_id, effort, member, live) => ok(await call('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json', ...(member ? MEMBER : {}) }, body: JSON.stringify({ messages, session_id, live, stream: true, step_results: true, ...(effort ? { reasoning_effort: effort } : {}) }) })),
  resume: async (task) => { const c = new AbortController(), t = setTimeout(() => c.abort(), 20000); try { return await ok(await call(`/api/chat/resume/${encodeURIComponent(task)}?offset=0`, { signal: c.signal })); } finally { clearTimeout(t); } },      // the time is for the answer to begin
  state: async (task) => (await ok(await call(`/api/chat/task/${encodeURIComponent(task)}/state`, { signal: AbortSignal.timeout(15000) }))).json(),
  // 404: the web server no longer has the request, so it has finished ({finished: true})
  stop: async (task) => { const r = await post(`/api/chat/cancel/${encodeURIComponent(task)}`); return r.status === 404 ? { finished: true } : (await ok(r)).json(); },
  ack: (task) => post(`/api/chat/ack/${encodeURIComponent(task)}`).catch(() => {}),
  // the one current conversation; the answer names it ({current})
  lead: async (session_id, only_if_unset) => (await ok(await post('/api/live/current', { session_id, only_if_unset }))).json(),
  session: async (id, ms) => { const r = await call(`/api/sessions/${encodeURIComponent(id)}`, ms ? { signal: AbortSignal.timeout(ms) } : {}); return r.status === 404 ? null : (await ok(r)).json(); },
  // a message for the request that is running; the agent answers what it did with it ({path: inject|status|cancel|queue})
  inbox: async (session_id, text) => (await ok(await call('/api/turn/inbox', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id, text }), signal: AbortSignal.timeout(35000) }))).json(),
  // what a finished request accepted and never read; the agent hands it out once
  leftovers: async (session_id) => { const d = await (await ok(await call('/api/turn/inbox/leftovers', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id }), signal: AbortSignal.timeout(8000) }))).json(); if (!Array.isArray(d.messages)) throw new Error('no list'); return d.messages.filter((t) => typeof t === 'string' && t.trim()); },
  sessions: async () => (await ok(await call('/api/sessions?limit=200'))).json(),      // all the agent keeps; without a number it gives 50
  forget: async (id) => { const r = await call(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }); if (r.status !== 404) await ok(r); },
  say: async (text) => (await ok(await post('/api/tts', { text }))).arrayBuffer(),
  // `turn`: a pause in a conversation; the answer then also says whether the speaker seems to have finished ({text, ended})
  hear: async (blob, name, turn) => { const f = new FormData(); f.append('file', blob, name); if (turn) f.append('turn', '1'); return (await ok(await call('/api/stt', { method: 'POST', body: f, ...(turn ? { signal: AbortSignal.timeout(20000) } : {}) }))).json(); },
  health: async () => (await ok(await call('/api/health', { signal: AbortSignal.timeout(10000) }))).json(),
  upload: async (file, name, session_id, signal) => { const f = new FormData(); f.append('file', file, name); const d = await (await ok(await call('/api/upload?on_conflict=rename&session_id=' + encodeURIComponent(session_id), { method: 'POST', body: f, signal }))).json(); if (d.error) throw new Error(String(d.error)); return typeof d.filename === 'string' && d.filename ? d.filename : name; },
  download: async (name, session_id) => (await ok(await call('/api/download/' + encodeURIComponent(name), { headers: { 'X-Ghost-Session': session_id } }))).blob(),
  // the whole sandbox and this conversation as a zip; `missing` = files the agent could not read
  save: async (chat_history) => { const r = await ok(await post('/api/workspace/save', { chat_history })); return { blob: await r.blob(), name: /filename="?([^";]+)/.exec(r.headers.get('content-disposition') || '')?.[1] || `workspace_${new Date().toISOString().replace(/[:.]/g, '-')}.zip`, missing: Number(r.headers.get('X-Ghost-Archive-Omitted')) || 0 }; },
  load: async (file) => { const f = new FormData(); f.append('file', file); const d = await (await ok(await call('/api/workspace/load', { method: 'POST', body: f }))).json(); if (d.error) throw new Error(String(d.error)); return d; },
  label: async (request_id, signal) => (await ok(await post('/api/feedback', { request_id, signal, source: 'web' }))).json().catch(() => ({})),
  memory: async (match, replacement) => { const d = await (await ok(await post(replacement ? '/api/memory/correct' : '/api/memory/delete', replacement ? { match, replacement } : { match }))).json(); if (d.ok === false) throw new Error(String(d.error || 'It was not changed.')); },
  // each reader has its own place in the agent's notices: this one takes none from the CLI or Slack
  notices: async (who) => (await ok(await call(`/api/notifications/pending?consumer=${encodeURIComponent(who)}&limit=50`))).json(),
  noticed: async (who, watermark) => ok(await post('/api/notifications/ack', { consumer: who, watermark })),
  pushKey: async () => (await ok(await call('/api/push/vapid'))).json(),
  // `test`: one alert goes to this address at once, and the answer says whether it was taken ({sent, reason, stale})
  subscribe: async (subscription, test) => (await ok(await post('/api/push/subscribe', { subscription, ...(test ? { test: true } : {}) }))).json().catch(() => ({})),
};

/** Is this click a plain click, not the end of a text selection? `down`: where the button went down and whether text
 *  was selected then ({x, y, sel}); `selected`: is text selected now. A drag selects; a click that only drops a
 *  selection is the reader putting it away, not a wish to change the view. */
export const plainClick = (down, x, y, selected) => !selected && (!down || (!down.sel && Math.hypot(x - down.x, y - down.y) < 6));
