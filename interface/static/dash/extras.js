// The dashboard beside the conversation: files, the buttons of a message, notifications, reasoning effort.
import { api } from './live.js?v=26';
import { uploadNameFor, _b64urlToUint8 } from './shared.js?v=8';
import { $, h, icon, I, store, uuid, VIEW } from './dom.js?v=5';
import { keyNeededText, showKeyNeeded } from '../key.js?v=1.1';
import { applyEffortSelector, effortForPayload, pickEffort, effortBars } from '../effort.js?v=1.5';

const size = (n) => n < 1024 ? `${n} B` : n < 1048576 ? `${Math.round(n / 1024)} KB` : `${(n / 1048576).toFixed(1)} MB`;
const json = (k) => { try { return JSON.parse(store.get(k)); } catch { return null; } };
function hand(blob, name) { const a = h('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000); }

/** `c` = what ui.js lends: form, input, say, sysMsg, changed (redraw the buttons), busy, sid, history, adopt(messages), member (is this conversation sent as a member's). */
export function initExtras(c) {
  const { say, sysMsg } = c;
  let working = '';                                   // a workspace is being saved or loaded

  // ----- files: they wait over the composer and go up when the message is sent -----
  const chips = $('#chips'), pick = $('#pick'), zip = $('#zip'), plus = $('#plus'), menu = $('#files');
  let held = [], rising = null; const files = () => held.filter((f) => f.sid === c.sid());      // [{file, name, sid, url, stored, error}]; a file stays with the conversation it was attached in
  plus.append(icon(I.plus));
  function drawChips() {
    const now = files(); chips.hidden = !now.length;
    chips.replaceChildren(...now.map((f) => {
      const li = h('li', f.error ? 'bad' : ''), x = h('button'); x.type = 'button'; x.title = 'Remove ' + f.name; x.setAttribute('aria-label', x.title); x.append(icon(I.bad, 14)); x.disabled = !!rising;
      x.onclick = () => { held = held.filter((k) => k !== f); if (f.url) URL.revokeObjectURL(f.url); drawChips(); c.input.focus(); };
      if (f.url) { const i = h('img'); i.src = f.url; i.alt = ''; li.append(i); }
      li.append(h('b', '', f.name), h('span', '', f.error || (f.stored ? 'Uploaded' : size(f.file.size))), x); return li;
    }));
    c.changed();
  }
  function attach(list) {
    if (rising) { say('Wait until the upload is finished.'); return; }
    // an upload goes to the owner's sandbox, and a member's request cannot read it there
    if (c.member()) { say('Files cannot be sent in a member conversation. Switch to Owner to send one.', 8); return; }
    for (const file of list) {
      let name = uploadNameFor(file), n = 2; const dot = name.lastIndexOf('.'), base = dot > 0 ? name.slice(0, dot) : name, ext = dot > 0 ? name.slice(dot) : '';
      while (files().some((f) => f.name === name)) name = `${base}-${n++}${ext}`;
      held.push({ file, name, sid: c.sid(), url: file.type.startsWith('image/') ? URL.createObjectURL(file) : '', stored: '', error: '' });
    }
    drawChips(); c.input.focus();
  }
  /** Sends what waits. The stored names, or null when one failed: then everything stays for another try. */
  async function upload(sid) {
    rising = new AbortController(); const { signal } = rising, now = files(); for (const f of now) f.error = ''; drawChips();
    for (const f of now) {
      if (f.stored) continue;                         // went up in an earlier try
      say(`Uploading ${f.name}`, 600);
      try { f.stored = await api.upload(f.file, f.name, sid, signal); } catch (e) { f.error = signal.aborted ? 'Stopped' : e.message; if (signal.aborted) break; }
    }
    rising = null; const bad = now.filter((f) => f.error);
    if (bad.length) { say(signal.aborted ? 'The upload was stopped. Nothing was sent.' : `${bad.length === 1 ? bad[0].name : bad.length + ' files'} could not be uploaded. Nothing was sent.`, 8); drawChips(); return null; }
    for (const f of now) if (f.url) URL.revokeObjectURL(f.url);
    held = held.filter((f) => !now.includes(f)); say('', 0); drawChips(); return now.map((f) => f.stored);
  }
  pick.onchange = () => { attach([...pick.files]); pick.value = ''; };
  const carries = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
  let drag = 0; const mark = (v) => document.body.classList.toggle('drop', v);
  addEventListener('dragover', (e) => { if (!carries(e)) return; e.preventDefault(); if (VIEW === 'reply') { e.dataTransfer.dropEffect = 'none'; return; } mark(true); clearTimeout(drag); drag = setTimeout(mark, 250, false); });
  addEventListener('drop', (e) => { if (!carries(e)) return; e.preventDefault(); mark(false); if (VIEW !== 'reply' && !document.querySelector('dialog[open]')) attach([...e.dataTransfer.files]); });
  addEventListener('paste', (e) => { const d = e.clipboardData; if (!d?.files.length || document.querySelector('dialog[open]') || d.getData('text/plain')) return; e.preventDefault(); attach([...d.files]); });

  const open = (v) => { menu.hidden = !v; plus.setAttribute('aria-expanded', v); if (v) { for (const b of menu.children) b.disabled = (b.dataset.do === 'save' || b.dataset.do === 'load') && c.busy() || b.dataset.do === 'save' && !c.history().length; menu.querySelector('button').focus(); } };
  plus.onclick = () => open(menu.hidden);
  menu.onclick = (e) => { const what = e.target.closest('button')?.dataset.do; if (!what) return; open(false); if (what === 'attach') pick.click(); else if (what === 'get') show(get); else if (what === 'save') save(); else if (what === 'wake') c.wake(); else zip.click(); };
  menu.onkeydown = (e) => { const d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (!d) return; e.preventDefault(); const l = [...menu.children].filter((b) => !b.disabled); l[(l.indexOf(document.activeElement) + d + l.length) % l.length].focus(); };
  async function long(text, job) { working = text; say(text, 600); c.changed(); try { await job(); } finally { working = ''; c.changed(); } }
  const tell = (t) => { sysMsg(t); say(t, 8); };
  const save = () => long('Saving the workspace', async () => {
    try { const r = await api.save(c.history()); hand(r.blob, r.name); tell(r.missing ? `The workspace was saved, but ${r.missing} ${r.missing === 1 ? 'file' : 'files'} ${r.missing === 1 ? 'is' : 'are'} missing: too large, or not readable. omitted.json in the zip lists them.` : 'The workspace was saved.'); } catch (e) { tell('The workspace could not be saved: ' + e.message); }
  });
  zip.onchange = () => {
    const f = zip.files[0]; zip.value = ''; if (!f) return; if (c.busy()) { say('Wait until the current request is finished, or stop it.'); return; }
    long('Loading the workspace', async () => {
      let d; try { d = await api.load(f); } catch (e) { tell('The workspace could not be loaded: ' + e.message); return; }
      c.adopt(Array.isArray(d.chat_history) ? d.chat_history : []);      // a conversation of its own: the open one stays as it is
      const lost = Array.isArray(d.unrestored) ? d.unrestored : [], old = Array.isArray(d.not_cleared) ? d.not_cleared : [], name = (x) => x && typeof x === 'object' ? x.path ?? JSON.stringify(x) : String(x);
      tell(lost.length || old.length ? `The workspace is incomplete: ${[lost.length && `${lost.length} not written`, old.length && `${old.length} old ones still there`].filter(Boolean).join(', ')}. First: ${[...lost, ...old].map(name).slice(0, 3).join(', ')}.` : 'The workspace is loaded. The conversation joins your sessions with your next message.');
      if (typeof d.note === 'string' && d.note) tell(d.note.slice(0, 600));      // what the load skipped on purpose, or the save left out
    });
  };

  // ----- dialogs -----
  const get = $('#get'), memory = $('#memory');
  const show = (d) => { d.querySelector('[role=alert]').textContent = ''; d.showModal(); d.querySelector('input,textarea').focus(); };
  async function act(d, job) { const note = d.querySelector('[role=alert]'), b = [...d.querySelectorAll('button:not([data-close])')]; if (b[0].disabled) return; note.textContent = ''; for (const x of b) x.disabled = true; try { await job(); d.close(); } catch (e) { note.textContent = e.message; } finally { for (const x of b) x.disabled = false; } }
  for (const d of [get, memory]) { d.querySelector('[data-close]').onclick = () => d.close(); let out = false; d.onpointerdown = (e) => { const r = d.getBoundingClientRect(); out = e.target === d && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom); }; d.onclick = (e) => { if (out && e.target === d) d.close(); }; }
  get.querySelector('form').onsubmit = (e) => { e.preventDefault(); act(get, async () => { const n = e.target.elements.name.value.trim().replace(/^\/+/, ''); if (!n) throw new Error('Type the name of the file.'); hand(await api.download(n, c.sid()), n.split('/').pop()); }); };
  const M = memory.querySelector('form').elements;
  const change = (forget) => act(memory, async () => { const a = M.match.value.trim(), b = M.to.value.trim(); if (!a) throw new Error('Type the text that is wrong.'); if (!forget && !b) throw new Error('Type the correct text, or use Forget it.'); await api.memory(a, forget ? '' : b); M.match.value = M.to.value = ''; say(forget ? 'The memory was removed.' : 'The memory was corrected.'); });
  memory.querySelector('form').onsubmit = (e) => { e.preventDefault(); change(false); }; memory.querySelector('[data-forget]').onclick = () => change(true);

  // ----- the buttons of a message. A thumb labels the agent's turn; the page remembers it, because stored conversations do not name their turns -----
  const THUMBS = 'ghost_dash_thumbs', thumbs = () => { const l = json(THUMBS); return Array.isArray(l) ? l : []; };
  const keep = (t) => store.set(THUMBS, JSON.stringify([...thumbs().filter((x) => x.k !== t.k && Date.now() - x.at < 7 * 864e5), t].slice(-80)));
  const said = new Set(); let filled = '';            // what the page itself put into the dialog; typed text is never replaced
  function actions(o) {
    const r = h('div', 'acts'), add = (name, title, f) => { const b = h('button'); b.type = 'button'; b.title = title; b.setAttribute('aria-label', title); b.append(icon(I[name], 15)); b.onclick = f; r.append(b); return b; };
    if (o.copy) add('copy', 'Copy', async (e) => { const b = e.currentTarget; try { await navigator.clipboard.writeText(o.copy()); b.replaceChildren(icon(I.ok, 15)); setTimeout(() => b.replaceChildren(icon(I.copy, 15)), 1500); } catch { say('The browser did not allow copying.'); } });
    if (o.edit) add('edit', 'Edit and send again', o.edit);
    if (o.redo) add('redo', 'Answer again', o.redo);
    if (o.memory) { const b = add('memory', 'Correct a memory', () => { if (sel && !M.to.value.trim() && [filled, ''].includes(M.match.value)) M.match.value = filled = sel; show(memory); }); let sel = ''; b.onpointerdown = () => { const s = getSelection(); sel = s && !s.isCollapsed && o.memory.contains(s.anchorNode) ? s.toString().trim() : ''; }; }
    const t = o.req ? { k: o.key, id: o.req, at: Date.now(), f: '' } : o.key && thumbs().find((x) => x.k === o.key);
    if (t) {
      if (o.req) keep(t);
      const b = {}, paint = () => { for (const s in b) b[s].setAttribute('aria-pressed', t.f === s); r.classList.toggle('kept', !!t.f); };
      const press = async (s) => {
        const back = t.f === s; for (const k in b) b[k].disabled = true;
        try {
          let d; for (let n = 0; ; n++) try { d = await api.label(t.id, (back ? 'retract:' : '') + s); break; } catch (e) { if (n || !(e.status === 404 || e.status === 429 || e.status >= 500)) throw e; await new Promise((z) => setTimeout(z, 4000)); }   // the turn is written a moment after its reply
          t.f = back ? '' : s; keep(t); paint(); for (const m of [d.hint, d.mood_note]) if (typeof m === 'string' && m && !said.has(m)) { said.add(m); sysMsg(m); }
        } catch (e) { say((back ? 'The thumb was not taken back: ' : 'The thumb was not saved: ') + e.message, 8); } finally { for (const k in b) b[k].disabled = false; }
      };
      b.positive = add('positive', 'Good answer', () => press('positive')); b.negative = add('negative', 'Bad answer', () => press('negative')); paint();
    }
    return r;
  }

  // ----- notifications: what Ghost reports by itself. The list is shared by the tabs of this browser -----
  const NOTES = 'ghost_dash_notices', bell = $('#bell'), panel = $('#notices'); let mem = { list: [], known: [] }, off = false, acked = null, polling = false;
  // each browser reads for itself: two computers with one name would take each other's
  let who = store.get('ghost_dash_reader'); if (!who) { store.set('ghost_dash_reader', 'web-dash-' + uuid().slice(0, 8)); who = store.get('ghost_dash_reader') || 'web-dash'; }
  const notes = () => { const n = json(NOTES); return n && Array.isArray(n.list) && Array.isArray(n.known) ? n : mem; };
  const write = (n) => { mem = n; store.set(NOTES, JSON.stringify(n)); drawBell(); };
  const when = (t) => { const s = Date.now() / 1000 - t; return !(s >= 0) ? '' : s < 60 ? 'just now' : s < 3600 ? `${Math.floor(s / 60)} min ago` : new Date(t * 1000).toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }); };
  const secs = (ts) => typeof ts === 'number' ? ts : Date.parse(ts) / 1000;
  function pushRow() {
    const r = h('div', 'push'), p = typeof Notification === 'undefined' || !('serviceWorker' in navigator) || !('PushManager' in window) ? 'none' : Notification.permission;
    const lost = p === 'granted' && alerts.why, waits = p === 'granted' && !alerts.on && !lost;      // allowed in the browser is not yet on: the server must have this browser's address, and what it sends must arrive
    r.append(lost ? 'Alerts do not get through: ' + alerts.why.replace(/\.$/, '') + '.' : waits ? 'Checking the alerts.' : p === 'none' ? 'This browser cannot show alerts while the page is closed.' : p === 'granted' ? 'Alerts are on: this computer tells you when a reply or a notification arrives while you are away from the page.' : p === 'denied' ? 'Alerts are blocked for this site in the browser settings.' : 'Get an alert on this computer when a reply or a notification arrives while you are away from the page.');
    if (p === 'default' || lost) { const b = h('button', '', 'Turn on alerts'); b.type = 'button'; b.onclick = async () => { b.disabled = true; if (await Notification.requestPermission() === 'granted') await turnOn(true); if (alerts.why) say('Alerts do not get through: ' + alerts.why, 8); drawBell(); }; r.append(b); }
    return r;
  }
  function drawBell() {
    const n = notes(), fresh = n.list.filter((x) => x.fresh).length; bell.replaceChildren(icon(I.bell, 16)); if (fresh) bell.append(h('b', '', fresh > 99 ? '99+' : fresh));
    bell.title = fresh ? `Notifications, ${fresh} new` : 'Notifications'; bell.setAttribute('aria-label', bell.title); if (panel.hidden) return;
    const clear = h('button', 'clear', 'Clear'); clear.type = 'button'; clear.onclick = () => write({ ...notes(), list: [] });
    panel.replaceChildren(pushRow(), ...(n.list.length ? [...n.list.map((x) => { const e = h('div', 'n'); e.append(h('b', '', x.summary), h('span', '', [x.phase, when(x.ts)].filter(Boolean).join(' · '))); return e; }), clear] : [h('p', '', off ? 'Notifications are turned off on the agent.' : 'Nothing yet. What Ghost reports by itself shows here.')]));
  }
  function list(v) { if (panel.hidden === !v) return; panel.hidden = !v; bell.setAttribute('aria-expanded', v); const n = notes(); if (v && n.list.some((x) => x.fresh)) write({ ...n, list: n.list.map((x) => ({ ...x, fresh: false })) }); else drawBell(); if (v && granted()) turnOn(); }
  bell.onclick = () => list(panel.hidden);
  async function poll() {
    if (polling) return; polling = true;
    try {
      const d = await api.notices(who); off = d.enabled === false; if (off) { drawBell(); return; }
      const n = notes(), known = new Set(n.known), got = (d.baseline ? [] : d.records || []).filter((r) => r && !known.has(`${r.ts}|${r.summary}`)).map((r) => ({ ts: secs(r.ts), k: `${r.ts}|${r.summary}`, phase: String(r.phase || ''), summary: String(r.summary || ''), fresh: panel.hidden }));
      if (got.length) { write({ list: [...got.map(({ k, ...x }) => x).reverse(), ...n.list].slice(0, 50), known: [...n.known, ...got.map((x) => x.k)].slice(-200) }); if (panel.hidden) { const s = got[got.length - 1].summary; say(s.length > 140 ? s.slice(0, 139) + '…' : s, 10); } }
      if (d.watermark !== acked) { await api.noticed(who, d.watermark); acked = d.watermark; }      // after the list is kept: a crash before this serves them again
    } catch { /* the agent is away; the next round asks again */ } finally { polling = false; }
  }
  addEventListener('storage', (e) => { if (e.key === NOTES) drawBell(); });
  // what is known about the alerts of this browser. on: the server has its address and nothing says that alerts fail; why: the reason they do
  let alerts = { on: false, why: '' }, turning = null;
  /** `asked`: the owner has just turned alerts on, so one is sent to this browser as a test. Never at a page's load. */
  function turnOn(asked) { const go = async () => { try { await push(asked); alerts = { on: true, why: '' }; } catch (e) { alerts = { on: false, why: e.message || String(e) }; } drawBell(); }; return turning = (turning || Promise.resolve()).then(go); }
  async function push(asked, again) {                  // one service worker for the site
    const reg = await navigator.serviceWorker.register('/sw.js') && await navigator.serviceWorker.ready, { enabled, key, delivery } = await api.pushKey(); if (!enabled || !key) throw new Error('The server has no key for them.');
    const want = _b64urlToUint8(key); let s = await reg.pushManager.getSubscription(); const cur = s?.options?.applicationServerKey && new Uint8Array(s.options.applicationServerKey);
    if (cur && !(cur.length === want.length && cur.every((v, i) => v === want[i]))) { await s.unsubscribe().catch(() => {}); s = null; }      // made for an older server key: it would never deliver
    s ||= await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: want }); const { test, last } = await api.subscribe(s.toJSON(), asked);
    if (test?.sent === false) { if (test.stale && !again) { await s.unsubscribe().catch(() => {}); return push(true, true); } throw new Error(test.reason || 'the test alert was refused'); }
    if (!test && (last === 'refused' || last !== 'ok' && delivery === 'refused')) throw new Error('the last one was refused');      // `last` is about this browser, `delivery` about all devices; a server that says neither (an older one) is not doubted
  }
  const granted = () => typeof Notification !== 'undefined' && Notification.permission === 'granted' && 'serviceWorker' in navigator && 'PushManager' in window;
  if (granted()) turnOn();
  /* a new service worker waits until every page of the old one is closed, and this page has no "new version" line: it says it started, and the worker takes over when no other page is open */
  navigator.serviceWorker?.getRegistration().then((r) => { const tell = (w) => w?.postMessage({ type: 'DASH_START' }); tell(r?.waiting); r?.addEventListener('updatefound', () => { const w = r.installing; w?.addEventListener('statechange', () => { if (w.state === 'installed' && navigator.serviceWorker.controller) tell(w); }); }); }).catch(() => {});
  navigator.serviceWorker?.addEventListener('message', (e) => { if (e.data?.type === 'push-resubscribed') turnOn(); else if (e.data?.type === 'push-click' && e.data.tag === 'ghost-notify') poll().then(() => list(true)); });
  /** A reply arrived: this page took it, so the server sends no push. With the page out of sight, say so here. */
  async function replied() { if (!document.hidden || !granted()) return false; try { await (await navigator.serviceWorker.ready).showNotification('Ghost', { body: 'The reply is ready.', tag: 'ghost-reply', icon: '/static/icons/icon-192.png?v=2', data: { url: location.pathname + location.search } }); return true; } catch { return false; } }      // true: it was told

  // ----- reasoning effort: shown when the agent offers it, as signal bars; the list behind them has the model's own words -----
  const effort = $('#effort'), bars = () => { $('#signal').dataset.level = effortBars(effort); effort.title = 'Reasoning effort: ' + (effort.selectedOptions[0]?.textContent || ''); };
  effort.onchange = () => { pickEffort(effort); bars(); };
  // ----- the agent itself: which model answers, and whether it answers at all -----
  const state = $('#state'); let misses = 0, told = false;
  const paint = (cls, text, title) => { state.className = cls; state.replaceChildren(h('i'), h('span', '', text)); state.title = title; state.hidden = false; };
  const health = async () => {
    let d; try { d = await api.health(); } catch (e) {
      if (e.status === 401) { misses = 1; state.hidden = true; showKeyNeeded(); return; }      // the web server answers: it is this browser's key that is wrong
      // one missed answer is a busy moment; two in a row is an agent that is away
      if (++misses >= 2) { paint('off', 'Agent offline', 'The agent does not answer: ' + e.message); if (!told) { told = true; say('The agent does not answer. Messages cannot be sent until it is back.', 10); } }
      return;
    }
    { const k = document.getElementById('key-needed'); if (k?.textContent === keyNeededText()) k.remove(); }
    if (told) say('The agent is back.', 6); misses = 0; told = false;
    const m = d.model_profile || {}, name = String(m.server_model || m.name || '').replace(/\.gguf$/i, ''), work = Number(d.foreground_requests) > 0, up = Number(d.uptime_s);
    paint(work ? 'work' : 'ok', name ? (name.length > 34 ? name.slice(0, 33) + '…' : name) : 'Agent online', [name && 'Model: ' + name, work ? 'Working on a request' : 'Idle', up > 0 && 'Up ' + (up < 5400 ? Math.round(up / 60) + ' min' : up < 172800 ? Math.round(up / 3600) + ' h' : Math.round(up / 86400) + ' days')].filter(Boolean).join(' · '));
    try { applyEffortSelector(effort, d); bars(); } catch { /* it stays as it is */ }
  };

  const all = () => { poll(); health(); }; all(); drawBell();
  setInterval(() => { poll(); if (!document.hidden) health(); }, 30000); setInterval(() => { if (misses && !document.hidden) health(); }, 5000); /* an agent that is away is asked more often */ document.addEventListener('visibilitychange', () => { if (!document.hidden) all(); });
  addEventListener('pointerdown', (e) => { if (!panel.hidden && !e.target.closest?.('#alerts')) list(false); if (!menu.hidden && !e.target.closest?.('#files,#plus')) open(false); }, true);
  return { attached: () => files().length > 0, moved: drawChips, waiting: () => held.map((f) => [f.sid, f.name]), stopUpload: () => rising?.abort(), busy: () => !!working, upload, actions, replied, effort: () => effortForPayload(effort),
    escape() { if (!menu.hidden) { open(false); plus.focus(); return true; } if (!panel.hidden) { list(false); bell.focus(); return true; } return false; } };
}
