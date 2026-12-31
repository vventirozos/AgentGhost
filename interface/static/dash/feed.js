// The live feed: what the other windows on this conversation do (interface/live_feed.py). A window without it works as one alone.
/** This page load's name. In memory only: a duplicated tab copies the tab's storage, and would then take the other tab for itself. */
export const ME = globalThis.crypto?.randomUUID?.() || Array.from({ length: 4 }, () => Math.random().toString(36).slice(2, 10)).join('-');
export const PING_MS = 25000, PONG_MS = 10000;

/** Opens the feed and keeps it open. `on(event)` gets every event (`hello` first, again after each reconnect); `on(null)`: the line is lost. */
export function openFeed(on, key = () => globalThis.GHOST_API_KEY || '', make = (u) => new WebSocket(u)) {
  let ws = null, wait = 1000, retry = 0, ping = 0, late = 0;
  const shut = () => { clearInterval(ping); clearTimeout(late); const w = ws; ws = null; if (w) { w.onopen = w.onmessage = w.onclose = null; try { w.close(); } catch { /* closed already */ } } };
  const lost = (code) => { if (!ws) return; shut(); on(null); clearTimeout(retry); retry = setTimeout(open, code === 4401 ? 60000 : wait * (.7 + Math.random() * .6)); wait = Math.min(15000, wait * 2); };
  const ask = () => { if (!ws || ws.readyState !== 1) return; clearTimeout(late); late = setTimeout(lost, PONG_MS); ws.send('{"t":"ping"}'); };
  function open() {
    clearTimeout(retry); if (ws) return; if (!key()) { on(null); return; }
    const w = ws = make(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/live`);
    w.onopen = () => { w.send(JSON.stringify({ key: key(), client: ME })); ping = setInterval(ask, PING_MS); };
    w.onmessage = (e) => { clearTimeout(late); let d; try { d = JSON.parse(e.data); } catch { return; } if (d?.t === 'hello') wait = 1000; if (d && d.t !== 'pong') on(d); };
    w.onclose = (e) => lost(e?.code);
  }
  // back from sleep or from another network: the line may be dead though nobody closed it
  const awake = () => { if (document.hidden) return; if (ws) ask(); else { wait = 1000; open(); } };
  document.addEventListener('visibilitychange', awake); addEventListener('online', awake);
  open();
  /** Asks what runs now: the answer comes as {t: 'running'}. */
  return { look: () => { if (ws?.readyState === 1) ws.send('{"t":"look"}'); } };
}

const text = (m) => (typeof m?.content === 'string' ? m.content : Array.isArray(m?.content) ? m.content.map((p) => p?.text || '').join('\n') : '').trim();
/** Has the agent's copy of a conversation more than this window? Then the window shows the copy. Not when the copy is behind it
 *  (a reply is stored a moment after its stream ended), nor when this window left out an answer that was replaced (the copy keeps it).
 *  `missed`: a request in between is known to be missing here, so anything more counts, once the copy has the last question too. */
export function copyIsAhead(copy, here, missed) {
  if (!here.length) return copy.length > 0;
  const lastAsked = (l) => l.findLastIndex((m) => m.role === 'user'), i = lastAsked(here); if (i < 0) return copy.length > here.length;
  const t = text(here[i]), same = (l) => l.filter((m) => m.role === 'user' && text(m) === t).length;
  const k = copy.findLastIndex((m) => m.role === 'user' && text(m) === t);
  if (missed) return k >= 0 && copy.length > here.length;
  return k >= 0 && same(copy) >= same(here) && copy.length - k > here.length - i;
}
/** Is the last question of this window in the copy yet? */
export const copyHasLast = (copy, here) => { const m = here.findLast((x) => x.role === 'user'); return !m || copy.some((x) => x.role === 'user' && text(x) === text(m)); };
/** The `nth` question with this text, or undefined. And which one a question is: what an edit tells the other windows to take away. */
export const nthAsked = (l, cut) => l.filter((m) => m.role === 'user' && text(m) === cut.text)[cut.nth];
export const whichAsked = (l, m) => ({ text: text(m), nth: l.slice(0, l.indexOf(m)).filter((x) => x.role === 'user' && text(x) === text(m)).length });
