// A hands-free conversation: when someone starts to talk, when they paused, and when what they said is a message.
// No page and no browser audio here: ui.js hands in the microphone and the transcriber; tests/test_dash_converse.py runs this under node.
import { rms, encodeWav } from '../bargein.js?v=1.5';

export const TALK = {
  roomMs: 320,        // the first look at the room: long enough for a gap between two syllables, short enough for prerollMs
  startMs: 160,       // voiced this long before it is someone talking
  overMs: 260,        // the same while Ghost speaks: the loudspeakers can leak into the microphone
  minRms: .003, overRms: .006, ratio: 3, maxFloor: .03, firstFloor: .006,      // firstFloor: they may talk already while the room is measured
  echoMs: 500,        // the reply is paused when sound is heard: its own echo ends within this, a person goes on
  steadyMs: 2000,     // a sound that never dips for this long is a machine, not talk
  deadMs: 4000,       // nothing but zeros since it opened: a muted microphone, or the one in a closed laptop
  stallMs: 3000,      // no sound at all from the microphone: it is gone
  checkMs: 300,       // a pause this long: write down what was said so far
  sendMs: 700,        // silence that ends a message when it sounds finished
  waitMs: 1800,       // and when it does not
  prerollMs: 500,     // kept from before the trigger: the first word
  minVoicedMs: 190,   // less is a click or a cough
  partMs: 20000,      // text of a stretch this long is kept at the next pause, so a long talk is not written down again and again
  maxMs: 60000,       // one stretch without any pause
  idleMs: 180000,     // nobody spoke for this long: the microphone closes
};

/** The frames as 16 kHz, averaged down: what the transcriber takes, and a third of the upload. */
export function to16k(frames, rate) {
  const n = frames.reduce((s, f) => s + f.length, 0), all = new Float32Array(n); let at = 0;
  for (const f of frames) { all.set(f, at); at += f.length; }
  if (rate <= 16000) return { samples: all, rate };
  const step = rate / 16000, out = new Float32Array(Math.floor(n / step));
  for (let i = 0; i < out.length; i++) { const a = Math.floor(i * step), b = Math.max(a + 1, Math.floor((i + 1) * step)); let s = 0; for (let k = a; k < b; k++) s += all[k]; out[i] = s / (b - a); }
  return { samples: out, rate: 16000 };
}

const words = (t) => String(t || '').normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
/** Do these words stand in the reply, in its order? Whether they are its echo also takes how long the sound went on (ui.js). */
export function isEcho(heard, spoken) {
  const h = words(heard), s = words(spoken); if (h.length < 2) return h.length === 1 && s.includes(h[0]);
  const pairs = new Set(); for (let i = 1; i < s.length; i++) pairs.add(s[i - 1] + ' ' + s[i]);
  let same = 0; for (let i = 1; i < h.length; i++) if (pairs.has(h[i - 1] + ' ' + h[i])) same++;
  return same / (h.length - 1) >= .7;
}

/** on = {openMic(onFrame, onLost) -> Promise<{close()}>, hear(wav) -> Promise<{text, ended}>, speaking(), working(), deaf(),
 *        speech() -> tag, nothing(info), words(text, info), error(e, atStart, textSoFar, info), closed(why)}
 *        dead(name): the microphone gives only silence
 *  info = {tag, over, after}: what speech() gave, whether it began over a reply, how long the voice went on after that. */
export function createConversation(on, options = {}) {
  const o = { ...TALK, ...options };
  let state = 'off', mic = null, rate = 16000, session = 0, level = 0;
  let floor = null, room = 0, lowest = 1, run = 0, runOver = false, pre = [], quietFor = 0, sinceOver = 1e9, stalled = 0, dead = 0;
  let u = null;      // the message being said: {frames, ms, voiced, silence, blip, bar, low, lowFor, info, parts, checking, moved, result}
  const len = (fs) => fs.reduce((n, f) => n + f.length, 0) / rate * 1000;
  const listen = () => { u = null; pre = []; run = 0; quietFor = 0; state = 'listening'; };
  const shut = (why) => { session++; state = 'off'; u = null; pre = []; level = 0; const m = mic; mic = null; try { m?.close(); } catch { /* already gone */ } on.closed(why); };

  // the room was louder than thought: what was just heard as speech is its new level
  function nothing() { const l = u.frames.map(rms).sort((a, b) => a - b); floor = Math.min(o.maxFloor, Math.max(floor, l[Math.floor(l.length * .2)] || 0)); const i = u.info; listen(); on.nothing(i); }
  function deliver() { const text = [...u.parts, u.result?.text || ''].filter(Boolean).join(' '); if (!text) return nothing(); const i = u.info; listen(); on.words(text, i); }
  const keep = (n, text) => { if (text) u.parts.push(text); u.frames = u.frames.slice(n); u.ms = len(u.frames); u.result = null; };

  async function check(forced = false) {
    const m = u, n = m.frames.length, ms = m.ms, mine = session, a = to16k(m.frames, rate); m.checking = true; m.moved = false;
    let r; try { r = await on.hear(encodeWav([a.samples], a.rate)); } catch (e) { if (mine === session && u === m) { listen(); on.error(e, false, m.parts.join(' '), m.info); } return; }
    if (mine !== session || u !== m) return;
    m.checking = false; const text = String(r?.text || '').trim();
    if (forced) { if (!text) return m.parts.length ? deliver() : nothing(); keep(n, text); return; }
    if (m.moved) { if (ms > o.partMs) keep(n, text); return; }        // they went on talking meanwhile: the next pause asks again
    m.result = { text, ended: r?.ended === true, n, ms }; settle();
  }
  function settle() { const r = u.result; if (!r) return; if (!r.text && !u.parts.length) return nothing(); if (u.silence >= (r.ended ? o.sendMs : o.waitMs)) deliver(); }

  function frame(samples, sampleRate) {
    if (state !== 'listening' && state !== 'speech') return;
    stalled = 0; rate = sampleRate; const ms = samples.length / rate * 1000, v = rms(samples); level = v;
    if (dead >= 0) { dead = v > 1e-6 ? -1 : dead + ms; if (dead >= o.deadMs) { dead = -1; on.dead(mic?.name || ''); } }
    if (state === 'listening') {
      pre.push(samples); while (pre.length > 1 && len(pre) - pre[0].length / rate * 1000 >= o.prerollMs) pre.shift();
      if (floor === null) { room += ms; lowest = Math.min(lowest, v); if (room >= o.roomMs) floor = Math.min(o.firstFloor, lowest); return; }
      sinceOver = on.speaking() ? 0 : sinceOver + ms; const over = sinceOver < o.prerollMs, bar = Math.max(over ? o.overRms : o.minRms, floor * o.ratio);
      if (v > bar && !(over && on.deaf())) { if (!run) runOver = false; if (sinceOver < 200) runOver = true; run += ms;
        if (run >= (over ? o.overMs : o.startMs)) { u = { frames: pre, ms: len(pre), voiced: run, silence: 0, blip: 0, bar: Math.max(Math.min(bar * .5, .02), floor * 1.5), low: 1, lowFor: 0, info: { tag: null, over: runOver, after: 0 }, parts: [], checking: false, moved: false, result: null }; pre = []; run = 0; state = 'speech'; u.info.tag = on.speech(); }
      } else { run = Math.max(0, run - ms); if (v <= bar) floor = Math.min(o.maxFloor, floor + (v - floor) * Math.min(1, ms / (v > floor ? 5000 : 800))); }
      quietFor = over || on.working() ? 0 : quietFor + ms; if (state === 'listening' && quietFor >= o.idleMs) shut('idle');
      return;
    }
    u.frames.push(samples); u.ms += ms;
    u.low = Math.min(u.low, v); u.lowFor += ms; if (u.lowFor >= o.steadyMs) { if (u.low > u.bar) { u.bar = u.low * 1.5; floor = Math.min(o.maxFloor, u.low); } u.low = 1; u.lowFor = 0; }
    if (v > u.bar) { u.blip += ms; u.voiced += ms; u.info.after += ms; } else { u.blip = 0; u.silence += ms; }
    if (u.blip >= 60) { u.silence = 0; u.moved = true; if (u.result) { if (u.result.ms > o.partMs) keep(u.result.n, u.result.text); u.result = null; } }
    if (u.checking) return;
    if (u.result) return settle();
    if (u.silence >= o.checkMs) { if (u.voiced < o.minVoicedMs && !u.parts.length) return nothing(); check(); }
    else if (u.ms >= o.maxMs) check(true);
  }

  async function end(why, keepWords) {
    if (state === 'off') return; const m = state === 'speech' && keepWords && (u.voiced >= o.minVoicedMs || u.parts.length) ? u : null, r = rate; shut(why); if (!m) return;
    const a = to16k(m.frames, r);
    try { const last = m.result?.text ?? String((await on.hear(encodeWav([a.samples], a.rate)))?.text || '').trim(), text = [...m.parts, last].filter(Boolean).join(' '); if (text) on.words(text, m.info); else on.nothing(m.info); }
    catch (e) { on.error(e, false, m.parts.join(' '), m.info); }
  }

  return {
    on: () => state !== 'off', live: () => state === 'listening' || state === 'speech', capturing: () => state === 'speech', level: () => level, name: () => mic?.name || '',
    async open() {
      if (state !== 'off') return; state = 'opening'; floor = null; room = stalled = dead = 0; lowest = 1; sinceOver = 1e9; const mine = ++session; let m;
      try { m = await on.openMic(frame, () => { if (mine === session) end('lost', true); }); } catch (e) { if (mine === session) { state = 'off'; on.error(e, true); on.closed('error'); } return; }
      if (mine !== session) { try { m.close(); } catch { /* already gone */ } return; }
      mic = m; listen();
    },
    /** The owner ends it. With `keepWords`, what was said up to now still becomes a message; without, it is thrown away. */
    close: (keepWords = false) => end('owner', keepWords),
    /** Called with the page's clock: only it notices that no sound comes any more. A step is capped, so a page that was held up does not blame the microphone. */
    tick(seconds) { if (state !== 'listening' && state !== 'speech') return; stalled += Math.min(1, seconds) * 1000; if (stalled >= o.stallMs) end('lost', true); },
  };
}
