// A hands-free conversation: when someone starts to talk, when they paused, and when what they said is a message.
// No page and no browser audio here: ui.js hands in the microphone and the transcriber; tests/test_dash_converse.py runs this under node.
import { rms, encodeWav, isStopWord, isWordless, createKept, tooLate } from '../bargein.js?v=1.6';

export const TALK = {
  roomMs: 320,        // the first look at the room: long enough for a gap between two syllables, short enough for prerollMs
  startMs: 160,       // voiced this long before it is someone talking
  overMs: 260,        // the same while Ghost speaks: the loudspeakers can leak into the microphone
  duckMs: 130,        // and while it waits for the phrase: "stop" is a short word, and being wrong only lowers the reply's voice for a moment
  apartMs: 2000,      // the reply was read this long and the microphone heard nothing of it: headphones, or good echo cancellation
  jump: 2.5,          // then a sound this much louder than what it did hear is a person
  stayMs: 350,        // after this long the lowered voice is lower in the microphone too, also with wireless loudspeakers
  duckPreMs: 350,     // of what was heard before that: mostly the reply itself
  ownMs: 40000,       // the reply's level is half forgotten after this long: somebody turned the sound down
  ownRatio: 1.3,      // so much louder than the reply's own sound in the microphone, once that is known
  minRms: .003, overRms: .006, ratio: 3, maxFloor: .03, firstFloor: .006,      // firstFloor: they may talk already while the room is measured
  echoMs: 500,        // the reply is paused when sound is heard: its own echo ends within this, a person goes on
  steadyMs: 2000,     // a sound that never dips for this long is a machine, not talk
  deadMs: 4000,       // nothing but zeros since it opened: a muted microphone, or the one in a closed laptop
  sleptMs: 10000,     // so long without a frame, by the clock on the wall: the computer slept, and what comes now is something else
  stallMs: 3000,      // no sound at all from the microphone: it is gone
  checkMs: 300,       // a pause this long: write down what was said so far
  sendMs: 700,        // silence that ends a message when it sounds finished
  waitMs: 1800,       // and when it does not
  prerollMs: 500,     // kept from before the trigger: the first word
  minVoicedMs: 190,   // less is a click or a cough
  partMs: 20000,      // text of a stretch this long is kept at the next pause, so a long talk is not written down again and again
  maxMs: 60000,       // one stretch without any pause
  idleMs: 180000,     // nobody spoke for this long: the microphone closes
  napMs: 45000,       // or, where it waits for "Hey Ghost", goes back to waiting
  onceMs: 10000,      // the phrase alone was said: so long it waits for the one request that goes with it
  earlyMs: 1000,      // someone who began at most about this long before the reply window opened is answering already
  skipMs: 3000,       // talk or music that never pauses: after this long it is the room, and a louder voice is heard over it
  keepMs: 10000,      // and stays the room's level this long, unless it is quiet for longer than music pauses (gapMs)
  gapMs: 400,
  loudFloor: .1,      // how loud a room that never pauses may be; it is forgotten at the first real quiet
  tries: 3,           // so often one stretch is asked about while its speaker is silent, before it is put aside
  againMs: 500,       // the pause before the second time, twice that before the third
  lateMs: 3000,       // silent for this long and it failed: put aside at once, the transcriber hangs
  headMs: 2200,       // while it waits: only this much of what is said is looked at, for the phrase at its start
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

// A transcriber hears "ghost" as "goes" now and then. "Hey goes" is no English; "okay, goes" could be. No "guys": people say that.
const WAKE = /^[^\p{L}\p{N}]*(?:(?:hey|hay)[^\p{L}\p{N}]+(?:ghosts?|goast|gose?|goes)|(?:hi|hello|ok|okay)[^\p{L}\p{N}]+(?:ghost|goast)|ghost(?=\s*(?:[,.!?:;]|$)))(?:['’]s)?(?![\p{L}\p{N}])[\s,.!?:;…–-]*/iu;
/** What was said after "Hey Ghost" at the start ('' when nothing), or null when it does not start with that. */
export function afterWake(text) { let r = null, t = String(text || ''); for (let m; (m = t.match(WAKE));) r = t = t.slice(m[0].length); return r && r.charAt(0).toUpperCase() + r.slice(1); }

// Said to end the reading, not to ask for anything. Only when it is all that was said: "stop the server" is a request.
const STOP = /^(?:(?:(?:no|hey|ok|okay|oh|please|just) )*(?:stop ?)+(?:(?:it|that|talking|reading|speaking|now))?(?: ?please)?|(?:please )?(?:be )?quiet(?: please)?|silence|hush|shut up|(?:ok(?:ay)? )?(?:that s |that is )?enough)$/;
const THANKS = /^(?:(?:ok(?:ay)?|alright|all right|great|perfect|cool|good|nice|fine|got it|no) )*(?:(?:thanks|thank you)(?: (?:a lot|very much|so much))?|got it|that s all|that is all|that will do|that ll do)(?: (?:thanks|thank you))?$/;
/** 'stop', 'thanks' or ''. A name at either end does not matter. */
export function endWord(text) { const t = words(text).join(' ').replace(/^ghost | ghost$/g, ''); return STOP.test(t) ? 'stop' : THANKS.test(t) ? 'thanks' : ''; }

const plainWords = (t) => words(t).join(' ');
/** Is this a word that ends the reading of `reply`? The start may be the reply's own sound; what the reply says itself is not somebody's word. */
export function endsReading(text, reply) {
  const stop = (t) => /^(?:stop|cancel|abort)$/.test(plainWords(t));
  const own = (t) => !stop(t) && isEcho(t, reply) || String(reply).split(/[.!?…:;\n]+/).some((s) => plainWords(s) === plainWords(t)), is = (t) => stop(t) || !!endWord(t);
  if (is(text)) return !own(text);
  const parts = String(text).match(/[^.!?…,]+[.!?…,]*/g) || [];
  for (let i = 1; i < parts.length; i++) { const tail = parts.slice(i).join(''); if (is(tail)) return !own(tail) && isEcho(parts.slice(0, i).join(' '), reply); }
  return false;
}
// What the transcriber writes for a cough, a cleared throat or a laugh, over a reading (`isWordless` is the shorter list: what is never sent). "Yeah" is the usual one, and somebody who does say it is listening, not interrupting. The 2B model also writes "Cough."
const SOUNDS = new Set(['mm', 'mmm', 'hm', 'hmm', 'mhm', 'uh', 'um', 'ah', 'eh', 'oh', 'er', 'ha', 'haha', 'huh', 'hah', 'ugh', 'yeah', 'cough']);
// It also writes them in Japanese or Chinese ("はい。", "ハハハ!"): over a reply that is not written in such letters that is a noise too.
const EAST = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}ー]/gu, eastern = (t) => (t.match(EAST) || []).length > (t.match(/\p{L}/gu) || []).length / 4;      // a name in a reply does not make it one
const spokenWords = (text, reply) => words(text).filter((x) => !SOUNDS.has(x) && (!eastern(x) || eastern(reply)));
// how much of `text` must be changed to make it a piece of `reply`, 0 to 1 (Sellers): "nothing means you're attacking" is "nothing needs your attention"
function unlike(text, reply) {
  const a = words(text).join(''), b = words(reply).join(''); let row = new Array(b.length + 1).fill(0);
  for (let i = 1; i <= a.length; i++) { const next = [i]; for (let j = 1; j <= b.length; j++) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); row = next; }
  return a ? Math.min(...row) / a.length : 0;
}
/** A short "stop" comes back as "So.", "Top.", "Stuff." from a headset's microphone. Only for sound that cannot be the reply itself. */
export function likeStop(text) { const w = words(text); return w.length === 1 && w[0].length > 1 && w[0].length < 6 && !['stay', 'step', 'sorry', 'start', 'also', 'just', 'last', 'skip', 'slow', 'show', 'soon', 'some'].includes(w[0]) && unlike('stop', w[0]) <= .5 && Math.abs(w[0].length - 4) < 3; }
/** Did somebody talk over `reply`? `stayed`: the voice went on after the reply's was lowered. Without that it must not even resemble the reply. Half of the words from the reply is the reply itself, written down with a mistake; a cough comes back as "Mm.". */
export function talkedOver(text, reply, stayed = true, apart = false) {
  if (apart && words(text).join('').length > 4 && unlike(text, reply) === 0) return false;      // word for word the reply after all
  if (apart) return spokenWords(text, reply).length > 0;      // it cannot be the reply: whatever word was heard, or misheard, is a person's
  if (unlike(text, reply) < (stayed ? .35 : .5)) return false;
  if (!stayed && /\d/.test(reply)) return false;      // "23 degrees" is heard as "twenty three degrees"
  const own = new Set(words(reply)), w = words(text).filter((x) => x === 'yeah' || x === 'cough' || !SOUNDS.has(x));      // these two may be the reply's own: they count there
  return spokenWords(text, reply).some((x) => x.length > 1) && w.filter((x) => own.has(x)).length < w.length / 2;
}
// over a reply the phrase may stand behind a piece of it
const wakeOver = (t) => { const i = [...t.matchAll(/(?<![\p{L}\p{N}])(?:hey|hay|hi|hello|ok|okay)[^\p{L}\p{N}]+(?:ghosts?|goast|gose?|goes)(?![\p{L}\p{N}])/giu)].at(-1)?.index; return i === undefined ? null : afterWake(t.slice(i)); };

/** on = {openMic(onFrame, onLost) -> Promise<{close()}>, hear(wav) -> Promise<{text, ended}>, speaking(), working(), deaf(),
 *        speech() -> tag, nothing(info), words(text, info), error(e, atStart, textSoFar, info), closed(why)}
 *        dead(name): the microphone gives only silence
 *        standby(): is there a wake phrase to go back to? ignore(): not now; woke(bare), tag(): what speech() gives, without pausing anything}. Asleep, nothing is reported but woke, dead, closed
 *        window(): ms to listen without the phrase, asked while it waits for it; opened(talking): that began, and someone talks already. words() gives false when it was no message
 *        quiet(text, stayed, apart): what was said over a reply without the phrase, or the start of it
 *        sounding(): does the reply make a sound at this moment? A gap between two sentences says nothing about headphones
 *        kept(e, first): what was said could not be written down. Its sound is kept and asked about again (createKept); words() comes later. first: of this outage
 *        tray(text, info): written down too late to be sent by itself. words(): info.at is when it was said, info.late that it waited, info.past that this talk began after it
 *        unheard(e): three times in a row something was said while it waits for the phrase and could not be written down. Once per outage
 *        mine(text): are these words of the reply being read?
 *        duck(on): lower the reply's voice while somebody may be talking over it
 *  info = {tag, over, after, once}: what speech() gave, whether it began over a reply, how long the voice went on after that. */
export function createConversation(on, options = {}) {
  const o = { ...TALK, ...options };
  // once: awake for one message only, and for how long it waits for that
  let state = 'off', asleep = false, once = 0, mic = null, rate = 16000, session = 0, level = 0;
  let floor = null, room = 0, lowest = 1, run = 0, runOver = false, pre = [], quietFor = 0, sinceOver = 1e9, stalled = 0, dead = 0, hold = 0, gap = 0, before = 0, own = 0, empty = 0, apartFor = 0, near = 0, burst = 0, ducked = false, endless = 0;      // own: how loud the reply is in the microphone
  const duck = (v) => { if (v !== ducked) { ducked = v; on.duck?.(v); } };      // endless: how often in a row one stretch had to be made the room's level
  let u = null;      // the message being said: {frames, ms, voiced, silence, blip, bar, low, lowFor, info, parts, checking, moved, result, tries, wait, at, gone}: at, when its last sound was heard; gone: given up, the rest of it is waited for
  let unheard = 0, heard = 0, since = 0;      // since: when this talk began; heard: when the last frame came
  /** What was said and is not sent yet. It outlives the microphone. */
  const K = createKept({
    send(text, k) { const i = { ...k.info, at: k.at, late: k.late, past: k.at < since }; if (k.send) return k.send(text, i); if (!text || isWordless(text)) { on.nothing({ ...i, over: false }); return false; } return on.words(text, i); },
    ...(on.tray && { tray: (text, k) => { if (!isWordless(text) && !isStopWord(text) && !endWord(text)) on.tray(text, k.info); } }),
    kept: (k, e, first) => on.kept?.(e, first), gone: (k, e) => { on.error(e, false, k.m ? said(k.m, '') : '', k.info); },
    stops: (t) => isStopWord(t) || endWord(t) === 'stop', hold: () => state === 'speech' && !asleep });
  /** Every question to the transcriber. */
  async function ask(frames, r) { const a = to16k(frames, r), got = await on.hear(encodeWav([a.samples], a.rate)); K.works(); unheard = 0; return got; }
  const place = (i) => `${i.tag?.room ?? ''}/${i.tag?.box ? 'box' : ''}`;      // one conversation, and for one place: only there it matters what was said first
  /** A stretch of talk whose text is not known: it is asked about, now or, when that just failed, later. */
  const keepSound = (m, r, info, e) => K.add({ at: m.at, info, place: place(info), m, hear: async () => said(m, String((await ask(m.frames, r))?.text || '').trim()) }, e);
  /** The one way to on.words. */
  const out = (text, info, at) => K.add({ at, info, place: place(info), text });
  const len = (fs) => fs.reduce((n, f) => n + f.length, 0) / rate * 1000;
  const listen = () => { duck(false); u = null; pre = []; run = 0; quietFor = 0; state = 'listening'; };
  const shut = (why) => { duck(false); session++; state = 'off'; u = null; pre = []; level = 0; const m = mic, awake = !asleep; mic = null; try { m?.close(); } catch { /* already gone */ } on.closed(why, awake); };

  const spent = () => quietFor + u.ms;
  // the room was louder than thought: what was just heard as speech is its new level
  function nothing() { const l = u.frames.map(rms).sort((a, b) => a - b); floor = Math.min(o.maxFloor, Math.max(floor, l[Math.floor(l.length * .2)] || 0)); const i = u.info, q = spent(); listen(); if (once) quietFor = q; on.nothing(i); }
  const said = (m, last) => { const t = [...m.parts, last].filter(Boolean).join(' '); return m.woke || on.standby?.() ? afterWake(t) ?? (m.behind ? wakeOver(t) : null) ?? t : t; };
  function deliver() { const text = said(u, u.result?.text || ''); const i = u.info, at = u.at; if (!text && (u.result?.text || u.parts.length)) { listen(); on.woke(true); on.nothing({ ...i, over: false }); return; } if (!text) return nothing(); const q = spent(); listen(); if (isWordless(text)) { if (once) quietFor = q; on.nothing({ ...i, over: false }); return; } const none = out(text, { ...i, once: once > 0 }, at) === false; if (once) { if (none) quietFor = q; else had(); } }      // one message: what is said after it is not for Ghost
  const had = () => { if (on.standby?.()) nap('sent'); else shut('sent'); };
  const keep = (n, text) => { if (text) u.parts.push(text); u.frames = u.frames.slice(n); u.ms = len(u.frames); u.result = null; };

  // asleep: does it start with the phrase? What does not is dropped here, and the rest of it is not even kept
  const cut = (m, n) => { m.frames = m.frames.slice(n); m.ms = len(m.frames); m.voiced = len(m.frames.filter((f) => rms(f) > m.bar)); };
  async function checkWake() {
    const m = u, n = m.frames.length, atPause = m.silence >= o.checkMs, mine = session; m.checking = true; m.moved = false; let r = null, failed = null;
    try { r = await ask(m.frames, rate); } catch (e) { failed = e; }
    if (mine !== session || u !== m || m.gone) return;
    m.checking = false;
    if (failed && asleep) { duck(false);      // it may have been the phrase: the same sound is asked about again, with whatever was said since
      if (retry(m)) return; if (++unheard === 3) on.unheard?.(failed); }
    const text = String(r?.text || '').trim(), rest = afterWake(text) ?? (m.info.over && wakeOver(String(m.info.tag?.aloud || '')) === null ? wakeOver(text) : null), paused = !m.moved && m.silence >= o.checkMs;
    if (rest === null) {
      if (!failed) { empty = text ? 0 : empty + 1; if (m.loud && !m.apart) apartFor = 0; if (asleep && m.loud) { if (on.mine?.(text)) own = Math.max(own, m.loud); else if (empty > 1) own = Math.max(own, Math.min(m.loud, o.maxFloor)); } }      // music is learned too, but no louder than a person: coughs must not make it deaf
      if (!asleep) { cut(m, m.from ?? n); m.from = undefined; if (m.voiced < o.minVoicedMs && m.silence >= o.checkMs) return listen(); m.info.tag = on.speech(); return; }      // a click woke it meanwhile: only what was said after the click is for Ghost
      const ended = !failed && m.info.over && on.quiet?.(text, m.stayed >= 100, m.apart) === true; if (!failed && !ended && spokenWords(text, String(m.info.tag?.aloud || '')).length) apartFor = 0;
      if (paused) return listen();
      if (atPause && !ended) cut(m, n);      // a cough, and then something new: that is looked at by itself
      else { duck(false); m.skip = 1; m.frames = []; m.levels = []; }
      return;
    }
    once = asleep ? o.onceMs : 0; if (asleep) since = m.at; asleep = false; m.woke = true; m.behind = m.info.over; m.from = undefined; m.info.over = false; { const g = on.speech(); m.info.tag ??= g; } on.woke(!rest && paused);
    if (!paused) return;                                      // they go on: from here it is a message like any other
    if (!rest) { const i = m.info; listen(); pre = m.frames.slice(-Math.ceil(200 / (1000 * m.frames[0].length / rate))); on.nothing(i); return; }      // the next word may have begun in these last frames
    m.result = { text, ended: r?.ended === true, n: m.frames.length, ms: m.ms }; settle();
  }
  /** It failed. True: the same sound is asked about once more, after a moment. */
  function retry(m) { m.tries = (m.tries || 0) + 1; if (m.tries >= o.tries || m.silence >= o.lateMs) return false; m.wait = o.againMs * m.tries; return true; }
  /** Talk without a pause is cut where it is quietest near its end, not inside a word. */
  function calm(fs) { let n = fs.length, low = Infinity; const from = Math.max(1, fs.length - Math.ceil(1500 / (len(fs) / fs.length))); for (let i = from; i < fs.length; i++) { const v = rms(fs[i]); if (v <= low) { low = v; n = i + 1; } } return n; }
  async function check(forced = false) {
    const m = u, n = forced ? calm(m.frames) : m.frames.length, ms = m.ms, mine = session; m.checking = true; m.moved = false;
    let r; try { r = await ask(m.frames.slice(0, n), rate); } catch (e) {
      if (mine !== session || u !== m || m.gone) return; m.checking = false; duck(false);
      if (m.moved || m.silence < o.checkMs) { m.wait = forced ? 2000 : 0; return; }      // they talk on: the next pause asks about all of it
      if (retry(m)) return;
      const i = { ...m.info, once: once > 0 }; listen(); keepSound(m, rate, i, e); if (once) had(); return; }      // it was the one message: what is said now is not for Ghost
    if (mine !== session || u !== m || m.gone) return;
    m.checking = false; m.tries = 0; const text = String(r?.text || '').trim();
    if (forced) { if (!text) return m.parts.length ? deliver() : nothing(); keep(n, text); return; }
    if (m.moved) { if (ms > o.partMs) keep(n, text); return; }        // they went on talking meanwhile: the next pause asks again
    m.result = { text, ended: r?.ended === true, n, ms }; settle();
  }
  function settle() { const r = u.result; if (!r) return; if (!r.text && !u.parts.length) return nothing(); if (u.silence >= (r.ended ? o.sendMs : o.waitMs)) deliver(); }

  function frame(samples, sampleRate) {
    if (state !== 'listening' && state !== 'speech') return;
    // the computer slept in the middle of it: a sound after that does not make the sentence any younger
    const slept = Date.now() - heard > o.sleptMs; heard = Date.now();
    if (u && (slept || tooLate(u.at))) { const m = u; listen(); if (!asleep && !m.gone) { if (m.voiced >= o.minVoicedMs || m.parts.length) keepSound(m, rate, { ...m.info, once: once > 0 }); else on.nothing({ ...m.info, over: false }); } }
    stalled = 0; rate = sampleRate; const ms = samples.length / rate * 1000, v = rms(samples); level = v;
    if (dead >= 0) { dead = v > 1e-6 ? -1 : dead + ms; if (dead >= o.deadMs) { dead = -1; on.dead(mic?.name || ''); } }
    if (asleep && on.ignore?.()) { if (state === 'speech') listen(); pre = []; run = 0; return; }
    if (asleep) { const w = on.window?.(); if (w > 0) invite(w); }
    hold -= ms; gap = v < floor * .4 ? gap + ms : 0; if (gap >= o.gapMs && endless) { hold = endless = 0; floor = Math.min(floor, before); }
    if (state === 'listening') {
      pre.push(samples); while (pre.length > 1 && len(pre) - pre[0].length / rate * 1000 >= o.prerollMs) pre.shift();
      if (floor === null) { room += ms; lowest = Math.min(lowest, v); if (room >= o.roomMs) floor = Math.min(o.firstFloor, lowest); return; }
      sinceOver = on.speaking() ? 0 : sinceOver + ms; const over = sinceOver < o.prerollMs, low = asleep && over; if (low) own *= .5 ** (ms / o.ownMs);      /* near: the loudest that did not count as a sound while the reply is read */ const bar = Math.max(over ? o.overRms : o.minRms, floor * o.ratio, low ? own * o.ownRatio : 0);
      if (v > bar && !(over && on.deaf())) { if (!run) runOver = false; if (sinceOver < 200) runOver = true; run += ms; if (low) burst = Math.max(burst, v);
        if (run >= (low ? o.duckMs : over ? o.overMs : o.startMs)) { const apart = low && apartFor >= o.apartMs && Math.max(...pre.map(rms)) > o.jump * near;      // with headphones the reply does not cover the person: lowering it at every breath only makes it sound broken
          if (low) { if (empty < 2 && !apart) duck(true);      /* twice nothing but noise: music. The next words bring it back */ while (pre.length > 1 && len(pre) - pre[0].length / rate * 1000 >= o.duckPreMs) pre.shift(); } u = { at: Date.now(), apart, stayed: 0, since: 0, loud: low ? Math.max(...pre.map(rms)) : 0, frames: pre, ms: len(pre), voiced: run, silence: 0, blip: 0, bar: Math.max(Math.min(bar * .5, .02), floor * 1.5), low: 1, lowFor: 0, info: { tag: null, over: runOver, after: 0 }, parts: [], checking: false, moved: false, result: null }; pre = []; run = burst = 0; state = 'speech'; u.info.tag = asleep ? on.tag?.() ?? null : on.speech(); }
      } else { if (low && on.sounding?.()) { apartFor += ms; near = Math.max(v, burst, near * .5 ** (ms / 3000)); } burst = 0; run = Math.max(0, run - ms); if (v <= bar && !(hold > 0 && v < floor) && !(low && v > floor)) floor = Math.min(hold > 0 ? o.loudFloor : o.maxFloor, floor + (v - floor) * Math.min(1, ms / (v > floor ? 5000 : 800))); }
      if (once && state === 'listening' && on.speaking() && on.standby?.()) return nap('reading');      // the time to answer counts from the end of the reading: window() opens it again then
      quietFor = !once && (over || on.working()) ? 0 : quietFor + ms; if (state === 'listening' && !asleep && quietFor >= (once || (on.standby?.() ? o.napMs : o.idleMs))) { if (on.standby?.()) nap('idle'); else shut(once ? 'sent' : 'idle'); }
      return;
    }
    if (!u.skip) u.frames.push(samples); u.ms += ms; u.since += ms;
    u.low = Math.min(u.low, v); u.lowFor += ms; if (u.lowFor >= o.steadyMs) { if (u.low > u.bar) { u.bar = u.low * 1.5; floor = Math.min(o.maxFloor, u.low); } u.low = 1; u.lowFor = 0; }
    if (v > u.bar) { u.blip += ms; u.voiced += ms; if (u.since > o.stayMs && v > u.loud * .3) u.stayed += ms; u.info.after += ms; if (u.blip === ms) u.was = u.at; u.at = Date.now(); } else { u.blip = 0; u.silence += ms; }
    if (u.gone) { u.frames = []; if (u.blip >= 60) u.silence = 0; if (u.silence >= o.checkMs) listen(); return; }
    // without the failure it would have been sent in this pause: what is said now is the next message
    if (u.blip >= 60 && u.tries && !asleep && !u.skip && u.silence >= o.waitMs) {
      const m = u, i = { ...m.info, once: once > 0 }; let n = m.frames.length; while (n > 0 && len(m.frames.slice(n)) < o.prerollMs) n--;
      const next = m.frames.slice(n); m.frames = m.frames.slice(0, n); m.at = m.was; listen(); pre = next; run = m.blip; keepSound(m, rate, i); if (once) had(); return;
    }
    if (u.blip >= 60) { u.silence = 0; u.moved = true; if (u.result) { if (u.result.ms > o.partMs) keep(u.result.n, u.result.text); u.result = null; } }
    if (u.skip) { u.levels.push(v); u.skip += ms; if (u.silence >= o.checkMs) listen(); else if (u.skip >= o.skipMs) { const l = u.levels.sort((a, b) => a - b); if (u.info.over && on.speaking()) return listen(); if (!endless) before = floor; floor = Math.min(o.loudFloor, Math.max(floor, l[l.length >> 1])); hold = o.keepMs * 2 ** Math.min(3, endless++); listen(); } return; }
    if (u.checking) { if (u.silence >= 1000) duck(false);      /* the transcriber hangs */ return; }
    if (u.wait > 0) u.wait -= ms;
    if (asleep) { if (u.silence >= o.checkMs && !u.apart && u.voiced < o.minVoicedMs) listen();      /* where it can only be a person even a very short sound is looked at */ else if (!(u.wait > 0) && (u.silence >= o.checkMs || u.ms >= o.headMs)) checkWake(); return; }
    if (u.result) return settle();
    if (u.silence >= o.checkMs) { if (u.voiced < o.minVoicedMs && !u.parts.length) return nothing(); if (!(u.wait > 0)) check(); }
    else if (u.ms >= o.maxMs && !(u.wait > 0)) check(true);
  }

  // back to waiting for the phrase, with the microphone open
  function nap(why) { const timed = once > 0; asleep = true; once = 0; listen(); on.closed(why, true, timed); }
  // Ghost finished its reply: for a while the next message needs no phrase. Someone who just began is heard from the first word; of longer talk the end is waited for
  function invite(ms) {
    if (state === 'speech' && on.loud?.()) listen();      // through loudspeakers what was heard until now can be the reply's own end: only what follows is somebody's
    const early = state === 'speech'; if (early && (u.checking || u.skip || u.ms - o.prerollMs > o.earlyMs)) return;
    asleep = false; once = ms; quietFor = 0; since = early ? u.at : Date.now();
    if (early) { u.info.after = 0; const g = on.speech(); u.info.tag ??= g; }      // the reply is over: its echo ends within echoMs from here
    on.opened(early);
  }
  async function end(why, keepWords) {
    if (state === 'off') return; if (u?.from !== undefined) cut(u, u.from); const m = state === 'speech' && keepWords && !asleep && !u.gone && (u.voiced >= o.minVoicedMs || u.parts.length) ? u : null, r = rate; if (why === 'owner' && on.standby?.() && mic) nap(why); else shut(why); if (!m) return;
    if (!m.result) return keepSound(m, r, m.info);
    const text = said(m, m.result.text); if (text && !isWordless(text)) out(text, m.info, m.at); else on.nothing(m.info);
  }

  return {
    on: () => state !== 'off' && !asleep, asleep: () => asleep && (state === 'listening' || state === 'speech'), live: () => !asleep && (state === 'listening' || state === 'speech'), capturing: () => !asleep && state === 'speech', level: () => level,
    /** How much of the window is left, 1 to 0; null when there is none. */
    left: () => once && !asleep && state === 'listening' ? Math.max(0, 1 - quietFor / once) : null, name: () => mic?.name || '',
    /** `sleep`: open it to wait for the phrase. A click on a sleeping one wakes it. */
    async open(sleep = false) {
      if (state !== 'off') { if (asleep && !sleep) { asleep = false; once = 0; since = Date.now(); hold = endless = 0; if (floor !== null) floor = Math.min(floor, o.firstFloor); if (u?.checking) u.from = u.frames.length; else if (mic) listen(); } return; } asleep = sleep; once = 0; since = Date.now(); state = 'opening'; floor = null; room = stalled = dead = hold = 0; lowest = 1; sinceOver = 1e9; const mine = ++session; let m;
      try { m = await on.openMic(frame, () => { if (mine === session) end('lost', true); }); } catch (e) { if (mine === session) { state = 'off'; on.error(e, true); on.closed('error'); } return; }
      if (mine !== session) { try { m.close(); } catch { /* already gone */ } return; }
      mic = m; listen();
    },
    /** The owner ends it. With `keepWords`, what was said up to now still becomes a message; without, it is thrown away. */
    close: (keepWords = false) => { if (state !== 'off' && !asleep) return end('owner', keepWords); },
    /** A recording of the held button waits in the same list: {at, info, hear() -> Promise<text>, send(text, info), over(): it is settled}. */
    add: (k) => K.add({ ...k, place: place(k.info) }), waiting: K.size,
    /** What was put aside is given up, all of it or what was said until `at`. */
    forget: K.forget,
    /** The owner gives up all they said, also what is being said or written down at this moment. Tells whether there was any. */
    drop() { const n = K.forget(), m = state === 'speech' && !u.gone ? u : null; if (m) { if (!asleep) on.nothing({ ...m.info, over: false }); duck(false); if (m.silence >= o.checkMs) listen(); else m.gone = true; } return n > 0 || !!m && !asleep; },
    /** Waiting for the phrase is switched off, or starts over with another microphone. */
    shut() { if (state !== 'off') shut('owner'); },
    /** Called with the page's clock: only it notices that no sound comes any more. A step is capped, so a page that was held up does not blame the microphone. */
    tick(seconds) { K.tick(); if (state !== 'listening' && state !== 'speech') return; stalled += Math.min(1, seconds) * 1000; if (stalled >= o.stallMs) end('lost', true); },
  };
}
