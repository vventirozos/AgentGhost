// A talk nobody has to say: words are stretches of sound of one loudness each, the made-up transcriber reads them back.
// Used by tests/test_5bg_voice.py. argv: converse.js, number of talks, seed, 'jumps' (a clock that jumps, and an owner who gives up).
// The wall's clock is the world's own: it goes with the sound, and jumps when the computer sleeps.
let wall = 1e12; Date.now = () => wall;
const { createConversation } = await import(process.argv[2]);
const tick = () => new Promise((r) => setImmediate(r));
let seed = +process.argv[4] || 1; const R = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
function decode(buf) { const v = new DataView(buf), N = (buf.byteLength - 44) / 2, ids = []; let last = -1, run = 0; const put = () => { if (last >= 0 && run >= 3) ids.push(last); };
  for (let i = 0; i + 512 <= N; i += 512) { const c = {}; for (let k = 0; k < 512; k += 8) { const a = Math.abs(v.getInt16(44 + 2 * (i + k), true)) / 32767, id = a < .02 ? -1 : Math.round((a - .05) / .002); c[id] = (c[id] || 0) + 1; } const id = +Object.entries(c).sort((a, b) => b[1] - a[1])[0][0]; if (id !== last) { put(); last = id; run = 1; } else run++; } put(); return ids; }
export async function world({ lat = () => 300, fail = () => false, ended = () => true, wake = false } = {}) {
  const zero = wall; let onFrame, pend = [], n = 0; const W = { sent: [], notes: [], speaking: false, base: zero - 1e12, get now() { return wall - zero; }, tray: [], stops: 0 };
  const c = W.c = createConversation({ openMic: async (f) => { onFrame = f; return { name: 'm', close() {} }; },
    hear: (w) => { const k = n++, ids = decode(w); return new Promise((y, r) => pend.push({ at: W.now + lat(k), f: () => fail(W.now) ? r(new Error('down')) : y({ text: ids.length === 1 && ids[0] === 98 ? 'Stop.' : ids.map((i) => i ? 'w' + i : 'Hey Ghost,').join(' '), ended: ended(k) }) })); },
    speaking: () => W.speaking, working: () => false, deaf: () => false, speech: () => ({ aloud: '' }), tag: () => ({ aloud: '' }), nothing: () => {}, words: (t, i) => { W.sent.push({ at: W.now, t, i }); return t !== 'Stop.'; }, tray: (t) => W.tray.push(t),
    error: (e, s, sofar) => W.notes.push('lost ' + sofar), kept: (e, first) => W.notes.push(first ? 'kept!' : 'kept'), unheard: () => W.notes.push('unheard'),
    closed: () => {}, woke: () => {}, opened: () => {}, dead: () => {}, standby: () => wake, window: () => 0 });
  await c.open(wake);
  const answers = async () => { for (const p of pend.filter((p) => p.at <= W.now)) { pend.splice(pend.indexOf(p), 1); p.f(); } await tick(); await tick(); };
  W.sound = async (ms, l) => { for (let t = 0; t < ms; t += 32) { wall += 32; onFrame(new Float32Array(512).fill(l), 16000); c.tick(.032); await answers(); } };
  W.idle = async (ms, step = 100) => { for (let t = 0; t < ms; t += step) { wall += step; c.tick(Math.min(1, step / 1000)); await answers(); } };
  W.quiet = (ms) => W.sound(ms, .001); W.word = async (id, ms = 256) => { await W.sound(ms, .05 + .002 * id); await W.sound(64, .002); };
  return W; }
const N = +process.argv[3] || 60, bad = [], count = { sent: 0, tray: 0, dropped: 0, lost: 0 };
/** Sleep, a hidden page, outages, Esc, Stop (button and word) and the button that closes, at any moment. */
async function jumps(r) {
  const outs = Array.from({ length: 1 + Math.floor(R() * 2) }, () => { const a = R() * 60000; return [a, a + R() * (r % 3 ? 90000 : 500000)]; }), p = [0, .15, .4][r % 3];
  const W = await world({ lat: () => 100 + R() * (r % 5 ? 600 : 5000), fail: (t) => outs.some(([a, b]) => t > a && t < b) || R() < p, ended: () => R() < .7 });
  await W.quiet(400); const said = [], why = [], stops = []; let id = 1, gap = 9999;      // said: {id, at, group, gone: when the owner gave it up, maybe}
  for (let u = 0, group = 0; u < 5 + R() * 9 && id < 85; u++) {
    if (!W.c.on()) { await W.c.open(); await W.quiet(400); }
    if (gap >= 2600) group++;
    if (gap >= 2600 && R() < .15) { await W.word(98, 320); await W.quiet(2700); gap = 2700; stops.push({ from: id, at: W.now - 2700 }); group++; continue; }
    for (let k = 1 + Math.floor(R() * 5); k > 0; k--) { await W.word(id, 256 + Math.floor(R() * 200)); said.push({ id, at: W.now - 64, group }); id++; }
    gap = 0; const x = R(), giveUp = (but) => { for (const w of said) if (w.group === but) w.maybe = true; else w.gone ??= W.now; };
    if (x < .1) { W.c.drop(); W.c.close(); giveUp(); }                                // Esc
    else if (x < .2) { if (R() < .5) { gap = 300 + R() * 4000; await W.quiet(gap); } W.c.drop(); giveUp(); await W.quiet(2700); gap = 9999; }      // the Stop button
    else if (x < .3) { const all = !W.c.waiting(); W.c.forget(); W.c.close(true); if (!all) giveUp(group); gap = 9999; }      // the button: what is being said still counts, and nothing waiting means that it is one stretch still
    else if (x < .42) { gap = R() * 3000; await W.quiet(gap); wall += 60000 + R() * (R() < .5 ? 200000 : 9 * 3600e3); if (gap < 2600) for (const w of said) if (w.group === group) w.maybe = true; gap = 9999; }      // asleep
    else { gap = R() < .3 ? 200 + R() * 900 : 2600 + R() * 9000; await W.quiet(gap); }
    if (R() < .2 && gap >= 2600) { await W.idle(R() * 900000, R() < .5 ? 60000 : 1000); }        // hidden: a step a minute
  }
  await W.quiet(3000); W.c.close(true); await W.idle(700000, 1000);
  const ids = (t) => (t.match(/\d+/g) || []).map(Number).filter((i) => i !== 98), at = Object.fromEntries(said.map((w) => [w.id, w])), flat = [], fault = (w, x) => why.push(w + ' ' + JSON.stringify(x));
  for (const m of W.sent) { const l = ids(m.t); flat.push(...l.map((i) => [i, m.at])); if (l.length && m.at - at[l.at(-1)].at > 121000) fault('late', m); }
  for (const [i, t] of flat) if (at[i].gone !== undefined && t > at[i].gone && !at[i].maybe) fault('after the drop', { i, t, gone: at[i].gone });
  const all = [...flat.map((x) => x[0]), ...W.tray.flatMap(ids)]; if (new Set(all).size !== all.length) fault('twice', all);
  if (flat.some((x, n) => n && x[0] < flat[n - 1][0])) fault('order', flat.map((x) => x[0]));
  for (const s of stops) if (W.sent.some((m) => m.t === 'Stop.' && Math.abs(m.i.at - 1e12 - (s.at + W.base)) < 700)) for (const [i, t] of flat) if (i < s.from && t > s.at) fault('after stop', { i, t, s });
  const missing = new Set(said.filter((w) => !all.includes(w.id) && w.gone === undefined && !w.maybe && !stops.some((s) => w.id < s.from)).map((w) => w.group)), notes = W.notes.filter((n) => n.startsWith('lost')).length;
  if (missing.size > notes) fault('lost without a word', [...missing]);
  count.sent += flat.length; count.tray += W.tray.length; count.lost += notes; count.dropped += said.filter((w) => w.gone !== undefined).length;
  if (why.length) bad.push({ r, why: why.slice(0, 3), sent: W.sent.map((m) => [m.at, m.t]), notes: W.notes });
}
if (process.argv[5] === 'jumps') { for (let r = 0; r < N; r++) await jumps(r); console.log(JSON.stringify({ N, bad: bad.length, count, some: bad.slice(0, 3) })); process.exit(0); }
for (let r = 0; r < N; r++) {
  // one call in p fails; every third talk also meets an outage of up to 20 s; every fifth has a slow transcriber; every fourth ends at the button, every seventh begins with the phrase
  const p = [0, .2, .5][r % 3], from = r % 3 === 1 ? R() * 15000 : 1e9, till = from + R() * 20000, wake = r % 7 === 3, stop = r % 4 === 1;
  const W = await world({ wake, lat: () => 100 + R() * (r % 5 === 0 ? 3000 : 500), fail: (t) => t > from && t < till || R() < p, ended: () => R() < .6 });
  await W.quiet(500); const said = [], after = new Set(), n = 5 + Math.floor(R() * (r % 6 === 0 ? 220 : 50)); let gap = 0;
  if (wake) { let tries = 0; while (W.c.asleep() && tries++ < 30) { await W.word(0); await W.quiet(4000); } if (W.c.asleep()) continue; }
  for (let i = 1; i <= n; i++) { const id = 1 + (i * 7) % 97; said.push('w' + id); await W.word(id, 224 + Math.floor(R() * 300)      /* shorter alone is a click */); const g = r % 6 && R() < .15 ? R() * 2500 : 0; if (g) await W.quiet(g); if (Math.ceil(g / 32) * 32 >= 600)      /* the sound comes in steps of 32 ms */ after.add(i); if (wake && !W.c.live() && g) break; }
  if (stop) { W.c.close(true); await W.idle(500000); } else { for (let i = 0; i < 8 && W.sent.reduce((k, x) => k + x.t.split(' ').length, 0) < said.length; i++) { await W.quiet(6000); await W.idle(55000); } }
  const got = W.sent.map((x) => x.t).join(' ').toLowerCase(), cuts = []; let at = 0; for (const x of W.sent.slice(0, -1)) { at += x.t.split(' ').length; cuts.push(at); }
  // with the phrase one message is all: what was sent is the start of what was said
  if (wake ? !(got && said.join(' ').startsWith(got)) || W.sent.length > 1 : got !== said.join(' ')) bad.push({ r, why: 'words', said: said.join(' '), got: W.sent.map((x) => x.t), notes: W.notes });
  else if (cuts.some((c) => !after.has(c))) bad.push({ r, why: 'halves', got: W.sent.map((x) => x.t), notes: W.notes });
}
console.log(JSON.stringify({ N, bad: bad.length, some: bad.slice(0, 3) }));
process.exit(0);
