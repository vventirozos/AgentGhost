// A talk nobody has to say: words are stretches of sound of one loudness each, the made-up transcriber reads them back.
// Used by tests/test_5bg_voice.py. argv: converse.js, number of talks, seed.
const { createConversation } = await import(process.argv[2]);
const tick = () => new Promise((r) => setImmediate(r));
let seed = +process.argv[4] || 1; const R = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
function decode(buf) { const v = new DataView(buf), N = (buf.byteLength - 44) / 2, ids = []; let last = -1, run = 0; const put = () => { if (last >= 0 && run >= 3) ids.push(last); };
  for (let i = 0; i + 512 <= N; i += 512) { const c = {}; for (let k = 0; k < 512; k += 8) { const a = Math.abs(v.getInt16(44 + 2 * (i + k), true)) / 32767, id = a < .02 ? -1 : Math.round((a - .05) / .002); c[id] = (c[id] || 0) + 1; } const id = +Object.entries(c).sort((a, b) => b[1] - a[1])[0][0]; if (id !== last) { put(); last = id; run = 1; } else run++; } put(); return ids; }
export async function world({ lat = () => 300, fail = () => false, ended = () => true, wake = false } = {}) {
  let now = 0, onFrame, pend = [], n = 0; const W = { sent: [], notes: [], speaking: false, get now() { return now; } };
  const c = W.c = createConversation({ openMic: async (f) => { onFrame = f; return { name: 'm', close() {} }; },
    hear: (w) => { const k = n++, ids = decode(w); return new Promise((y, r) => pend.push({ at: now + lat(k), f: () => fail(now) ? r(new Error('down')) : y({ text: ids.map((i) => i ? 'w' + i : 'Hey Ghost,').join(' '), ended: ended(k) }) })); },
    speaking: () => W.speaking, working: () => false, deaf: () => false, speech: () => ({ aloud: '' }), tag: () => ({ aloud: '' }), nothing: () => {}, words: (t) => { W.sent.push({ at: now, t }); return true; },
    error: (e, s, sofar) => W.notes.push('lost ' + sofar), kept: (e, first) => W.notes.push(first ? 'kept!' : 'kept'), unheard: () => W.notes.push('unheard'),
    closed: () => {}, woke: () => {}, opened: () => {}, dead: () => {}, standby: () => wake, window: () => 0 });
  await c.open(wake);
  W.sound = async (ms, l) => { for (let t = 0; t < ms; t += 32) { now += 32; onFrame(new Float32Array(512).fill(l), 16000); c.tick(.032); for (const p of pend.filter((p) => p.at <= now)) { pend.splice(pend.indexOf(p), 1); p.f(); } await tick(); await tick(); } };
  W.idle = async (ms) => { for (let t = 0; t < ms; t += 100) { now += 100; c.tick(.1); for (const p of pend.filter((p) => p.at <= now)) { pend.splice(pend.indexOf(p), 1); p.f(); } await tick(); await tick(); } };
  W.quiet = (ms) => W.sound(ms, .001); W.word = async (id, ms = 256) => { await W.sound(ms, .05 + .002 * id); await W.sound(64, .002); };
  return W; }
const N = +process.argv[3] || 60, bad = [];
for (let r = 0; r < N; r++) {
  // one call in p fails; every third talk also meets an outage of up to 20 s; every fifth has a slow transcriber; every fourth ends at the button, every seventh begins with the phrase
  const p = [0, .2, .5][r % 3], from = r % 3 === 1 ? R() * 15000 : 1e9, till = from + R() * 20000, wake = r % 7 === 3, stop = r % 4 === 1;
  const W = await world({ wake, lat: () => 100 + R() * (r % 5 === 0 ? 3000 : 500), fail: (t) => t > from && t < till || R() < p, ended: () => R() < .6 });
  await W.quiet(500); const said = [], after = new Set(), n = 5 + Math.floor(R() * (r % 6 === 0 ? 220 : 50)); let gap = 0;
  if (wake) { let tries = 0; while (W.c.asleep() && tries++ < 30) { await W.word(0); await W.quiet(4000); } if (W.c.asleep()) continue; }
  for (let i = 1; i <= n; i++) { const id = 1 + (i * 7) % 97; said.push('w' + id); await W.word(id, 224 + Math.floor(R() * 300)      /* shorter alone is a click */); const g = r % 6 && R() < .15 ? R() * 2500 : 0; if (g) await W.quiet(g); if (g >= 600) after.add(i); if (wake && !W.c.live() && g) break; }
  if (stop) { W.c.close(true); await W.idle(500000); } else { for (let i = 0; i < 8 && W.sent.reduce((k, x) => k + x.t.split(' ').length, 0) < said.length; i++) { await W.quiet(6000); await W.idle(55000); } }
  const got = W.sent.map((x) => x.t).join(' ').toLowerCase(), cuts = []; let at = 0; for (const x of W.sent.slice(0, -1)) { at += x.t.split(' ').length; cuts.push(at); }
  // with the phrase one message is all: what was sent is the start of what was said
  if (wake ? !(got && said.join(' ').startsWith(got)) || W.sent.length > 1 : got !== said.join(' ')) bad.push({ r, why: 'words', said: said.join(' '), got: W.sent.map((x) => x.t), notes: W.notes });
  else if (cuts.some((c) => !after.has(c))) bad.push({ r, why: 'halves', got: W.sent.map((x) => x.t), notes: W.notes });
}
console.log(JSON.stringify({ N, bad: bad.length, some: bad.slice(0, 3) }));
process.exit(0);
