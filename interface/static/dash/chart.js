// Charts inside a reply. Two sources, one drawing:
//   - a table or a csv block of the reply itself (`fromTable`, `fromCsv`): the page reads the numbers the reader sees;
//   - a `.chart.json` file the agent's `chart` tool wrote from a data file (`normalise`).
// `plan` turns a chart into shapes and hover stops with no page code (tests/test_4xz_dash_charts.py runs it under
// node); `chartEl` and `tableChartEl` put them on the page. Every name and label is untrusted text: it reaches the
// page as text only, never as markup.

/** The eight series colours, in this order and never cycled (validated on the chart's own dark surface). */
export const SERIES = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];
export const TYPES = ['line', 'area', 'bar', 'stacked_bar', 'scatter', 'pie'];
export const TYPE_NAMES = { bar: 'Bars', stacked_bar: 'Stacked', line: 'Line', area: 'Area', pie: 'Pie', scatter: 'Points' };
const MAX_SERIES = 8, MAX_BARS = 60, MAX_ROWS = 500, MAX_SLICES = 7, MAX_POINTS = 2000, MAX_SCATTER = 12000, MAX_MARKS = 8;
const SURFACE = '#230c0f';
const text = (v, cap = 200) => String(v ?? '').replace(/\s+/g, ' ').trim().slice(0, cap);
const BIG = 1e15;       // past this an axis label is longer than the plot
const num = (v) => (typeof v === 'number' && Number.isFinite(v) && Math.abs(v) < BIG ? v : null);

// ------------------------------------------------------------------ numbers and times as text

/** A number as the reader should see it: thousands separated, no more decimals than its size needs. */
export function fmt(v) {
  if (!Number.isFinite(v)) return '';
  const a = Math.abs(v);
  if (a !== 0 && a < 1e-4) return v.toPrecision(3);
  return v.toLocaleString('en-US', { maximumFractionDigits: a >= 1e5 ? 2 : a >= 100 ? 3 : a >= 1 ? 4 : 6 });
}
/** A value with its unit: $12, 12%, 12 kWh. */
export const withUnit = (v, unit) => (!unit ? fmt(v) : /^[$€£]$/.test(unit) ? (v < 0 ? '-' : '') + unit + fmt(Math.abs(v)) : unit === '%' ? fmt(v) + '%' : `${fmt(v)} ${unit}`);
/** An axis number: in full under 10,000 on the axis, compact (12K, 1.5M) on an axis that reaches it. */
const sizeOf = (top) => (top >= 1e12 ? [1e12, 'T'] : top >= 1e9 ? [1e9, 'B'] : top >= 1e6 ? [1e6, 'M'] : top >= 1e4 ? [1e3, 'K'] : [1, '']);
export function short(v, top) {
  const [size, unit] = sizeOf(top);
  return size === 1 || v === 0 ? fmt(v) : (v / size).toLocaleString('en-US', { maximumFractionDigits: 2 }) + unit;
}
/** The labels of an axis: as many decimals as its step needs, so two gridlines never carry the same number. */
export function tickLabels(ticks, top) {
  const [size, unit] = sizeOf(top), vs = ticks.map((v) => v / size);
  let d = 0; while (d < 12 && vs.some((v) => Math.abs(Number(v.toFixed(d)) - v) > Math.abs(v) * 1e-9 + 1e-300)) d++;
  return vs.map((v) => (v === 0 ? '0' : v.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: d }) + unit));
}
/** The number written on a bar: in full, compact only from 100,000 (the tooltip has it in full). */
const onBar = (v) => (Math.abs(v) < 1e5 ? fmt(v) : short(v, Math.abs(v)));
/** Round steps that cover lo..hi: {lo, hi, ticks}. */
export function nice(lo, hi, n = 5) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) { lo = 0; hi = 1; }
  // numbers a few float steps apart have no round steps between them: the range is widened until it has
  const least = Math.max(Math.abs(lo), Math.abs(hi)) * 1e-9;
  if (!(hi - lo > least)) { const pad = Math.max(Math.abs(lo), Math.abs(hi)) * 0.1 || 1; lo -= pad; hi += pad; }
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
  const step = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * mag;
  const a = Math.floor(lo / step + 1e-9), b = Math.ceil(hi / step - 1e-9), ticks = [];
  if (!(step > 0) || !Number.isFinite(a) || !Number.isFinite(b)) { const z = Math.floor(lo) || 0; return { lo: z, hi: z + 1, ticks: [z, z + 0.5, z + 1] }; }
  for (let k = 0; k <= Math.min(b - a, 24); k++) ticks.push(+((a + k) * step).toPrecision(12));
  return { lo: ticks[0], hi: ticks[ticks.length - 1], ticks };
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const two = (n) => String(n).padStart(2, '0');
/** "2026-12-15 01:30:00" (as the agent writes a time) -> milliseconds, read as written: no time zone moves it. */
export function timeOf(s) {
  const m = /^(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d):(\d\d)(?::(\d\d)(?:\.(\d{1,6}))?)?)?$/.exec(String(s ?? '').trim());
  if (!m) return null;
  const t = Date.UTC(+m[1], +m[2] - 1, +m[3], +(m[4] || 0), +(m[5] || 0), +(m[6] || 0), Math.round(+`0.${m[7] || 0}` * 1000));
  return Number.isFinite(t) ? t : null;
}
/** A moment in full, for the tooltip. `clock`: a time of day with no date. */
export function showTime(ms, clock = false) {
  const d = new Date(ms), secs = d.getUTCSeconds() || d.getUTCMilliseconds();
  const hm = `${two(d.getUTCHours())}:${two(d.getUTCMinutes())}${secs ? ':' + two(d.getUTCSeconds()) : ''}`;
  if (clock) return hm;
  const day = `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
  return hm === '00:00' ? day : `${day}, ${hm}`;
}
const SEC = 1000, MIN = 60 * SEC, HOUR = 60 * MIN, DAY = 24 * HOUR;
const STEPS = [SEC, 5 * SEC, 15 * SEC, 30 * SEC, MIN, 5 * MIN, 15 * MIN, 30 * MIN, HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 7 * DAY, 14 * DAY];
/** The marks of a time axis: [{v, label}], at most `n`, on round moments. */
export function timeTicks(lo, hi, n = 7, clock = false) {
  const span = Math.max(hi - lo, SEC), step = STEPS.find((s) => span / s <= n), out = [];
  if (step) {
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
      const d = new Date(v), midnight = !(d.getUTCHours() || d.getUTCMinutes() || d.getUTCSeconds());
      const hm = `${two(d.getUTCHours())}:${two(d.getUTCMinutes())}${step < MIN ? ':' + two(d.getUTCSeconds()) : ''}`;
      out.push({ v, label: clock || (step < DAY && !midnight) ? hm : `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}` });
    }
    return out;
  }
  const months = [1, 2, 3, 6, 12, 24, 60, 120, 240].find((m) => span / (m * 30.44 * DAY) <= n) || 600;
  const a = new Date(lo);
  let y = a.getUTCFullYear(), m = a.getUTCMonth();
  if (months >= 12) { y = Math.ceil((y + (m || a.getUTCDate() > 1 ? 1 : 0)) / (months / 12)) * (months / 12); m = 0; } else m = Math.ceil(m / months) * months;
  for (let v = Date.UTC(y, m, 1), k = 0; v <= hi && k < 400; k++, m += months, v = Date.UTC(y, m, 1)) {
    if (v < lo) continue;
    const d = new Date(v);
    out.push({ v, label: months >= 12 || d.getUTCMonth() === 0 ? String(d.getUTCFullYear()) : MONTHS[d.getUTCMonth()] });
  }
  return out;
}

// ------------------------------------------------------------------ a table of the reply

const BLANK = /^(?:|-|–|—|n\/a|na|null|none|nan)$/i;
/** A cell as a number with its unit, or null: "1,234.5", "$12", "45%", "12 kWh", "1.2M". */
export function cellNumber(cell) {
  const s = String(cell ?? '').replace(/\u2212/g, '-').trim();
  const m = /^([-+]?)([$€£]?)(\d{1,3}(?:,\d{3})+|\d+)?(\.\d+)?\s?([^\d\s.,][^\d]{0,11})?$/.exec(s);
  if (!m || (m[3] == null && m[4] == null)) return null;
  const tail = (m[5] || '').trim();
  if (m[2] && tail) return null;                                   // "$1.2M", "$900K": the letter is a size this page will not guess
  if (/^0\d\d/.test(m[3] || '') || MONTH.test(tail)) return null;   // "007" is a name, "12 Dec" a date
  if (tail && !/[\p{L}%°‰]/u.test(tail)) return null;               // "5-": no unit
  const value = Number((m[1] === '-' ? '-' : '') + (m[3] || '0').replace(/,/g, '') + (m[4] || ''));
  return Number.isFinite(value) && Math.abs(value) < BIG ? { value, unit: m[2] || tail } : null;
}
const MONTH = /^(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?$/i;
const TOTAL = /^(?:(?:(?:grand|sub)[\s-]*)?totals?\b.*|(?:sum|overall|all|average|avg|mean|median)\s*:?)$/i;
/** A column whose numbers are names, not amounts: it is never a series. */
const NAMES = /^(?:id|version|ver\.?|phone|zip|post ?code)$/i, YEAR = /^(?:year|yr)$/i;
const ORDERED = /^(?:\d{4}(?:-\d\d(?:-\d\d)?)?(?:[ T]\d\d:\d\d(?::\d\d)?)?|\d{1,2}:\d\d(?::\d\d)?|[-+]?\d+(?:\.\d+)?)$/;

/** What of a table can be drawn: {labels, series: [{name, y}], unit, skipped, clean, ordered}, or null when it is
 *  not a table of numbers. The first column names the rows; the columns drawn share ONE unit (one scale), the unit
 *  of the first numeric column. `clean`: every other column was a number in that unit. */
export function fromTable(head, rows) {
  if (!Array.isArray(head) || !Array.isArray(rows) || head.length < 2) return null;
  let body = rows.filter((r) => Array.isArray(r) && r.some((c) => text(c)));
  const totalled = body.length > 2 && TOTAL.test(text(body[body.length - 1][0]));
  if (body.length < 2 || body.length > MAX_ROWS) return null;
  const labels = body.map((r) => text(r[0], 80));
  if (labels.some((l) => !l) || new Set(labels).size !== labels.length) return null;
  const cols = [];
  for (let c = 1; c < head.length; c++) {
    if (NAMES.test(text(head[c]))) { cols.push(null); continue; }
    const cells = body.map((r) => (BLANK.test(text(r[c])) ? null : cellNumber(text(r[c]))));
    const blank = body.map((r) => BLANK.test(text(r[c])));
    const got = cells.filter(Boolean);
    if (YEAR.test(text(head[c])) && got.every((v) => Number.isInteger(v.value) && v.value >= 1000 && v.value <= 2200)) { cols.push(null); continue; }
    if (got.length < 2 || cells.some((v, i) => !v && !blank[i]) || new Set(got.map((v) => v.unit)).size !== 1) { cols.push(null); continue; }
    cols.push({ name: text(head[c], 60) || `Column ${c + 1}`, unit: got[0].unit, y: cells.map((v) => (v ? v.value : null)) });
  }
  let numeric = cols.filter(Boolean);
  if (!numeric.length) return null;
  // a last row CALLED a total (or an average) that also IS the sum, the mean or the median of the rows above it would
  // dwarf or repeat its parts: it is left out. A row that is only called so ("Total War") or only adds up stays.
  const summary = (s) => { const last = s.y[s.y.length - 1], rest = s.y.slice(0, -1).filter((x) => x != null); if (last == null) return true; if (!rest.length) return false;
    const sum = rest.reduce((t, x) => t + x, 0), sorted = [...rest].sort((p, q) => p - q), mid = sorted.length >> 1, med = sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    return [sum, sum / rest.length, med].some((v) => Math.abs(last - v) <= Math.max(Math.abs(v), Math.abs(last)) * 0.01); };
  if (totalled && numeric.some((s) => s.y[s.y.length - 1] != null) && numeric.every(summary)) { labels.pop(); numeric.forEach((s) => s.y.pop()); numeric = numeric.filter((s) => s.y.filter((v) => v != null).length >= 2); if (!numeric.length || labels.length < 2) return null; }
  const unit = numeric[0].unit, same = numeric.filter((s) => s.unit === unit), series = same.slice(0, MAX_SERIES);
  const skipped = [...numeric.filter((s) => s.unit !== unit), ...same.slice(MAX_SERIES)].map((s) => s.name);
  return { labels, series: series.map((s, i) => ({ name: s.name, y: s.y, slot: i })), unit, skipped,
    clean: cols.every(Boolean) && !skipped.length, ordered: labels.every((l) => ORDERED.test(l)), x_label: text(head[0], 60) };
}
/** One csv line into cells (quotes, doubled quotes). */
function csvCells(line, sep) {
  const out = []; let cur = '', quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) { if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; } else if (ch === '"') quoted = false; else cur += ch; }
    else if (ch === '"' && !cur) quoted = true;
    else if (ch === sep) { out.push(cur); cur = ''; } else cur += ch;
  }
  out.push(cur);
  return out;
}
/** A csv (or tab separated) block: its first line is the header. */
export function fromCsv(source) {
  const lines = String(source ?? '').split(/\r?\n/).filter((l) => l.trim());
  if (lines.length < 3 || lines.length > MAX_ROWS + 1) return null;
  const sep = lines[0].includes('\t') ? '\t' : lines[0].includes(';') && !lines[0].includes(',') ? ';' : ',';
  const all = lines.map((l) => csvCells(l, sep));
  if (all.some((r) => r.length !== all[0].length)) return null;      // a row with other cells: its columns would shift
  if (all[0].slice(1).some((c) => cellNumber(c.trim()))) return null;   // no header line: the first row would be taken for one
  return fromTable(all[0], all.slice(1));
}
/** The chart types a table can be shown as, the first being the one it opens with. */
export function typesFor(base, hidden = new Set()) {
  const shown = base.series.filter((s) => !hidden.has(s.slot)), n = base.labels.length, vals = shown.flatMap((s) => s.y).filter((v) => v != null);
  if (!shown.length || !vals.length) return [];
  const out = [];
  if (n <= MAX_BARS) out.push('bar');
  if (n <= MAX_BARS && shown.length > 1 && vals.every((v) => v >= 0)) out.push('stacked_bar');
  if (n >= 3) out.push('line', 'area');
  const first = shown[0].y.filter((v) => v != null);
  // parts of a whole only: percentages that do not add up to 100 are not shares of one thing
  const whole = base.unit !== '%' || Math.abs(first.reduce((t, v) => t + v, 0) - 100) <= 1;
  if (whole && first.every((v) => v >= 0) && first.filter((v) => v > 0).length >= 2 && n <= MAX_BARS) out.push('pie');
  if ((base.ordered && n > 12 || n > MAX_BARS) && out.includes('line')) out.unshift(...out.splice(out.indexOf('line'), 1));
  return out;
}
/** The table as a chart of one type. A series keeps its colour (`slot`) whichever others are hidden. */
export function make(base, type, hidden = new Set()) {
  const shown = base.series.filter((s) => !hidden.has(s.slot));
  const c = { type, kind: 'category', categories: base.labels, series: [], marks: [], limits: [], title: '', caption: '', source: '',
    x_label: '', y_label: '', unit: base.unit, notes: [] };
  if (type === 'pie') {
    const s = shown[0];
    let parts = base.labels.map((l, i) => [l, s.y[i]]).filter((p) => p[1] > 0).sort((a, b) => b[1] - a[1]);
    if (parts.length > MAX_SLICES) { const rest = parts.slice(MAX_SLICES - 1); parts = [...parts.slice(0, MAX_SLICES - 1), [`Other (${rest.length})`, rest.reduce((t, p) => t + p[1], 0)]]; }
    c.categories = parts.map((p) => p[0]); c.series = [{ name: s.name, y: parts.map((p) => p[1]), slot: 0 }];
    if (shown.length > 1) c.notes.push(`The pie shows ${s.name} only.`);
    return c;
  }
  const lines = type === 'line' || type === 'area';
  c.series = shown.map((s) => ({ name: s.name, slot: s.slot, y: s.y, ...(lines ? { x: s.y.map((_, i) => i) } : {}) }));
  return c;
}

// ------------------------------------------------------------------ a chart file of the agent

/** A `.chart.json` as the page will draw it, or null. The file is data from outside the page: every list is capped,
 *  every number checked, and nothing but the fields named here is read. Times become milliseconds. */
export function normalise(raw) {
  if (!raw || typeof raw !== 'object' || !TYPES.includes(raw.type) || !Array.isArray(raw.series)) return null;
  const kind = ['time', 'clock', 'number', 'category'].includes(raw.kind) ? raw.kind : 'category';
  const timed = kind === 'time' || kind === 'clock', X = (v) => (timed ? timeOf(v) : num(v));
  const cats = Array.isArray(raw.categories) ? raw.categories.slice(0, MAX_BARS).map((c) => text(c, 80)) : [];
  const bars = raw.type === 'bar' || raw.type === 'stacked_bar' || raw.type === 'pie', cap = raw.type === 'scatter' ? MAX_SCATTER : MAX_POINTS;
  if ((bars || kind === 'category') && !cats.length) return null;
  const series = [];
  for (const s of raw.series.slice(0, MAX_SERIES)) {
    if (!s || !Array.isArray(s.y)) continue;
    let y = s.y.slice(0, bars ? cats.length : cap).map(num), x = null;
    if (!bars) {
      if (!Array.isArray(s.x)) continue;
      const pts = s.x.slice(0, y.length).map((v, i) => [X(v), y[i]]).filter((p) => p[0] != null && (kind !== 'category' || (Number.isInteger(p[0]) && p[0] >= 0 && p[0] < cats.length)));
      x = pts.map((p) => p[0]); y = pts.map((p) => p[1]);
    }
    if (y.some((v) => v != null)) series.push({ name: text(s.name, 60) || `Series ${series.length + 1}`, slot: series.length, y, ...(x ? { x } : {}) });
  }
  if (!series.length) return null;
  if (raw.type === 'pie' && (series[0].y.length !== cats.length || series[0].y.some((v) => !(v > 0)))) return null;
  const marks = (list, place) => (Array.isArray(list) ? list : []).slice(0, MAX_MARKS).map((m) => ({ at: place(m?.at), label: text(m?.label, 60) })).filter((m) => m.at != null);
  const stackable = series.length > 1 && series.every((s) => s.y.every((v) => v == null || v >= 0));
  return { type: raw.type === 'stacked_bar' && !stackable ? 'bar' : raw.type, kind: bars ? 'category' : kind, categories: cats, series: raw.type === 'pie' ? series.slice(0, 1) : series,
    marks: raw.type === 'pie' ? [] : marks(raw.marks, bars || kind === 'category' ? (v) => (Number.isInteger(v) && v >= 0 && v < cats.length ? v : null) : X),
    limits: raw.type === 'pie' ? [] : marks(raw.limits, num),
    title: text(raw.title, 160), caption: text(raw.caption, 400), source: text(raw.source, 200), x_label: text(raw.x_label, 80), y_label: text(raw.y_label, 80), unit: '',
    notes: (Array.isArray(raw.notes) ? raw.notes : []).slice(0, 6).map((n) => text(n, 300)).filter(Boolean) };
}

// ------------------------------------------------------------------ shapes

const est = (t, size = 11) => String(t).length * size * 0.56;      // the width of a label, near enough to lay out by
const clip = (t, n) => (t.length > n ? t.slice(0, n - 1).trimEnd() + '…' : t);
const colour = (s) => SERIES[s.slot % SERIES.length];
const r1 = (v) => Math.round(v * 10) / 10;

/** The chart as shapes: {W, H, items, stops, pick(x, y)}. `items` are {t: 'line'|'rect'|'path'|'circle'|'text', …};
 *  `stops` are the places the pointer can rest: {x, y, title, rows: [{color, name, value}], hl: [items]};
 *  `pick` gives the stop under a point of the drawing, or -1. */
export function plan(c, W = 640) {
  if (c.type === 'pie') return planPie(c);
  const bars = c.type === 'bar' || c.type === 'stacked_bar';
  if (bars) { const longest = Math.max(...c.categories.map((l) => l.length)), n = c.categories.length; if (longest * n > 95 && n <= 30) return planRows(c, W); }
  return planXY(c, W, bars);
}

function domain(c, bars) {
  let lo = Infinity, hi = -Infinity;
  if (c.type === 'stacked_bar') { lo = 0; c.categories.forEach((_, i) => { hi = Math.max(hi, c.series.reduce((t, s) => t + Math.max(0, s.y[i] ?? 0), 0)); }); }
  else for (const s of c.series) for (const v of s.y) if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (const m of c.limits) { lo = Math.min(lo, m.at); hi = Math.max(hi, m.at); }
  if (bars || c.type === 'area' || (c.type !== 'scatter' && lo >= 0 && lo < hi * 0.5)) lo = Math.min(lo, 0);
  if (bars) hi = Math.max(hi, 0);
  return nice(lo, hi, 5);
}
const value = (c, v) => withUnit(v, c.unit);

function planXY(c, W, bars) {
  const items = [], stops = [], yt = domain(c, bars), top = Math.max(Math.abs(yt.lo), Math.abs(yt.hi)), ylab = tickLabels(yt.ticks, top);
  const cat = c.kind === 'category', n = c.categories.length, timed = c.kind === 'time' || c.kind === 'clock';
  const named = c.marks.some((m) => m.label), head = c.y_label || c.unit;
  const L = Math.ceil(Math.max(...ylab.map((t) => est(t)))) + 12, R = 18, T = 14 + (head ? 14 : 0) + (named ? 14 : 0), B = 24 + (c.x_label ? 16 : 0), H = 250, pw = W - L - R, ph = H - T - B;
  const Y = (v) => T + ph * (1 - (v - yt.lo) / (yt.hi - yt.lo)), base = Y(Math.max(yt.lo, Math.min(0, yt.hi)));
  yt.ticks.forEach((v, i) => { items.push({ t: 'line', x1: L, x2: W - R, y1: r1(Y(v)), y2: r1(Y(v)), cls: 'cg' }, { t: 'text', x: L - 7, y: r1(Y(v) + 3.5), text: ylab[i], anchor: 'end', cls: 'ct' }); });
  if (head) items.push({ t: 'text', x: 0, y: 10, text: clip(head, 60), anchor: 'start', cls: 'ct' });
  if (c.x_label) items.push({ t: 'text', x: L + pw / 2, y: H - 4, text: clip(c.x_label, 70), anchor: 'middle', cls: 'ct' });

  let X, showX;
  if (cat) {
    const band = pw / n; X = (i) => L + band * (i + 0.5); showX = (i) => c.categories[i];
    const wide = Math.min(16, Math.max(...c.categories.map((l) => l.length))), every = Math.max(1, Math.ceil((est(clip('x'.repeat(wide), 16)) + 10) / band));
    for (let i = 0; i < n; i += every) items.push({ t: 'text', x: r1(X(i)), y: T + ph + 16, text: clip(c.categories[i], 16), anchor: 'middle', cls: 'ct' });
  } else {
    const xs = c.series.flatMap((s) => s.x); let lo = Math.min(...xs), hi = Math.max(...xs);
    if (!(hi > lo)) { const pad = timed ? HOUR : Math.abs(lo) * 0.1 || 1; lo -= pad; hi += pad; }
    X = (v) => L + pw * (v - lo) / (hi - lo); showX = (v) => (timed ? showTime(v, c.kind === 'clock') : fmt(v));
    const ticks = timed ? timeTicks(lo, hi, Math.max(3, Math.floor(pw / 80)), c.kind === 'clock') : nice(lo, hi, 6).ticks.filter((v) => v >= lo && v <= hi).map((v) => ({ v, label: fmt(v) }));
    const room = Math.max(...ticks.map((k) => est(k.label)), 1) + 14, gap = ticks.length > 1 ? Math.abs(X(ticks[1].v) - X(ticks[0].v)) : pw, every = Math.max(1, Math.ceil(room / gap));
    for (const k of ticks.filter((_, i) => i % every === 0)) items.push({ t: 'text', x: r1(X(k.v)), y: T + ph + 16, text: k.label, anchor: 'middle', cls: 'ct' });
  }
  items.push({ t: 'line', x1: L, x2: W - R, y1: r1(base), y2: r1(base), cls: 'ca' });

  if (bars) {
    const band = pw / n, k = c.series.length, stacked = c.type === 'stacked_bar';
    const gap = stacked || band * 0.8 / k < 4 ? 0 : 2, bw = Math.max(0.3, Math.min(24, stacked ? band * 0.7 : (band * 0.8 - gap * (k - 1)) / k)), tips = c.series.flatMap((s) => s.y).filter((v) => v != null).map(onBar);
    const labelled = !stacked && n * k <= 14 && Math.max(...tips.map((t) => est(t))) + 4 <= (k === 1 ? band : bw + gap);      // a number on a bar only where it has room
    for (let i = 0; i < n; i++) {
      const rows = []; let up = 0, tip = base;
      c.series.forEach((s, j) => {
        const v = s.y[i]; if (v == null) return;
        rows.push({ color: colour(s), name: s.name, value: value(c, v) });
        const x = stacked ? X(i) - bw / 2 : X(i) + (j - (k - 1) / 2) * (bw + gap) - bw / 2;
        if (stacked) { const y1 = Y(up + v), y0 = Y(up); up += v; if (y0 - y1 > 0.2) items.push({ t: 'rect', x: r1(x), y: r1(y1), w: r1(bw), h: r1(Math.max(0.5, y0 - y1 - (up > v ? 2 : 0))), fill: colour(s) }); tip = Math.min(tip, y1); return; }
        const y1 = Y(v); items.push({ t: 'path', d: column(x, base, y1, bw), fill: colour(s) }); tip = Math.min(tip, y1, base);
        if (labelled) items.push({ t: 'text', x: r1(x + bw / 2), y: r1(Math.min(y1, base) - 5), text: onBar(v), anchor: 'middle', cls: 'cv' });
      });
      if (rows.length) stops.push({ x: X(i), y: tip, title: c.categories[i], rows, hl: [{ t: 'rect', x: r1(X(i) - band / 2), y: T, w: r1(band), h: ph, cls: 'cb' }] });
    }
  } else {
    const at = new Map();      // every x that holds a value -> its stop
    c.series.forEach((s) => {
      const pts = s.x.map((x, i) => (s.y[i] == null ? null : [X(x), Y(s.y[i]), x, s.y[i]]));
      if (c.type === 'scatter') {
        for (const p of pts) if (p) { items.push({ t: 'circle', cx: r1(p[0]), cy: r1(p[1]), r: 3.5, fill: colour(s), ring: true });
          stops.push({ x: p[0], y: p[1], title: `${c.x_label || 'x'}: ${showX(p[2])}`, rows: [{ color: colour(s), name: s.name, value: value(c, p[3]) }], hl: [{ t: 'circle', cx: r1(p[0]), cy: r1(p[1]), r: 6, stroke: '#e6edf6' }] }); }
        return;
      }
      let d = '', fill = '', run = [];
      const end = () => {
        if (run.length === 1) items.push({ t: 'circle', cx: r1(run[0][0]), cy: r1(run[0][1]), r: 2.5, fill: colour(s) });
        if (run.length > 1) { const line = run.map((p, i) => `${i ? 'L' : 'M'}${r1(p[0])} ${r1(p[1])}`).join(''); d += line; fill += `${line}L${r1(run[run.length - 1][0])} ${r1(base)}L${r1(run[0][0])} ${r1(base)}Z`; }
        run = [];
      };
      for (const p of pts) { if (p) run.push(p); else end(); } end();
      if (c.type === 'area' && fill) items.push({ t: 'path', d: fill, fill: colour(s), opacity: 0.12 });
      if (d) items.push({ t: 'path', d, stroke: colour(s), width: 2 });
      const some = pts.filter(Boolean);
      if (some.length <= 24) for (const p of some) items.push({ t: 'circle', cx: r1(p[0]), cy: r1(p[1]), r: 3.5, fill: colour(s), ring: true });
      for (const p of some) {
        let st = at.get(p[2]); if (!st) { st = { x: p[0], y: p[1], title: showX(p[2]), rows: [], hl: [{ t: 'line', x1: r1(p[0]), x2: r1(p[0]), y1: T, y2: T + ph, cls: 'cx' }] }; at.set(p[2], st); }
        st.y = Math.min(st.y, p[1]); st.rows.push({ color: colour(s), name: s.name, value: value(c, p[3]) }); st.hl.push({ t: 'circle', cx: r1(p[0]), cy: r1(p[1]), r: 4.5, fill: colour(s), ring: true });
      }
    });
    stops.push(...[...at.values()].sort((a, b) => a.x - b.x));
  }
  for (const m of c.limits) { const y = r1(Y(m.at)); items.push({ t: 'line', x1: L, x2: W - R, y1: y, y2: y, cls: 'cm' }, { t: 'text', x: W - R, y: y - 4, text: clip(`${m.label ? m.label + ' ' : ''}${short(m.at, top)}`, 40), anchor: 'end', cls: 'cv' }); }
  for (const m of c.marks) { if (!(X(m.at) >= L - 0.5 && X(m.at) <= L + pw + 0.5)) continue; const x = r1(X(m.at)), right = x > L + pw * 0.7; items.push({ t: 'line', x1: x, x2: x, y1: T, y2: T + ph, cls: 'cm' }); if (m.label) items.push({ t: 'text', x, y: T - 5, text: clip(m.label, 36), anchor: right ? 'end' : 'start', cls: 'cv' }); }
  const pick = c.type === 'scatter' ? (x, y) => nearest(stops, (s) => (s.x - x) ** 2 + (s.y - y) ** 2, 18 ** 2)
    : (x, y) => (x < L - 4 || x > W - R + 4 || y < T - 4 || y > T + ph + 20 ? -1 : nearest(stops, (s) => Math.abs(s.x - x), Infinity));
  return { W, H, items, stops, pick };
}
function nearest(stops, far, limit) { let best = -1, d = limit; stops.forEach((s, i) => { const v = far(s); if (v < d) { d = v; best = i; } }); return best; }
/** A column from the baseline `y0` to its value at `y1`: the data end rounded, the baseline end square. */
function column(x, y0, y1, w) {
  const r = Math.min(4, w / 2, Math.abs(y0 - y1)), s = y1 <= y0 ? 1 : -1;
  return `M${r1(x)} ${r1(y0)}L${r1(x)} ${r1(y1 + s * r)}Q${r1(x)} ${r1(y1)} ${r1(x + r)} ${r1(y1)}L${r1(x + w - r)} ${r1(y1)}Q${r1(x + w)} ${r1(y1)} ${r1(x + w)} ${r1(y1 + s * r)}L${r1(x + w)} ${r1(y0)}Z`;
}
/** The same lying down: from `x0` to its value at `x1`. */
function row(y, x0, x1, h) {
  const r = Math.min(4, h / 2, Math.abs(x1 - x0)), s = x1 >= x0 ? 1 : -1;
  return `M${r1(x0)} ${r1(y)}L${r1(x1 - s * r)} ${r1(y)}Q${r1(x1)} ${r1(y)} ${r1(x1)} ${r1(y + r)}L${r1(x1)} ${r1(y + h - r)}Q${r1(x1)} ${r1(y + h)} ${r1(x1 - s * r)} ${r1(y + h)}L${r1(x0)} ${r1(y + h)}Z`;
}

/** Bars with long names: one row per name, the name beside it. */
function planRows(c, W) {
  const items = [], stops = [], xt = domain(c, true), top = Math.max(Math.abs(xt.lo), Math.abs(xt.hi)), n = c.categories.length, k = c.series.length, stacked = c.type === 'stacked_bar';
  const names = c.categories.map((l) => clip(l, 30)), head = c.y_label || c.unit, labelled = !stacked && n * k <= 14;
  const L = Math.min(200, Math.ceil(Math.max(...names.map((t) => est(t, 12))))) + 12, R = labelled ? 56 : 18, T = c.limits.some((m) => m.label) ? 20 : 6, B = 24 + (head ? 16 : 0);
  const bh = stacked || k === 1 ? 16 : 11, band = (stacked ? bh : k * bh + (k - 1) * 2) + 12, ph = band * n, H = T + ph + B, pw = W - L - R;
  const X = (v) => L + pw * (v - xt.lo) / (xt.hi - xt.lo), base = X(Math.max(xt.lo, Math.min(0, xt.hi)));
  const xlab = tickLabels(xt.ticks, top);
  xt.ticks.forEach((v, i) => { items.push({ t: 'line', x1: r1(X(v)), x2: r1(X(v)), y1: T, y2: T + ph, cls: 'cg' }, { t: 'text', x: r1(X(v)), y: T + ph + 16, text: xlab[i], anchor: 'middle', cls: 'ct' }); });
  if (head) items.push({ t: 'text', x: L + pw / 2, y: H - 4, text: clip(head, 70), anchor: 'middle', cls: 'ct' });
  for (let i = 0; i < n; i++) {
    const y0 = T + band * i, rows = []; let up = 0, tip = base;
    items.push({ t: 'text', x: L - 8, y: r1(y0 + band / 2 + 4), text: names[i], anchor: 'end', cls: 'cl' });
    c.series.forEach((s, j) => {
      const v = s.y[i]; if (v == null) return;
      rows.push({ color: colour(s), name: s.name, value: value(c, v) });
      if (stacked) { const x0 = X(up), x1 = X(up + v); up += v; if (x1 - x0 > 0.2) items.push({ t: 'rect', x: r1(x0 + (up > v ? 2 : 0)), y: r1(y0 + 6), w: r1(Math.max(0.5, x1 - x0 - (up > v ? 2 : 0))), h: bh, fill: colour(s) }); tip = Math.max(tip, x1); return; }
      const y = y0 + 6 + j * (bh + 2), x1 = X(v); items.push({ t: 'path', d: row(y, base, x1, bh), fill: colour(s) }); tip = Math.max(tip, x1);
      if (labelled) items.push({ t: 'text', x: r1(Math.max(x1, base) + 6), y: r1(y + bh / 2 + 4), text: onBar(v), anchor: 'start', cls: 'cv' });
    });
    if (rows.length) stops.push({ x: Math.min(tip, W - R), y: y0 + 4, title: c.categories[i], rows, hl: [{ t: 'rect', x: 0, y: r1(y0), w: W, h: band, cls: 'cb' }] });
  }
  items.push({ t: 'line', x1: r1(base), x2: r1(base), y1: T, y2: T + ph, cls: 'ca' });
  for (const m of c.limits) { const x = r1(X(m.at)); items.push({ t: 'line', x1: x, x2: x, y1: T, y2: T + ph, cls: 'cm' }); if (m.label) items.push({ t: 'text', x, y: T - 6, text: clip(`${m.label} ${short(m.at, top)}`, 40), anchor: x > L + pw * 0.6 ? 'end' : 'start', cls: 'cv' }); }
  const pick = (x, y) => (y < T || y >= T + ph ? -1 : stops.findIndex((s) => y >= s.y - 4 && y < s.y - 4 + band));
  return { W, H, items, stops, pick, flat: true };
}

function planPie(c) {
  const ys = c.series[0].y, total = ys.reduce((a, b) => a + b, 0), S = 190, R = S / 2 - 4, cx = S / 2, cy = S / 2, items = [], stops = [];
  let a = -Math.PI / 2; const ends = [];
  ys.forEach((v, i) => {
    const b = a + (v / total) * Math.PI * 2, mid = (a + b) / 2, color = SERIES[i % SERIES.length], share = (100 * v) / total;
    const d = ys.length === 1 || b - a > Math.PI * 2 - 0.02 ? `M${cx} ${cy - R}A${R} ${R} 0 1 1 ${cx - 0.01} ${cy - R}Z`
      : `M${cx} ${cy}L${r1(cx + R * Math.cos(a))} ${r1(cy + R * Math.sin(a))}A${R} ${R} 0 ${b - a > Math.PI ? 1 : 0} 1 ${r1(cx + R * Math.cos(b))} ${r1(cy + R * Math.sin(b))}Z`;
    items.push({ t: 'path', d, fill: color, gap: ys.length > 1, slice: i });
    stops.push({ x: cx + R * 0.62 * Math.cos(mid), y: cy + R * 0.62 * Math.sin(mid), title: c.categories[i], share: `${share < 0.05 ? '<0.1' : share.toFixed(1)}%`,
      rows: [{ color, name: `${share < 0.05 ? '<0.1' : share.toFixed(1)}%`, value: withUnit(v, c.unit) }], hl: [], slice: i });
    ends.push(b); a = b;
  });
  const pick = (x, y) => { const dx = x - cx, dy = y - cy; if (dx * dx + dy * dy > R * R) return -1; let t = Math.atan2(dy, dx); if (t < -Math.PI / 2) t += Math.PI * 2; const i = ends.findIndex((e) => t <= e); return i < 0 ? ys.length - 1 : i; };
  return { W: S, H: S, items, stops, pick, pie: true };
}

// ------------------------------------------------------------------ the page

const NS = 'http://www.w3.org/2000/svg';
const el = (tag, cls, t) => { const e = document.createElement(tag); if (cls) e.className = cls; if (t != null) e.textContent = t; return e; };
function shape(it) {
  const e = document.createElementNS(NS, it.t), set = (k, v) => { if (v != null) e.setAttribute(k, v); };
  if (it.t === 'line') { set('x1', it.x1); set('y1', it.y1); set('x2', it.x2); set('y2', it.y2); }
  else if (it.t === 'rect') { set('x', it.x); set('y', it.y); set('width', it.w); set('height', it.h); set('fill', it.fill); }
  else if (it.t === 'circle') { set('cx', it.cx); set('cy', it.cy); set('r', it.r); set('fill', it.fill || 'none'); if (it.ring) { set('stroke', SURFACE); set('stroke-width', 1.5); } if (it.stroke) { set('stroke', it.stroke); set('stroke-width', 1.5); } }
  else if (it.t === 'path') { set('d', it.d); set('fill', it.fill || 'none'); set('opacity', it.opacity); if (it.stroke) { set('stroke', it.stroke); set('stroke-width', it.width); set('stroke-linejoin', 'round'); set('stroke-linecap', 'round'); } if (it.gap) { set('stroke', SURFACE); set('stroke-width', 2); set('stroke-linejoin', 'round'); } }
  else if (it.t === 'text') { set('x', it.x); set('y', it.y); set('text-anchor', it.anchor); e.textContent = it.text; }
  if (it.cls) e.setAttribute('class', it.cls);
  if (it.slice != null) e.dataset.slice = it.slice;
  return e;
}
const typeWord = (c) => ({ bar: 'Bar', stacked_bar: 'Stacked bar', line: 'Line', area: 'Area', pie: 'Pie', scatter: 'Scatter' })[c.type];

/** Draws `c` into `box` (emptied first). `toggle(slot)`: the legend's names become switches (a table's chart). */
const widthFor = (box) => Math.max(260, Math.min(640, box.clientWidth || (parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--col')) || 670) - 30));
/** Draws again when the room for the chart changes: a scaled drawing has labels too small or too large. */
function follow(box, again) { new ResizeObserver(() => { if (box.clientWidth && box.drawn && Math.abs(widthFor(box) - box.drawn) > 8) again(); }).observe(box); }
function paint(box, c, { toggle = null, all = null, hidden = null } = {}) {
  // drawn for the width it gets: a drawing that is scaled down has labels nobody can read
  const P = plan(c, box.drawn = widthFor(box)), plot = el('div', 'cplot' + (P.pie ? ' pie' : '')), svg = document.createElementNS(NS, 'svg'), hl = document.createElementNS(NS, 'g'), tip = el('div', 'ctip');
  tip.setAttribute('role', 'status'); tip.setAttribute('aria-live', 'polite');
  svg.setAttribute('viewBox', `0 0 ${P.W} ${P.H}`); svg.setAttribute('role', 'img'); svg.setAttribute('tabindex', '0');
  svg.setAttribute('aria-label', `${typeWord(c)} chart${c.title ? ': ' + c.title : ''}. ${c.type === 'pie' ? c.categories.join(', ') : c.series.map((s) => s.name).join(', ')}. Arrow keys read the values.`);
  svg.append(...P.items.map(shape), hl); tip.hidden = true; plot.append(svg, tip);
  const legend = all || c.series, key = el('div', 'ckey');
  if (P.pie) {
    key.classList.add('parts');
    P.stops.forEach((s) => { const r = el('div'), sw = el('i'); sw.style.background = s.rows[0].color; r.append(sw, el('span', '', s.title), el('b', '', s.share), el('em', '', s.rows[0].value)); key.append(r); });
  } else if (legend.length > 1) for (const s of legend) {
    const off = hidden?.has(s.slot), r = el(toggle ? 'button' : 'span', off ? 'off' : ''), sw = el('i'); sw.style.background = colour(s); r.append(sw, el('span', '', s.name));
    if (toggle) { r.type = 'button'; r.setAttribute('aria-pressed', String(!off)); r.title = off ? `Show ${s.name}` : `Hide ${s.name}`; r.onclick = () => toggle(s.slot); }
    key.append(r);
  }
  let at = -1;
  const show = (i) => {
    if (i === at) return; at = i; hl.replaceChildren();
    for (const p of svg.querySelectorAll('[data-slice]')) p.setAttribute('opacity', i < 0 || +p.dataset.slice === P.stops[i].slice ? 1 : 0.45);
    if (i < 0) { tip.hidden = true; return; }
    const s = P.stops[i]; hl.append(...s.hl.map(shape));
    tip.replaceChildren(el('span', '', s.title), ...s.rows.map((r) => { const d = el('div'), sw = el('i'); sw.style.background = r.color; d.append(sw, el('b', '', r.value), el('em', '', r.name)); return d; }));
    tip.hidden = false;
    const b = svg.getBoundingClientRect(); tip.style.maxWidth = `${Math.max(120, b.width)}px`;
    const x = (s.x / P.W) * b.width, y = (s.y / P.H) * b.height, tw = tip.offsetWidth, th = tip.offsetHeight;
    const clipTop = svg.closest('.say')?.getBoundingClientRect().top ?? -Infinity, above = b.top + y - th - 10 >= clipTop;      // the reply box cuts what leaves it
    tip.style.left = `${Math.max(0, Math.min(x - tw / 2, Math.max(0, b.width - tw)))}px`; tip.style.top = `${above ? y - th - 10 : y + 14}px`;
  };
  const point = (e) => { const b = svg.getBoundingClientRect(); return b.width ? P.pick(((e.clientX - b.left) / b.width) * P.W, ((e.clientY - b.top) / b.height) * P.H) : -1; };
  svg.addEventListener('pointermove', (e) => show(point(e))); svg.addEventListener('pointerdown', (e) => show(point(e)));
  svg.addEventListener('pointerleave', () => show(-1)); svg.addEventListener('blur', () => show(-1));
  svg.addEventListener('keydown', (e) => { const n = P.stops.length; if (!n) return;
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); show(Math.min(n - 1, at + 1)); } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); show(Math.max(0, at < 0 ? 0 : at - 1)); }
    else if (e.key === 'Home') { e.preventDefault(); show(0); } else if (e.key === 'End') { e.preventDefault(); show(n - 1); } else if (e.key === 'Escape' && at >= 0) { e.stopPropagation(); show(-1); } });
  box.replaceChildren(...(P.pie ? [plot, key] : key.childNodes.length ? [key, plot] : [plot]));
  box.classList.toggle('pie', !!P.pie);
}

/** A finished chart (the agent's file) as a figure. */
export function chartEl(c) {
  const fig = el('figure', 'chart'), box = el('div', 'cbox');
  if (c.title) fig.append(el('figcaption', '', c.title));
  fig.append(box); paint(box, c); follow(box, () => paint(box, c));
  if (c.caption) fig.append(el('p', 'cnote', c.caption));
  for (const n of c.notes) fig.append(el('p', 'cnote', n));
  if (c.source) fig.append(el('p', 'cnote src', `Source: ${c.source}`));
  return fig;
}

/** The chart of a table (`fromTable`): its type can be switched and each series hidden. A table that is not all
 *  numbers in one unit starts closed, behind one button. */
export function tableChartEl(base, onResize = () => {}) {
  const fig = el('figure', 'chart of-table'), bar = el('div', 'ctypes'), box = el('div', 'cbox'), note = el('p', 'cnote'), hidden = new Set();
  let type = typesFor(base)[0], open = base.clean;
  if (!type) return null;
  function draw() {
    // the buttons are made anew: focus goes back to the same button of the same row (type row or legend), never by name alone
    const at = document.activeElement, row = bar.contains(at) ? bar : box.contains(at) ? box : null, opener = !!at?.hasAttribute?.('aria-expanded');
    const all = (r) => [...r.querySelectorAll('button')], i = row ? all(row).indexOf(at) : -1, name = at?.textContent;
    paintAll();
    if (row) (opener ? all(bar).find((b) => b.hasAttribute('aria-expanded')) : all(row).find((b) => b.textContent === name && !b.hasAttribute('aria-expanded')) || all(row)[i])?.focus();
  }
  function paintAll() {
    const types = typesFor(base, hidden); if (!types.includes(type)) type = types[0];
    const opener = el('button', '', open ? 'Hide chart' : 'Show as chart'); opener.type = 'button'; opener.setAttribute('aria-expanded', String(open)); opener.onclick = () => { open = !open; draw(); onResize(); };
    bar.replaceChildren(...(open ? types.map((t) => { const b = el('button', '', TYPE_NAMES[t]); b.type = 'button'; b.setAttribute('aria-pressed', String(t === type)); b.onclick = () => { type = t; draw(); onResize(); }; return b; }) : []), opener);
    fig.classList.toggle('shut', !open); box.hidden = note.hidden = !open; if (!open) { box.replaceChildren(); return; }
    const c = make(base, type, hidden);
    paint(box, c, { all: type === 'pie' ? null : base.series, hidden, toggle: base.series.length > 1 ? (slot) => { if (hidden.has(slot)) hidden.delete(slot); else if (hidden.size < base.series.length - 1) hidden.add(slot); draw(); onResize(); } : null });
    const notes = [...c.notes, ...(base.skipped.length ? [`Not drawn, another unit or scale: ${base.skipped.join(', ')}.`] : [])]; note.textContent = notes.join(' '); note.hidden = !notes.length;
  }
  fig.append(bar, box, note); draw(); follow(box, draw);
  return fig;
}

/** A table element of a rendered reply -> `fromTable`'s answer. */
export function fromTableEl(table) {
  const cells = (tr) => [...tr.children].map((c) => c.textContent);
  const head = table.tHead?.rows[0], rows = [...table.tBodies].flatMap((b) => [...b.rows]);
  if (!head || !rows.length || table.tHead.rows.length !== 1) return null;
  // a merged cell or a short row shifts the columns after it: such a table is not charted
  if ([head, ...rows].some((r) => r.children.length !== head.children.length || [...r.children].some((c) => c.rowSpan > 1 || c.colSpan > 1))) return null;
  return fromTable(cells(head), rows.map(cells));
}
/** What tells one table of a reply from another: its cells, kept apart. */
export function tableKey(table) {
  return [...table.rows].map((r) => [...r.cells].map((c) => c.textContent).join('\u241f')).join('\u241e');
}
