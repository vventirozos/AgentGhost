// §4RB: the reasoning-effort selector beside Send.
//
// Shown only while the agent's /api/health says the switch is on
// (GHOST_REASONING_EFFORT=1 — the 27B); hidden, it is reset to the default so a
// stale choice is never sent. status.js announces every health result as a
// `ghost-health` window event (detail = the health object, null when the
// agent did not answer — then the selector is left as it is).
//
// The choice rides the chat body as `reasoning_effort`; the interface turns
// it into the X-Ghost-Effort header.
//
// §4WD (operator: "remove default, default is high"): there is no "Default"
// entry. The selector starts on the model server's own level (health's
// `reasoning_effort_default`; medium until it is known) and follows
// it until the user picks a level. Unpicked, nothing is sent, as "Default"
// did; a pick equal to the server's KNOWN level sends nothing either, so the
// prompt the server already holds is not re-read.

export const EFFORT_LEVELS = ['low', 'medium', 'high', 'xhigh'];

// §4WD: the levels are named as the live model names them. The agent's
// health carries `reasoning_effort_names` (agent level → the model's word:
// Qwen4 has no "medium", its middle level is "high"); the option VALUES stay
// the agent's levels. A level the model does not have is hidden. Without the
// names (an older agent) the page's own labels stay.
const EFFORT_WORDS = { low: 'Low', medium: 'Med', high: 'High', xhigh: 'X-high' };

export function effortLabel(word) {
    const w = String(word || '').trim().toLowerCase();
    return EFFORT_WORDS[w] || (w ? w[0].toUpperCase() + w.slice(1) : '');
}

// The levels the live model has (all of them until health names them).
function effortLevels(sel) {
    const l = sel && sel.ghostLevels;
    return Array.isArray(l) && l.length ? l : EFFORT_LEVELS;
}

// §4YK: how many of the icon's four bars a level fills — by the model's own word, so Qwen4's
// "High" (the agent's medium) fills three like every other "High"; a word of its own: the level's place.
function barsFor(level, word) {
    const at = EFFORT_LEVELS.indexOf(String(word).trim().toLowerCase());
    return String((at < 0 ? EFFORT_LEVELS.indexOf(level) : at) + 1);
}

export function effortBars(sel) {
    const opt = Array.from((sel && sel.options) || []).find(o => o.value === sel.value);
    return Number(opt && opt.dataset && opt.dataset.bars) || EFFORT_LEVELS.indexOf(sel && sel.value) + 1;
}

export function applyEffortNames(sel, names) {
    if (!sel || !names || typeof names !== 'object' || Array.isArray(names)) return;
    const word = l => (typeof names[l] === 'string' ? names[l].trim() : '');
    const have = EFFORT_LEVELS.filter(word);
    if (!have.length) return;
    sel.ghostLevels = have;
    for (const opt of Array.from(sel.options || [])) {
        if (!EFFORT_LEVELS.includes(opt.value)) continue;
        const w = word(opt.value);
        opt.hidden = opt.disabled = !w;
        opt.textContent = w ? effortLabel(w) : '';          // (a browser that shows hidden options: no second "High")
        if (w && opt.dataset) opt.dataset.bars = barsFor(opt.value, w);
    }
    // a selection on a level the model does not have → the server's own level, not picked
    if (!have.includes(String(sel.value || ''))) { sel.ghostPicked = false; sel.value = effortDefault(sel); }
}

export const EFFORT_FALLBACK = 'medium';

// The level shown while the user has picked none: the server's own level as
// last known; before any is known, the middle level (or, on a model without
// one, a level it has).
export function effortDefault(sel) {
    const have = effortLevels(sel);
    const d = sel && sel.ghostDefault;
    if (have.includes(d)) return d;
    return have.includes(EFFORT_FALLBACK) ? EFFORT_FALLBACK : have[have.length - 1];
}

// §4WD review: "the user picked this level" is its own fact (a `change` event),
// not "the value differs from the server's level" — a pick stays when the
// server's level moves onto it and off again; and the server's level is only
// trusted while health KNOWS it (`reasoning_effort_default` is "" right after
// a restart): a pick is then sent as picked, never swallowed as "the default".
export function pickEffort(sel) {
    if (sel) sel.ghostPicked = true;
}

export function applyEffortSelector(sel, health) {
    if (!sel || !health) return;
    const on = health.reasoning_effort === true;
    sel.classList.toggle('hidden', !on);
    if (!on) { sel.ghostPicked = false; sel.value = effortDefault(sel); return; }
    const d = health.reasoning_effort_default;
    sel.ghostKnown = EFFORT_LEVELS.includes(d);
    if (sel.ghostKnown) sel.ghostDefault = d;          // unknown: the last known level stays on show
    applyEffortNames(sel, health.reasoning_effort_names);
    if (!sel.ghostPicked || !effortLevels(sel).includes(String(sel.value || ''))) {
        sel.ghostPicked = false;
        sel.value = effortDefault(sel);
    }
}

export function effortForPayload(sel) {
    if (!sel || sel.classList.contains('hidden') || !sel.ghostPicked) return '';
    const v = String(sel.value || '');
    if (!effortLevels(sel).includes(v)) return '';
    return sel.ghostKnown && v === sel.ghostDefault ? '' : v;   // the server's own level: nothing to send
}

export function initEffortSelector(doc = document, win = window) {
    const sel = doc.getElementById('effort-select');
    if (sel && sel.addEventListener) sel.addEventListener('change', () => pickEffort(sel));
    win.addEventListener('ghost-health', ev => applyEffortSelector(sel, ev && ev.detail));
    applyEffortSelector(sel, win.__ghostHealth || null);   // a poll that landed before this ran
    return sel;
}
