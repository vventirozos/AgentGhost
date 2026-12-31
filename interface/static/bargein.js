// Talk over a spoken reply (2026-11-07, operator: "interrupt the ai mid sentence").
// The microphone listens only while a reply to a voice message is being spoken.
// Hearing speech pauses the reply; words cut it and go to the agent, while a cough
// or an empty transcript lets it carry on.
//
// No DOM and no browser audio here: the page hands in the microphone and the audio
// frames, so all of this runs under node in tests/test_interface_bargein.py.

export const BARGE_DEFAULTS = {
    calibrateMs: 300,    // measure the room (and any speaker bleed) before listening
    startMs: 220,        // voiced this long before it counts as someone talking
    endMs: 900,          // silence this long ends the utterance
    maxMs: 60000,        // one utterance, at most
    prerollMs: 500,      // kept up to the trigger, its own frames included: the first word
    minVoicedMs: 280,    // a trigger alone (256 ms in a browser) is a cough; "wait" measured 341
    minRms: 0.012,       // never trigger below this, however quiet the room
    maxFloor: 0.02,      // someone already talking at open must not read as "the room"
    ratio: 3.5,          // this far above the room counts as voiced
    endRatio: 0.5,       // the bar drops once talking: the reply's bleed stopped at the pause
    maxEndBar: 0.02,     // however loud the room was while the reply played
    stallMs: 1500,       // no frames this long while capturing: the browser suspended audio
};

export function rms(samples) {
    if (!samples || !samples.length) return 0;
    let sum = 0;
    for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
    return Math.sqrt(sum / samples.length);
}

// feed() one frame's level and length; returns 'start', 'end' or null.
export function createSpeechDetector(options = {}) {
    const o = { ...BARGE_DEFAULTS, ...options };
    let phase = 'calibrate', elapsed = 0, levelTime = 0, floor = 0;
    let run = 0, silence = 0, voiced = 0, total = 0, bar = 0;
    const threshold = () => Math.max(o.minRms, floor * o.ratio);
    return {
        voicedMs: () => voiced,
        reachedLimit: () => total >= o.maxMs,
        feed(level, ms) {
            if (phase === 'calibrate') {
                levelTime += level * ms;
                elapsed += ms;
                if (elapsed >= o.calibrateMs) {
                    floor = Math.min(o.maxFloor, levelTime / elapsed);
                    phase = 'listen';
                }
                return null;
            }
            if (phase === 'listen') {
                if (level > threshold()) {
                    run += ms;
                    if (run >= o.startMs) {
                        phase = 'speech';
                        bar = Math.min(threshold() * o.endRatio, o.maxEndBar);
                        voiced = run;
                        total = run;
                        silence = 0;
                        return 'start';
                    }
                } else {
                    run = Math.max(0, run - ms);
                    floor = Math.min(o.maxFloor, floor + (level - floor) * 0.02);
                }
                return null;
            }
            if (phase === 'speech') {
                total += ms;
                if (level > bar) {
                    voiced += ms;
                    silence = 0;
                } else {
                    silence += ms;
                }
                if (silence >= o.endMs || total >= o.maxMs) {
                    phase = 'done';
                    return 'end';
                }
            }
            return null;
        },
    };
}

// One mono PCM clip as a 16-bit WAV: /api/stt takes it as it takes a recording.
export function encodeWav(frames, sampleRate) {
    const count = frames.reduce((n, f) => n + f.length, 0);
    const buffer = new ArrayBuffer(44 + count * 2);
    const view = new DataView(buffer);
    const text = (at, s) => { for (let i = 0; i < s.length; i++) view.setUint8(at + i, s.charCodeAt(i)); };
    text(0, 'RIFF');
    view.setUint32(4, 36 + count * 2, true);
    text(8, 'WAVE');
    text(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    text(36, 'data');
    view.setUint32(40, count * 2, true);
    let at = 44;
    for (const frame of frames) {
        for (let i = 0; i < frame.length; i++, at += 2) {
            const s = Math.max(-1, Math.min(1, frame[i]));
            view.setInt16(at, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        }
    }
    return buffer;
}

// Twin of core/queued_messages.py is_stop_word: a stop said with no turn running
// only ends the speech, so it must not start a new turn. The table in the test
// runs both.
const _STOP_RE = /^(?:stop|cancel|abort|σταματα|σταματησε|ακυρο|ακυρωσε)[\s.!]*$/;
export function isStopWord(text) {
    const folded = String(text || '').normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().trim();
    return _STOP_RE.test(folded);
}

// A sound that is no word: "Mm.", "Uh.", "Hm.", "Mhm.". Alone it is not sent and does not stop a reading.
// The one place that decides it, for both pages and the Mac app. "Yes", "yeah", "no", "ok" and "stop" are words.
const _WORDLESS_RE = /^(?:m{2,}|h+m+|m+h+m+|u+h+(?:m+|u+h+)?|u+m+|e+r+m*|e+h+|a+h+|u+g+h+|h+u+h+)$/;
export function isWordless(text) {
    const said = String(text || '').normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
    return said.length > 0 && said.every((w) => _WORDLESS_RE.test(w));
}

// One listening session at a time. Callbacks, all optional except where used:
//   openMic(onFrame) -> Promise<{close()}>   onFrame(samples, sampleRate)
//   onListening(bool)       the microphone opened or closed
//   onSpeechStart()         someone is talking: pause the reply
//   onUtterance(wav, reachedLimit)  they stopped, or hit maxMs: transcribe this
//   onShort()               too short to be words: resume the reply
//   onMicError(error)       no microphone: the reply simply carries on
// now() is the clock for finishIfStalled.
export function createBargeIn({ openMic, onListening, onSpeechStart, onUtterance, onShort, onMicError, options, now = Date.now }) {
    const o = { ...BARGE_DEFAULTS, ...(options || {}) };
    let state = 'closed', session = 0, mic = null, detector = null;
    let preroll = [], capture = [], lastFrameAt = 0, rate = 0;

    const shut = () => {
        session += 1;
        const was = state;
        state = 'closed';
        preroll = [];
        capture = [];
        detector = null;
        if (mic) {
            try { mic.close(); } catch (_) { /* already gone */ }
            mic = null;
        }
        if (was !== 'closed' && onListening) onListening(false);
    };

    const finish = (dropShort = false) => {
        const voiced = detector.voicedMs();
        const reachedLimit = detector.reachedLimit();
        const frames = capture;
        const sampleRate = rate;
        shut();
        if (voiced < o.minVoicedMs) {
            if (onShort && !dropShort) onShort();
        } else if (onUtterance) {
            onUtterance(encodeWav(frames, sampleRate), reachedLimit);
        }
    };

    const onFrame = (samples, sampleRate) => {
        if (state !== 'listening' && state !== 'capturing') return;
        lastFrameAt = now();
        rate = sampleRate;
        const ms = samples.length / sampleRate * 1000;
        if (state === 'capturing') {
            capture.push(samples);
        } else {
            preroll.push(samples);
            let held = preroll.reduce((n, f) => n + f.length, 0) / sampleRate * 1000;
            while (preroll.length > 1 && held - preroll[0].length / sampleRate * 1000 >= o.prerollMs) {
                held -= preroll[0].length / sampleRate * 1000;
                preroll.shift();
            }
        }
        const event = detector.feed(rms(samples), ms);
        if (event === 'start') {
            capture = preroll;
            preroll = [];
            state = 'capturing';
            if (onSpeechStart) onSpeechStart();
        } else if (event === 'end') {
            finish();
        }
    };

    return {
        state: () => state,
        isCapturing: () => state === 'capturing',
        // The operator pressed the button mid-sentence: what was said so far still counts.
        // dropShort: too short to be words, and the caller wants no resume from it.
        finishNow({ dropShort = false } = {}) {
            if (state === 'capturing') finish(dropShort);
        },
        finishIfStalled() {
            if (state === 'capturing' && now() - lastFrameAt >= o.stallMs) finish();
        },
        async open() {
            if (state !== 'closed') return;
            state = 'opening';
            const mine = ++session;
            let opened = null;
            try {
                opened = await openMic(onFrame);
            } catch (error) {
                if (mine !== session) return;
                state = 'closed';
                if (onMicError) onMicError(error);
                return;
            }
            if (mine !== session) {
                // closed while the permission or the stream was pending
                try { opened.close(); } catch (_) { /* already gone */ }
                return;
            }
            mic = opened;
            detector = createSpeechDetector(o);
            state = 'listening';
            if (onListening) onListening(true);
        },
        close: shut,
    };
}

// Words that were said and could not be written down at once: how long they may still be used.
export const KEPT = {
    freshMs: 120000,    // sent by themselves until this long after they were said
    goneMs: 600000,     // until then they are written down for the owner to send; after it they are given up
    laterMs: 15000,     // asked about again after 1, 2, 4 … seconds, at most this many
    alone: 3,           // a recording that failed so often while the service wrote down others is broken itself
};
/** The one age limit of everything that is sent by itself. By the clock on the wall: a hidden page and a sleeping computer count no steps. */
export const tooLate = (at) => Date.now() - at > KEPT.freshMs;
// These answers are about the clip itself (too long, unreadable): the same clip gets the same answer again.
const _CLIP_REFUSED = [400, 413, 415, 422];

/** Everything that was said and is not sent yet, oldest first: sentences of a conversation and recordings of the held button.
 *  One list, one way out (flush), one way to drop it (forget). An entry: {at: when it was said, text | hear() -> Promise<text>, place, quiet: a recording, so many failures before it is told, over(): it is not asked about any more}.
 *  on = {send(text, entry), tray?(text, entry): too old to be sent by itself (without it such words are given up),
 *        kept(entry, error, first): it failed and is asked about again; first: of this outage, gone(entry, error): given up,
 *        stops(text): it ends what was said before it, hold(): somebody is talking, which may be such a word} */
export function createKept(on) {
    let list = [], outage = false, worked = 0;
    const age = (k) => Date.now() - k.at, has = (k) => list.includes(k), out = (k) => { list = list.filter((x) => x !== k); };
    const fresh = (k) => !tooLate(k.at), gone = (k) => age(k) > (on.tray ? KEPT.goneMs : KEPT.freshMs);
    const giveUp = (k, e) => { out(k); k.over?.(); on.gone(k, e || k.error || new Error('It took too long, so it was not sent.')); };
    /** An answer came, for whatever was asked: the service works, and what waits is asked about at once. */
    function works() { worked++; outage = false; for (const k of list) k.next = 0; }
    function failed(k, e) {
        k.n++; k.error = e;
        if (worked > k.seen && k.n > 1) k.alone++;
        k.seen = worked;
        if (_CLIP_REFUSED.includes(e?.status) || k.quiet && k.alone >= KEPT.alone) { giveUp(k, e); return flush(); }
        k.next = Date.now() + Math.min(KEPT.laterMs, 1000 * 2 ** (k.n - 1));
        if (k.n < (k.quiet || 1)) return;
        const first = !outage && !k.told; outage = k.told = true; on.kept(k, e, first);
    }
    const forget = (at, but) => { const old = list.filter((k) => k.at <= at && k !== but); for (const k of old) { out(k); k.over?.(); } return old.length; };
    const written = (k, t) => { k.text = String(t || '').trim(); if (on.stops?.(k.text)) forget(k.at, k); };
    function ask(k) {
        k.busy = true;
        return k.hear().then((t) => { works(); if (!has(k)) return; k.busy = false; written(k, t); flush(); },
            (e) => { if (!has(k)) return; k.busy = false; failed(k, e); });
    }
    /** In the order it was said, and only when all of it is known: the last of it may be "stop". What is too old to be sent holds nothing up. */
    function flush() {
        const waits = new Set(list.filter((k) => k.text === undefined && fresh(k)).map((k) => k.place));
        for (const k of list) {
            if (!has(k)) continue;                             // sending one may have dropped the others ("stop")
            if (gone(k)) { giveUp(k); continue; }
            if (k.text === undefined) continue;
            if (fresh(k) && (waits.has(k.place) || on.hold?.())) { k.late = true; continue; }
            out(k);
            if (fresh(k)) k.result = on.send(k.text, k); else if (k.text) on.tray(k.text, k);
        }
    }
    return {
        /** error: it was asked about already, and that failed. Gives what `send` gave, or a promise while it is asked about. */
        add(k, error) {
            Object.assign(k, { n: 0, alone: 0, seen: worked, next: 0, busy: false, late: !!error }); list.push(k);
            if (error) return failed(k, error);
            if (k.text === undefined) { flush(); return has(k) ? ask(k) : undefined; }      // it may be too old already
            written(k, k.text); flush(); return k.result;
        },
        works,
        /** The owner gives it up, up to what was said at `at`: an answer that is still on its way finds nothing to send. */
        forget: (at = Infinity) => forget(at),
        size: () => list.length,
        /** The page's clock. Its steps only wake this; every time is read from the wall. */
        tick() {
            if (!list.length) return;
            flush();
            if (on.hold?.() || list.filter((k) => k.busy).length > 1) return;
            const k = list.find((x) => x.text === undefined && !x.busy && Date.now() >= x.next); if (k) { k.late = true; ask(k); }
        },
    };
}
