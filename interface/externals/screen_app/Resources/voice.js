// The app's side of a spoken conversation: what the dashboard's ui.js does around converse.js, without a page.
// build.sh puts bargein.js and converse.js before this file, their `import`/`export` words taken out, and the app runs
// the three in JavaScriptCore; tests/test_ghost_ai_voice.py runs the same text under node. No timers and no browser here:
// the host (Voice.swift) feeds the microphone's frames and its clock, and does everything that makes a sound or a request.
//
// host = { openMic() -> Promise<name>, closeMic(), hear(wavBytes, turn) -> Promise<{text, ended}>,
//          speaking(), sounding(), working(), aloud() -> the last sentences read, lastReply() -> text, wasRead(),
//          send(text, eyes), add(text, eyes) (to the request that runs; eyes: the question is about the screen), cancel(), hush(), pause(on), duck(on),
//          mute() (the rest of what is being written is not read; the agent's next step is), silence() (nothing more of
//          this reply is read), dictating() (the words go to a text field: no rule reads them), refused() (no microphone
//          permission: "Hey Ghost" goes off), began() -> when the last request was sent (Date.now()), chime(up), fell() (the tone of something that failed), note(text), changed(), retry() }
// "Nothing", "never mind": said when Ghost listens and nothing is wanted after all. Only when it is all that was said:
// "never mind the weather, what time is it" is a request. No "forget it": Ghost can forget things, and that asks for it.
const NO_MORE = /^(?:(?:no|nah|oh|ah|ok|okay|well|actually|sorry) )*(?:(?:nothing|never ?mind|it s nothing|it is nothing|leave it|not now)(?: (?:it|that|then|now|really|thanks|thank you|sorry))*(?: |$))+$/;
function wantsNothing(text) { return NO_MORE.test(words(text).join(' ').replace(/^ghost | ghost$/g, '')); }

// "Look at my screen, ..." ("my monitor", "my display"; "this monitor" may be one in a shop) and "Point to ... / point at ...": the ways a spoken question gets a picture of the screen.
// Only at the start, and only these wordings: every other one would be a guess, and a wrong guess takes a picture nobody
// asked for. ("Point add error" is how "point at error" gets written down.) Not "point me to a good article", "point to point", "point at which water boils".
const LOOK = /^\W*(?:(?:please|can you|could you|and|now)\W+)*(?:look at (?:(?:my|the|this) screen(?![\p{L}\p{N}])(?!\W+(?:time|saver|shots?|recordings?)(?![\p{L}\p{N}]))|my (?:monitor|display)(?![\p{L}\p{N}])(?!(?:['’]s)?\s+(?:settings?|name|stand|arm|cable|case|cabinet|ads?|script|logs?)(?![\p{L}\p{N}])))|point (?:to|at|add)(?![\p{L}\p{N}])(?!\W+(?:point|which|note|remember|consider)(?![\p{L}\p{N}])))/iu;
const looksAt = (t) => LOOK.test(t), onlyLooks = (t) => looksAt(t) && !words(t.replace(LOOK, '')).some((w) => w !== 'please' && w !== 'ghost');

function createVoice(host) {
  // of something said earlier: the reply is not started again under somebody who talks now
  const goOn = () => { if (!C.capturing()) host.pause(false); };
  let keeps = false;      // the note says that something is kept
  const dropped = () => { if (keeps && !C.waiting()) { keeps = false; host.note('What you said was dropped.'); } };
  const READ_MS = 10000, TEXT_MS = 20000, MISSES = 3;
  let chat = false, cutIn = false, cutOff = false, over = false, misses = 0, wakes = false, frame = null, lost = null, told = false;
  // A question about the screen stays with it: what is said in the time to answer is the next one (a new picture, no
  // phrase again), until "Hey Ghost" or the Talk button begins something else.
  // calm: when Ghost last worked or read. It is decided when the talk begins, not when its words are known
  let look = false, phrase = false, calm = 0, resting = null;
  // the opening alone was said. wants: a time to ask is to open; armed: when it did. It counts for that time only
  let wants = false, armed = 0;
  // what was just written down behind the phrase, also where the phrase was not needed: by its words, because an older
  // sentence may be written down in the middle of a newer one
  let called = [];
  const byName = (t) => afterWake(t) !== null || called.some((x) => x && t.startsWith(x));
  const follows = () => !phrase && (look && (host.working() || host.speaking() || Date.now() - calm <= TEXT_MS) || !!armed && Date.now() - armed <= TEXT_MS);
  // Ghost's last words were a question: "ok, thanks" is the answer to it
  const asks = () => !host.working() && /[?;]\W*$/.test(String(host.lastReply() || '').trim());
  const lastPart = (t) => (String(t).match(/[^.!?…,]+/g) || []).filter((x) => /\p{L}/u.test(x)).at(-1) || '';

  // what was said, by where things stand: a request, an addition to the one that runs, or only the end of the reading
  // i.at: when it was said. It may have waited: what began after that is none of its business (null: nothing was done)
  function said(t, i) {
    if ((isStopWord(t) || endWord(t) || i.late && wantsNothing(t)) && (i.past || host.began() > i.at)) return null;
    if (isStopWord(t)) { if (host.working()) host.cancel(); else { host.elsewhere(); host.hush(); } return false; }
    // nothing is wanted: the listening ends, with its sound, and whatever runs goes on. After the owner cut the reading
    // off Ghost asked nothing; else "nothing" may be the answer to its question, and that is sent
    if (wantsNothing(t) && (cutOff || !asks())) { if (host.speaking()) { host.silence(); host.hush(); } if (C.left() != null) host.chime(false); over = true; return false; }
    const e = endWord(t);
    if (e && (e === 'thanks' ? !asks() : host.speaking() || !host.working() && !asks())) {
      if (host.speaking()) { host.silence(); host.hush(); return false; }
      if (C.left() != null) host.chime(false);
      return host.working() && chat;
    }
    const own = afterWake(t); if (own !== null && looksAt(own)) t = own;      // (with "Hey Ghost" switched off nobody took the phrase away)
    const eyes = looksAt(t) || !!(i.tag && i.tag.eyes) && !byName(t);
    // the screen is another one by now: no picture of it
    if (eyes && i.late) { host.note('Heard too late to look at the screen, ask again: “' + t + '”'); host.fell(); return false; }
    if (onlyLooks(t)) { phrase = false; host.mute(); host.hush(); if (i.once) wants = true; else { armed = Date.now(); host.chime(true); } host.note('What do you want to know about your screen?'); return null; }      // (what runs keeps its own time to answer)
    const working = host.working(); host.mute(); host.hush();
    look = eyes; phrase = false; armed = 0;
    if (working) host.add(t, eyes); else host.send(t, eyes);
    return true;
  }

  const on = {
    openMic: (f, l) => { frame = f; lost = l; return Promise.resolve(host.openMic()).then((name) => ({ name: String(name || ''), close: () => host.closeMic() })); },
    hear: (wav) => Promise.resolve(host.hear(new Uint8Array(wav), true)).then((r) => { const x = afterWake(String(r && r.text || '').trim()); if (x) called.push(x); return r; }),
    speaking: () => !!host.speaking(), working: () => !!host.working(), loud: () => !!(host.loud && host.loud()),
    // through loudspeakers the microphone hears the reply itself: while it is read, and for a moment after, no sound
    // starts anything. Not "stop", not "Hey Ghost": the owner's Esc does (interrupt, below)
    deaf: () => misses >= MISSES || on.loud(),
    // box: these words are for the question box, also when they are written down late
    tag() { const a = C.asleep(), g = { aloud: String(host.aloud() || ''), box: !!host.dictating(), eyes: !a && follows() }; called = []; if (a) resting = g; return g; }, speech() { host.pause(true); host.changed(); return on.tag(); },
    nothing(i) { if (i.over && ++misses === MISSES) host.note('The microphone seems to hear the loudspeakers. Stop this reply with the button, and set “Ghost is heard through” to Speakers in Settings.'); host.pause(false); host.changed(); },
    words(t, i) {
      if (i.over && i.after < TALK.echoMs && !isStopWord(t) && !endsReading(t, i.tag.aloud) && isEcho(t, i.tag.aloud)) { host.note('That sounded like Ghost’s own voice, so it was not sent.'); on.nothing(i); return false; }
      host.pause(false);
      if (!C.waiting()) keeps = false;
      const box = !!(i.tag && i.tag.box);
      if (box && !host.dictating()) { host.note('For the question box, heard late: “' + t + '”'); host.changed(); return; }
      if (box || host.dictating() && !i.late) { host.send(t); chat = false; host.changed(); return; }       // "stop" too is only a word there
      const c = said(t, i); if (c !== null) chat = c && i.once;
      // a conversation begun with the Talk button has no window that ends by itself: "never mind" ends it
      if (over) { over = false; if (!i.once && C.on()) C.close(false); }
      host.changed();
    },
    error(e, start, sofar) {
      if (!start) { goOn(); keeps = false; }
      // without the permission there is nothing to try again: the switch goes off, and says why
      if (start && wakes && e && e.name === 'NotAllowedError') { wakes = false; host.refused(); }
      if (start && wakes && e && e.name !== 'NotAllowedError') { if (!told) host.note(String(e.message || e) + ' Ghost keeps trying.'); told = true; host.changed(); return; }
      host.note(start ? String(e && e.message || e) : 'That could not be written down: ' + String(e && e.message || e)); host.changed();
    },
    // its sound is not lost: converse.js asks again, and `words` comes when it worked
    kept(e, first) { goOn(); keeps = true; if (first) host.note('That could not be written down yet: ' + String(e && e.message || e).replace(/\.$/, '') + '. Ghost keeps it and sends it when it can.'); host.changed(); },
    unheard(e) { host.note('“Hey Ghost” does not work now: ' + String(e && e.message || e).replace(/\.$/, '') + '. Ghost goes on trying.'); host.fell(); },
    standby: () => wakes, ignore: () => false,
    sounding: () => !!host.sounding(), mine: (t) => t.trim().split(/\s+/).length > 2 && isEcho(t, String(host.aloud() || '')), duck: (v) => host.duck(!!v),
    // talking over the reading needs no phrase. It ends the reading only: the work goes on, and nothing of it is sent.
    // After "ok, thanks" that is all; after "stop" or anything else Ghost listens for what is wanted instead
    quiet(t, stayed, apart) {
      if (!host.speaking()) return;
      const reply = String(host.aloud() || ''), echo = t.trim().includes(' ') && !endWord(t) && isEcho(t, reply); if (echo) apart = false;
      if (endsReading(t, reply) || apart && (endWord(t) || likeStop(t))) { if ((endWord(t) || endWord(lastPart(t))) === 'thanks') chat = chat && asks(); else { cutIn = true; chat = false; } }
      else if (talkedOver(t, reply, stayed, apart)) cutIn = true;
      else { if (/\p{L}/u.test(t) && !(t.trim().includes(' ') && isEcho(t, reply))) host.note('Heard “' + (t.length > 60 ? t.slice(0, 60) + '…' : t) + '” and read on'); return; }
      host.silence(); host.hush(); return true;
    },
    window() { if (wants || cutIn) return READ_MS; if (!chat || host.working() || host.speaking()) return 0; return host.wasRead() ? READ_MS : TEXT_MS; },
    // (who began just before the window opened is in it)
    opened(early) { phrase = false; armed = wants ? Date.now() : 0; chat = chat && wants; wants = false; if (early && resting) resting.eyes = follows(); cutOff = cutIn; cutIn = false; misses = 0; if (!early) host.chime(true); host.changed(); },
    // the bare phrase gets a sound; with a request behind it the answer is the sign
    woke(bare) { phrase = true; wants = false; armed = 0; misses = 0; cutIn = false; if (bare) { host.mute(); host.hush(); host.chime(true); } host.changed(); },
    dead(name) { host.note((name || 'The microphone') + ' gives only silence. It may be muted: choose another one.'); },
    closed(why, awake, timed) {
      host.pause(false); cutIn = cutOff = false; armed = 0;
      if (why === 'reading') chat = true; else if (why === 'owner' || !host.working()) chat = false;
      if (why === 'idle' && timed) host.chime(false);
      if (wakes) { if (!C.asleep()) host.retry(); if (why === 'lost' && awake) host.note('The microphone went away. Ghost listens again when it is back.'); }
      else if (why === 'idle') host.note('The microphone is off: nobody spoke for three minutes.');
      else if (why === 'lost') host.note('The microphone went away, so the conversation ended.');
      host.changed();
    },
  };
  const C = createConversation(on);
  return {
    /** A frame of the microphone, and the clock (seconds since the last call). */
    frame(samples, rate) { if (frame) frame(samples, rate); },
    tick(seconds) { if (host.working() || host.speaking()) calm = Date.now(); C.tick(seconds); },
    micLost() { if (lost) lost(); },
    /** "Hey Ghost" on or off: on, the microphone opens and waits for the phrase. */
    setWake(v) { wakes = !!v; told = false; if (wakes) { if (!C.on() && !C.asleep()) C.open(true); } else if (!C.on()) C.shut(); host.changed(); },
    /** The app tries again after a failure, or with another microphone. */
    again(fresh) { if (fresh && (C.asleep() || !C.on())) C.shut(); if (wakes && !C.on() && !C.asleep()) C.open(true); },
    /** The Talk button: start listening now, or end the conversation (what is being said still counts, what waited does not). */
    talk() { misses = 0; told = false; if (C.on()) { C.forget(); dropped(); C.close(true); return; } phrase = true; C.open(); host.changed(); },
    /** Esc while Ghost reads through loudspeakers, where words cannot: the reading ends and Ghost listens for what is
     *  wanted instead, as after "stop" said over it. Whatever the agent works on goes on. */
    interrupt() { if (!host.speaking()) return; if (C.asleep()) cutIn = true; chat = false; host.silence(); host.hush(); host.changed(); },
    /** Typed under the reply. eyes: with a picture of the screen, as the button beside the field says; the opening always
     *  is. plain: something goes along that is no matter for a picture (a file, an earlier answer), so never with one. Nothing is listened to after it: who types does not talk. False: only the opening was typed, the question is missing. */
    typed(t, eyes, plain) {
      const own = afterWake(t); if (own !== null && looksAt(own)) t = own;
      if (!plain && onlyLooks(t)) return false;
      if (C.left() != null) C.close(false);      // the time to answer by voice is over
      eyes = !plain && (!!eyes || looksAt(t)); look = eyes; phrase = wants = chat = false; armed = 0;
      const working = host.working(); host.mute(); host.hush();
      if (working) host.add(t, eyes); else host.send(t, eyes);
      return true;
    },
    /** A new conversation: what is said next is not about the screen. */
    fresh() { look = wants = false; armed = 0; },
    /** The request was stopped: nobody waits for an answer, so nothing is listened to after it, least of all for the screen. */
    stopped() { look = wants = chat = false; armed = 0; },
    /** Stop listening without sending. all: also what waits to be written down. */
    drop(all) { if (all) { C.drop(); dropped(); } if (C.on()) C.close(false); },
    /** Esc, the bar's button, a new conversation: nothing said until now is sent. The listening goes on. */
    forget() { C.drop(); dropped(); },
    /** 'off', 'waiting' (for the phrase), 'listening', 'hearing' */
    state: () => C.capturing() ? 'hearing' : C.live() ? 'listening' : C.asleep() ? 'waiting' : 'off',
    left: () => C.left(), level: () => C.level(), mic: () => C.name(),
  };
}
