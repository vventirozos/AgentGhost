// The app's side of a spoken conversation: what the dashboard's ui.js does around converse.js, without a page.
// build.sh puts bargein.js and converse.js before this file, their `import`/`export` words taken out, and the app runs
// the three in JavaScriptCore; tests/test_ghost_ai_voice.py runs the same text under node. No timers and no browser here:
// the host (Voice.swift) feeds the microphone's frames and its clock, and does everything that makes a sound or a request.
//
// host = { openMic() -> Promise<name>, closeMic(), hear(wavBytes, turn) -> Promise<{text, ended}>,
//          speaking(), sounding(), working(), aloud() -> the last sentences read, lastReply() -> text, wasRead(),
//          send(text), add(text) (to the request that runs), cancel(), hush(), pause(on), duck(on),
//          mute() (the rest of what is being written is not read; the agent's next step is), silence() (nothing more of
//          this reply is read), dictating() (the words go to a text field: no rule reads them), refused() (no microphone
//          permission: "Hey Ghost" goes off), chime(up), note(text), changed(), retry() }
function createVoice(host) {
  const READ_MS = 10000, TEXT_MS = 20000, MISSES = 3;
  let chat = false, cutIn = false, misses = 0, wakes = false, frame = null, lost = null, told = false;
  // Ghost's last words were a question: "ok, thanks" is the answer to it
  const asks = () => !host.working() && /[?;]\W*$/.test(String(host.lastReply() || '').trim());
  const lastPart = (t) => (String(t).match(/[^.!?…,]+/g) || []).filter((x) => /\p{L}/u.test(x)).at(-1) || '';

  // what was said, by where things stand: a request, an addition to the one that runs, or only the end of the reading
  function said(t) {
    if (isStopWord(t)) { if (host.working()) host.cancel(); else host.hush(); return false; }
    const e = endWord(t);
    if (e && (e === 'thanks' ? !asks() : host.speaking() || !host.working() && !asks())) {
      if (host.speaking()) { host.silence(); host.hush(); return false; }
      if (C.left() != null) host.chime(false);
      return host.working() && chat;
    }
    const working = host.working(); host.mute(); host.hush();
    if (working) host.add(t); else host.send(t);
    return true;
  }

  const on = {
    openMic: (f, l) => { frame = f; lost = l; return Promise.resolve(host.openMic()).then((name) => ({ name: String(name || ''), close: () => host.closeMic() })); },
    hear: (wav) => host.hear(new Uint8Array(wav), true),
    speaking: () => !!host.speaking(), working: () => !!host.working(), deaf: () => misses >= MISSES,
    tag: () => ({ aloud: String(host.aloud() || '') }), speech() { host.pause(true); host.changed(); return on.tag(); },
    nothing(i) { if (i.over && ++misses === MISSES) host.note('The microphone seems to hear the loudspeakers. Stop this reply with the button; headphones avoid it.'); host.pause(false); host.changed(); },
    words(t, i) {
      if (i.over && i.after < TALK.echoMs && !isStopWord(t) && !endsReading(t, i.tag.aloud) && isEcho(t, i.tag.aloud)) { host.note('That sounded like Ghost’s own voice, so it was not sent.'); on.nothing(i); return false; }
      host.pause(false);
      if (host.dictating()) { host.send(t); chat = false; host.changed(); return; }       // "stop" too is only a word there
      chat = said(t) && i.once; host.changed();
    },
    error(e, start, sofar) {
      host.pause(false);
      // without the permission there is nothing to try again: the switch goes off, and says why
      if (start && wakes && e && e.name === 'NotAllowedError') { wakes = false; host.refused(); }
      if (start && wakes && e && e.name !== 'NotAllowedError') { if (!told) host.note(String(e.message || e) + ' Ghost keeps trying.'); told = true; host.changed(); return; }
      host.note(start ? String(e && e.message || e) : 'That could not be written down: ' + String(e && e.message || e)); host.changed();
    },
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
    window() { if (cutIn) return READ_MS; if (!chat || host.working() || host.speaking()) return 0; return host.wasRead() ? READ_MS : TEXT_MS; },
    opened(early) { chat = cutIn = false; misses = 0; if (!early) host.chime(true); host.changed(); },
    // the bare phrase gets a sound; with a request behind it the answer is the sign
    woke(bare) { misses = 0; cutIn = false; if (bare) { host.mute(); host.hush(); host.chime(true); } host.changed(); },
    dead(name) { host.note((name || 'The microphone') + ' gives only silence. It may be muted: choose another one.'); },
    closed(why, awake, timed) {
      host.pause(false); cutIn = false;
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
    tick(seconds) { C.tick(seconds); },
    micLost() { if (lost) lost(); },
    /** "Hey Ghost" on or off: on, the microphone opens and waits for the phrase. */
    setWake(v) { wakes = !!v; told = false; if (wakes) { if (!C.on() && !C.asleep()) C.open(true); } else if (!C.on()) C.shut(); host.changed(); },
    /** The app tries again after a failure, or with another microphone. */
    again(fresh) { if (fresh && (C.asleep() || !C.on())) C.shut(); if (wakes && !C.on() && !C.asleep()) C.open(true); },
    /** The Talk button: start listening now, or end the conversation (what was said so far still counts). */
    talk() { misses = 0; told = false; if (C.on()) { C.close(true); return; } C.open(); host.changed(); },
    /** Esc: stop listening without sending. */
    drop() { if (C.on()) C.close(false); },
    /** 'off', 'waiting' (for the phrase), 'listening', 'hearing' */
    state: () => C.capturing() ? 'hearing' : C.live() ? 'listening' : C.asleep() ? 'waiting' : 'off',
    left: () => C.left(), level: () => C.level(), mic: () => C.name(),
  };
}
