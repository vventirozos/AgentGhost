"""Ghost AI, the Mac app (2026-12-23): its side of a spoken conversation, `Resources/voice.js`, run under node on the
same bundle the app runs in JavaScriptCore. The microphone, the transcriber and the agent are made up; all text is
fictional. Each test names a world where it would fail."""
import json
import subprocess
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "interface" / "externals" / "screen_app"

HARNESS = r"""
const log = [], H = { speaking: false, working: false, sounding: false, aloud: '', lastReply: '', wasRead: true, dictating: false, refuse: false }; let answers = [];
const host = { openMic: () => { log.push('mic'); return H.refuse ? Promise.reject({ name: 'NotAllowedError', message: 'No microphone access.' }) : 'Desk Mic'; },
  silence: () => log.push('silence'), dictating: () => H.dictating, refused: () => log.push('refused'), closeMic: () => log.push('mic closed'),
  hear: () => Promise.resolve(answers.length ? answers.shift() : { text: '', ended: true }),
  speaking: () => H.speaking, sounding: () => H.sounding, working: () => H.working, aloud: () => H.aloud, lastReply: () => H.lastReply, wasRead: () => H.wasRead,
  send: (t) => { log.push('send:' + t); H.working = true; },      // the app marks the request as running before it returns
  add: (t) => log.push('add:' + t), cancel: () => log.push('cancel'),
  hush: () => { if (H.speaking) log.push('hush'); H.speaking = false; }, mute: () => log.push('mute'), pause: () => {}, duck: () => {},
  chime: (up) => log.push(up ? 'chime up' : 'chime down'), note: (t) => log.push('note:' + t), changed: () => {}, retry: () => log.push('retry') };
const V = createVoice(host);
const tick = () => new Promise((r) => setTimeout(r));
const sound = async (ms, level) => { for (let t = 0; t < ms; t += 32) { V.frame(new Float32Array(512).fill(level), 16000); V.tick(.032); await tick(); } };
const quiet = (ms) => sound(ms, .001);
const say = async (text, ended = true) => { answers.push({ text, ended }); for (let t = 0; t < 900; t += 320) { await sound(288, .1); await sound(32, .002); } await quiet(1200); };
const reading = async (text) => { H.speaking = H.sounding = true; H.aloud = H.lastReply = text; await quiet(300); };
"""


def run(script):
    bundle = subprocess.run([str(APP / "bundle.sh")], capture_output=True, text=True, check=True).stdout
    code = bundle + HARNESS + "(async () => {" + script + "\nconsole.log(JSON.stringify({log, state: V.state(), left: V.left()}));process.exit(0);})();"
    done = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    out["all"] = out["log"]
    out["log"] = [x for x in out["log"] if x not in ("mic", "mute", "silence")]      # the tests below name the ones they mean
    return out


WAKE = "V.setWake(true); await quiet(400);"


def test_the_bundle_is_one_plain_script():
    bundle = subprocess.run([str(APP / "bundle.sh")], capture_output=True, text=True, check=True).stdout
    assert "createConversation" in bundle and "createVoice" in bundle and "function _speechLive" in bundle
    assert not [line for line in bundle.splitlines() if line.startswith(("import ", "export "))]


def test_hey_ghost_sends_the_request_and_other_talk_does_not():
    out = run(WAKE + "await say('Dinner is ready, come down.'); await say('Hey Ghost, what time is it?');")
    assert out["log"] == ["send:What time is it?"] and out["state"] == "waiting"


def test_stop_over_the_reading_ends_it_and_ghost_listens_for_the_next_words():
    """Operator 12-23: "stop still opens a window"."""
    out = run(WAKE + "await reading('Once there was a lighthouse.'); await say('Stop.'); await quiet(100); log.push(V.state()); await say('The one about the island.');")
    assert out["log"] == ["hush", "chime up", "listening", "send:The one about the island."]


def test_thanks_over_the_reading_ends_it_and_nothing_more():
    out = run(WAKE + "await reading('Once there was a lighthouse.'); await say('Ok, thanks.'); await say('Dinner is ready.');")
    assert out["log"] == ["hush"] and out["state"] == "waiting"


def test_talking_over_the_reading_is_not_sent_and_opens_the_window():
    out = run(WAKE + "await reading('Once there was a lighthouse.'); await say('No, wait, that is not what I meant.'); await quiet(100); log.push(V.state());")
    assert out["log"] == ["hush", "chime up", "listening"] and out["left"] is not None


def test_a_cough_lets_the_reading_go_on():
    out = run(WAKE + "await reading('Once there was a lighthouse.'); await say('Yeah.'); await say('Mm.');")
    assert not [x for x in out["log"] if not x.startswith("note:Heard")] and out["state"] == "waiting"


def test_words_said_while_ghost_works_are_added_and_stop_cancels():
    out = run(WAKE + "H.working = true; await say('Hey Ghost, and make it short.'); await say('Hey Ghost, stop.');")
    assert out["log"] == ["add:And make it short.", "cancel"]


def test_the_talk_button_needs_no_phrase_and_ends_by_itself_only_when_clicked():
    out = run("V.talk(); await quiet(400); await say('What is the weather?'); H.working = false; log.push(V.state()); V.talk(); await quiet(50); log.push(V.state());")
    assert out["log"] == ["send:What is the weather?", "listening", "mic closed", "off"]


def test_the_window_after_a_reply_closes_with_a_tone():
    out = run(WAKE + "await say('Hey Ghost, what time is it?'); await quiet(500); log.push(V.state()); H.working = false; H.lastReply = 'It is ten.'; await quiet(200); log.push(V.state()); await quiet(10200);")
    assert out["log"] == ["send:What time is it?", "waiting", "chime up", "listening", "chime down"] and out["state"] == "waiting"


def test_what_is_read_aloud_follows_the_dashboards_rule():
    out = run("log.push(_speechLive('Here is **the plan**. First, open `a.py` and', false).chunks, _speechChunks('Done. See you.'));")
    assert out["log"] == [["Here is the plan."], ["Done.", "See you."]]


def test_a_refused_microphone_turns_hey_ghost_off_instead_of_asking_forever():
    """Review: the note came back every 15 s with the switch still on."""
    out = run("H.refuse = true; V.setWake(true); await quiet(300); V.again(false); await quiet(300); V.again(false); await quiet(300);")
    assert out["all"].count("mic") == 1 and out["all"].count("refused") == 1 and "retry" not in out["all"]
    assert len([x for x in out["all"] if x.startswith("note:")]) == 1 and out["state"] == "off"


def test_dictated_words_are_never_read_as_commands():
    """Review: "stop" said into the question box stopped the running request."""
    out = run(WAKE + "H.working = true; H.dictating = true; V.talk(); await quiet(200); await say('Stop.');")
    assert out["log"] == ["chime up", "send:Stop."] or out["log"] == ["send:Stop."]


def test_ending_the_reading_silences_the_reply_and_a_new_request_only_cuts_it():
    """Review: one flag did both, so a reply was never read after an addition. `silence` = this reply is over;
    `mute` = the rest of what is being written (the app reads again from the agent's next step)."""
    over = run(WAKE + "await reading('Once there was a lighthouse.'); await say('Ok, thanks.');")
    assert "silence" in over["all"] and "mute" not in over["all"]
    more = run(WAKE + "H.working = true; await say('Hey Ghost, and make it short.');")
    assert "mute" in more["all"] and "silence" not in more["all"]
