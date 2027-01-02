"""Ghost AI, the Mac app (2026-12-23): its side of a spoken conversation, `Resources/voice.js`, run under node on the
same bundle the app runs in JavaScriptCore. The microphone, the transcriber and the agent are made up; all text is
fictional. Each test names a world where it would fail."""
import json
import subprocess
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "interface" / "externals" / "screen_app"

HARNESS = r"""
let clock = 1e12; Date.now = () => clock;
const log = [], H = { speaking: false, working: false, sounding: false, aloud: '', lastReply: '', wasRead: true, dictating: false, refuse: false, loud: false }; let answers = [];
const host = { began: () => H.began || 0, openMic: () => { log.push('mic'); return H.refuse ? Promise.reject({ name: 'NotAllowedError', message: 'No microphone access.' }) : 'Desk Mic'; },
  loud: () => H.loud, silence: () => log.push('silence'), dictating: () => H.dictating, refused: () => log.push('refused'), closeMic: () => log.push('mic closed'),
  hear: () => Promise.resolve(answers.length ? answers.shift() : { text: '', ended: true }),
  speaking: () => H.speaking, sounding: () => H.sounding, working: () => H.working, aloud: () => H.aloud, lastReply: () => H.lastReply, wasRead: () => H.wasRead,
  send: (t, eyes) => { log.push((eyes ? 'eyes:' : 'send:') + t); H.working = true; H.began = clock; },      // the app marks the request as running before it returns
  add: (t, eyes) => log.push((eyes ? 'eyes+' : 'add:') + t), fell: () => log.push('fell'), cancel: () => { log.push('cancel'); if (H.stops) { H.working = false; V.stopped(); } },
  hush: () => { if (H.speaking) log.push('hush'); H.speaking = false; }, mute: () => log.push('mute'), pause: () => {}, duck: () => {},
  chime: (up) => log.push(up ? 'chime up' : 'chime down'), note: (t) => log.push('note:' + t), changed: () => {}, retry: () => log.push('retry') };
const V = createVoice(host);
const tick = () => new Promise((r) => setTimeout(r));
const sound = async (ms, level) => { for (let t = 0; t < ms; t += 32) { clock += 32; V.frame(new Float32Array(512).fill(level), 16000); V.tick(.032); await tick(); } };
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


def test_never_mind_after_cutting_the_reading_off_closes_the_listening():
    """Operator 12-23: "after I interrupt it, if I say nothing or nevermind I want it to stop listening". Fails where
    the word is sent to the agent as a request, or where the window stays open."""
    for word in ("Never mind.", "Nevermind.", "Nothing.", "No, nothing, thanks.", "Not now."):
        out = run(WAKE + "await reading('Once there was a lighthouse.'); await say('Stop.'); await quiet(100); log.push(V.state()); await say(%r); log.push(V.state()); await say('Dinner is ready.');" % word)
        assert out["log"] == ["hush", "chime up", "listening", "chime down", "waiting"], (word, out["log"])


def test_never_mind_after_cutting_off_a_question_is_still_no_answer():
    """The reply that was cut off ended in a question: the owner stopped it, so "nothing" answers nothing."""
    out = run(WAKE + "await reading('Shall I go on with the story?'); await say('Stop.'); await quiet(100); await say('Nothing.');")
    assert out["log"] == ["hush", "chime up", "chime down"] and out["state"] == "waiting"


def test_nothing_in_the_window_after_a_reply_closes_it_unless_ghost_asked():
    after = WAKE + "await say('Hey Ghost, what time is it?'); await quiet(500); H.working = false; H.lastReply = %r; await quiet(200); log.push(V.state()); await say('Nothing.');"
    out = run(after % "It is ten.")
    assert out["log"] == ["send:What time is it?", "chime up", "listening", "chime down"] and out["state"] == "waiting"
    out = run(after % "It is ten. Anything else?")
    assert out["log"] == ["send:What time is it?", "chime up", "listening", "send:Nothing."]


def test_forget_that_is_a_request_ghost_can_forget_things():
    """Review 12-23: "forget it" closed the listening, and "forget that" after a fact never reached the agent."""
    for word in ("Forget that.", "Forget it."):
        out = run(WAKE + "await say('Hey Ghost, my flight is on the fifth.'); await quiet(500); H.working = false; H.lastReply = 'Noted.'; await quiet(200); await say(%r);" % word)
        assert out["log"][-1] == "send:" + word, out["log"]


def test_a_request_that_begins_with_never_mind_is_a_request():
    out = run(WAKE + "await reading('Once there was a lighthouse.'); await say('Stop.'); await quiet(100); await say('Never mind the story, what time is it?');")
    assert out["log"] == ["hush", "chime up", "send:Never mind the story, what time is it?"]


def test_the_talk_button_then_never_mind_closes_the_microphone():
    out = run("V.talk(); await quiet(400); await say('Never mind.'); await quiet(50);")
    assert out["log"] == ["mic closed"] and out["state"] == "off"


def test_through_loudspeakers_no_word_interrupts_the_reading():
    """Operator 12-23: with loudspeakers the microphone hears Ghost itself, "impossible to use". In speakers mode
    nothing said over the reading counts: not talk, not "stop", not "Hey Ghost". Fails where any of them ends it."""
    loud = WAKE + "H.loud = true; await reading('Once there was a lighthouse.'); "
    for words in ("No, wait, that is not what I meant.", "Stop.", "Hey Ghost, what time is it?", "Once there was a lighthouse."):
        out = run(loud + "await say(%r); log.push(H.speaking ? 'still reading' : 'ended');" % words)
        assert out["log"] == ["still reading"] and out["state"] == "waiting", (words, out["log"])
    # the same words with headphones do end it: the mode is what made the difference
    out = run(WAKE + "await reading('Once there was a lighthouse.'); await say('Stop.'); log.push(H.speaking ? 'still reading' : 'ended');")
    assert "ended" in out["log"]


def test_esc_interrupts_the_reading_through_loudspeakers_and_ghost_listens():
    out = run(WAKE + "H.loud = true; await reading('Once there was a lighthouse.'); V.interrupt(); H.sounding = false; await quiet(600); log.push(V.state()); await say('The one about the island.');")
    assert out["log"] == ["hush", "chime up", "listening", "send:The one about the island."]


def test_esc_with_nothing_being_read_does_nothing():
    out = run(WAKE + "H.loud = true; V.interrupt(); await quiet(300);")
    assert out["log"] == [] and out["state"] == "waiting"


def test_after_the_reading_through_loudspeakers_hey_ghost_is_heard_again():
    out = run(WAKE + "H.loud = true; await reading('Once there was a lighthouse.'); H.speaking = H.sounding = false; await quiet(1500); await say('Hey Ghost, what time is it?');")
    assert [x for x in out["log"] if x.startswith("send:")] == ["send:What time is it?"]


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


ANSWERED = "await quiet(500); H.working = false; H.wasRead = true; H.lastReply = 'It says so.'; await quiet(300);"


def test_only_the_fixed_opening_looks_at_the_screen():
    """Operator 12-30. Fails where another wording takes a picture nobody asked for, or where the opening does not."""
    for t in ("Look at my screen, what is this error?", "Please look at my screen. What is this?", "Can you look at the screen and tell me what this means?", "Could you please look at this screen: is it right?",
              "Look at my monitor, what is this?", "Look at my display and tell me what is wrong.",
              "Look at my screen, name this font.", "Look at my screen name this font.", "Look at my monitor, name this font.", "Look at my screen: settings are open, what now?"):
        assert run(WAKE + "await say(%r);" % ("Hey Ghost, " + t))["log"] == ["eyes:" + t], t
    for t in ("What is on my screen?", "Look at my screen time for this week.", "Look at my screenshots folder.", "Why does he look at my screen all day?", "Look at the weather.",
              "Look at this monitor, is it worth the price?", "Look at my monitor settings.", "Look at my display name.", "Look at my monitor's settings.", "Look at my monitor\u2019s settings.", "Look at my display case.", "Look at my monitor script.", "Look at my monitoring setup."):
        assert run(WAKE + "await say(%r);" % ("Hey Ghost, " + t))["log"] == ["send:" + t], t


def test_the_opening_alone_listens_for_the_question():
    out = run(WAKE + "await say('Hey Ghost, look at my screen.'); log.push(V.state()); await say('What is this error?');")
    assert [x for x in out["log"] if not x.startswith("note:")] == ["chime up", "listening", "eyes:What is this error?"]
    out = run(WAKE + "await say('Hey Ghost, look at my screen.'); await quiet(11000); await say('What is this error?');")
    assert [x for x in out["log"] if not x.startswith("note:")] == ["chime up", "chime down"] and out["state"] == "waiting"


def test_a_follow_up_stays_with_the_screen_until_hey_ghost_begins_something_else():
    """The last case is the phrase said while Ghost listens without it: it was taken for a question about the screen."""
    begin = WAKE + "await say('Hey Ghost, look at my screen, what is this?');" + ANSWERED
    out = run(begin + "await say('And the one below it?');" + ANSWERED + "await say('Hey Ghost, what time is it?');" + ANSWERED + "await say('And in Athens?');")
    assert [x for x in out["log"] if not x.startswith("chime")] == ["eyes:Look at my screen, what is this?", "eyes:And the one below it?", "send:What time is it?", "send:And in Athens?"]
    out = run(begin + "await quiet(11000); await say('Hey Ghost, what time is it?');")
    assert out["log"][-1] == "send:What time is it?"


def test_someone_who_begins_just_before_the_window_opens_is_in_it():
    out = run(WAKE + "await say('Hey Ghost, look at my screen, what is this?'); await quiet(500); H.working = false; await reading('It is a map.');"
              "answers.push({text: 'And the one below it?', ended: true}); await sound(96, .1); H.speaking = H.sounding = false; await sound(700, .1); await quiet(1500);")
    assert out["log"][-1] == "eyes:And the one below it?", out["log"]


def test_with_the_talk_button_a_follow_up_has_twenty_seconds():
    talk = "V.talk(); await quiet(400); await say('Look at my screen, what is this?');" + ANSWERED
    assert run(talk + "await say('And below it?');")["log"][-1] == "eyes:And below it?"
    assert run(talk + "await quiet(21000); await say('What time is it?');")["log"][-1] == "send:What time is it?"
    assert run(talk + "V.talk(); await quiet(200); V.talk(); await quiet(400); await say('What time is it?');")["log"][-1] == "send:What time is it?"


def test_a_question_about_the_screen_heard_too_late_takes_no_picture():
    """The transcriber was down: the words come later, and the screen shows something else by then."""
    out = run(WAKE + "await say('Hey Ghost, look at my screen, what is this?');" + ANSWERED + "const h = host.hear; host.hear = () => Promise.reject(new Error('down'));"
              "await sound(600, .1); await quiet(9000); host.hear = () => Promise.resolve({ text: 'And the one below it?', ended: true }); await quiet(60000);")
    assert not [x for x in out["log"][1:] if x.startswith(("eyes", "send"))] and any("too late to look" in x for x in out["log"]), out["log"]


def test_said_while_ghost_works_each_goes_its_own_way():
    out = run(WAKE + "await say('Hey Ghost, look at my screen, what is this?'); await say('Hey Ghost, what is the weather?'); await say('Hey Ghost, look at my screen, and this?');")
    assert out["log"] == ["eyes:Look at my screen, what is this?", "add:What is the weather?", "eyes+Look at my screen, and this?"]


def test_words_for_the_question_box_are_never_a_look():
    out = run("H.dictating = true; V.talk(); await quiet(400); await say('Look at my screen, what is this?');")
    assert out["log"] == ["send:Look at my screen, what is this?"]


def test_a_new_conversation_ends_the_questions_about_the_screen():
    out = run(WAKE + "await say('Hey Ghost, look at my screen, what is this?');" + ANSWERED + "V.fresh(); await say('And below it?');")
    assert out["log"][-1] == "send:And below it?"


def test_after_a_stopped_request_nothing_is_listened_to():
    """Review 12-30: Esc left the window open, and "Dinner is ready" took a picture. Also after "stop"."""
    ask = WAKE + "await say('Hey Ghost, look at my screen, what is this?');"
    out = run(ask + "H.working = false; V.forget(); V.stopped(); await quiet(300); log.push(V.state()); await say('Dinner is ready, come down.');")
    assert out["log"] == ["eyes:Look at my screen, what is this?", "waiting"], out["log"]
    talk = "H.stops = true; V.talk(); await quiet(400); await say('Look at my screen, what is this?'); await say('Stop.'); await say('What time is it?');"
    assert run(talk)["log"] == ["eyes:Look at my screen, what is this?", "cancel", "send:What time is it?"]


def test_the_opening_alone_and_no_question_leaves_nothing_behind():
    """Review 12-30: "and tomorrow?" after the weather took a picture."""
    out = run(WAKE + "await say('Hey Ghost, what is the weather?'); await say('Hey Ghost, look at my screen.'); await quiet(11000);" + ANSWERED + "await say('And tomorrow?');")
    assert out["log"][-1] == "send:And tomorrow?", out["log"]


def test_the_opening_alone_works_after_a_long_quiet():
    """Review 12-30: the quiet before the phrase was counted as time to ask, so the listening closed at once."""
    for ms in (7000, 15000, 40000):
        out = run(WAKE + "await quiet(%d); await say('Hey Ghost, look at my screen.'); await quiet(5000); await say('What is this error?');" % ms)
        assert [x for x in out["log"] if not x.startswith("note:")] == ["chime up", "eyes:What is this error?"], (ms, out["log"])


def test_with_the_talk_button_the_opening_alone_listens_too():
    out = run("V.talk(); await quiet(15000); await say('Look at my screen.'); await quiet(3000); await say('What is this error?');")
    assert [x for x in out["log"] if not x.startswith("note:")] == ["chime up", "eyes:What is this error?"]


def test_a_kept_follow_up_does_not_lose_its_mark_to_a_later_hey_ghost():
    """Review 12-30: one flag for all sentences, so a private follow-up went into the remembered conversation."""
    out = run(WAKE + "V.talk(); await quiet(400); await say('Look at my screen, what is this?');" + ANSWERED +
              "let down = true; host.hear = () => down ? Promise.reject(new Error('down')) : Promise.resolve(answers.length ? answers.shift() : { text: '', ended: true });"
              "await sound(600, .1); await quiet(4000); down = false; answers = [{ text: 'Hey Ghost, what time is it?', ended: true }, { text: 'And the one below it?', ended: true }]; await sound(700, .1); await quiet(8000);")
    assert not [x for x in out["log"] if "below" in x and x.startswith(("send", "add", "eyes"))], out["log"]
    assert any("too late to look" in x for x in out["log"]) and any(x.endswith(":What time is it?") for x in out["log"]), out["log"]


def test_with_hey_ghost_switched_off_the_whole_phrase_is_understood():
    out = run("V.talk(); await quiet(400); await say('Hey Ghost, look at my screen, what is this?');")
    assert out["log"] == ["eyes:Look at my screen, what is this?"]


def test_typed_messages_go_where_the_button_says_and_nothing_is_listened_to_after_them():
    """Operator 12-30: a field under the reply, "look at my screen should work there as well"."""
    out = run(WAKE + "V.typed('What time is it?', false);" + ANSWERED + "log.push(V.state()); V.typed('And this?', true);" + ANSWERED + "log.push(V.state()); V.typed('Hey Ghost, look at my screen, what is it?', false); log.push(String(V.typed('Look at my screen.', false)));")
    assert out["log"] == ["send:What time is it?", "waiting", "eyes:And this?", "waiting", "eyes:Look at my screen, what is it?", "false"]


def test_typing_ends_the_time_to_answer_by_voice():
    out = run(WAKE + "await say('Hey Ghost, what is this?');" + ANSWERED + "log.push(V.state()); V.typed('Tell me more', false); log.push(V.state()); await say('Dinner is ready.');")
    assert out["log"] == ["send:What is this?", "chime up", "listening", "send:Tell me more", "waiting"], out["log"]


def test_point_to_and_point_at_look_at_the_screen_too():
    """Operator 12-30: "Point at error" went out as an ordinary request, and Ghost said it cannot see the screen."""
    for t in ("Point at error.", "Point to the word error.", "Can you point to the Save button?", "Please, point at the last line.", "Point add error.", "And point to the word normal.", "Now look at my screen, what is it?"):
        assert run(WAKE + "await say(%r);" % ("Hey Ghost, " + t))["log"] == ["eyes:" + t], t
    for t in ("Point me to a good article about ferries.", "What is the point to all this?", "Point to point ferries, are there any?", "Point at which water boils?", "Pointing to the left is rude?", "Point two is wrong."):
        assert run(WAKE + "await say(%r);" % ("Hey Ghost, " + t))["log"] == ["send:" + t], t
    out = run(WAKE + "await say('Hey Ghost, point to.'); await say('The Save button.');")
    assert out["log"][0] != "send:Point to." and out["log"][-1] == "eyes:The Save button.", out["log"]
    assert run(WAKE + "V.typed('point to the word error', false);")["log"] == ["eyes:point to the word error"]
    # §5CI: a file or an earlier answer goes along: never with a picture, and the bare opening is an ordinary message then
    for t in ("point to the word error", "look at my screen"):
        assert run(WAKE + f"V.typed('{t}', true, true);")["log"] == [l.replace("hello", t) for l in run(WAKE + "V.typed('hello', false);")["log"]]
