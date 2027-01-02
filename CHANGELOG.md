# Changelog

What changed in Ghost, in plain language, newest first. One entry per deploy (or per day when
several small changes went out together). The agent reads this file through
`introspect(action="changes")`, beside the record of which code files each deploy changed.

Format: a `## YYYY-MM-DD — Title` heading, then a few lines saying what changed and what it means
for the owner. The section code at the end points to the full record in PROJECT_JOURNAL.md.
Entries before 2026-12-08 were written afterwards from that journal.

## 2027-01-02 — Chess Coach is back

- You can play chess against Ghost again, or against Stockfish (8 levels), where Ghost gives a hint when you ask for one. It is a project of its own, and the board runs as a kept app on the labs host, so every device shows the same game.
- Ghost chooses its moves itself; there is no engine behind it. When it cannot answer, the page says so.
- The old app's code was gone, so this one is newly written. Old games are not in it.
- For this, an app on the labs host can hold a token that opens the game routes of the agent and nothing else. (§5CK)

## 2027-01-02 — Ghost AI 0.9.1: much less power while it waits

- The app used 15 to 23% of a processor core while nothing happened. It drew its windows again ten times a second: with "Hey Ghost" on at every change of the room's noise, and also whenever the reply window was simply open. Now only the small meter and the sound wave are drawn, and only while you can see them.
- The loudspeaker is released ten seconds after the last sound. Before, it stayed open until the app was closed. The open microphone ("Hey Ghost") still costs a little and keeps the Mac awake. (§5CJ)

## 2027-01-02 — Ghost AI 0.9: everything you need is in the reply window

- ⌃⌥G opens the reply window ready to type. It now has New, a microphone, a + for files, Open in Chat, and a pin that keeps it open. The small window has a field too, and a click on its cloud brings the replies back.
- Closing the window no longer stops a request: a separate red button does. When the reply comes, the ghost in the menu bar gets a red dot, and the panel shows which window has it.
- An answer about your screen can go on in the remembered conversation: "Continue in chat" adds it to your next message. Until you send that, nothing is kept.
- A failed request stays in the window with "Try again". A long reply stays open for as long as it takes to read. "Read aloud" in another box no longer closes the window.
- The lit eye means "goes with a picture" in every box. The window is always dark. With the chat window open, the menu bar has Settings, Hide, Minimize and Quit. (§5CI)

## 2027-01-02 — Ghost AI 0.8.1: the reply window can be made small

- The order in the reply window is now: the controls, the cloud, the replies.
- A new button beside the close button hides the replies and makes the window small: only the controls and the cloud, for a corner of the screen. It remembers its own place and stays until you close it. The same button brings the replies back. (§5CH)

## 2027-01-02 — Ghost AI 0.8: the cloud is part of the reply window

- The cloud has no window of its own any more: it is the top part of the app's reply window and hides with it. Drag the cloud or the line under it and the whole window moves; it opens there next time.
- "Cloud" in the app's panel is now an on/off switch, remembered. Off, the cloud is not loaded at all and its graphics memory is given back.
- Opened from the panel, the reply window stays until you close it. Opened by your voice, it still leaves by itself after a while. (§5CH)

## 2027-01-02 — Ghost reads whole conversations for its notes, and finds them again

- Notes about you are now taken from a whole conversation, about 45 minutes after it ends, and no longer from each message alone. Read alone, "he likes chess more now" became a note about you; now it is one about your son. On 31 old conversations with something worth keeping, every fact was found in three out of three tries, and of 157 with nothing in them two gave a note.
- A note is marked as true now, past, or a plan with its last day. After that day it is shown as over. When you tell something new, the older note it contradicts is marked as replaced; nothing is deleted.
- This reading no longer writes to your profile, where half of what it used to add was junk. Your profile changes when you tell Ghost something and it saves it there. "Remember that …" works at once, as before.
- Asked about you or someone you know, Ghost now also sees your notes that name them, beside the profile. "How is my uncle?" used to be answered with the town he lives in, over a note that he broke his wrist.
- A conversation you ask Ghost to delete is no longer read for notes afterwards. `/clear` is not a deletion.
- `GHOST_CONVERSATION_NOTES=1` switches the new reading on; without it messages are read one by one as before. Finding notes better has no switch. (§5CG)

## 2027-01-01 — No cheerful replies when you are annoyed with Ghost

- When a message of yours sounds annoyed with Ghost or its work, a cheerful, content or curious mood steps back for that one reply: calm and plain, no jokes, no long apology. Ghost owns a real mistake once and puts it right; an answer that was right it keeps, and explains. Teasing does not count as annoyance, though a dry tease can be taken for it. A manner you have set stays as it is. (§5CE)

## 2027-01-01 — Bad news gets a gentle reply, also when Ghost is cheerful

- When you share bad news, a cheerful, content or curious mood steps back for that one reply: warm and gentle, no jokes and no pep talk. It also works when the same message asks for something, or is urgent. The mood comes back with the next reply, normally without a cheerful remark, and a manner you have set stays. (§5CD)
- Thanks said beside bad news count as thanks again, and a message you send while Ghost is working no longer takes the place of the one it is answering when Ghost checks for a correction.

## 2027-01-01 — Ghost reads your messages itself; the three small mood models are retired

- How a message of yours sounds (pleased, annoyed, bad news, a joke, in a hurry) is now read by the main model in one short background call. Until now three small models on nova did it, with about twenty word rules to correct them. On 582 old messages every thanks was seen (35 of 35, before 24), and what a message is for was right 106 times of 108 (before 51). (§5CC)
- Every message except plain thanks and greetings is now checked for "was the last answer wrong?". All 9 real corrections were found, before 5. About one message in a hundred is still taken for a correction wrongly. So when neither your wording nor your tone says so too, it lowers the mood only a little (0.08 instead of 0.27).
- Putting your own words right ("I meant Anna, not Hanna") no longer counts as a correction.
- Your own frustration about something else lowers the mood a little, and no longer reads as annoyance with Ghost.
- Languages other than English are read too. They were not measured.
- `GHOST_MESSAGE_READING=0` switches it off. The settings `GHOST_SENTIMENT_URL`, `GHOST_SENTIMENT_KEY_FILE`, `--sentiment-url` and `--sentiment-key-file` are gone. Take the two flags out of a start script: with them the agent does not start.

## 2027-01-01 — Ghost AI 0.7.2: an enlarged picture opens beside the reply, with zoom and save

- A picture opened from the app's reply window lay over that window. It now opens beside it; the reply window moves aside when the picture needs the room, and goes back when the picture is closed. (§5CB)
- It can be zoomed (pinch, double-click, buttons, ⌘+ and ⌘−), dragged, and saved in Downloads. Pictures of your screen can be zoomed but not saved.

## 2027-01-01 — Ghost AI 0.7: the whole conversation on the Mac, and the cloud in a small window

- The Mac app has two new windows made from the dashboard itself. "Chat" is the whole conversation with pictures, charts, files and older conversations; "Cloud" is Ghost's cloud alone, small, above the other windows, and it can be closed. The dashboard is not needed on the laptop any more. (§5CB)
- What you say to the app now belongs to the same conversation as the dashboard, live in both. Before, voice had a conversation of its own.
- A PDF in a reply opens on the page, also on the dashboard. On a phone it is downloaded as before.

## 2027-01-01 — Ghost AI 0.7.1: pictures and charts asked for by voice are shown

- Asked by voice, a picture or a chart was made but shown nowhere when the Chat window was closed: the app's reply window could only draw text. It now shows what the dashboard shows: pictures, charts, tables, code and files, and it opens by itself when a reply has one. (§5CB)
- A click on a picture enlarges it, a PDF opens in the Chat window, other files are saved in Downloads.
- Dashboard: a window opened right after several quick questions showed them twice, and the same question asked twice could appear once. Both are fixed.
- Stop pressed in one window could show "The reply was cut off" in the other. It says "Stopped here" now.

## 2026-12-31 — The same conversation in every dashboard window, live

- Open the dashboard on the laptop and on the phone: both show the same conversation, and a question asked in one appears in the other with its steps and its reply as it is written. Stop, messages added during a reply, and `/clear` work across windows too. (§5CB)
- "New chat" moves every window to the new conversation, except one where you are typing. Opening an older conversation moves only that window.
- Only the window you asked in reads the reply aloud. If two windows ask at the same moment, the second message waits and goes out after the first reply.

## 2026-12-31 — One web page: the dashboard

- The old web page is gone. Its address now opens the dashboard, so old bookmarks, home-screen icons and alerts keep working. A runnable copy is kept outside the project, and its last state is the git tag `classic-web-final`. (§5CB)
- What only the old page had goes with it: the animated face in the browser, the live log window, the mood in the status chip, the PDF viewer, Mermaid diagrams, the token counter and the ⌘K menu. The ClockworkPi keeps its face and its log.
- This is the first of four steps. Next, the dashboard and the Mac app will show the same conversation live, and the app gets the dashboard's chat and its cloud as two windows of its own.

## 2026-12-31 — A stopped request stays stopped

- After Stop, the next message could be answered together with the ones you had stopped. The agent now marks them as stopped and leaves them alone, unless you come back to them. (§5CA)
- The Mac app: "look at my monitor" and "look at my display" take a picture, like "look at my screen".

## 2026-12-31 — The Mac app points at several things, and aims better

- Ask Ghost AI to "point at the differences" (or at every overdue invoice): the rings come one after another, each while its sentence is read aloud. In the question box you step through them with Next. (§5BZ)
- Rings land closer on wide windows and screens: there the aim was up to 4 % of the width too far to the right.

## 2026-12-31 — The Mac app in screenshots, and a Clear button

- "Show Ghost AI in Screenshots" in the app's … menu now also covers the reply window and the panel under the ghost. Settings stays out. It is off again when the app restarts. (§5BY)
- The reply window has a Clear button. It empties the window only: Ghost still remembers the conversation.

## 2026-12-31 — Ghost can always answer in English

- A new start option, `--multilanguage-replies off`: Ghost still understands Greek, spoken and typed, and answers in English, so one voice reads the replies. Greek you ask for, such as a translation or a message to send, is still written in Greek. A Greek reply may slip through now and then. (§5BX)
- Off on eve only. Without the option nothing changes: Ghost answers in the language you write in.

## 2026-12-31 — Ghost hears you more accurately

- The speech model on nova is now the larger Cohere Transcribe 2. In tests it got 4.6 % of Greek words wrong instead of 7.8 %, 4.2 % of English words instead of 5.2 %, and about half as many as before in noise. A sentence takes about 0.2 s longer, and several seconds while a picture is being made. (§5BW)
- A cough that the new model writes down as "Cough." does not stop the reading.

## 2026-12-31 — Your message no longer waits behind a scheduled task

- When you write while a scheduled task runs, the task stops within seconds, you get your answer, and the task starts again ten minutes later. (§5BV)
- A scheduled task has 5 minutes; then it reports what it has. A task that belongs to a project keeps its time.

## 2026-12-31 — Ghost knows which day your "tomorrow" was

- You say in the evening that you plan something for tomorrow. The next morning Ghost now knows that it means today, and asks far less often how it went "yesterday". Its notes on earlier talks carry the day and the time. (§5BU)

## 2026-12-30 — Type in the reply window; pointing at words works on large screens

- The Mac app's reply window has a field to type in. The eye beside it shows whether the message goes with a picture of your screen; "look at my screen, …" works there too.
- "Hey Ghost, point to …" and "point at …" take a picture of the screen by themselves, without "look at my screen" first. (§5BS)
- The panel under the ghost has a "Reply window" button: it opens the reply window at any time, also with nothing in it, ready to type.
- "Point to the word error" drew no ring, or one far off, on a large screen: Ghost sees it made smaller and could only guess where the word is. Now Ghost says which text it means and the Mac finds it, exactly.
- In a log that runs on, the ring goes to where the line is by the time the answer comes. (§5BQ)

## 2026-12-30 — "Hey Ghost, look at my screen"

- In the Mac app, say "Hey Ghost, look at my screen, what is this error?". Ghost takes one picture, reads the answer aloud and points at the place. Follow-ups need no phrase: "and the one below it?".
- Only that opening takes a picture. It is private, like a typed question about the screen: Ghost does not remember it. Nothing is taken at a locked Mac or of a hidden app, and Ghost says so. (§5BP)

## 2026-12-30 — Ghost AI points at things

- Ask "where do I click?" and Ghost draws a ring on your screen at the place, with a label. It only shows; you click. "Show where" brings the ring back.
- When the screen has changed since you asked, it draws no ring and marks the place in the picture instead. (§5BO)

## 2026-12-30 — Ghost AI: files and selected text

- Drop a file on the ghost in the menu bar and it eats it. Then ask about it, or click Summarise, What needs my attention or Keep this. The file goes to Ghost's workspace when you ask, and the conversation is on the dashboard too.
- Select text in another app and choose Services → Ask Ghost: Explain, Translate, Shorten, Draft a reply, or your own question. Private, like a question about the screen.
- When the speech service is down, the app keeps your words and tries again, as it should. Before, it took the failure for silence. (§5BN)

## 2026-12-30 — Ghost AI looks at the screen only when you ask

- The Mac app no longer keeps pictures of the last five minutes. It takes one when you ask about the screen, and shows a preview while the question box is open. With the box closed it takes none.
- "Pause looking" and "Last 5 minutes" are gone, because there is nothing left to pause. (§5BM)

## 2026-12-30 — Search, research and reports, reviewed

- **Official pages are found.** The filter no longer hides a page because it says "rates" and you asked for "rate". A question with "today" also finds pages that rarely change, such as a museum's own opening hours.
- **Searching inside one site** ("on postgresql.org") and for **exact words in quotes** really works now. When it finds nothing, Ghost searches everywhere and says so.
- **No advertisements** as results or sources.
- **Deep research keeps every fact.** Lines that differ only in a year, a price or a time were taken for repeats and dropped. Figures are now tied to the right product and year, because the page's title and date are read too.
- **An incomplete research says so:** when a long page was read only in part, and when a search failed. In a project, a failed search is no longer saved as a finished note, and the results of a deep research are kept in the project.
- **"Where did you get that?"** is answered from a record of the last search, with the real address.
- **After a pause of six hours or more** Ghost is told how old the conversation is, so that it checks prices and news again.
- **The list of sources** names the pages the answer rests on, and stays out of files such as CSV that you want to copy.
- **Reports:** wide tables get smaller letters or a page on its side; a column that still does not fit is named. Words in tables stay whole, addresses can be clicked, checkboxes and note boxes are drawn.
- **Charts** understand the usual ways to write a date and draw time in the right order. When a date can be read two ways, Ghost asks for a clear form. (§5BL)

## 2026-12-30 — The dashboard and the labs, reviewed

- **Alerts on the iPhone.** Apple refused every one of them, because Ghost named no valid sender. That is corrected. When you turn alerts on, one test alert comes at once, and the page says so when alerts do not get through. Several alerts no longer replace each other, and one that fails is tried again for up to 12 hours.
- **The page stays where you read.** It no longer jumps to the end when a reply finishes. At the end it still follows.
- **All conversations.** Sessions shows up to 200 instead of the newest 50, and the search finds them.
- **While a reply is written** links can be clicked and text can be selected.
- **Unsent text** survives a reload.
- **A lost connection** is noticed after 45 seconds and picked up again. On the older page a reload in Chrome no longer loses the reply, and "Retry" does not ask twice.
- **Files for a lab.** A file sent to the path of a folder goes into the folder. Before, it deleted the folder and still said OK.
- **"Live" is true.** A small change to a running app is published as a full deploy, so the new version really runs and the next deploy does not undo it.
- **Your apps are found** from every conversation, and Ghost sees the beginning of a page when it checks one.
- **Keeping an app** that fails halfway can be finished by asking again.
- **"What changed in your code?"** Many deploys in a few days no longer cut the answer off: older entries are listed by title, and Ghost says what is missing.
- **Secrets stay home.** Files like `prod.env` are no longer put online with an app. (§5BJ, §5BK)

## 2026-12-30 — The connection to the model, reviewed

- **Less waiting in long conversations.** Ghost no longer has the model read parts of the conversation again at every step. In twelve test tasks a round took about a fifth less time, with equally good answers.
- **A model that restarts.** A running request waits up to 60 seconds for it, says so, and then goes on. If the model does not come back, Ghost says that honestly.
- **Broken-off answers.** Half an answer is never shown as a finished one. Ghost continues where it stopped, or says that the answer is incomplete. Stop works at once, also while the model is silent.
- **Your question goes first.** Background work steps back when you ask something.
- **Reports with Qwen.** With a chosen thinking level, the final report of a long request could get lost. That is fixed.
- **No raw technical text.** When Muse makes a mistake in a tool call, its text no longer ends up in the answer.
- **Short paragraphs stay.** "Option A is cheaper." and "Option B is cheaper." used to lose the first one.
- **"Forget" really forgets.** "Forget where I live" now also removes the sentence you said it in, the notes made from it and its history, and nothing else. Similar notes stay; Ghost names them. The text of the conversation itself stays until you delete it, and backups and logs keep older text for some days.
- **Corrections replace.** "My dentist is Dr. Markos now" no longer leaves the old name beside the new one. (§5BI)

## 2026-12-29 — Mood, character and self-knowledge, reviewed

- **The reason for a mood is the right one.** Ghost named the last thing that happened; now it names what weighed most, and when that was.
- **Manners.** "Be more blunt with me", "be warmer", "be funnier" and "be drier" work, from the next answer on. "Back to normal" ends it. "Make this mail warmer" changes only the mail.
- **"Forget Rose"** also reaches the notes behind a mood, the work log and its summary. Ghost quotes what it removed, and "prices rose" stays.
- **Own skills no longer vanish.** Ghost says when it switches one off after three failures, and can show, repair or restore it. A lost connection does not count as a failure. A replaced version is kept.
- **Long texts.** "Write a detailed report" is no longer sent together with an instruction to be brief.
- **A thumbs up** takes back an earlier thumbs down. (§5BH)

## 2026-12-29 — Voice and pictures, reviewed

- **Nothing you say is lost without a word.** When writing down your speech fails, Ghost keeps the recording, tries again and sends it if that works within two minutes. Later than that it is not sent by itself. Esc, Stop or closing the talk drops it for good.
- **Read aloud is what is on the screen**, including "less than 4", `max_load` and prices. A table is announced, a web address is read as the name of the site.
- **More to hear.** "How is it going?" gets a spoken answer, a request that fails has its own short tone, and reading goes on after a lost connection.
- **Recordings.** Ghost says when a file is cut off, and where.
- **Scans** are read to the end, not only the first ten pages. Very tall screenshots are read whole, small print can be looked at as a part of the picture, and several pictures can be compared in one look. A picture that cannot be read is refused with the reason.
- **Making pictures.** Text for a picture stays as you wrote it, with times and brackets. "Add the dog from my photo", "put this logo on the shirt" and "make it wider" change the picture and keep the rest. Photos up to 50 MB work. Whether a pose is followed ("sitting") is still partly luck. (§5BG)

## 2026-12-29 — Web access, reviewed: pages are read as they stand, logins last, clicks tell what they did

- **Tables, code and PDFs.** Empty columns stay in place, so a number belongs to the right year. Code keeps its lines. A PDF is read beyond page 20, and Ghost says how many pages it read.
- **Searches.** The same question with another page is a new search. When engines refused, Ghost names them instead of saying that there is nothing. A page that turns down one way of asking gets a second try in deep research too.
- **Logins last.** Once Ghost is logged in on a site it stays so between steps, until you say close the browser or erase everything.
- **Clicks.** Ghost follows a tab that its click opened, saves a file that its click started (up to 50 MB each) and says when a page answered with an error. When a site asks "Delete order 7?" because of Ghost's own click, Ghost says yes and tells you. A question the page brings up by itself gets no.
- **New steps.** Keys, lists, frames inside a page, and uploads. Ghost uploads only files of its own workspace, and only when your message asks for it: you name the file, send it along, or ask for something to be made and sent. "Yes, try again" works for the same file and site.
- **One refused page** no longer closes a site that works.
- **Ready for the next model server.** Splash 1.9.3 let the model think a little even when Ghost asked for none, and short answers came back empty. Ghost now asks in a way that both versions follow. (§5BD, §5BF)

## 2026-12-29 — Slack, reviewed: finished answers arrive, direct messages have a memory, files come through

- **Answers.** When Slack says "too many requests", Ghost waits and sends the answer; before, a finished answer was thrown away. If it cannot be delivered, the thread says so. Very long answers come in parts.
- **Direct messages to Ghost (owner).** A follow-up knows what was said before it: the last 20 messages of the past six hours. `/clear` starts afresh; type a space before the slash, or Slack takes it as its own command.
- **Files you send.** A direct message with a file is read (it was ignored). Every pasted picture is called `image.png` by Slack; Ghost now tells them apart, never puts the original over a copy it has edited, and does not bring back one you had it delete.
- **Files Ghost sends.** A PDF or another file arrives as an attachment, not as a dead link. Members get pictures only. A picture that could not be sent is named.
- **Threads.** Two people asking in one thread each get their own answer, and the second request knows the first answer. Forwarded messages are read, as another person's words. A stopped request is not taken up again later.
- **Notifications** are not repeated when only their confirmation failed. (§5BE)

## 2026-12-29 — No more missing words in lists

- "It contains 3 files, listed as,, and." Ghost sometimes put the names themselves into its hidden source notes, which are removed before you read the answer. Such names are shown now. A single name after a verb can still be missing. (§5BC)

## 2026-12-29 — The sandbox and the file tools, reviewed

- **Commands run exactly as written.** The old block on short inline programs is gone, and a command is tried a second time only when the first try changed nothing.
- **Files.** Every way of changing or deleting a file keeps the version before it, scripts stay executable when brought back, and searching finds text with special characters such as `total(items)`.
- **Services.** The log of a service keeps its newest 200 MB. A service started before this update gets the limit when it is restarted. (§5BB)

## 2026-12-29 — Backups that work, "delete this conversation", and a week to undo an erase

- **Backups** no longer fail because of an odd character in a PDF, and Ghost tells you once when backups keep failing.
- **"Delete this conversation"** deletes that one only. "Erase everything" can be undone for 7 days, unless you ask for it to be for good.
- **Saving facts.** Ghost no longer refuses what you ask it to keep because it had read a file. What comes from a file is added and never replaces what you said.
- **Uploads** up to 1 GB, and large batches of pictures are looked at completely. (§5BA)

## 2026-12-29 — Work done while you are away, reviewed

- **Reminders for one moment.** "Tomorrow at 9" is a task that runs once.
- **Watches and tasks** fire when they should, also two in the same minute, and a run cut by a restart is made up for.
- **Projects.** A task that makes no progress is given up after three attempts, and you are told. A paused project stays paused.
- **Backups** include hidden files such as `.git` and `.env`. (§5AZ)

## 2026-12-28 — The answer checker, reviewed: good answers are left alone, and a finished answer is never lost

- **Fewer false alarms.** Before an answer goes out, Ghost checks it against what was really done. Those checks often objected to good answers and made Ghost write them again. On 47 new good answers the wrong objections went from 9 to 1. Of 32 bad ones 24 are caught; it was 26.
- **Finished answers are kept.** If you stop Ghost, close the page or something breaks while an answer is being corrected, you get the answer that was ready. Before, it could be lost.
- **"Never run" on code that did run.** This warning now follows what a command really used, so it shows up far less on code that was tested. It still appears when Ghost says "tested" and nothing was run.
- **Your limits count everywhere.** "Answer in at most five words" now also holds for simple questions: a longer answer is written once more. If the reply appears bit by bit, you may see the long one for a moment.
- **Links.** Useful links that were cut before (your own machine, maps, pages below one Ghost had read) stay in the answer.
- **No criticism inside the answer.** Late objections go to the record and no longer become project tasks.
- **The old second opinion is gone.** Since October a second model no longer judged every answer, because it was wrong more often than right. Its code is removed now; nothing you see changes. (§5AV)

## 2026-12-28 — The way a request runs, reviewed: your question is kept however it ends, steps run in order, and giving up comes with a report

- **Requests that do not finish.** Your question stays in the conversation, however the request ends. If you stop it, close the page, or the model breaks off, the text you saw is kept with a note that says what happened. If you close the page when the answer is already written, the whole answer is kept. After an internal error the reply also lists what was done before it.
- **Members and public channels.** When a request fails they read one plain sentence. Before, a reply could then show them the raw output of a step.
- **Two messages in a row.** A second message sent while the first is being answered now knows what the first one asked and got.
- **When Ghost gives up.** After too many failed steps you get a report of what it did, what blocked it and what is left, instead of "I hit a hard limit". A line under the report says that it stopped. If the very same step keeps giving the same result, Ghost is warned after 10 times and stops after 20.
- **Long steps.** A step that has been running for 3, 10 or 30 minutes says "still running" on the page and in the log. It is not stopped, and you get no notification.
- **Order.** Steps written together run in the order they were written. Before, file changes ran first, so a backup copy could be made after the edit it was meant to come before. Steps that only read still run at the same time.
- **Fewer repeated answers.** Three checks that made Ghost answer again are gone, because they misread requests: one for "notify me", one for "remember this", one for picture links. When Ghost announces a step and is asked to do it, a good answer it had already written is no longer lost.
- **"Notify me when it's done"** is now up to Ghost itself; in a project the wish is stored with the project and kept when the work is finished. The automatic message at the end of every other request is gone.
- **Long conversations.** Follow-up answers start sooner once a conversation is very long, 600 messages are kept instead of 400, and Ghost knows when the conversation is longer than what it sees.
- **Long messages.** A message that does not fit the model is no longer cut without a word: you are told how long it is, how much fits, and to send it in parts or as a file.
- **Pages that change.** Ghost can watch a page now: a page read more than a minute ago is really read again. Before, the first reading was repeated for the rest of the request.
- **Code that was not run.** When Ghost says plainly "I have not run it", that is accepted. A claim that something works is still checked. (§5AU)

## 2026-12-28 — Project files and notes reviewed: clean-up keeps your files, edits can be undone, projects stay apart

- **Clean-up.** Finishing or tidying a project now removes only caches and similar generated files, and the agent's own screenshots that nothing uses (those go to a trash for 30 days). Before, it deleted uploaded and generated pictures nobody had registered, and files with unusual names or types.
- **Undo.** Editing a file, uploading over one or writing a report over one now keeps the earlier version for 14 days, as overwrites and deletes already did. Several changes in one request keep one version: the file as it was before the request. A failed edit puts the file back.
- **Projects stay apart.** A project's folder can no longer be a link into another project, and deleting one cannot touch another's files. The change log keeps an entry it could not write and tries again, with the right files.
- **Tests stay out.** A test request, and anything it starts, can no longer write, move or delete files in your projects, and your own "create" never opens a test's project.
- **Project notes.** Notes written in a project belong to that project, and a restart or a crash no longer replaces them with older ones. When free chat has a note of the same name, the answer says so.
- **Erase everything** also clears the text of your requests from the project records. (§5AT)

## 2026-12-28 — Memory reviewed end to end: forget reaches everything, stores cannot be lost quietly, the address opens only when asked

- **Forget.** A forget now tests every stored fact for the name, not only the 20 nearest, so "done" means done. It also reaches the old diary entries and the graded past turns (more than five matches are shown and kept until you say so), and removes earlier values of a graph fact. A conversation summary that only mentions the word is listed and kept; for a family member it is removed. A name no longer takes other words with it ("Tony" does not remove "tonight"), and a word inside a school or company name does not count as a family member.
- **Your notes.** The agent's own working notes can no longer push your scratchpad notes out. When the pad is full of your notes, a new one is refused with a message instead of an old one vanishing.
- **Backups.** A memory store that has lost its rows is no longer saved as a good backup, and no longer pushes the last good copy out. A large drop in a store is reported.
- **Documents.** A transcription or ingest you stop leaves no half document; closing the page lets it finish. Numbers in PDF tables are kept (only real page numbers at a page edge are removed). The file you name is the file that is read; one file is one document however its name is spelled. A partly read document says "partial". An expired temporary document is no longer answered from. Forgetting one of two documents with similar names removes only that one.
- **Facts about you.** A second value for a one-value field (birth date, city, blood type, spouse's name and the like) replaces the first and says what it was. A fact about a relative's category stays with the relative. A screen question writes nothing to your profile. Private identifiers are recognised in other spellings before anything goes out.
- **Recall.** Your street address and a relative's description are shown only for questions that ask for them: "what is my home wifi password?" no longer prints the street, and a work address is shown only when asked for by name. If the profile file cannot be read, the agent says so instead of answering as if it knew nothing, and web tools that take free text are refused until it can. Lists come back whole. Short words ("car", "BMW") are found in past conversations.
- **Erase everything.** If part of an erase fails it is tried again at the next start (three starts at most), touching only what was left over and nothing you created since; every path that could not be erased is named.
- Not changed: how the agent decides which sentences of yours state a fact about you. Four findings there (a fact under the wrong relative, wishes stored as current, a statement after a colon missed) stay open; each rule tried against them also refused true statements. (§5AS)

## 2026-12-27 — A failed request is no longer announced as "Reply ready"

- When the agent fails a request with an internal error and nobody is looking at the page, the phone now gets
  "Failed" with the question, instead of "Reply ready". The page itself already showed the error.
- The picture node's status line names the text encoder it really serves (Sakura), not the one it was built with.
- The agent itself did not change: web server and picture node only. (§5AQ)

## 2026-12-27 — The dashboard can ask as a member: a conversation that recalls and keeps nothing of yours

- Beside "New chat" the dashboard has a small list: Owner or Member. A member conversation is not stored as a session,
  reads and writes nothing of the owner's memory or profile, and leaves mood, diary and projects alone.
- It has a member's tools only: web search, dark web search, making and looking at pictures. No sandbox, code, files or
  web pages; files cannot be attached; the reply arrives in one piece.
- Every change of the list starts a new conversation. A reload empties a member conversation: only the page holds it.
- The agent itself did not change: the page sends the member marks the Slack bot already sends. (§5AP)

## 2026-12-26 — No file names one computer's home folder any more

- The web interface, the Slack bot, the handheld client and the maintenance scripts took several paths from a home folder
  that exists on one computer only. They now use the home folder of whoever runs them. On a second host the web
  interface no longer needs a setting to find the agent's log.
- The launchd files in the tree are templates now: they say `__HOME__` and `__USER__`, and the install line fills them in.
  A test fails when a file names a real home folder again. (§5AL)

## 2026-12-26 — The command for remote access is right on every host

- When Ghost starts a small server and tells you how to reach it from another device, the command it prints now points
  at the `remote.sh` that came with its own code. Before, it printed a path that existed on one computer only, so on any
  other host the command failed. `GHOST_REMOTE_SCRIPT` still names a script of your own. (§5AK)

## 2026-12-26 — The dashboard names the ghost as its icon

- Browser tabs and saved pages of the dashboard have the ghost and the name "Ghost" to use. An iPhone may still show a letter
  on its home screen; why is not known yet. (§5AM)

## 2026-12-26 — The dashboard without its boxes, with the conversation on both sides of the cloud

- The twelve tool boxes are gone from the computer's view too. The cloud is larger and stands free in the middle: Ghost's
  replies are on its left, your messages on its right, level with each other. Both stand on panes one can see through.
- What a tool did is behind its coloured dot above the reply: rest the pointer on it, or tap it on a phone. Older replies keep theirs.
- Esc while a reply is read aloud stops the voice and nothing else. It used to hide the conversation.
- A long message of yours is folded, with "Show all", so the reply stays in view beside it.
- Charts are drawn for the width they get, and a wide table scrolls instead of breaking its words.
- On an iPhone a second touch on the cloud brings the conversation back. The buttons at the top are much quieter. (§5AJ)

## 2026-12-26 — The dashboard on a phone held sideways

- A phone that is turned on its side now shows the same clean view as upright: the cloud without the boxes, a message box
  of one line, and all of it above the keyboard. Before, it got the desktop's layout: the boxes stood behind the text,
  Safari could enlarge the text, and the keyboard covered the message box. (§5AI)

## 2026-12-26 — The dashboard's face is there for every reply

- The cloud now gathers into the face whenever Ghost replies, with the speaker button on or off, on a computer and on a
  phone. Without a voice the lips move a little by themselves. Before, a silent reply showed no face. (§5AG)

## 2026-12-26 — On a phone the dashboard shows only the cloud

- The tool boxes and their threads are gone from the phone view, which looked too busy with them. The cloud is larger.
  It still turns into the icon of the tool at work, and now takes on that tool's colour all over.
- What a tool did is in the list of steps above the answer. On a computer, and on a phone held sideways, the boxes stay. (§5AF)

## 2026-12-26 — The dashboard works on a phone

- Opened on a phone held upright, the dashboard now has a layout of its own: the cloud, or the face, in the middle, six
  boxes down each side, and replies written over it as on a desktop. Tap a box to see what that tool did.
- With the keyboard open, the message box sits right above it and the rest fits into what is left of the screen.
- The buttons under a message and the one that deletes a session can be seen on a touch screen. On a computer nothing changes. (§5AE)

## 2026-12-26 — The agent knows when its web pages change

- Asked what changed in it, the agent now also sees updates of its web pages made since it last started, and says since
  when they are live. Before, it only knew what was there at its last start. (§5AD)

## 2026-12-26 — The dashboard's cloud has a face when Ghost speaks

- While a reply is read aloud on the dashboard, the cloud gathers into a face made of its own points; the mouth follows
  the voice. It falls apart again when the voice ends. With the speaker button off nothing changes.
- The cloud is a different one every time the page is loaded. (§5AC)

## 2026-12-25 — Code runs on Python 3.13

- The sandbox, where the agent runs its code, moves from Python 3.11 to 3.13, the version the agent itself uses. Newer
  syntax now works there, and the packages that come with it are the current ones.
- Files stay. Packages installed by hand in the old sandbox and services running in it do not carry over. (§5AB)

## 2026-12-25 — PDF reports keep their charts

- A report asked for with charts sometimes came out as raw data text with no charts, and the agent said it was done.
  The agent now reads that kind of call correctly, and when part of the report would be lost, it makes no PDF and is told what to correct. (§5AA)

## 2026-12-25 — "Delete everything you have on record" does that, and short names can be forgotten

- Asked to delete everything on record, the agent now does: conversations, memories, profile, diary, scheduled tasks,
  learned skills, backups, turn records and logs. It answers first, then restarts and erases before it opens any store,
  and a message says what went and what could not be removed. It cannot be undone.
- Projects and files stay unless the owner says they go too. Copies outside the agent (chat history in a browser, an app
  or Slack, the model server's cache, backups by other programs) are not reached, and the reply says so.
- With the files kept, the projects lose their history of requests, answers and private notes; titles, goals, tasks, results stay.
- Before, the nearest thing cleared only the documents and learned facts, and the reply sounded as if all was gone.
- A name of one or two characters ("G", "Jo") can be forgotten: it matches only a whole stored value, never a part of
  one. When several values are exactly that, they are listed instead.
- §4ZY.

## 2026-12-25 — Large data files: a table over time before any totals

- When an answer has to come out of big data files (logs, CSV, JSON), the agent still works on them with scripts and
  does not read them whole. What it is told to do in those scripts changed: print the values over time across the whole
  period before any totals, use columns by their header names, and print what the question needs.
- The old rule capped a script's output at about 50 lines. It was written for a window of 131 thousand tokens; the
  window is one million now. With the cap, four requests to find what happened to a database from its monitoring logs
  described the symptom and missed the cause.
- The rule now states the room there really is: one run shows about 24 KB (some 250 lines of a table) and cuts the
  middle out of anything longer, so a longer table is printed in slices. A script that runs past about 90 seconds
  hands back only its last 80 lines, so a slow script writes its table to a file.
- Two refusal messages of the file tool still asked for a short digest, one of them for "about 50 lines"; they now
  say the same as the rule.
- Not live until the agent is restarted. §4ZX.

## 2026-12-24 — The log browser: Live is a readable tail of the log

- `bin/ghost.log.parser` opens on Live, now the end of the log as it is written: each request opens with a bar that
  says what was asked and closes with how it ended, every line carries its request's tag and colour, and a short line
  says whose lines come next when two requests are mixed.
- The earlier live view (what runs now, what finished lately, today) is the second tab, Dashboard.
- The screen is drawn again after the terminal changes size (a pane that shrank kept it shifted); Ctrl-L does it on demand.
- In Live, Ctrl-L clears the screen: only what is written from then on shows, and `r` brings the log back.
- A line in an opened request now reads as the log writes it: title and text on one line, a long text under its own
  beginning.

## 2026-12-24 — Every request says what it was sent

- The agent writes one new log line per request, `request text`, with the message it was sent. Before, only the memory
  bus line named the message, so probes, project tasks and members' requests had none.
- `bin/ghost.log.parser` shows that line as the request's title, so every new request has a title. Older parts of the
  log keep the titles they had.

## 2026-12-24 — The log browser: a live view, titles, tabs, statistics and errors

- `bin/ghost.log.parser`: the message a request was sent is now its title, in the list (before how it ended) and at the
  top of an opened request. It is read from the request's memory bus line; a request without that line has no title.
- It opens on a new Live tab that looks at the log every second: the requests running now, what each is doing, the ones
  that finished lately. Enter on a running request follows its lines as they arrive.
- Five more tabs: Requests, Statistics, Tools, Errors, Days. Statistics shows how requests ended, the time they took by origin,
  where the time went (model, tools, the rest), tokens, and problems by kind. Enter on an error opens its request at that
  line; Enter on a tool or a day lists its requests.
- An opened request has five tabs: Timeline, Summary, Tools, Errors, Reply.
- Without a terminal: `--live`, `--stats`, `--tools`, `--errors`, `--days`, and `--show ID --tab summary`.
- Fixed: every "execution ok" line was coloured as an error, because the title holds the letters "cut".

## 2026-12-23 — Ghost AI: the microphone opens, stop stops, speakers mode

The Mac app's microphone now opens with a wireless headset (it failed with "The operation couldn't be
completed"). Stopping a request from the app stops the agent too; before, only the reading ended. "Nothing"
or "never mind" closes the listening. Settings has "Ghost is heard through": with Speakers nothing is
listened to while Ghost reads, and Esc stops it; with Headphones you talk over it as before. A wireless
headset used as the microphone makes everything sound like a phone call: use another microphone with it. §4ZP

## 2026-12-23 — Ghost AI: Esc stops a request

- While Ghost works on something you said, Esc stops it, from any app. While Ghost listens, Esc ends the listening and nothing
  is sent. The bar shows a small "esc" while the key is Ghost's; for that time other apps do not get Esc. (§4ZP)

## 2026-12-23 — A browser for the agent's log

- `bin/ghost.log.parser`: a terminal browser that lists the requests in the agent's log (time, id, source, duration, how it
  ended), each in its own colour, and opens one to read its lines alone. It reads only the end of the file and goes further
  back a page at a time. `--list` and `--show ID` print plain text. (§4ZO)

## 2026-12-23 — Docs: a guide to Ghost AI and how to install it

- New page "Ghost AI (Mac app)" under Features: what it does, a first try, how to install and update it, the two permissions,
  limits. The Voice page says what is the same and what differs in the app; Installation has the short version.

## 2026-12-23 — Ghost AI: a light while it works, the reply in writing, the Mac's own look

- While Ghost works on something you said, a coloured light moves around the voice bar.
- Click the voice bar to read the whole reply in writing, and to copy it. With "Read replies aloud" off it opens by itself.
- All of the app now uses the Mac's own materials, colours, switches and menus, and follows light or dark mode. (§4ZN)

## 2026-12-23 — Ghost Screen becomes Ghost AI

- The Mac app has a new name and look. A click on the ghost in the menu bar opens one panel: Talk, Ask about screen, Dashboard, Pause
  looking, the voice switches, and a choice of microphone and speaker.
- Voice in the app: "Hey Ghost" without a browser tab, replies read aloud, the same rules as on the dashboard (it runs the same
  file). A slim bar at the top of the screen shows what it hears and reads. The Mac's echo cancelling is off unless you switch it on,
  so other sound is not changed while it listens.
- The dashboard opens in a window of its own, with the key filled in.
- Screen questions work as before and stay private; what you say by voice is remembered like any other request. Fixed there: "Try
  again" could send no picture, the history strip could send more pictures than it showed, a waiting question could vanish, and
  asking without pictures was impossible without the screen permission.
- The agent no longer writes screen questions into its LLM recordings. Until now, with recording on, the question, the window
  titles and the answer were in a file for 7 days, although such questions are meant to leave nothing.
- Not installed on the laptop yet, and not tried with a real microphone. (§4ZM)

## 2026-12-23 — "Stop" over the reading: Ghost listens afterwards

- After "stop" or "that's enough" said over a reply being read, Ghost now listens for ten seconds, as after any other interruption, so
  you can say what you want next without "Hey Ghost". "OK, thanks" still just ends the reading. (§4ZL)

## 2026-12-23 — A cough no longer stops the reading

- Clearing your throat, coughing or laughing while Ghost reads aloud often stopped it: the speech model writes such sounds down as
  "Yeah." or as a Japanese word. With "Hey Ghost" on, those no longer count. "Stop", "wait", "no" and other real words do, as before. Just saying "yeah" lets
  Ghost read on. Now and then a sneeze or cough still comes back as a real word and stops it. (§4ZK)

## 2026-12-22 — Classic page: the speaker button alone decides

- With the speaker button off, a message from the microphone is no longer answered aloud, as on the dashboard. The button shows only your
  own setting. If you want spoken answers to spoken messages, switch it on once; the browser remembers it. (§4ZJ)

## 2026-12-22 — remote.sh can publish the web interface

- `remote.sh funnel 8080` (public) and `remote.sh serve 8080 <port>` (tailnet) now work: the script notices that the interface speaks
  HTTPS and connects that way. Before, it always used plain HTTP. (§4ZI)

## 2026-12-22 — Interrupt the reading by talking

- While a reply is read aloud, just talk: Ghost lowers its voice at once, stops reading when it hears real words, and listens ten
  seconds for what you want instead. What you said over it is not sent. A cough or its own echo lets it read on.
- "Stop", "that's enough" and "OK, thanks" only end the reading. "OK, thanks" is not sent as a message, unless Ghost had asked you
  something. "Okay Ghost, stop" is heard much better over loudspeakers. For "Hey Ghost" on the dashboard.
- With headphones any word stops the reading, also a "stop" that was misheard. If Ghost reads on, the page shows what it heard.
  Its voice is not lowered then: small sounds had made the reading sound broken.
- The time to answer counts from the end of the reading, or from the interruption. It could run out in the middle of a long one. (§4ZH)

## 2026-12-22 — Say "Hey Ghost" once, then just talk

- After a reply the dashboard listens for your next words without the phrase: 10 seconds after a spoken reply, 20 after one that
  was only written. Every reply opens this window again; silence closes it. While Ghost works or speaks, begin with the phrase.
- You can see it: the microphone button is red while it listens and its ring runs down, the message box says "Listening, just talk" and the browser tab
  "● Listening". With the speaker button on there is a rising sound when it opens and a falling one when the time ran out. (§4ZG)

## 2026-12-22 — "Hey Ghost"

- The dashboard can wait for "Hey Ghost" or "Okay Ghost" and take a request without a click: turn on "Listen for Hey Ghost" in the +
  menu. The page must be open, a background tab is enough. "Hey Ghost, what's the weather?" works in one breath.
- One phrase is one request: after it Ghost ignores what is said until the phrase comes again. Click the microphone for a
  conversation without the phrase.
- While it waits, the start of what is said near the microphone goes to the Mac mini to look for the phrase; it is not
  stored or logged. Off unless you turn it on, and remembered per browser.
- On the dashboard the speaker button alone decides whether answers are read aloud. A spoken question was always answered
  aloud before, even with the button off. (§4ZF)

## 2026-12-22 — Talk with Ghost hands-free, and much faster listening

- On the dashboard a click on the microphone opens a conversation: talk, pause, and what you said is sent; the answer is
  spoken and Ghost listens again. Talk over an answer to interrupt it. Hold the button to record a single message.
- The line over the message box names the microphone in use, and says so when it gives only silence (as the built-in one
  of a closed MacBook does).
- Speech is written down in 0.1-0.2 seconds instead of 2-3, by a new model on the Mac mini, with fewer mistakes in Greek
  and in noise. It knows 14 languages; speech in any other comes out as wrong text. (§4ZC, §4ZD)

## 2026-12-22 — Fewer needless lookups, and reports in the right folder

- A general explanation (why the sky is blue, how a lock works) is answered directly, without a web search and so without
  sources. Dates, versions, prices, names and what a product supports are still searched first.
- A plain "hello" no longer makes Ghost look up its own state first; "how are you?" still does.
- A PDF report goes into the folder you name. If that folder cannot be used, Ghost is told to say so. (§4ZE)

## 2026-12-22 — Big files are written again

- Building a large file in parts could stop after a minute with "I hit a hard limit". The new model server held Ghost to a
  fixed order of the fields in a tool call, and in that order a part could go out without its text. Ghost is free to order
  the fields now; a few other tools (reading its own code, deep research) lost details the same way.
- A write that goes out without its text no longer counts against a job once the text gets through, and if it keeps
  happening Ghost says the fault is on its side instead of asking you to rephrase. (§4ZB)

## 2026-12-22 — A calmer dashboard

- The tool boxes on `/dash` stand still in two half-ellipses at the sides, and the chat opens between them. A new or
  cleared conversation shows the cloud; from the first reply on the chat stays in front and the work runs behind it.
- Each box says in one line what it is doing. Cards open only when you point at a box or click it, and close with × or Esc.
- Pictures and charts Ghost made can be folded away and brought back; a click opens a picture in full size.
- Red wording is gone from the page: red is for the cloud and for what failed. (§4ZA)

## 2026-12-22 — Better notes about you

- What you ask Ghost to do ("run a health check") is no longer kept as a fact about you.
- When Ghost searches its memory about you and nothing matches, it now sees the last few things you told it. "What do
  you remember about my trip" used to find nothing, although the note about taking the BMW was there. (§4YZ)

## 2026-12-22 — Ghost can say which model it runs on

- The health check, the "how are you" overview and Ghost's own manual now name the main model, the program that serves
  it and its context size, as the server itself reports them. Before, nothing did, and Ghost could name the previous
  ones. Replies that others read do not name them. (§4YX)

## 2026-12-22 — Ghost uses its documents and your profile better

- Ghost now knows which documents you gave it, and reads them first for questions they cover, also when you do not
  mention them. "What is the latest version" still goes to the web.
- "Where do I live" finds the answer at the first try.
- The ages of your family are worked out for Ghost instead of by it, so it does not get them wrong. (§4YW)

## 2026-12-22 — "Forget" now also forgets what you said

- Forgetting something used to remove the stored facts and leave your own words in Ghost's diary, so the topic could
  come back in a "how are you". Your messages about it now go too, also those not yet processed.
- When it is not sure (a file, a word in many messages, a name your profile still holds), it shows them first.
- Past conversations are not edited. Ghost says when one still holds it. (§4YV)

## 2026-12-22 — Passing news no longer ends up in your profile

- "My cousin is home from the clinic" used to be filed as a permanent fact about your cousin. Ghost now asks itself
  whether something will still be true in a year before filing it; if not, it only remembers it with its date. (§4YU)

## 2026-12-22 — Ghost keeps track of what is going on in your life

- News told in one long sentence ("I have to visit my cousin, he's in the clinic, …") is now remembered.
  Before, a check could drop it because no single part of the sentence said enough.
- Ghost keeps such news together with what you say about it later, and can ask about it when you ask how it is.
  It asks once a day at most, and stops showing a matter you have not mentioned for 21 days.
- It no longer loses who a conversation was about: it could ask about the wrong relative.
- Only you see this, in private. Forgetting the fact removes it here too. (§4YT)

## 2026-12-15 — PDF reports with charts and pictures

- A PDF report can now hold charts (line, area, bar, stacked bar, scatter, pie) and pictures from the workspace.
  Before, it held text only, and a picture became the word "[image]".
- Charts are drawn from a data file, never from numbers typed in by the model, and each shows its source underneath.
  A file whose rows do not match its header is refused.
- Reports have a summary box, numbered figures, cleaner tables, page numbers, and a contents list when they are long.
- Lists and tables written straight after a sentence, and nested lists, now print as lists and tables.
- A corrected report replaces the first one instead of leaving several files behind.
- If a picture or chart is missing, Ghost is told and must say so. (§4XS)

## 2026-12-15 — Ghost remembers its own reasoning during a request

- While it works on a request, the model now keeps its earlier thinking. Before, the thinking was removed
  after every step, so it could find a mistake and then repeat it. The thinking still ends with the request.
- After a failed command it gets the error once, and the list of files only when a file was missing.
- A follow-up question now knows which commands and files stood behind the previous answer, and is told
  that anything not shown there has not been looked at. This is for the owner's conversations only. (§4XR)



## 2026-12-10 — Project tasks: DONE means the code ran; promotion copies

- An unattended task now closes DONE only when the last run of the project's code after its last edit
  succeeded, and only exit codes count: a command such as `python app.py`, `pytest` or `npm test`, a
  collected job, or `curl -f` / the browser reaching the project's own server started after the edit.
  Starting a server, or reading its status or logs, is not a check. The refusal says which case it is
  (failed with the exit code, no result yet, an old run, a server started before the edit, nothing
  ran), and only a real failure suggests closing the task FAILED. This is tracked per task, across turns.
- A task whose last run failed is held showing the failure; the owner's next run no longer closes it
  just because its files are on disk.
- The reply check ("I tested it") reads the same runs as the task check, so the two no longer disagree.
- Promoting a conversation into a project now COPIES: each server's whole folder and the files the
  conversation wrote go into the project folder; the originals are never changed. A server follows the
  copy (short restart, same port) only when everything it runs and serves lies inside the copy;
  otherwise, and for servers run from the workspace root or folders with a running job, it stays with
  the conversation and the answer says why. A failed start restarts the original. Links are recreated,
  never followed; links into other parts of the workspace are left out and listed.
- Releasing checks the deliverables before touching any server, waits for slow servers, and on failure
  stops only what it started. `verify_release` only looks — it never restarts production. Both run off
  the main loop, one release per project at a time.
- After a promotion, `run status` and `run restart` use the copy's command, and `verify_release` is
  listed so the agent can find it (both found by the live check).
- Files the agent names by their sandbox path (`/workspace/...`) are recorded too, so a promotion copies
  them and project writes reach the change log (was: silently unrecorded).
- A quote the agent uses as the sentence itself ("it refused — [quote]") is shown when it is found in the
  tool output, instead of removed (replies read "it refused —."); non-streamed replies (Slack).
- DONE reads the real exit of a check whose status the command hides: `check; echo "exit=$?"` with exit=1 is a
  failure; `check || true` or `check; ls` with no printed code is no check (operator 12-10).
- A project create or switch runs first in its batch: files written in the same step land in the new project
  (they went to the shared workspace).
- A quote of JSON or with inner quotation marks no longer leaves `"]` in a reply; a comma inside a code span no
  longer splits a stored constraint ("`assert 1 == 2, 'x'`" was stored cut at its comma).
- Reply finishing audit: each step that removes text from a finished reply is recorded (step, characters, a
  short excerpt; census `kind: finish`, owner turns). The streamed quote filter balances brackets like the
  finished reply; `(src: "…")` and `[label](src: "…")` markers are removed too.
- Slack: Markdown italics are posted as Slack italics (they showed bold) and tables as an aligned
  fixed-width block (they showed raw pipes). A missing-file check the reply reports is no longer a failed turn.
- Dark-web search works on all four engines again (torgle moved address; torch rejected the browser-like
  client). A daily search canary checks every engine, adopts a moved onion address automatically and tells
  you once when an engine fails or recovers. Refused test/member writes are booked "refused", not "failed".
- Autopilot: a project resting for the day no longer blocks the others, and every project takes its turn.
- Two small fixes: the document check counts words again (a list of numbers or an empty table is
  hollow), and the project status no longer shows internal bookkeeping events.

§4XE



## 2026-12-10 — Servers and jobs in the sandbox: honest answers, nothing left behind

- `run` no longer reports a server as started when nothing is listening. A server whose process died
  is a failed start with the reason; one that is still coming up (npm install, a compile) or listens on
  another port is reported as "not listening yet" and is never killed — `run status` checks the port
  until it answers.
- Run ids now work for status, logs, url and restart (not only stop) in the owner's own turn, and a name
  that lives in another conversation or project is answered with where it is and the exact call to reach
  it. Answers like "not found", "already stopped" or "already running" no longer count as failed tool
  calls, so a correct reply is no longer booked failed and no longer moves the mood — and they never
  count as a program having run.
- After a sandbox rebuild, stopped servers stay visible for 7 days with the reason and
  `run restart name=X`; nothing restarts on its own. Restart works for stopped and crashed servers.
- Dead service entries no longer hold ports, keep a working API token (10-minute grace), or block names.
  `run stop` of a dead server removes its entry, and entries dead for more than 7 days are removed by
  maintenance (this clears the November test leftovers).
- A project release and promoting a conversation into a project keep their servers tracked: a running
  server is moved by a short restart on the same port with its files; when that is not safe it stays
  with the conversation and the answer says why.
- A sandbox that does not answer (for example while Tor is down) is never read as "everything died":
  nothing is removed, stopped or expired on that reading. Shutdown keeps the sandbox up while live work
  is inside, and never wakes a stopped one to check. A job lost to a rebuild now closes in the ledger.
- A moved port is rewritten in the command (also inside `bash -c "…"` and behind `timeout`/`nice`),
  never inside other words or another host's address, and the result lists what was and wasn't
  rewritten.

§4XD

## 2026-12-09 — The sandbox's Tor-only rule can no longer be switched off from inside

- The sandbox now gets its network from a separate small container (the "network sidecar") that runs Tor and holds the firewall rules. Commands in the sandbox can no longer see or change those rules, and they are reloaded every time it starts. Before, root inside the sandbox could rewrite them or borrow Tor's user and go out directly.
- Every command the agent runs inside the sandbox names its user by number (`0:0`), so editing the sandbox's `/etc/passwd` changes nothing. A sandbox the agent finds already running is checked (capabilities, no-new-privileges, user, network) before anything runs in it; one that fails is removed, never started.
- The first start after this deploy recreates the sandbox inside the sidecar: services on ports 8100–8104 stop and need starting again, and setup now downloads over Tor (slower, only on a fresh image). Docker's own base-image download is unchanged (direct, only when the image is missing), by the owner's decision.
- The agent's own connections go through one rule for "local or Tor". Keys go only to trusted hosts and never follow a redirect; a `GHOST_LAN_HOSTS` entry must be a host name or a local address (a bad entry is named once in the log).
- Files: when the agent reads, writes, lists or deletes something in a project folder, it no longer follows a link the sandbox planted. Before, a swapped folder could make it read a host file into the prompt (the background file-description job did this), list host file names in the project briefing, or delete host files during project delete, tidy or workspace load. A folder swapped for a pipe can no longer freeze the agent.
- Shell commands: a command hidden in base64 or inline code no longer slips past the safety checks. "No match" from a final `grep` no longer hides an earlier failure, and exit 137 names both possible causes.
- Section §4XC.

## 2026-12-08 — No more "promote this to a project?" footer

- Replies in a free chat no longer end with "💡 This looks like ongoing work … Want me to promote it to a tracked project?". It counted file writes from other chats, and it used a greeting as the project title. A chat still becomes a project when you ask.
- Section §4WZ.

## 2026-12-08 — The health check counts labs from the labs host

- The health check said "6 live labs", but the labs host had 1. Labs that expired stayed "live" in the agent's records whenever the conversation that made them never listed its labs again.
- The health check now asks the labs host for its own list. It reports the host's count, and how many records the host no longer lists. It still changes nothing.
- At start and every 6 hours, the agent closes the records of labs the host no longer has, for every conversation and project. A record is closed only when the host confirms that lab is gone with nothing left.
- Section §4WY.

## 2026-12-08 — A refusal by design gets its own label: "refused"

- A turn that ends because the request may not do something (for example, the owner-only code view asked for in a shared channel), or because the file asked about does not exist, is now booked "refused", no longer "failed". It is counted apart from both ok and failed. A reply that claims success when every call was refused is still booked failed.
- The agent still treats the refusal as a stop while it works: it does not retry a refused action.
- Smaller fixes: the CLI help no longer says ratings retrain anything. Two readers of the "attempt aborted" marker now ignore one quoted inside code. The home-area weather has its own reference page, and three documentation pages for code that no longer runs were removed.
- Section §4WX.

## 2026-12-08 — Machine addresses moved out of the code

- The private network addresses of the other machines (the worker, the image node, the handheld) and the network's name were written into the code, tests and journal, which are published. They are now settings in a private file outside the code; the code holds only placeholder addresses, and a test fails if a real one appears again.
- Nothing changes in use: the agent and the web console get the same addresses from their start scripts. The handheld receives its settings with its next deploy.
- Section §4WW.

## 2026-12-08 — Documentation brought up to date

- Every documentation page (138 pages and the README) was checked against the code and the settings the agent actually runs with, and 104 pages were corrected: names that had been renamed, parts described as running that were removed or are switched off (the idle learning loops, the self-play, the Mirror, sub-agents, confirmation steps), old model and context figures, and recent behaviour the pages had not caught up with.
- The pages the agent reads about itself (its manual) now describe it as it is: only the owner's facts are added to each request, the answer checks are mechanical with one short repair round, the main model is Qwen4 with a 524k window, and forgetting a rule happens at once.
- Section §4WV.

## 2026-12-08 — The agent can read its own manual, code and changes
- New `introspect` actions, for the owner in a private conversation only: `manual` (what the agent can do and what it is made of, built from its docs and code), `code` (search its own source, or read a file of it) and `changes` (this changelog, plus which files each deploy changed).
- At every start the agent records a fingerprint of its code. When the code is different from the last start, that counts as a new deploy, and the files it changed are noted.
- It reads a copy of the code taken when it started, not the working tree. That is the version the agent started with; a module first loaded later in the run is read from the working tree at that moment, so an edit made after the start can be running without being in the copy until the next start.
- Until the start's own record is made (about a second), or if it fails or is switched off (`GHOST_SELF_KNOWLEDGE=0`), the three actions say the record is not available rather than describe an older copy.
- A project task that asks the agent to analyse itself now gets the manual instead of answering from nothing.
- Reading a file of its code with a search word opens the file at the first line that has it (the first live test read the top of the file twice and was stopped by the loop breaker); naming a package as a path lists its files.
- Reading its own source file through the file tool now points it to the code reader; older change entries say their date plainly.
- A reply that quotes an internal abort marker inside code (as when explaining the loop breaker) is no longer booked as an aborted turn.
- (§4WU)

## 2026-12-08 — Spoken replies use the Everly voice
- The text-to-speech voice changed from Maeve to Everly, after an evaluation of the voices the speech service has. (§4WT)

## 2026-12-08 — Live model: SC117 Qwen4-35B at 512k context
- The live model is now the SC117 abliterated Qwen4-35B-A3B (IQ3_XXS) with a 524k context window, after a blind comparison against the previous uncensored model (slightly more right answers, fewer wrong). (§4WS)

## 2026-12-07 — Face swap: the tool writes the swap sentence
- A face swap now asks the image node with the tool's own sentence (the face of the person in the other picture, with their features named) instead of the model's wording, which missed more often. A group photo is refused with the way out, rather than falling back to a whole-picture render. (§4VQ-b)

## 2026-12-07 — Owed checks and small fixes
- A model-server outage no longer counts against the mood as the agent's own trouble; a correction from the owner moves the mood a little more.
- A stored note whose text holds an encoded token (for example in a link) is masked in place instead of being re-encoded; reply smoothing now logs the text it removed.
- The "pending consolidation" counter was removed from the health report (nothing was pending; it only grew). (§4WQ, §4WR)

## 2026-12-07 — Recall's owner-fact word rule measured and kept
- No code change: a stricter word rule for matching owner facts was tried and lost real owner answers, so the existing rule (which shares a 5-letter prefix) stays. A fixed scorecard of 186 recall checks now guards it. (§4WP)

## 2026-12-07 — Address handling: postcode restored
- The home address keeps its postcode again; markup between a street and its number no longer lets the address slip past the masking. (§4WO)

## 2026-12-07 — Memory consolidation and cleanup reviewed
- A review of the existing consolidation, aging, cleanup and episode code: its fixes to consolidation and episodes shipped (unused write-time merge code removed, episode end reasons recorded in one place, stored arguments masked). A new ranking of owner facts in recall was tried for 13 rounds and rolled back to the original. (§4WN)

## 2026-12-06 — Memory pipeline: facts are only added
- The memory extractor only adds facts, never rewrites or deletes what the owner told it; recall reads hidden fields one way; stores keep what the owner said. (§4WM)

## 2026-12-06 — Weather and location use the home area
- Weather and location tools can use the suburb of the hidden home address (the full address still never leaves). (§4WL)

## 2026-12-05 — Unusual live requests tested
- A live run of 57 unusual requests; a test's knowledge-base document is temporary (one day); a probe remembers the site that refused it. (§4WJ)

## 2026-12-05 — Search service on nova (not used by the agent)
- A Brave-API search service was built on nova and benchmarked against the Tor search path. It is not connected to the agent. (§4WK)

## 2026-12-04 — Project flow fixes
- Redo after a replan, bulk delete of tasks, a list sent to task_add becomes a decomposition, the file map and change log fixed, probe transcripts registered where they are cited, the failure banner no longer repeats the result's first line. (§4WE–§4WI)

## 2026-12-04 — Effort levels named like the model names them
- The web, CLI and handheld clients show the model's own effort names (Low / High / X-high); no "Default" entry. (§4WD)

## 2026-12-04 — A named effort level no longer re-reads the whole conversation
- A request that named an effort level while the server's level was unknown re-read its whole conversation after each probe; fixed. (§4WB)

## 2026-12-04 — Qwen4-35B ready and live
- Qwen4-35B-A3B with its own llama.cpp build and model profile; a re-run of the answer census on it. (§4WA, §4WC)

## 2026-12-03 — Portfolio advice: honest numbers
- "Over 1 day" means one finished trading session; the share count says which price it used; a number is never guessed. (§4VZ)

## 2026-12-03 — Outside calls save the conversation first
- A call from an outside program saves the kept conversation to disk before it takes the model, instead of being refused. (§4VY)

## 2026-12-02 — Replies in shared channels get their own head
- The owner's reply in a shared Slack channel is built from its own prompt head, so private context stays out of it. (§4VX)

## 2026-12-01 — Long requests re-read only what is new
- Long state sections are kept once and only changed lines are marked, so a long request does not re-read everything each step. (§4VW)

## 2026-12-01 — Logs show when a request really ends
- A streamed request's frame closes when the request ends, and a stop that forced a report says why. (§4VV)

## 2026-12-01 — Humour and directness can move again
- The humour dial reads the agent's own work; directness reads each day as two numbers (faulted / approved). (§4VU)

## 2026-11-30 — The correction judge's ruling is read
- The judge that decides whether the owner corrected the agent had never been read (zero corrections ever counted); fixed. (§4VT)

## 2026-11-30 — Seven fixes from the live log
- Render budget, deadlines, the served model in turn records, the age note, a Slack hint and the search step line. (§4VS)

## 2026-11-27 — Face swaps edit only the head
- `image_generation(face_only=true)` edits the head and pastes it back, with a second head render on a miss. (§4VQ)

## 2026-11-26 — Model profiles
- What is particular to a model (tokenizer, effort levels, quirks) lives in one profile file per model; an unknown model gets a generic profile. (§4VM–§4VP)

## 2026-11-24 — Screen claims and the job-wake clock
- A reply that contradicts what the screen showed gets a footer; a finished background job wakes the agent within 45 minutes. (§4VK)

## 2026-11-23 — Pictures at 1152×768; reach and cover checks
- Images render at 1152×768 (crossed eyes came from the render size). Code that names hosts the agent never reached gets a reach check. (§4VJ, §4VG)

## 2026-11-23 — Portfolio advisor
- A portfolio advisor over the read-only IBKR data, for a beginner, with no reminders. (§4VH)

## 2026-11-21 — Intent reading
- The agent reads what the owner wants from a request before acting on it (all owner effects on). (§4VE)

## 2026-11-20 — Research, search and functional fixes
- One research distillation at a time; search engines over several Tor circuits; image retry from the source; fixes from a live functional run. (§4UZ, §4VA–§4VD)

## 2026-11-19 — Fixes from the four-subsystem review
- Internet tools, code generation, projects and mid-turn progress: every finding of the review fixed. (§4UY)

## 2026-11-18 — Mood reads batch tasks and cut turns
- Background task batches and failed or cut turns reach the mood; an undo brings back the matching ledger. (§4UW)

## 2026-11-17 — Builds that check themselves
- Coding mechanics: a page check, a checklist, "it ran" is told apart from "it passed a syntax check". (§4UU)

## 2026-11-16 — Live steps while the agent works
- The web and CLI clients show steps as the agent works, like Claude Code. Who-may-act refusals name their reason. (§4UT, §4UR)

## 2026-11-14 — The character system checked against its own data
- Evaluated end to end from live data and fixed; a job log the model already read does not wake it again. (§4UP, §4UO)

## 2026-11-13 — Living projects; honest internet tools
- Projects stay open until the owner closes them, with a change log. Web search reads the top pages instead of snippets and fails honestly. (§4UM, §4UN)

## 2026-11-12 — No confirmations; coding guards relaxed
- Nothing asks the owner for a yes any more (only who-may-act walls remain). Coding and project guards relaxed for the dense model. The Mirror was removed; `mirror` shows the character's path. (§4UK, §4UI, §4UH)

## 2026-11-11 — Ghost Personality: a character that moves by itself
- Three dials (warmth, humour, directness) and one sentence that says them; they move a step at a time from how the agent's days go. (§4UG, §4UH)

## 2026-11-10 — Documentation by feature
- The docs were restructured into feature pages with What it does / Try it / How it works / Where it runs / Limits. Mood, tone and self-image designed as one. (§4UC, §4UA)

## 2026-11-09 — Sentiment of the owner's messages; the web face
- A sentiment model on nova reads the tone of the owner's messages and nudges the mood. The web face got its green rim, nine moods and hypercube. (§4TW, §4TT–§4TV)

## 2026-11-07 — Spoken replies on nova
- Spoken English replies come from a speech service on nova; a speaker button and talking over a reply in the web client. (§4TK–§4TN)

## 2026-11-06 — Portfolio tool; a real mood
- A read-only IBKR service and the `portfolio` tool. The mood became automatic, adjustable in chat and audible in replies. The lesson store was removed. (§4TI, §4TC, §4TD)

## 2026-11-05 — The learning system reduced to the owner's rules
- Only rules the owner dictates remain ("learn this rule: …"); automatic lessons, the replay loop, the regression suite and the macro engine were removed. The health check reports the stores and services. (§4SZ, §4TA, §4SY)

## 2026-11-05 — Labs
- Disposable lab machines on a separate host (`lab` tool) replace the local Postgres admin tool; a project owns its runs, services, jobs and labs. (§4SX)

## 2026-11-02 — Experiments need evidence
- A model experiment closes as done only with a kept probe transcript; the projects system audited and redesigned. (§4ST, §4SU)

## 2026-11-01 — Slack maintenance mode; a batch of tasks runs past one that waits for you
- While maintenance mode is on, the Slack bot answers with a short notice and sends nothing to the agent. The owner switches it in a direct message ("maintenance on", "maintenance off"). (§4SQ)
- A project task waits for you only when its text really asks for a decision: "confirmation" inside another word no longer stops it. "Do all tasks" skips a waiting task, goes on, and names it at the end. (§4SR)
- A follow-up after a very long request starts sooner. When Ghost asks you to confirm in a new message, that no longer counts as a broken promise. (§4SO, §4SP)

## 2026-10-31 — Memory clean-up reviewed; better speech recognition
- "I'm not selling the BMW after all" no longer deletes the BMW from your profile. When the small model that sorts new facts is away, the facts wait for it instead of being lost. (§4SN)
- Speech is written down by Whisper on a machine of its own, better in Greek. (Replaced again on 2026-12-22.) (§4SL)
- Starting a service with a new command replaces the old one. A refused address on the web no longer blocks the agent's own local server. (§4SK)
- The news skill reads 18 sources instead of one. (§4SJ)

## 2026-10-30 — Documents, facts and recall reviewed; sub-agents and dream mode removed
- Recall rates its matches with limits measured on real questions; before, every hit counted as a strong one. Binary files are refused, and a scanned PDF without text is reported as partly read. (§4SE)
- Sub-agents, the swarm and dream mode are gone, because they were not needed. (§4SI)
- A large file written in parts closes when its content ends, and a web page is then checked as a whole. (§4SH)
- Background builds step back when you send a request. The sandbox has the PostgreSQL 18 client. The face reacts in a more varied way. (§4SD, §4SF, §4SG)

## 2026-10-29 — Send a message while Ghost works; long builds have no time limit
- A message sent during a request is read at the next step, and "stop" also ends a command that is running. (§4RZ, §4SB)
- A build that makes progress is no longer cut off after an hour in the web page and the CLI. A file write that finds the file busy is tried again. (§4SD)
- Restarting the agent no longer makes the model read a long conversation again from the start. (§4SA, §4SC)

## 2026-10-27 — A more reliable browser
- A long series of steps in the browser gets its whole time budget; before, 21 steps had the time meant for one. When the time does run out, the finished steps are kept and reported. (§4RX)
