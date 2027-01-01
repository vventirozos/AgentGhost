// The dashboard's chat, tool tiles and voice. stage.js owns the 3D scene; live.js talks to the agent.
import { api, call, cubesOf, landStep, lastSaid, mindOf, newlySaid, readStream, runSecs, stepHead, taskTitle, thoughtMs } from './live.js?v=26';
import { openFeed, ME, copyIsAhead, copyHasLast, nthAsked, whichAsked } from './feed.js?v=1';
import { renderMarkdown, _ownApiUrl, _stripInternalTags, _historyContent, _speechLive, _speechChunks, _heldSpeech, _isCleanReply, _holdWordIn, composeUploadRequest } from './shared.js?v=8';
import { VIEW, app, $, h, icon, I, store, uuid, stands, patch, settle as placed } from './dom.js?v=5';
import { initExtras } from './extras.js?v=25';
import { createConversation, endsReading, endWord, isEcho, likeStop, talkedOver, TALK } from './converse.js?v=11';
import { openMic } from './mic.js?v=2';
import { isStopWord, isWordless } from '../bargein.js?v=1.6';
import { chartEl, fromCsv, fromTableEl, normalise, tableChartEl, tableKey } from './chart.js?v=3';
const clamp=x=>Math.max(0,Math.min(1,x)), nap=ms=>new Promise(r=>setTimeout(r,ms));
// each browser tab keeps its own conversation; a new tab opens the current one (boot), or without the live feed the one used last
const perTab={ get:k=>{ try{ return sessionStorage.getItem(k)??localStorage.getItem(k); }catch{ return null; } }, set:(k,v)=>{ try{ if(v==null){ if(localStorage.getItem(k)===sessionStorage.getItem(k)) localStorage.removeItem(k); sessionStorage.setItem(k,''); } else{ sessionStorage.setItem(k,v); localStorage.setItem(k,v); } }catch{} } };
const SID='ghost_dash_session', GUEST='ghost_dash_members', FLIGHT='ghost_dash_inflight', SOUND='ghost_dash_sound';
// the server refuses more than 500 messages in one request and the agent has the earlier ones stored
const SEND_LAST=400, SEND_BLOCK=100;      // old messages are left out 100 at a time: the start of what is sent stands still
// the request this tab follows; `drop` also takes another tab's leftover of the same request or conversation out of the shared copy
const flight={ get:()=>{ try{ return JSON.parse(perTab.get(FLIGHT)); }catch{ return null; } }, set:f=>perTab.set(FLIGHT,JSON.stringify(f)),
  drop(same){ const f=flight.get(); if(f&&same(f)) perTab.set(FLIGHT,null); try{ const l=JSON.parse(localStorage.getItem(FLIGHT)); if(l&&same(l)) localStorage.removeItem(FLIGHT); }catch{} } };
const plain=c=>typeof c==='string'?c:Array.isArray(c)?c.map(p=>p?.type==='text'?p.text:'').filter(Boolean).join('\n')||'(a picture)':'';
const ago=ms=>{ const s=Math.round(ms/1000); return s<90?`${s} s`:`${Math.round(s/60)} min`; };

export function initUI(stage){
  const log=$('#log'), more=$('#more'), form=$('#composer'), input=$('#ask'), mic=$('#mic'), go=$('#go'), snd=$('#snd'), bars=$('#bars'), caption=$('#caption'), note=$('#note'), tiles=$('#tiles'), fresh=$('#new'), who=$('#who'), tab=$('#tab'), drawer=$('#drawer'), slist=$('#slist'), snote=$('#snote'), wipe=$('#wipe'), tray=$('#queue');
  // What stands in the message box and is not sent outlives a reload (a phone drops a page in the background). It belongs to its conversation,
  // so a member's text never stands in one of the owner's. {text, edit: what an earlier message was being changed to}
  const DRAFT='ghost_dash_draft:', SENT='sent:', drafts={ get:id=>{ try{ const d=JSON.parse(sessionStorage.getItem(DRAFT+id)); return d&&typeof d==='object'?d:null; }catch{ return null; } }, set:(id,d)=>{ try{ d?sessionStorage.setItem(DRAFT+id,JSON.stringify(d)):sessionStorage.removeItem(DRAFT+id); }catch{} } }; let drafted=null;
  const keepDraft=()=>{ if(!box) return; const text=editing?editing.draft:input.value, edit=changed(), now=text.trim()||edit?JSON.stringify({text,edit}):''; if(now===drafted) return; drafted=now; drafts.set(sid,now?{text,edit}:null); };
  let box=false;      // the box holds this conversation's text: not before the page has put it there
  const unbox=first=>{ const d=drafts.get(sid); drafted=null; box=true; if(!first||d) input.value=typeof d?.text==='string'?d.text:''; if(typeof d?.edit==='string'&&d.edit) putBack(d.edit,'Your edit, not sent'); };
  let X={attached:()=>false,busy:()=>false,moved(){}}, sending=false, editing=null; mic.append(icon(I.mic)); let sid=perTab.get(SID), history=[], trimmed=new Set(), cards=[], turn=null, sound=store.get(SOUND)==='1', rec=null, asking=false, hold='', holdT=0;
  let newTab=true; try{ newTab=!sessionStorage.getItem(SID); }catch{}
  if(!sid){ sid=uuid(); perTab.set(SID,sid); }
  // ----- who is asking: the owner, or a member. A member conversation is one the agent recalls and keeps nothing of the owner's for
  // (no stored session, no memory, search and pictures only). The mark belongs to ONE conversation id: every change starts a new
  // conversation, so the owner's history never goes out as a member's and a member conversation never becomes a stored session -----
  // An id on the list is a member's for good, in every tab: a member conversation that left unsent messages behind is opened again from
  // the Sessions list, and must come back as a member's. The list is the last 200; an id that leaves it takes its unsent messages along.
  const mine=new Set(), members=()=>{ try{ const l=JSON.parse(store.get(GUEST)); return Array.isArray(l)?l.filter(x=>typeof x==='string'):[]; }catch{ return []; } };
  const guest=()=>mine.has(sid)||members().includes(sid);
  const mode=()=>{ const g=guest(); who.value=g?'member':'owner'; who.title=g?'Member: Ghost recalls and keeps nothing of yours here, and has only search and pictures':'Owner: your own conversation. Pick Member for one that recalls and keeps nothing of yours'; document.body.classList.toggle('guest',g); };
  const setGuest=()=>{ mine.add(sid); const l=members().filter(x=>x!==sid); l.push(sid); for(const old of l.splice(0,Math.max(0,l.length-200))) forgetQ(old); store.set(GUEST,JSON.stringify(l)); mode(); };
  // a new conversation of the same kind: whatever empties the page (New chat, a deleted session, Clear all) keeps who is asking
  const anew=()=>{ endEdit(); const g=guest(), t=input.value; drop_(); input.value=''; leave(uuid()); if(g) setGuest(); if(t){ input.value=t; buttons(); } };      // what is typed goes along: it is still for whoever is asking now
  let all=[], pinned=true, wasAt=0, unasked=false;
  // The page follows what is written only while the reader is at the end (`pinned`). The first step up lets go, by wheel, finger or key; coming back
  // down near the end takes hold again. Only the owner's own act (a message sent, a conversation opened) moves the page there by force (`f`); unasked: what happens now is not one.
  log.addEventListener('scroll',()=>{ const at=log.scrollTop, rest=log.scrollHeight-at-log.clientHeight; if(rest<2||at>wasAt&&rest<60) pinned=true; else if(at<wasAt) pinned=false; wasAt=at; });
  const bottom=f=>{ if(f&&!unasked) pinned=true; if(pinned){ log.scrollTop=log.scrollHeight; wasAt=log.scrollTop; } };
  let keepNote=''; const say=(t,secs=6)=>{ hold=t; holdT=secs; };                       // a line under the stage, for a few seconds
  const TITLE=document.title, ear=()=>C?.capturing()?2:C?.live()?1:0; let heard=0;      // what the page shows about the microphone: 2 hears someone, 1 listens
  const buttons=()=>{ keepDraft(); if(hold&&hold===keepNote&&!C?.waiting()) hold='';      /* nothing is kept any more */ const text=!!input.value.trim(), files=X.attached(), b=sending||(!!turn||talking())&&!text&&!files; input.style.height=''; input.style.height=Math.min(168,input.scrollHeight)+'px'; input.placeholder=files?'Ask about it, or send it without a question':C?.capturing()?'Hearing you…':C?.live()?'Listening, just talk':turn?C?.asleep()?'Add something, or say “Hey Ghost”':'Add something while Ghost works':C?.asleep()?'Ask something, or say “Hey Ghost”':'Ask something'; go.replaceChildren(icon(b?I.stop:I.send)); go.title=!b?files&&!text?'Upload':'Send':sending||turn?'Stop':'Stop speaking'; go.setAttribute('aria-label',go.title); const talk=C?.on(); mic.disabled=!talk&&(sending||!!editing||X.busy()||clearing); mic.title=talk?'End the conversation':C?.asleep()?'Waiting for “Hey Ghost”. Click to talk now, hold to record one message':'Talk with Ghost. Hold to record one message'; mic.classList.toggle('wait',!!C?.asleep()); mic.setAttribute('aria-label',mic.title); if(!rec) mic.setAttribute('aria-pressed',!!talk); mic.classList.toggle('live',!!talk); mic.classList.toggle('count',C?.left()!=null); document.title=(C?.live()?'● Listening · ':'')+TITLE; heard=ear(); shown=busy(); fresh.disabled=who.disabled=shown; };
  const setSound=()=>{ snd.replaceChildren(icon(sound?I.on:I.off)); snd.title=sound?'Replies are spoken':'Replies are silent'; snd.setAttribute('aria-label',snd.title); snd.setAttribute('aria-pressed',sound); };

  // ----- the agent's voice: chunks of the reply, spoken in order; the wave follows the real sound -----
  let ctx=null, held=false; const audio=()=>{ ctx??=new AudioContext(); if(held) ctx.suspend(); else wakeUp(); return ctx; };
  // not only 'suspended': an iPhone that was locked or took a call says 'interrupted', and may want a touch before it plays again
  const wakeUp=()=>{ if(ctx&&!held&&ctx.state!=='running') ctx.resume().catch(()=>{}); };
  document.addEventListener('visibilitychange',()=>{ if(!document.hidden&&talking()) wakeUp(); }); addEventListener('pointerdown',()=>{ if(talking()) wakeUp(); },true);
  // someone is talking: the reply waits where it is, and carries on if it was nothing
  const hold_=v=>{ held=v; if(v) ctx?.suspend(); else wakeUp(); }, goOn=()=>{ if(!C?.capturing()) hold_(false); };      // goOn: about something said earlier, so not under somebody who talks now
  const LOW=.1; let low=false;                                        // the voice is lowered while somebody may be talking over it
  // the face is there for every reply, read aloud or not (operator 12-26): so many seconds more, from the text as it comes. They count from when the face stands: the icons of quick tools go first, and may take LATE_S
  const FACE_S=3.5, GAP_S=2.5, LATE_S=15; let replies=0, late=0, novoice=false;      // novoice: the voice failed
  const replying=T=>{ if(T.stopped) return; if(!replies) late=0; replies=Math.max(replies,replies?GAP_S:FACE_S); };
  addEventListener('visibilitychange',()=>{ if(!document.hidden&&!turn) replies=0; });      // written while nobody looked
  let V=null;                                                         // {texts, clips, node, an, buf, fetching}
  const talking=()=>!!V&&(!!V.node||V.fetching||V.texts.length>0||V.clips.length>0);
  function hush(){ const v=V; V=null; aloud=[]; read=false; replies=0; if(v?.node){ v.node.onended=null; try{ v.node.stop(); }catch{} } buttons(); }
  function speak(chunks){ if(!chunks.length) return; V??={texts:[],clips:[],node:null,fetching:false,peak:.05}; V.texts.push(...chunks); fetchNext(V); buttons(); }
  // a clip that did not come is asked for once more. If that fails too the reading of this reply ends: with a step missing it would say something else
  const clipOf=async(v,t)=>{ try{ return await audio().decodeAudioData(await api.say(t)); }catch(e){ await nap(400); if(V!==v) throw e; return audio().decodeAudioData(await api.say(t)); } };
  async function fetchNext(v){ if(v.fetching||!v.texts.length) return; v.fetching=true; const t=v.texts.shift();
    try{ const clip=await clipOf(v,t); if(V!==v) return; clip.text=t; novoice=false; v.clips.push(clip); play(v); }
    catch(e){ if(V!==v) return; v.texts=[]; novoice=true; if(turn) turn.voiced=false; say('The voice did not work, so the rest is not read: '+e.message); }
    v.fetching=false; fetchNext(v); buttons(); }
  function play(v){ if(v.node||rec||asking||V!==v||!v.clips.length) return; const c=audio(), n=c.createBufferSource(); n.buffer=v.clips.shift(); aloud=[...aloud.slice(-2),n.buffer.text]; if(!v.an){ v.an=c.createAnalyser(); v.an.fftSize=1024; v.buf=new Float32Array(1024); v.out=c.createGain(); v.out.gain.value=low?LOW:1; v.an.connect(v.out); v.out.connect(c.destination); } n.connect(v.an); v.node=n; n.onended=()=>{ v.node=null; play(v); buttons(); }; n.start(); read=true; }
  const loud=(o)=>{ o.an.getFloatTimeDomainData(o.buf); let s=0; for(const x of o.buf) s+=x*x; s=Math.sqrt(s/o.buf.length); o.peak=Math.max(.03,o.peak*.998,s); return s<.004?0:Math.pow(clamp(s/o.peak),.7); };
  // how bright the sound is, from "oo" at 0 to "ee" at 1: how far 1.6 to 3.4 kHz lies under 250 to 900 Hz, in the analyser's steps of .27 dB. It shapes
  // the mouth of the face. The two ends are measured on Ghost's own voice (12-26): half of its sound lies between -82 and -48
  const tone=o=>{ if(!o.an.getByteFrequencyData) return null; o.fr??=new Uint8Array(o.an.frequencyBinCount); o.an.getByteFrequencyData(o.fr); const hz=o.an.context.sampleRate/o.an.fftSize, mean=(a,b)=>{ let s=0,n=0; for(let i=Math.round(a/hz);i<b/hz;i++,n++) s+=o.fr[i]; return s/n; }; return clamp((mean(1600,3400)-mean(250,900)+95)/75); };
  // ----- a conversation: the microphone stays open, and a pause sends what was said (converse.js). Talking over a reply interrupts it -----
  // chat: what Ghost works on was asked after "Hey Ghost", so its reply opens a window for the next words; read: the reply was read aloud
  const READ_MS=10000, TEXT_MS=20000; let chat=false, read=false, cutIn=false;      // cutIn: somebody talked over the reading; it stopped, and Ghost listens now, also while it still works
  let C=null, aloud=[], misses=0, room=0;             // aloud: the last chunks played; misses: how often noise paused this reply; room: counts the conversations this page showed, so words stay with theirs
  const OLD='You said this some minutes ago, so it was not sent', MISSES=3, ECHO='This sounded like Ghost’s own voice, so it was not sent';
  const talkOf={ openMic, hear:wav=>api.hear(new Blob([wav],{type:'audio/wav'}),'voice.wav',true),
    speaking:()=>talking(), working:()=>!!turn||!!settling, deaf:()=>misses>=MISSES,
    tag:()=>({room,aloud:aloud.join(' ')}), speech(){ hold_(true); buttons(); return talkOf.tag(); },
    nothing(i){ if(i.over&&++misses===MISSES) say('The microphone seems to hear the loudspeakers. This reply can be stopped with the button; a headset avoids it.',8); hold_(false); buttons(); },
    // i.at: when it was said. It may have waited: what Ghost began after that is none of its business
    words(t,i){ if(i.over&&i.after<TALK.echoMs&&!isStopWord(t)&&!endsReading(t,i.tag.aloud)&&isEcho(t,i.tag.aloud)){ Q=Q.filter(q=>q.note!==ECHO); later_(t,ECHO,i.tag.room); talkOf.nothing(i); return false; } hold_(false); const c=said(t,i.tag.room,i); if(c!==null) chat=c&&i.once; buttons(); },
    tray(t,i){ goOn(); later_(t,OLD,i.tag.room); buttons(); },
    error(e,start,sofar,i){ if(!start) goOn(); if(start&&wakes&&e.name!=='NotAllowedError'){ if(!told) say(micError(e)+' Ghost keeps trying.',8); told=true; buttons(); return; } if(start&&wakes) setWake(false); if(sofar) later_(sofar,'The rest of this could not be written down',i.tag.room); say(start?micError(e):'That could not be written down: '+e.message,8); buttons(); },
    // its sound is not lost: converse.js asks again, and `words` comes when it worked
    kept(e,first){ goOn(); if(first) say(keepNote=`That could not be written down yet: ${e.message.replace(/\.$/,'')}. Ghost keeps it and sends it when it can.`,10); buttons(); },
    unheard(e){ if(rec||asking) return; say(`“Hey Ghost” does not work now: ${e.message.replace(/\.$/,'')}. Ghost goes on trying.`,30); fails(); },
    standby:()=>wakes, ignore:()=>!!rec||asking,
    sounding(){ if(!V?.node||!V.an||held) return false; V.an.getFloatTimeDomainData(V.buf); let s=0; for(const x of V.buf) s+=x*x; return s/V.buf.length>4e-4; },
    mine:t=>t.trim().split(/\s+/).length>2&&isEcho(t,aloud.join(' ')), duck(v){ low=v; if(V?.out) V.out.gain.setTargetAtTime(v?LOW:1,audio().currentTime,v?.02:.15); },
    // talking over the reading needs no phrase. It ends the reading only: the work goes on, and nothing of it is sent, it may be for somebody else.
    // After "ok, thanks" that is all; after "stop" or anything else Ghost listens for what is wanted instead (operator 12-23: "stop still opens a window")
    quiet(t,stayed,apart){ if(!talking()&&!(turn?.voiced&&turn.answering)) return; const reply=aloud.join(' '), echo=t.trim().includes(' ')&&!endWord(t)&&isEcho(t,reply); if(echo) apart=false; if(endsReading(t,reply)||apart&&(endWord(t)||likeStop(t))){ if((endWord(t)||endWord((t.match(/[^.!?…,]+/g)||[]).filter(x=>/\p{L}/u.test(x)).at(-1)||''))==='thanks') chat=chat&&asks(); else{ cutIn=true; chat=false; } } else if(talkedOver(t,reply,stayed,apart)) cutIn=true; else{ if(/\p{L}/u.test(t)&&!(t.trim().includes(' ')&&isEcho(t,reply))) say(`Heard “${t.length>60?t.slice(0,60)+'…':t}” and read on`,5); return; } silence(); return true; },
    window(){ if(cutIn){ if(!editing&&!sending&&!clearing&&!booting&&!X.busy()) return READ_MS; cutIn=false; } if(!chat||turn||settling||talking()||Q.some(q=>q.state==='later')) return 0; if(editing||sending||clearing||booting||X.busy()){ chat=false; return 0; } return read?READ_MS:TEXT_MS; },
    opened(early){ chat=cutIn=false; misses=0; if(!early) chime(true); buttons(); },
    // the bare phrase gets a sound; with a request behind it the answer is the sign
    woke(bare){ misses=0; cutIn=false; audio(); if(bare){ mute(); hush(); chime(true); } buttons(); },
    dead(name){ say(`${name||'The microphone'} gives only silence. It may be muted, or in a closed laptop: choose another microphone in the computer’s sound settings, then click here again.`,30); stale=true; },
    closed(why,awake,timed){ hold_(false); cutIn=false; if(why==='reading') chat=true; else if(why==='owner'||!turn&&!settling) chat=false; if(why==='idle'&&timed) chime(false); if(wakes){ if(C.asleep()){ if(stale){ C.shut(); waitFor(); } } else again_(); if(why==='lost'&&awake) say('The microphone went away. Ghost listens again when it is back.',8); } else if(why==='idle') say('The microphone is off: nobody spoke for three minutes.',8); else if(why==='lost') say('The microphone went away, so the conversation ended.',8); buttons(); } };
  C=createConversation(talkOf);
  // ----- "Hey Ghost": the microphone waits for the phrase. One tab of this browser does it (a lock), or all of them would answer -----
  const WAKES='ghost_dash_wake', wakeItem=$('#files [data-do=wake]'); let wakes=false, wanted=false, release=null, asked_wake=null, retry=0, told=false, inputs='', stale=false;      // stale: the open microphone is not the one to use any more
  // up: it listens; down: it stopped. Like the replies, only with the speaker button on
  const tones=(notes,loud=.07)=>{ if(!sound) return; const c=audio(), g=c.createGain(); g.connect(c.destination); g.gain.setValueAtTime(0,c.currentTime); g.gain.linearRampToValueAtTime(loud,c.currentTime+.02); g.gain.exponentialRampToValueAtTime(.0005,c.currentTime+.14+notes.length*.09); notes.forEach((f,i)=>{ const n=c.createOscillator(); n.frequency.value=f; n.connect(g); n.start(c.currentTime+i*.09); n.stop(c.currentTime+.16+notes.length*.09); }); };
  const chime=up=>tones(up?[660,990]:[660,440]), fell=()=>tones([440,349,262],.05);      // fell: a spoken request came to nothing
  let toned=false; const fails=()=>{ toned=true; }, toneNow=()=>{ if(toned&&!talking()){ toned=false; fell(); } };      // not over a sentence that is still read
  const waitFor=()=>{ clearTimeout(retry); if(!inputs) mics().then(l=>{ inputs||=l; },()=>{}); if(C.on()||C.asleep()) return; stale=false; if(wakes) C.open(true).then(async()=>{ if(C.asleep()){ told=false; inputs=await mics().catch(()=>''); } buttons(); }); };
  function again_(){ clearTimeout(retry); retry=setTimeout(waitFor,15000); }
  function setWake(on,keep=true){ told=false; if(keep) store.set(WAKES,on?'1':null); wanted=on; wakeItem.setAttribute('aria-checked',on); wakeItem.querySelector('i').textContent=on?'On':'Off';
    if(on&&!asked_wake){ const L=navigator.locks, stop=asked_wake=new AbortController(), held=()=>new Promise(r=>{ release=r; wakes=true; waitFor(); }); if(L) L.request('ghost-dash-wake',{signal:stop.signal},held).catch(()=>{}); else held(); }
    if(!on){ asked_wake?.abort(); asked_wake=null; clearTimeout(retry); const talk=C.on(); wakes=false; if(!talk) C.shut(); release?.(); release=null; }
    buttons(); }
  addEventListener('storage',e=>{ if(e.key===WAKES&&(e.newValue==='1')!==wanted) setWake(e.newValue==='1',false); });
  // a page that was just loaded may not use sound before the first touch; a microphone that was plugged in is not used by itself
  addEventListener('pointerdown',()=>{ if(wakes&&!C.on()&&!C.asleep()) waitFor(); },true);
  let plug=0; const mics=async()=>(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='audioinput').map(d=>d.deviceId+d.label).sort().join();
  navigator.mediaDevices?.addEventListener?.('devicechange',()=>{ clearTimeout(plug); plug=setTimeout(async()=>{ const now=await mics().catch(()=>inputs); if(now===inputs) return; const first=!inputs; inputs=now; if(!first&&wakes){ if(C.asleep()){ C.shut(); waitFor(); } else stale=true; } },1500); });      // opening a headset's microphone is a change of its own: only another list of microphones counts
  const micError=e=>e.name==='NotAllowedError'?'No microphone access. Allow it in the browser and try again.':e.name==='NotFoundError'?'No microphone was found.':e.message;
  // what was said, by where the page stands. It is never dropped: what cannot go out now waits over the composer
  // a conversation being cleared or deleted empties its list: words wait until that is over
  function later_(t,note,r){ if(clearing){ setTimeout(()=>later_(t,note,r),200); return; } putBack(t,r===room?note:'You said this in another conversation, so it was not sent'); }
  // Ghost's last words were a question: "ok, thanks" is the answer to it
  const asks=()=>!turn&&/[?;]\W*$/.test(plain(history.at(-1)?.role==='assistant'?history.at(-1).content:'').trim());
  // this reply is not read any more, also not after the agent's next step
  const silence=()=>{ toned=false; mute(); if(turn) turn.voiced=false; hush(); };
  function said(t,r,i){ if(r!==room){ if(!isStopWord(t)) later_(t,'',r); return false; }
    const e=endWord(t); if((isStopWord(t)||e)&&(i.past||all.at(-1)?.began>i.at)) return null;      // "stop" is for what went on when it was said
    if(isStopWord(t)){ if(turn) halt(i.at); else hush(); return false; }
    if(e&&(e==='thanks'?!asks():talking()||!turn&&!settling&&!asks())){ if(talking()){ silence(); return false; } if(C.left()!=null) chime(false); return !!(turn||settling)&&chat; }
    if(editing||sending||clearing||booting||X.busy()){ hush(); later_(t,'You said this while the page was busy, so it was not sent',r); return false; }
    const T=turn; mute(); hush(); if(T||settling){ if(T) T.voiced=sound; enqueue(t); } else if(!send(t,true)){ putBack(t,'Not sent yet'); return false; } return true; }
  // the rest of the reply being written is not read aloud; the agent's next step, or a new request, is
  const mute=()=>{ if(turn&&(talking()||turn.answering)){ turn.cut=true; turn.speech=''; if(turn.catch) Object.assign(turn.catch,{cut:true,speech:''}); } };
  function converse(){ if(app){ app({talk:true}); return; }      /* the app listens, for all of its windows */ if(C.on()){ C.forget(); C.close(true); buttons(); return; }      /* what is being said still counts, what waited does not */ if(rec||asking) return; misses=0; told=false; audio(); if(stale&&C.asleep()) C.shut(); clearTimeout(retry); stale=false; C.open().then(buttons); buttons(); }
  snd.onclick=()=>{ sound=!sound; store.set(SOUND,sound?'1':'0'); setSound(); if(sound){ audio(); if(turn&&!turn.answering&&!turn.stopped) turn.voiced=true; }      /* also the reply Ghost is still working on */ else{ hush(); if(turn) turn.voiced=false; } };
  const BAR=new Float32Array(160); let barT=0, lipT=0;
  function drawBars(cv,color){ const r=Math.min(devicePixelRatio||1,2), w=cv.clientWidth, hh=cv.clientHeight; if(!w) return; if(cv.width!==Math.round(w*r)){ cv.width=Math.round(w*r); cv.height=Math.round(hh*r); } const x=cv.getContext('2d'); x.setTransform(r,0,0,r,0,0); x.clearRect(0,0,w,hh); x.fillStyle=color; const n=Math.min(160,Math.floor(w/5)); for(let i=0;i<n;i++){ const v=BAR[i], b=Math.max(2.5,v*hh*.92); x.globalAlpha=.35+.65*(1-i/n); x.beginPath(); x.roundRect(w-(i+1)*5,(hh-b)/2,3,b,1.5); x.fill(); } }

  // ----- chat -----
  const talked=()=>history.some(m=>m.role==='assistant');            // the first reply moves the focus from the cloud to the chat
  const flip=()=>{ if(!stage.split?.()&&(stage.reading()||log.childElementCount)) show(!stage.reading()); };
  const show=v=>{ if(stage.split?.()&&log.childElementCount) v=true;      /* beside the cloud the conversation is in nobody's way: it is always there */ stage.read(v); if(!stage.split?.()) clearTiles();      /* under the text there is no cloud to point at */ more.replaceChildren(icon(v?I.down:I.up)); more.title=v?'Back to the stage':'Show the conversation'; more.setAttribute('aria-label',more.title); log.inert=!v; if(v) bottom(); };
  const hash=t=>{ let a=5381, b=52711; for(let i=0;i<t.length;i++){ const c=t.charCodeAt(i); a=a*33^c; b=b*31+c|0; } return (a>>>0).toString(36)+(b>>>0).toString(36); };
  const els=new WeakMap();                                            // a history entry -> its place on the page
  // a long message is folded: the reply beside or under it stays in view
  const LONG=600, folded=t=>{ const w=h('div','long'), b=h('button','all'), set=v=>{ w.classList.toggle('open',v); b.textContent=v?'Show less':'Show all'; b.setAttribute('aria-expanded',String(v)); }; b.type='button'; b.onclick=()=>set(!w.classList.contains('open')); w.append(h('div','',t),b); set(false); return w; };
  function userEl(t,entry){ const big=t.length>LONG||t.split('\n').length>10, e=h('div','msg user',big?'':t); if(big) e.append(folded(t)); if(entry){ els.set(entry,e); e.append(X.actions({copy:()=>t,edit:()=>edit(entry)})); } return e; }
  const userMsg=(t,entry)=>{ log.append(userEl(t,entry)); bottom(true); };
  function replyBar(m,entry,text,req,once=true){ els.set(entry,m); m.append(X.actions({copy:()=>text,redo:()=>redo(entry),memory:m,req,key:once?`${sid}|${text.length}|${hash(text)}`:''})); }
  const sysMsg=t=>{ log.append(h('div','msg sys',t)); bottom(); if(!pinned||!stage.reading()) say(t,10); };      // to somebody who reads further up, or has the text put away, it is said under the stage
  function botMsg(){ const m=h('div','msg bot'), fold=h('button','fold'), steps=h('div','steps'), cv=h('canvas','talk'), body=h('div','say'), wait=h('div','wait','Thinking'); fold.type='button'; fold.hidden=steps.hidden=cv.hidden=true; fold.setAttribute('aria-expanded','false'); fold.onclick=()=>{ steps.hidden=!steps.hidden; if(!steps.hidden) pinned=false;      /* it is opened to be read */ fold.setAttribute('aria-expanded',!steps.hidden); }; m.append(fold,steps,cv,body,wait); log.append(m); bottom(true); return {m,fold,stepsEl:steps,cv,body,wait}; }
  const pics=new Map();                                              // our files need the key: fetched here, shown from memory
  const oldPics=[];                                                  // §4YG: pictures of earlier turns — still on screen, never served to a new reply
  function freshPics(){ oldPics.push(...pics.values()); pics.clear(); }
  const picOf=new WeakMap();                                         // a result keeps the picture it was first shown with: an old card asks for nothing
  const seenRes=new WeakSet();                                       // a step's picture result, first sight: the file may be a RETAKE under the same name
  function retaken(r,path){ if(seenRes.has(r)) return; seenRes.add(r); const p=pics.get(path); if(p){ oldPics.push(p); pics.delete(path); } }   // a new turn may write the same file name again (a screenshot, a plot): fetch it anew
  function file(path){ let p=pics.get(path); if(!p){ p=call(path,{cache:'no-store',headers:{'X-Ghost-Session':sid}}).then(r=>{ if(!r.ok) throw new Error(`HTTP ${r.status}`); return r.blob(); }).then(b=>URL.createObjectURL(b)); p.catch(()=>{ if(pics.get(path)===p) pics.delete(path); }); pics.set(path,p); } return p; }
  // charts (chart.js). A chart stays the same element while its reply is drawn again and again, so a hover, a chosen type and a loaded file survive.
  // a file's size as the web server states it (X-Ghost-File-Size): a compressed answer, which is every browser's, has no Content-Length
  const fileSize=r=>+(r.headers.get('x-ghost-file-size')||r.headers.get('content-length')||0);
  const CHART_FILE_MAX=5e6, figs=new WeakMap(), kept=(body,key,make)=>{ let m=figs.get(body); if(!m) figs.set(body,m=new Map()); if(!m.has(key)) m.set(key,make()); return m.get(key); };
  // the agent's `chart` tool wrote NAME.chart.json beside the picture it tells the reply to show: the page draws from the numbers, and shows the picture only when it cannot
  // A chart that did not load keeps its picture; it is asked for ONCE more, when the reply has ended (`charts`). A conversation the page has left gets nothing from a late answer.
  function fileChart(node,u){ const json=u.pathname.replace(/\.png$/i,'.json')+u.search, slot=h('div','cslot'), id=sid; slot.append(h('p','wait','Drawing the chart'));
    call(json,{headers:{'X-Ghost-Session':id}}).then(r=>{ if(!r.ok||fileSize(r)>CHART_FILE_MAX) throw new Error(`HTTP ${r.status}`); return r.text(); }).then(d=>{ const c=d.length<=CHART_FILE_MAX?normalise(JSON.parse(d)):null; if(!c) throw new Error('not a chart'); if(sid===id) slot.replaceChildren(chartEl(c)); })
      .catch(()=>{ slot.dataset.failed='1'; if(sid!==id) return; if(node.tagName!=='IMG'){ slot.replaceChildren(node); return; } const img=h('img'); img.alt=node.alt; slot.replaceChildren(img); file(u.pathname+u.search).then(b=>{ img.src=b; img.onload=()=>bottom(); },()=>slot.replaceChildren(h('span','','The chart could not be loaded.'))); }).finally(()=>{ if(sid===id) bottom(); });
    return slot; }
  function charts(body,root,done){ const seen=new Map(), nth=k=>{ const n=seen.get(k)||0; seen.set(k,n+1); return `${k}#${n}`; };      // the same table or file twice in one reply: one chart each
    for(const n of root.querySelectorAll('img,a[href]')){ const pic=n.tagName==='IMG', u=_ownApiUrl(n.getAttribute(pic?'src':'href'),'/api/download/'); if(!u||!(pic?/\.chart\.png$/i:/\.chart\.json$/i).test(u.pathname)) continue;
      if(!pic&&n.parentNode.childNodes.length!==1) continue;             // a link inside a sentence stays a link
      const key=nth('f'+u.pathname+u.search), was=figs.get(body)?.get(key)?.firstChild, again=done&&was?.dataset.failed&&!was.dataset.again; if(again) figs.get(body).delete(key);
      n.replaceWith(stands(kept(body,key,()=>{ const s=fileChart(n.cloneNode(true),u); if(again) s.dataset.again='1'; return closable(s,fileName(u.pathname).replace(/\.chart\.(png|json)$/i,'')+' chart'); }))); }
    if(!done) return;                                                   // a table still being written would be drawn anew at every word
    for(const tb of root.querySelectorAll('table')){ const base=fromTableEl(tb), f=base&&kept(body,nth('t'+hash(tableKey(tb))),()=>tableChartEl(base,()=>bottom())); if(f) tb.after(stands(f)); }
    for(const code of root.querySelectorAll('pre>code.language-csv')){ const base=fromCsv(code.textContent), f=base&&kept(body,nth('c'+hash(code.textContent)),()=>tableChartEl(base,()=>bottom())); if(f) code.parentNode.after(stands(f)); } }
  // what is drawn above the place being read (a table's chart, when the reply has ended) does not push it away
  function steady(body,change){ if(pinned){ change(); return; } const top=log.getBoundingClientRect().top, at=[...body.children].find(e=>e.getBoundingClientRect().bottom>top), was=at?.getBoundingClientRect().top; change();
    if(at?.isConnected){ const by=at.getBoundingClientRect().top-was; if(was<top+log.clientHeight&&Math.abs(by)>=1){ log.scrollTop+=by; wasAt=log.scrollTop; } } }
  // An error here must not stop the page: this reply is then drawn whole, and the next words try again
  function draw(body,text,done=true){ try{ steady(body,()=>patch(body,made(body,text,done))); }catch(e){ console.error('A reply was drawn whole:',e); try{ body.replaceChildren(placed(made(body,text,done))); }catch{ body.textContent=text; } } }
  function made(body,text,done){ const t=document.createElement('template'); t.innerHTML=renderMarkdown(text); for(const c of t.content.querySelectorAll('td')) if(c.textContent.length>24) c.classList.add('long'); charts(body,t.content,done);
    const nth=new Map();
    for(const at of t.content.querySelectorAll('img')){ const u=_ownApiUrl(at.getAttribute('src'),'/api/download/'); if(!u) continue; const path=u.pathname+u.search, n=nth.get(path)||0, name=fileName(u.pathname); nth.set(path,n+1);
      const box=kept(body,`p${path}#${n}`,()=>{ const i=h('img'); i.alt=at.alt; zoomable(i,name); i.onload=()=>bottom(); return closable(i,name); }), img=box.querySelector('img'); at.replaceWith(stands(box));
      file(path).then(b=>{ if(img.src!==b) img.src=b; },()=>box.replaceWith(h('span','','The picture could not be loaded.'))); }
    for(const a of t.content.querySelectorAll('a[href]')) if(!_ownApiUrl(a.getAttribute('href'),'/api/download/')){ a.target='_blank'; a.rel='noopener noreferrer'; }
    return t.content; }
  log.addEventListener('click',async e=>{ const a=e.target.closest('a[href]'), u=a&&_ownApiUrl(a.getAttribute('href'),'/api/download/'); if(!u) return; e.preventDefault(); if(/\.pdf$/i.test(u.pathname)&&(REPLY||pdfs())){ openPdf(u); return; } try{ const d=h('a'); d.href=await file(u.pathname+u.search); d.download=fileName(u.pathname); d.click(); }catch(x){ sysMsg('The file could not be downloaded: '+x.message); } });
  // ----- the Mind: the agent's own thinking and its account of the work. It has no shape: the pointer resting on the cloud opens its card -----
  const MIND=stage.id('Mind'), own=i=>i>=0&&i===MIND, ofTurn=()=>turn||all[all.length-1]||null, count=n=>`${n} ${n===1?'step':'steps'}`; let thinkOn=false;
  function mind(T){ thinkOn=mindOf(T).thinking; if(newlySaid(T)) stage.said?.();      // a sentence about a step arrived: the cloud stirs
    for(const c of cards) paintMind(c); }
  // the line under the card's name: it counts time, so it is written again every second while the turn runs
  function mindSub(c){ const T=ofTurn(), n=T?T.steps.length:0, out=Number(T?.usage?.completion_tokens)||0;
    const t=!T?'No reply on this page yet. These details are not stored.':[n?count(n):T.ended?'This reply took no steps':'No step yet',...(T.resumed||T.gap?[]:[`thought for ${ago(thoughtMs(T,thinkOn&&T===turn?Date.now():0))}`]),...(out?[`${out.toLocaleString('en')} tokens written`]:[])].join(' · ');
    if(c.sub.textContent!==t) c.sub.textContent=t; }
  const SHOWN=6;
  // one row for a step: what was thought before it, what ran, what was said about it
  function paintMind(c){ const T=ofTurn(), ht=c.el.offsetHeight, steps=T?T.steps:[], tag=s=>{ const tools=cubesOf(s.tools), e=h('i','from',(tools.join(', ')||'Step')+(s.thought>=1000?` · thought ${ago(s.thought)}`:'')); e.style.setProperty('--c',stage.color(tools[0]||'System')); return e; }; mindSub(c);
    const sig=JSON.stringify([T?T.began:0,!!T?.ended,steps.map(s=>[s.seq,stepHead(s),s.text,s.thinking,s.thought>=1000?ago(s.thought):0,s.failed,s.cut,s.tasks])]); if(sig===c.sig) return; c.sig=sig;
    const n=steps.length, plan=steps.findLast(s=>s.tasks)?.tasks, bare=n&&!steps.some(s=>s.thinking);
    c.list.replaceChildren(...(n>SHOWN?[h('div','earlier',`${n-SHOWN} earlier steps are in the list above the answer`)]:[]),
      ...steps.slice(-SHOWN).map(s=>{ const r=h('div',s.failed||s.cut?'bad':''); r.append(tag(s),...(s.thinking?[h('p','thought',s.thinking)]:[]),h('b','',stepHead(s)),...(s.text?[h('span','said',s.text)]:[])); return r; }),
      ...(plan?[taskList(plan,!!T.ended)]:[]),
      ...(T&&!n?[h('div','earlier',T.ended?'This reply took no steps.':'Each step shows here as it ends: what was thought, what ran, what came of it.')]:bare?[h('div','earlier','The thinking behind these steps was not sent to this page.')]:[]));
    if(c.el.offsetHeight!==ht) place(c); }
  function peekMind(i){ if(stage.reading()&&!stage.split?.()||!ofTurn()||cards.length) return null;      /* nothing to show before the first question: no card for a pointer that only crosses the cloud */
    tipShut(); const c=openTile(stage.name(i)); c.left=.4; paintMind(c); place(c); return c; }
  function foldLine(T){ T.fold.turn=T; const n=T.steps.length; T.fold.hidden=!n; if(!n) return; const seen=[]; for(const s of T.steps) for(const c of cubesOf(s.tools)) if(!seen.includes(c)) seen.push(c);
    T.fold.replaceChildren(...seen.map(c=>{ const d=h('i','dot'); d.style.setProperty('--c',stage.color(c)); d.dataset.tool=c; d.setAttribute('aria-label',c); return d; }),h('span','',`${n} ${n===1?'step':'steps'} · ${ago((T.ended||Date.now())-T.began)}`),...(lastSaid(T.steps)?[h('span','said',lastSaid(T.steps))]:[]));
    let under=''; T.stepsEl.replaceChildren(...T.steps.flatMap(s=>{ const r=h('div','step'+(s.task?' sub':'')), name=s.task!==under&&s.task?h('div','undertask',taskTitle(T.steps,s)||'Project task'):null; under=s.task; const c=cubesOf(s.tools), d=h('i','dot'+(s.done?s.failed||s.cut?' bad':' ok':'')); d.style.setProperty('--c',stage.color(c[0]||'System')); const p=h('div'); p.append(h('b','',c.join(', ')+'  '),h('span','',stepHead(s)),...(s.text?[h('em','said',s.text)]:[]),...(s.tasks?[taskList(s.tasks,s.done)]:[]),...resultsOf(s)); r.append(d,p); return name?[name,r]:[r]; })); }

  // ----- what one tool did for a reply: its dot above the reply, under the pointer or a finger. A click keeps the card open -----
  let tip=null, tipGo=0; const PEEK=12;
  const tipShut=()=>{ clearTimeout(tipGo); tip?.el.remove(); tip=null; };
  // the card follows its reply: a step that ends is in it at once, and it moves with its dot
  function tipDraw(){ if(!tip) return; const {T,tool,el}=tip, rows=T.steps.filter(s=>cubesOf(s.tools).includes(tool)), n=rows.length, run=rows.findLast(s=>!s.done), sig=JSON.stringify(rows.map(s=>[s.done,stepHead(s),s.text,s.failed,s.cut,s.tasks,s.results.length])); if(!n){ tipShut(); return; }
    const sub=run?`Working · ${runSecs(run,Date.now())} s`:n===1?'Used once for this reply':`Used in ${n} steps of this reply`; if(tip.sub.textContent!==sub) tip.sub.textContent=sub;
    if(sig!==tip.sig){ tip.sig=sig; let under=''; tip.list.replaceChildren(...rows.slice(-PEEK).flatMap(s=>{ const r=h('div',(s.failed||s.cut)&&cubesOf(s.tools).length===1?'bad':''), name=s.task&&s.task!==under?h('div','undertask',taskTitle(T.steps,s)||'Project task'):null; under=s.task; r.append(h('b','',stepHead(s)),...(s.text?[h('span','said',s.text)]:[]),...(s.tasks&&tool==='Projects'?[taskList(s.tasks,s.done)]:[]),...resultsOf(s,tool)); return name?[name,r]:[r]; })); if(n>PEEK) tip.list.prepend(h('div','earlier',`${n-PEEK} earlier steps are in the list above the answer`)); }
    const dot=[...T.fold.querySelectorAll('.dot')].find(d=>d.dataset.tool===tool), b=dot?.getBoundingClientRect(), view=log.getBoundingClientRect(); if(!b||b.bottom<view.top||b.top>view.bottom){ tipShut(); return; }
    const room=form.getBoundingClientRect().top-12; el.style.maxHeight=document.body.classList.contains('phone')?'':`min(62vh,${Math.max(80,room-56)}px)`;
    const w=el.offsetWidth, ht=el.offsetHeight, below=b.bottom+8, beside=b.top-8-ht<56&&below+ht>room, end=T.fold.querySelector('.dot:last-of-type').getBoundingClientRect().right+12;      /* no room above or below: beside the dots, never over the one it belongs to */
    el.style.left=Math.round(Math.max(12,Math.min(stage.W()-w-12,beside?end:b.x+b.width/2-22)))+'px'; el.style.top=Math.round(b.top-8-ht>=56?b.top-8-ht:below+ht<=room?below:Math.max(56,room-ht))+'px'; }
  function tipFor(dot,keep){ const T=dot.parentElement.turn, tool=dot.dataset.tool; if(!T) return; clearTimeout(tipGo); if(tip&&tip.T===T&&tip.tool===tool){ if(keep) tip.kept=true; return; } if(tip?.kept&&!keep) return; tipShut(); clearTiles();
    const el=h('section','tile peek tip'), head=h('header'), x=h('button','x'), sub=h('span'), list=h('div','k-list'); x.type='button'; x.title='Close'; x.setAttribute('aria-label',`Close ${tool}`); x.append(icon(I.bad,14)); x.onclick=tipShut; head.append(h('b','',tool),x); el.append(head,sub,list); el.style.setProperty('--c',stage.color(tool)); tiles.append(el);
    tip={el,T,tool,sub,list,sig:'',kept:!!keep}; tipDraw(); el.animate([{opacity:0,transform:'translateY(4px)'},{opacity:1,transform:'none'}],{duration:stage.calm?1:160}); el.onpointerenter=()=>clearTimeout(tipGo); el.onpointerleave=()=>leaveTip(); }
  const leaveTip=()=>{ clearTimeout(tipGo); if(tip&&!tip.kept) tipGo=setTimeout(tipShut,220); }, dotAt=e=>e.target.closest?.('.fold .dot');
  log.addEventListener('pointerover',e=>{ const d=dotAt(e); if(d&&e.pointerType!=='touch') tipFor(d); }); log.addEventListener('pointerout',e=>{ if(dotAt(e)) leaveTip(); });
  let away=false; addEventListener('pointermove',e=>{ if(!tip||tip.kept){ away=false; return; } const off=!tip.el.contains(e.target)&&!dotAt(e); if(off&&!away) leaveTip(); away=off; });      // a dot that was drawn anew under the pointer never says that the pointer left
  log.addEventListener('click',e=>{ const d=dotAt(e); if(d){ e.stopPropagation(); e.preventDefault(); if(tip?.kept&&tip.tool===d.dataset.tool&&tip.T===d.parentElement.turn) tipShut(); else tipFor(d,true); } },true);
  addEventListener('pointerdown',e=>{ if(tip&&!tip.el.contains(e.target)&&!dotAt(e)) tipShut(); }); log.addEventListener('scroll',tipDraw);
  // a question and its reply share a row: the question on the right of the cloud, the reply on its left
  // While a long row is read, the shorter of the two stays in view beside it (.pin is sticky). A sticky thing in a grid is held by the whole
  // grid, not by its row, so its `top` lets go in time: else every older message would stay at the top, under the newer ones.
  let rows=[];
  // One that is taller than the view stops at its lower end, so all of an opened message can be read. Everything is read before anything is
  // written, and only rows at the edge of the view change: a scroll event costs one layout, however long the conversation is.
  const unpin=e=>{ e.classList.remove('pin'); e.style.top=''; };
  function pins(){ if(!stage.split?.()){ for(const e of log.querySelectorAll(':scope>.pin')) unpin(e); return; }
    const pad=getComputedStyle(log), at=log.getBoundingClientRect().top+parseFloat(pad.paddingTop), high=log.clientHeight-parseFloat(pad.paddingTop)-parseFloat(pad.paddingBottom);      /* `top` counts from inside the padding */
    const two=rows.filter(r=>r.length>1).map(([a,b])=>{ const x=a.offsetHeight, y=b.offsetHeight; return x>=y?[a,b,y]:[b,a,x]; });
    for(const [long,short] of two){ if(long.classList.contains('pin')) unpin(long); if(!short.classList.contains('pin')) short.classList.add('pin'); }
    const ends=two.map(([long])=>long.getBoundingClientRect().bottom-at);
    two.forEach(([,short,tall],n)=>{ const top=ends[n]<-60?'-99999px':Math.round(Math.min(6,high-tall,ends[n]-tall))+'px'; if(short.style.top!==top) short.style.top=top; }); }
  const rowsOf=()=>{ rows=[]; let open=false; for(const e of log.children){ const mine=e.classList.contains('user'); if(mine||!open) rows.push([]); const r=rows[rows.length-1]; r.push(e); open=mine; e.style.gridRow=rows.length; if(r.length<2) unpin(e); sizes.observe(e); } pins(); }, sizes=new ResizeObserver(()=>pins()); new MutationObserver(rowsOf).observe(log,{childList:true}); log.addEventListener('scroll',pins);

  // ----- the Mind's card opens beside the cloud, over whatever is there -----
  function place(c){ const b=stage.core(), W=stage.W(), H=stage.H(), x=Math.round(Math.min(W-c.el.offsetWidth-16,b.x+b.w+14)), y=Math.round(Math.max(16,Math.min(H-c.el.offsetHeight-124,b.y))); c.pos={x,y}; c.el.style.left=x+'px'; c.el.style.top=y+'px'; }
  // ----- something Ghost made: it can be put away, brought back, and looked at in full size -----
  // the state lives in the element, and `kept` hands the same element to every redraw of its reply: a new picture under an old name starts open
  function closable(el,name){ const w=h('div','made'), x=h('button','x'), back=h('button','back'), set=v=>{ w.classList.toggle('shut',v); (v?back:x).focus({preventScroll:true}); bottom(); };
    x.type=back.type='button'; x.title='Hide'; x.setAttribute('aria-label',`Hide ${name}`); x.append(icon(I.bad,15)); back.append(h('b','',name),h('span','','Show')); x.onclick=e=>{ e.preventDefault(); e.stopPropagation(); set(true); }; back.onclick=e=>{ e.preventDefault(); e.stopPropagation(); set(false); }; w.append(el,x,back); return w; }
  const viewer=$('#view'), vimg=viewer.querySelector('img'); let vname='';
  const REPLY=VIEW==='reply'&&!!app;      // inside the app's voice window: too small to open something over it, so the app opens it
  const toApp=async(img,name)=>{ try{ const b=await (await fetch(img.src)).blob(), r=new FileReader(); r.onload=()=>app({picture:r.result,name}); r.readAsDataURL(b); }catch{ say('The picture could not be opened'); } };
  function view(img,name){ if(!img.src) return; if(REPLY){ toApp(img,name); return; } vname=name; vimg.src=img.src; vimg.alt=img.alt; viewer.querySelector('b').textContent=name; viewer.showModal(); }
  viewer.addEventListener('click',e=>{ if(!e.target.closest('img,header')||e.target.closest('[data-close]')) viewer.close(); });
  viewer.querySelector('[data-save]').onclick=()=>{ const a=h('a'); a.href=vimg.src; a.download=vname; a.click(); };
  // ----- a PDF is shown in the page. Not on a phone: there a frame shows only its first page, and the phone's own viewer opens the download -----
  const pdf=$('#pdf'), frame=pdf.querySelector('iframe'), pdfNote=pdf.querySelector('p'), pdfs=()=>navigator.pdfViewerEnabled!==false&&!matchMedia('(hover:none)').matches&&!(navigator.maxTouchPoints>1&&/Mac/.test(navigator.platform)/* an iPad with a mouse */); let pdfUrl='', pdfName='', pdfN=0;
  const pdfGone=()=>{ pdfN++; frame.hidden=true; frame.removeAttribute('src'); if(pdfUrl) URL.revokeObjectURL(pdfUrl); pdfUrl=''; };
  async function openPdf(u){ if(REPLY){ app({pdf:u.pathname+u.search}); return; } pdfGone(); const n=pdfN; pdfName=fileName(u.pathname); pdf.querySelector('b').textContent=pdfName; pdfNote.textContent='Opening the document'; if(!pdf.open) pdf.showModal();
    try{ const r=await call(u.pathname+u.search,{cache:'no-store',headers:{'X-Ghost-Session':sid}}); if(!r.ok) throw new Error(`HTTP ${r.status}`); const b=await r.blob(), head=new Uint8Array(await b.slice(0,1024).arrayBuffer());
      if(!String.fromCharCode(...head).includes('%PDF-')) throw new Error('this is not a PDF'); if(n!==pdfN) return; pdfUrl=URL.createObjectURL(new Blob([b],{type:'application/pdf'})); pdfNote.textContent=''; frame.hidden=false; frame.src=pdfUrl; }
    catch(x){ if(n===pdfN) pdfNote.textContent='The document could not be opened: '+x.message; } }
  pdf.addEventListener('close',pdfGone); pdf.addEventListener('click',e=>{ if(e.target===pdf||e.target.closest('[data-close]')) pdf.close(); });
  pdf.querySelector('[data-save]').onclick=()=>{ if(!pdfUrl) return; const a=h('a'); a.href=pdfUrl; a.download=pdfName; a.click(); };
  const zoomable=(img,name)=>{ img.classList.add('zoom'); img.tabIndex=0; img.setAttribute('role','button'); img.title='Open in full size'; img.onclick=()=>{ if(!img.closest('a')) view(img,name); };      /* inside a link the click is the link's; a reply still being written may close that link later */ img.onkeydown=e=>{ if(e.key==='Enter'||e.key===' '){ e.preventDefault(); e.stopPropagation(); view(img,name); } }; };
  const fileName=p=>{ const n=p.split('/').pop(); try{ return decodeURIComponent(n); }catch{ return n; } };      // `growth_50%.png` is a name too
  // what a call returned (core/step_preview.py): shown as text, never as html
  function result(r){ if(r.kind==='picture'){ const u=_ownApiUrl(r.path,'/api/download/'); if(!u) return null; const img=h('img','k-img'); img.alt='Result'; zoomable(img,fileName(u.pathname)); retaken(r,u.pathname+u.search); if(!picOf.has(r)){ const p=file(u.pathname+u.search); picOf.set(r,p); p.catch(()=>picOf.delete(r)); } picOf.get(r).then(b=>{ img.src=b; },()=>img.remove()); img.onload=()=>{ relayout(); bottom(); }; return img; }
    const rows=Array.isArray(r.rows)?r.rows.filter(Array.isArray):[]; if(!rows.length) return null;
    if(r.kind==='code'){ const e=h('div','k-code'); e.append(...rows.map(([k,t])=>h('div',k==='cmd'||k==='add'||k==='del'||k==='err'?k:'',(k==='add'?'+ ':k==='del'?'− ':'')+t))); return e; }
    if(r.kind==='list'){ const e=h('div','k-hits'); e.append(...rows.map(([a,b])=>{ const d=h('div'); d.append(h('b','',a)); if(b) d.append(h('span','',b)); return d; })); return e; } return null; }
  const MARK={done:'✓',now:'▸',failed:'✕',you:'?',paused:'‖'}, STATE={done:'done',now:'in progress',failed:'failed',you:'needs you',paused:'paused',open:'not finished',next:'not started'};
  function taskList(t,over){ const e=h('div','k-tasks'); e.append(h('em','',`${t.done} of ${t.of} tasks done`),...t.items.map(x=>{ const st=over&&x.state==='now'?'open':x.state, r=h('div',st), m=h('i','',MARK[st]||'·'); m.title=STATE[st]||''; r.append(m,h('span','',x.title)); return r; })); return e; }
  const resultsOf=(s,tool)=>s.results.filter(r=>!tool||cubesOf({[r.tool]:1}).includes(tool)).map(result).filter(Boolean);
  function openTile(tool){ const el=h('section','tile peek mind'), head=h('header'), sub=h('span'), list=h('div','k-list'), shutIt=h('button','x'); shutIt.type='button'; shutIt.title='Close'; shutIt.setAttribute('aria-label',`Close ${tool}`); shutIt.append(icon(I.bad,14)); shutIt.onclick=()=>{ quiet=over; clearTiles(); }; head.append(h('b','',tool),shutIt); el.append(head,sub,list); el.style.setProperty('--c',stage.color(tool)); tiles.append(el);
    const c={tool,el,sub,list,left:0,hover:false,tick:0}; el.onpointerenter=()=>c.hover=true; el.onpointerleave=()=>c.hover=false; cards.push(c); place(c);
    const b=stage.core(); el.animate([{opacity:0,transform:`translate(${b.x+b.w/2-c.pos.x-el.offsetWidth/2}px,${b.y+b.h/2-c.pos.y-el.offsetHeight/2}px) scale(.15)`},{opacity:1,transform:'none'}],{duration:stage.calm?1:520,easing:'cubic-bezier(.2,1.15,.35,1)'}); return c; }
  function close(c){ if(!c||c.gone) return; c.gone=true; cards=cards.filter(k=>k!==c); const a=c.el.animate([{opacity:1},{opacity:0}],{duration:stage.calm?1:140}); a.onfinish=a.oncancel=()=>c.el.remove(); }
  let over=-1, rest=0, quiet=-1;      // quiet: the card was just closed; it does not open again until the pointer has left the cloud
  const clearTiles=()=>{ for(const c of [...cards]) close(c); };
  function onStep(T,f){ const s=landStep(T,f,Date.now()); if(!s) return; if(!s.done) replies=0;      /* words before a tool: the tool is what happens now */ foldLine(T); mind(T); bottom(); sync(T); }
  // the cloud follows the steps: a tool's shape and colour while a step of its runs. Every frame may call this: it only acts on a change
  const lit=Array(12).fill(null), landed=new WeakSet();
  function sync(T){ if(document.hidden) return; for(let i=0;i<12;i++){ const tool=stage.name(i), mine=T.steps.filter(s=>cubesOf(s.tools).includes(tool)), run=T.ended?null:mine.findLast(s=>!s.done), last=mine[mine.length-1];
      if(run){ if(lit[i]!==run) stage.start(i); lit[i]=run; }
      else if(lit[i]||last?.done&&!landed.has(last)){ const s=lit[i]&&!lit[i].gone?lit[i]:last; if(!lit[i]) stage.start(i); lit[i]=null; stage.stop(i,!!s&&s.failed>0); }
      for(const s of mine) if(s.done) landed.add(s); }
    if(tip?.T===T) tipDraw(); }
  document.addEventListener('visibilitychange',()=>{ if(document.hidden) return; const T=turn||all[all.length-1]; if(T) sync(T); if(turn?.dirty) flush(turn); });
  // ----- a turn -----
  const visible=T=>_stripInternalTags(T.acc,T.prefix), pace=T=>Math.min(400,60+T.acc.length/60);
  function answer(T){ if(T.answering) return; T.answering=true; replying(T); T.wait.hidden=true; T.lastThought=Math.max(0,Date.now()-T.idle); stage.think(0); sync(T); mind(T); show(true); }
  function flush(T){ T.dirty=false; T.drawn=performance.now(); const t=visible(T); if(!t) return; answer(T); draw(T.body,t,!!T.ended); bottom(); }
  // the stream comes again from its start after a lost connection. What was said is not said twice: the voice goes on where the text reaches what stood there
  const lostAt=T=>{ if(T.acc) T.catch??={acc:T.acc,speech:T.speech,first:T.first,cut:T.cut}; T.acc=''; T.prefix=0; T.held=false; };
  const unsaid=(T,t)=>{ const c=T.catch; if(!c) return t; if(!T.acc.startsWith(c.acc)) return ''; T.catch=null; T.speech=c.speech; T.first=c.first; T.cut=c.cut; return T.acc.slice(c.acc.length); };
  const handlers=T=>({ over:()=>T.ended>0, stopped(){ T.stopped=true; }, progress:f=>{ T.took?.(); T.cut=false; onStep(T,f); }, unparsed:()=>{ T.held=true; },
    retract(){ if(!T.acc) return; T.acc=''; T.prefix=0; T.held=T.cut=false; T.speech=''; T.first=false; T.dirty=false; T.body.replaceChildren(); if(V&&!T.catch) hush(); if(T.answering){ T.answering=false; replies=0; T.wait.hidden=false; T.idle=Date.now()-(T.lastThought||0); T.lastThought=0; stage.think(1); show(talked()); mind(T); }      /* the wait before the answer that was taken back goes on */ },
    text(t,isPrefix){ T.took?.(); T.acc+=t; if(T.answering) replying(T); if(isPrefix) T.prefix=T.acc.length; T.dirty=true; if(document.hidden&&performance.now()-T.drawn>pace(T)) flush(T); const fresh=unsaid(T,t); if(fresh&&T.voiced&&!T.held&&!T.cut){ const s=_speechLive(T.speech+=fresh,T.first); T.speech=s.rest; T.first=s.firstSaid; speak(s.chunks); } },
    error(m){ T.failed=true; sysMsg(m); }, usage(u){ if(u&&typeof u==='object') T.usage=u; }, id:v=>{ T.req??=v; }, unlabelable:()=>{ T.nolabel=true; } });
  function begin(text,spoken,again){ toned=false; freshPics(); audioReady(spoken); for(const e of log.querySelectorAll('.again')) e.remove(); caption.textContent=text; misses=0; show(talked()); turn={...botMsg(),text,steps:[],acc:'',prefix:0,speech:'',first:false,held:false,voiced:!again&&sound, cut:false,byVoice:!!spoken,catch:null,answering:false,dirty:false,drawn:0,failed:false,stopped:false,task:null,typed:[],posts:[],unread:[],stopping:null,reply:null,took:null,undo:null,ask:null,req:null,nolabel:guest(),sure:false,good:false,resumed:!!again,followed:false,others:[],began:Date.now(),idle:Date.now(),lastThought:0,usage:null,ended:0,kept:false}; all=[...all.slice(-20),turn]; stage.think(1); mind(turn); buttons(); return turn; }
  const audioReady=spoken=>{ if(sound||spoken||C.on()) audio(); };
  // leaving the page aborts its requests; a page on its way out must not write that down as the end of the request
  let leaving=false; addEventListener('pagehide',()=>{ leaving=true; }); addEventListener('pageshow',e=>{ if(e.persisted) location.reload(); });
  async function run(T,first){ let clean=false, error='';
    try{ T.sure=clean=await readStream(await first(),handlers(T)); }catch(e){ if(e.running){ notFirst(T,e.running); return; } error=e.message||String(e); } if(leaving) return;
    // the line dropped while the agent still works: the server keeps the whole stream, so read it again from the start
    let lost=Date.now(), gone=false, short=0;
    for(let n=0;!clean&&!T.stopped&&!T.failed&&!T.ended&&T.task;n++){ if(Date.now()-lost>RETRY_MS){ T.kept=true; error='The connection was lost and did not come back. Ghost may still be working: reload the page to pick the request up.'; break; }
      T.gap=true; say('Reconnecting',3); await nap(Math.min(8000,700*2**Math.min(n,5))); if(T.stopped||T.ended) break;
      try{ const st=await api.state(T.task); if(!st.exists||st.cancelled){ error=st.exists?'The request was stopped.':'The agent no longer has this request.'; gone=!st.exists; break; }
        const r=await api.resume(T.task), since=Date.now(); lostAt(T); let quiet=0; try{ T.sure=clean=await readStream(r,handlers(T)); }catch(e){ quiet=e.quiet||0; throw e; } finally{ if(Date.now()-since-quiet>30000){ lost=Date.now(); n=-1; } } error=''; 
        // over at the agent, and yet the end mark did not come: this line was cut too. Read again; after three times the agent's stored copy is the reply (below)
        if(!clean&&!T.failed&&st.done&&++short>2){ gone=true; error='It did not come through whole.'; break; } }catch(e){ error=e.message||String(e); } }
    if(T.ended) return;
    // the web server forgot the request (it restarted, or the reply is older than it keeps): what the agent stored is the reply
    if(gone&&!T.stopped){ const kept=await storedReply(T); if(T.ended) return; if(kept){ lostAt(T); T.acc=kept.text; T.prefix=kept.prefix; T.dirty=true; T.speech+=unsaid(T,''); clean=_isCleanReply(kept.text); error=clean?'':'The request was interrupted. This is what Ghost had written.'; } }
    finish(T,clean,error); }
  const RETRY_MS=10*60*1000;
  function lastOnes(l){ let a=Math.max(0,Math.ceil((l.length-SEND_LAST)/SEND_BLOCK)*SEND_BLOCK); while(a<l.length-1&&l[a].role!=='user') a++; return l.slice(a); }
  async function storedReply(T){ if(trimmed.has(T.text.trim())) return null; try{ const m=(await api.session(sid,8000))?.messages||[]; let j=m.length-1; if(j<1||m[j].role!=='assistant') return null; let k=j-1; while(k>=0&&m[k].role==='user'&&plain(m[k].content).trim()!==T.text.trim()) k--; if(k<0||m[k].role!=='user') return null;
      const count=l=>l.filter(x=>x.role==='user'&&plain(x.content).trim()===T.text.trim()).length; if(count(m)<count(history)) return null;   /* the same question asked before: that reply is the earlier one's */ const text=plain(m[j].content); return text?{text,prefix:Number(m[j].prefixLen)||0}:null; }catch{ return null; } }
  const UNSURE='Stop was not confirmed. Ghost may still be working.';
  function finish(T,clean,error){ const unsure=T.unsure&&!clean; if(unsure){ if(T.task) T.kept=true; say(UNSURE,8); }      /* a reload finds the request, if it goes on */ if(!clean||T.stopped||T.failed) chat=false; T.ended=Date.now(); T.good=T.sure&&!T.failed&&!T.stopped&&_isCleanReply(T.acc); if(clean&&!T.failed) T.took?.(); T.undo?.(); if(T.dirty||T.acc) flush(T); if(T.stopped) replies=0; const text=visible(T);
    if(T.voiced&&clean&&!T.failed&&!T.cut&&!T.catch) speak(T.held?_heldSpeech(T.speech,T.acc,T.prefix,T.first):_speechChunks(T.speech,T.first));
    if(!text){ T.wait.remove(); if(T.stopped) T.body.append(T.line=h('p','',unsure?UNSURE:'Stopped.')); else if(error) sysMsg(error); else if(!T.failed) T.body.append(h('p','','The agent finished without a written reply.')); if(!T.steps.length&&!T.body.childNodes.length) T.m.remove(); seen(T); }
    else{ T.wait.remove(); T.reply={role:'assistant',content:_historyContent(T.acc,T.prefix)}; history.push(T.reply); if(T.stopped) T.body.append(T.line=h('p','wait',unsure?UNSURE:'Stopped here.')); else if(!clean&&error) sysMsg('The reply was cut off: '+error); if(!clean||T.failed) seen(T); replyBar(T.m,T.reply,text,T.nolabel?null:T.req); }
    if(T.byVoice&&!T.stopped&&(!clean||T.failed||!text)) fails();
    if((!clean||T.failed||T.stopped||!text)&&!T.kept&&T.ask&&history.includes(T.ask)){ const r=h('div','again'), b=h('button','','Try again'); b.type='button'; b.onclick=()=>{ const read=history.slice(history.indexOf(T.ask)+1).filter(m=>m.role==='user').map(m=>plain(m.content)); if(redo(T.ask)) for(const t of read) putBack(t,'Ghost read this in the try before'); }; r.append(b); log.append(r); }
    if(clean&&!T.failed&&text) arrived(T);
    for(const s of T.steps) if(!s.done){ s.done=true; s.cut=true; } foldLine(T); sync(T); mind(null); if(!T.kept) flight.drop(l=>l.task===T.task); stage.think(0); if(turn===T) turn=null; if(!T.answering) show(true); else bottom(); T.cv.hidden=!talking(); spoken=T; buttons(); if(!drawer.hidden) readSessions(); if(T.typed.length||T.others.length||Q.some(q=>q.state==='later')) settle(T,T.sure&&_isCleanReply(T.acc)); }
  // the web server sends an alert to the owner's devices unless the page says the reply arrived: that is so when it is in view, or when this browser told of it itself
  const unseen=new Set(), arrived=async T=>{ if(!T.task||T.followed) return;      /* the window that asked says so: a page left open on a desk must not silence the phone */ if(!document.hidden||await X.replied()||!document.hidden) api.ack(T.task); else unseen.add(T.task); };
  document.addEventListener('visibilitychange',()=>{ if(document.hidden) return; for(const t of unseen) api.ack(t); unseen.clear(); });
  const seen=T=>{ if(T.task&&!T.followed&&!T.stopped&&!T.kept&&!document.hidden) api.ack(T.task); };      // the failure is on the screen: no alert about it later
  let spoken=null;                                                   // the reply being read aloud keeps its voice bars until it ends
  function send(text,byVoice=false,q=null,cut_=null){ if(turn||settling){ say('Still working on the last request. Stop it first, or wait.'); return false; } if(clearing){ say('Still clearing. Wait a moment.'); return false; } hush(); if(!q||q.typed) chat=false; cutIn=false; if(C.left()!=null) C.close();      /* the window was for this message, also when it is typed */
    acted=true; app?.({quiet:true}); const ask={role:'user',content:text}, live={n:history.length,...(cut_?{cut:cut_}:{})}; userMsg(text,ask); const bubble=log.lastElementChild; history.push(ask); const T=begin(text,byVoice,false); T.ask=ask; T.bubble=bubble; T.q=q; T.byVoice=byVoice||!!q&&!q.typed;
    // the web server takes a request before the agent has it: a waiting message is let go only at the agent's first sign of work
    if(q){ T.took=()=>{ T.took=T.undo=null; dropQ(q); }; T.undo=()=>{ T.took=T.undo=null; if(T.stopped){ setQ(q,'back','You stopped this one'); return; } history=history.filter(m=>m!==ask); bubble.remove(); setQ(q,'back','The request failed before Ghost started on it'); }; }
    // Kept until the web server names the request, for this tab only: a reload before that finds the question (pickUp). A waiting message is still in its list
    const n=times(text), id=sid; if(!q) drafts.set(SENT+id,{text,n});
    run(T,async()=>{ const r=await api.chat(lastOnes(history),id,X.effort(),guest(),live); T.task=r.headers.get('X-Task-ID'); if(T.task){ begun.add(T.task); drafts.set(SENT+id,null); if(!turn||turn===T) flight.set({task:T.task,sid:id,text,at:T.began,n,tab:tab_}); } if(T.stopped&&T.task) T.stopping=cancel(T); return r; }); return true; }
  async function cancel(T){ try{ const r=await api.stop(T.task); if(Array.isArray(r.agent?.undelivered)) T.unread.push(...r.agent.undelivered); if(r.agent?.cancelled===false){ T.unsure=!T.ended||T.unsure; return; }
      flight.drop(l=>l.task===T.task); if(T.unsure&&T.line) T.line.textContent='Stopped.'; T.unsure=false; }catch(e){ T.unsure=true; if(T.m.isConnected) sysMsg('Stop did not reach the agent: '+e.message); } }
  // the owner gives up what they said and is not sent yet, wherever it waits
  const drop_=()=>{ toned=false; const n=C.drop(); buttons(); return n; };
  // at: when the word "stop" was said; without it, a button or a key
  async function halt(at){ if(at===undefined) drop_(); else C.forget(at); const T=turn; chat=cutIn=false; hush(); if(!T||T.stopped) return; T.stopped=true; say('Stopping',4); if(!T.task) await nap(5000); if(!T.task){ if(!T.ended){ T.unsure=true; finish(T,false,''); } return; }      /* the web server has not answered; if it still does, the request is stopped there (send) */ T.stopping??=cancel(T); await T.stopping; await nap(1500); if(!T.ended) finish(T,false,''); }
  // ----- messages typed while a request runs. Each one is in the list over the composer until the agent's own answer says
  // it was read: one shown twice is fine, one lost is not. States: sending, taken (in the agent's inbox), maybe (the agent
  // did not answer), later (goes out as its own request after this reply), back (waits for a click) -----
  // Each browser tab keeps its own ({conversation: {tab: [...]}}); what a closed tab left behind is taken over by the next one to open the conversation.
  const QUEUE='ghost_dash_queue', TAB='ghost_dash_tab'; let Q=[], settling=null, qid=0, loaded=null, tab_=null;
  const queues=()=>{ try{ const m=JSON.parse(store.get(QUEUE)); return m&&typeof m==='object'?m:{}; }catch{ return {}; } };
  const saveQ=()=>{ if(loaded!==sid) return; const m=queues(), own={...m[sid]}; if(Q.length) own[tab_]=Q.map(q=>({text:q.text,state:q.state,note:q.note,n:q.n})); else delete own[tab_]; if(Object.keys(own).length) m[sid]=own; else delete m[sid]; store.set(QUEUE,JSON.stringify(m)); };
  const forgetQ=id=>{ const m=queues(); delete m[id]; store.set(QUEUE,JSON.stringify(m)); drafts.set(id,null); drafts.set(SENT+id,null); if(id===sid) drafted=null; };
  // a lock held for the life of the page says which tabs are open; a duplicated tab finds its name taken and gets a new one
  const tabName=(async()=>{ let name=null; try{ name=sessionStorage.getItem(TAB); }catch{} const L=navigator.locks, hold=n=>new Promise(r=>L.request('ghost-dash-'+n,{ifAvailable:true},l=>{ r(!!l); return l?new Promise(()=>{}):null; }).catch(()=>r(false)));
    if(L&&name){ let mine=false; for(let i=0;i<6&&!mine;i++){ mine=await hold(name); if(!mine) await nap(60); } if(!mine) name=null; }
    if(!name){ name=uuid(); if(L) await hold(name); } try{ sessionStorage.setItem(TAB,name); }catch{} return tab_=name; })();
  async function loadQ(){ const id=sid; await tabName; let open=[]; try{ open=(await navigator.locks.query()).held.map(l=>l.name); }catch{} if(sid!==id||loaded===id) return;
    const read=(l,own)=>(Array.isArray(l)?l:[]).filter(q=>typeof q?.text==='string').map(q=>({id:++qid,text:q.text,state:q.state==='out'?'lost':own||q.state==='back'?q.state:q.state==='later'?'back':'lost',note:q.note||(q.state==='later'?'Not sent yet':''),n:q.n,turn:null}));
    const m=queues(), all_=m[id]||{}, old=[]; for(const t of Object.keys(all_)){ if(t===tab_) old.push(...read(all_[t],true)); else if(!open.includes('ghost-dash-'+t)){ old.push(...read(all_[t],false)); delete all_[t]; } }
    store.set(QUEUE,JSON.stringify(m)); Q=[...old,...Q]; loaded=id; saveQ(); drawQ(); }
  const SAYS={sending:'Sending',taken:'Ghost reads this at its next step',maybe:'The agent did not answer; it may have this',later:'Goes out after this reply',lost:'Checking'};
  function drawQ(){ const f=tray.contains(document.activeElement)&&document.activeElement, at=f?[[...tray.children].indexOf(f.closest('.q')),f.textContent]:null, list=Q.filter(q=>q.state!=='out'); const others=turn?.others||[]; tray.hidden=!list.length&&!others.length; tray.replaceChildren(...others.map(t=>{ const r=h('div','q'), p=h('div'); p.append(h('b','',t),h('span','','Added in another window')); r.append(p); return r; }),...list.map(q=>{ const r=h('div','q'+(q.state==='back'?' back':'')), p=h('div'); p.append(h('b','',q.text),h('span','',q.state==='back'?q.note||'Not sent':SAYS[q.state])); r.append(p); const b=(t,f)=>{ const e=h('button','',t); e.type='button'; e.onclick=f; r.append(e); };
      if(q.state==='back') b('Send',()=>{ if(turn||settling){ if(!rec&&!asking){ dropQ(q); enqueue(q.text,true); } } else if(!busy()){ q.typed=true; sendQ(q); } }); if(q.state==='back'||q.state==='later') b('Remove',()=>dropQ(q)); return r; }));
    if(at){ const rows=[...tray.querySelectorAll('.q')], r=rows[Math.min(at[0],rows.length-1)]; ([...(r?.querySelectorAll('button')||[])].find(e=>e.textContent===at[1])||r?.querySelector('button')||input).focus(); } relayout(); }
  const setQ=(q,state,note='')=>{ q.state=state; q.note=note; saveQ(); drawQ(); };
  const dropQ=q=>{ Q=Q.filter(x=>x!==q); saveQ(); drawQ(); };
  // out: on its way as its own request; it leaves the list for good only when that request exists
  const sendQ=q=>{ q.state='out'; saveQ(); drawQ(); if(!send(q.text,false,q)) setQ(q,'back','Not sent yet'); };
  function enqueue(raw,typed=false){ const T=turn||settling, text=raw.replace(/\r/g,'').trim(), q={id:++qid,text,state:'sending',note:'',turn:T,typed}; Q.push(q); T.typed.push(text); if(!turn||guest()){ setQ(q,'later'); return; }      /* a member's request has no inbox: it goes out after this reply */ setQ(q,'sending');
    T.posts.push((async()=>{ let d=null; try{ d=await api.inbox(sid,text); }catch{}
      if(d?.path==='inject')setQ(q,'taken');
      else if(d?.path==='status'){ dropQ(q); const t=String(d.reply||'Still working.'); say(t,10); sysMsg(t); if(sound&&T.m.isConnected) speak(_speechChunks(t)); }
      else if(d?.path==='cancel'){ dropQ(q); if(Array.isArray(d.undelivered)) T.unread.push(...d.undelivered); T.stopped=true; hush(); say('Stopping',4); setTimeout(()=>{ if(!T.ended) finish(T,false,''); },1500); }
      else if(d?.path==='queue'){ if(/queued messages are off/i.test(String(d.reason||''))) setQ(q,'back','The agent does not take messages while it works'); else setQ(q,'later'); }
      else setQ(q,'maybe'); })()); }
  // The request is over. A message was read when the conversation the agent stored has it beside this request; it was not when the agent hands it back. Anything else waits for a click.
  async function storedTurn(T){ const end=Date.now()+8000; for(let i=0;i<4&&Date.now()<end;i++){ if(i) await nap(500); try{ const m=(await api.session(sid,5000))?.messages||[]; let j=m.length-1; while(j>=0&&m[j].role!=='assistant') j--; const run=[]; while(--j>=0&&m[j].role==='user') run.unshift(plain(m[j].content).trim()); const k=run.lastIndexOf(T.text.trim()); if(k>=0) return run.slice(k+1); }catch{} } return []; }
  async function settle(T,clean){ settling=T; buttons(); try{ await Promise.allSettled(T.posts); await Promise.race([T.stopping,nap(20000)]);
      const mine=()=>Q.filter(q=>q.turn===T&&(q.state==='taken'||q.state==='maybe')); let got=[]; if(mine().length) try{ got=await api.leftovers(sid); }catch{ got=null; }
      const ok=clean&&!T.stopped&&!T.failed&&!!got, unread=[...(got||[]),...T.unread];
      for(const q of mine()){ const k=unread.indexOf(q.text); if(k>=0){ unread.splice(k,1); q.state='later'; } }
      const stored=ok&&(mine().length||T.others.length)?await storedTurn(T):[];
      const place=text=>{ const at=T.reply?history.indexOf(T.reply):-1, entry={role:'user',content:text}; history.splice(at<0?history.length:at,0,entry); const e=userEl(text,entry); if(T.m.isConnected) T.m.before(e); else log.append(e); };
      for(const t of stored){ const q=mine().find(q=>q.text===t), k=T.others.indexOf(t); if(q) Q=Q.filter(x=>x!==q); else if(k>=0) T.others.splice(k,1); else if(!T.followed) continue; place(t); }
      for(const q of mine()){ q.state='back'; q.note='Ghost may have read this already'; }
      for(const t of unread){ const b=Q.find(q=>q.state==='back'&&q.text===t); if(b) b.note='Not sent yet'; else Q.push({id:++qid,text:t,state:'back',note:'Not sent yet',turn:null}); }   // of an earlier request
      const word=T.typed.map(_holdWordIn).find(Boolean);          // "wait" holds everything typed beside it
      if(!ok||word) for(const q of Q) if(q.state==='later'){ q.state='back'; q.note=word?`Not sent, because you wrote “${word}”`:T.stopped?'Not sent, because you stopped the request':got?'Not sent, because the request did not finish':'Not sent, because the agent could not say what it read'; }
    }finally{ settling=null; saveQ(); drawQ(); buttons(); bottom(); } }
  // a page that was away while the request ended cannot know what was read: nothing is sent by itself, everything is shown
  async function orphans(id){ if(sid!==id) return; const old=Q.filter(q=>!q.turn&&q.state!=='back'&&q.state!=='out'); if(!old.length) return;
    if(turn?.resumed){ for(const q of old) if(q.state!=='lost'){ if(q.state==='sending') q.state='maybe'; q.turn=turn; turn.typed.push(q.text); } }
    const left=old.filter(q=>!q.turn); if(!left.length) return; let got=[]; if(!turn) try{ got=await api.leftovers(id); }catch{} if(sid!==id) return;
    for(const q of left){ const k=got.indexOf(q.text); if(k>=0) got.splice(k,1); q.note=k>=0||q.state==='later'?'Not sent yet':'Ghost may have read this already'; q.state='back'; }
    for(const t of got) Q.push({id:++qid,text:t,state:'back',note:'Not sent yet',turn:null}); saveQ(); drawQ(); }
  // ----- doing a message again: the page drops everything from that message on, then sends it as a new request. The agent's
  // own copy of the conversation keeps the earlier answer (core/sessions.py never deletes). -----
  const asked_=entry=>{ for(let i=history.indexOf(entry);i>=0;i--) if(history[i].role==='user') return history[i]; return null; };
  const ready=()=>{ const theirs=pend.some(p=>p.sid===sid&&!p.over); if(busy()||theirs) say(busy()?'Wait until the current request is finished, or stop it.':'Ghost is answering another window. Wait until that is finished.'); return !busy()&&!theirs; };
  function again(entry){ const u=asked_(entry), c=u?.content; if(!u||!ready()) return null; if(typeof c!=='string'&&!(Array.isArray(c)&&c.every(p=>p?.type==='text'))){ say('That message holds a picture, so it cannot be sent again from here.'); return null; } return u; }
  function cut(u){ const which=whichAsked(history,u); let e=els.get(u); while(e){ const n=e.nextElementSibling; e.remove(); e=n; } for(const m of history.slice(history.indexOf(u))) if(m.role==='user') trimmed.add(plain(m.content).trim()); history=history.slice(0,history.indexOf(u)); all=all.filter(T=>T.m.isConnected); return which; }
  function redo(entry){ const u=again(entry); if(!u) return false; endEdit(); const which=cut(u); send(plain(u.content),false,null,which); return true; }
  const banner=$('#edit');
  function edit(entry){ const u=again(entry); if(!u) return; endEdit(); editing={entry:u,draft:input.value}; banner.hidden=false; els.get(u)?.classList.add('editing'); input.value=plain(u.content); buttons(); input.focus(); input.setSelectionRange(input.value.length,input.value.length); }
  const putBack=(text,note,n)=>{ Q.push({id:++qid,text,state:'back',note,n,turn:null}); saveQ(); drawQ(); };
  const changed=()=>{ const t=input.value.trim(); return editing&&t!==plain(editing.entry.content).trim()?t:''; };
  function endEdit(sent){ const E=editing, t=sent?'':changed(); if(!E||sending) return false; if(t) putBack(t,'Your edit, not sent'); editing=null; banner.hidden=true; els.get(E.entry)?.classList.remove('editing'); input.value=E.draft; buttons(); return true; }
  banner.querySelector('button').onclick=()=>{ endEdit(); input.focus(); };

  // /clear, alone in the box: this conversation starts over under its own id. The agent's copy goes first: if that fails, nothing changes here
  async function clearChat(){ if(busy()){ say('Stop the current request or wait until it is finished, then clear.'); return; } if(editing) endEdit(true); else input.value=''; const id=sid; hush(); clearing=true; buttons();      // an edit's text was replaced by the command: nothing left to keep
    try{ await api.forget(id); forgetQ(id); Q=[]; flight.drop(l=>l.sid===id); leave(id); show(false); say('The conversation is cleared.'); }
    catch(e){ say('The conversation could not be cleared: '+e.message,8); if(!input.value) input.value='/clear'; } finally{ clearing=false; buttons(); } if(!drawer.hidden) readSessions(); input.focus(); }
  async function submit(){ if(rec){ rec.r.stop(); return; } if(sending) return; let t=input.value.trim(); if(!t&&!X.attached()) return; if(clearing){ say('Still clearing. Wait a moment.'); return; } if(t.toLowerCase()==='/clear'){ clearChat(); return; } if(X.busy()){ say('Wait until the workspace is ready.'); return; } if(editing&&!ready()) return; const beside=turn||settling, last=all[all.length-1];
    if(X.attached()){ let names=null; sending=true; input.readOnly=true; buttons(); try{ names=await X.upload(sid); } finally{ sending=false; input.readOnly=false; buttons(); }
      if(!names) return; const full=composeUploadRequest(t,names.join(', ')); if(!full){ const m=`${names.join(', ')} ${names.length===1?'is':'are'} in the sandbox.`; sysMsg(m); say(m,8); return; } t=full; const now=all[all.length-1], T=beside||(now!==last?now:null);      // the request it was sent beside, or one that was picked up meanwhile
      if(T&&!turn&&!settling&&(!T.good||T.typed.some(_holdWordIn))){ putBack(t,'Not sent, because the request ended before the file was up'); input.value=''; buttons(); return; }
      if(!editing&&!turn&&!settling&&Q.some(q=>q.state==='later')){ Q.push({id:++qid,text:t,state:'later',note:'',turn:null,typed:true}); saveQ(); drawQ(); input.value=''; buttons(); return; } }      // after the ones that wait already
    const E=editing; if(turn||settling) enqueue(t,true); else{ const which=E?cut(E.entry):null; if(!send(t,false,null,which)) return; } input.value=''; endEdit(true); buttons(); }
  form.onsubmit=e=>{ e.preventDefault(); submit(); };
  input.addEventListener('input',buttons);
  // Enter sends, Shift+Enter is a new line; in the empty box it does nothing to the work: one press too many must not stop it
  input.addEventListener('keydown',e=>{ if(e.key!=='Enter'||e.shiftKey||e.isComposing) return; e.preventDefault(); if(input.value.trim()||X.attached()) submit(); else if(!turn&&talking()) halt(); });
  go.onclick=e=>{ if(sending){ e.preventDefault(); if(e.detail<2) X.stopUpload(); return; } if((turn||talking())&&!input.value.trim()&&!X.attached()){ e.preventDefault(); halt(); } };
  // nothing of the last conversation stays; pictures too, two conversations can hold one name for different files
  // what stays unsent in a conversation this tab leaves belongs to whichever tab opens it next
  const dropOff=()=>{ if(!Q.length||loaded!==sid) return; saveQ(); const m=queues(), own=m[sid]; if(!own?.[tab_]) return; own.left=[...(own.left||[]),...own[tab_]]; delete own[tab_]; store.set(QUEUE,JSON.stringify(m)); };
  function leave(id){ wiped=0; looks=[]; app?.({sid:id}); endEdit(); if(id!==sid&&input.value.trim()&&(guest()||!history.length)){ putBack(input.value.trim(),'Not sent yet'); input.value=''; }      /* the list of sessions does not have such a conversation: a waiting message is the way back to it */ keepDraft(); box=false; sync({steps:[],ended:1}); dropOff(); hush(); clearTiles(); sid=id; perTab.set(SID,id); pinned=true; wasAt=0; history=[]; trimmed.clear(); all=[]; spoken=null; for(const p of [...pics.values(),...oldPics.splice(0)]) p.then(URL.revokeObjectURL,()=>{}); pics.clear(); log.replaceChildren(); caption.textContent=''; mind(null); clearTiles(true); Q=[]; loaded=null; drawQ(); loadQ(); X.moved(); room++; chat=cutIn=false; C.close(true); mode(); unbox(); buttons(); }
  fresh.onclick=()=>{ if(busy()) return; anew(); lead(); drawerTo(false); show(false); input.focus(); };
  who.onchange=()=>{ const g=who.value==='member'; if(g===guest()) return; if(busy()||clearing){ mode(); say('Wait until the current request is finished, or stop it.'); return; }
    leave(uuid()); if(g) setGuest(); else lead(); drawerTo(false); show(false); say(g?'Member conversation: nothing of yours is recalled or kept. Search and pictures only.':'Owner conversation.',8); input.focus(); };
  function fill(messages){ const old=(messages||[]).filter(m=>m&&(m.role==='user'||m.role==='assistant')&&plain(m.content)); history=old.map(m=>({role:m.role,content:m.content})); trimmed.clear(); const same=t=>old.filter(m=>m.role==='assistant'&&plain(m.content)===t).length;      // two equal replies: the page cannot tell whose thumb is whose
    old.forEach((m,i)=>{ if(m.role==='user') userMsg(plain(m.content),history[i]); else{ const b=botMsg(), t=_stripInternalTags(plain(m.content),Number(m.prefixLen)||0); b.wait.remove(); draw(b.body,t); replyBar(b.m,history[i],t,null,same(plain(m.content))===1); } }); bottom(true); }

  // ----- sessions: closed whenever the page opens; the list is read each time it is opened -----
  let list=null, asked=0, booting=false, clearing=false, sure=0, drawnBusy=null, shown=null, swallow=false, find='', doomed=null, doomT=0; const busy=()=>!!turn||!!rec||asking||booting||clearing||!!settling||sending||X.busy();
  const when=t=>{ const d=new Date(t*1000), s=(Date.now()-d)/1000; return s<60?'just now':s<3600?`${Math.floor(s/60)} min ago`:d.toDateString()===new Date().toDateString()?d.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}):d.toLocaleDateString([],{day:'numeric',month:'short',...(d.getFullYear()!==new Date().getFullYear()?{year:'numeric'}:{})}); };
  const sfind=$('#sfind'); sfind.oninput=()=>{ find=sfind.value.trim().toLowerCase(); drawSessions(); };
  function drawSessions(){ const b=drawnBusy=busy(); wipe.hidden=!list?.length; wipe.disabled=b; sfind.hidden=!(list?.length>6||find); if(!list) return; const rows=list.filter(s=>!find||(s.title||'Untitled').toLowerCase().includes(find));
    snote.textContent=clearing?'Clearing':b?'You can switch when the current request is finished.':!list.length?'No saved sessions yet.':rows.length?'':'No session has that in its title.';
    const keep=slist.contains(document.activeElement)&&document.activeElement.dataset.id, was=document.activeElement?.className;
    slist.replaceChildren(...rows.map(s=>{ const li=h('li'), e=h('button','open'), n=s.message_count, run=s.id===sid&&!!turn; e.type='button'; e.title=s.title||'Untitled'; e.dataset.id=s.id;
      e.append(h('b','',s.title||'Untitled'),h('span',run?'run':'',run?'Ghost is working here':s.unsent?'Not sent yet':`${when(s.updated_at)} · ${n} ${n===1?'message':'messages'}`)); if(s.id===sid) e.setAttribute('aria-current','true'); e.disabled=b; e.onclick=()=>openSession(s.id); li.append(e);
      if(!s.unsent){ const d=h('button','del'+(doomed===s.id?' sure':''),doomed===s.id?'Delete?':'×'); d.type='button'; d.dataset.id=s.id; d.title=d.ariaLabel=doomed===s.id?`Click again to delete “${s.title||'Untitled'}”`:`Delete “${s.title||'Untitled'}”`; d.disabled=clearing||(s.id===sid&&b); d.onclick=()=>removeSession(s); li.append(d); } return li; }));
    if(keep) [...slist.querySelectorAll('button')].find(x=>x.dataset.id===keep&&x.className.split(' ')[0]===was?.split(' ')[0])?.focus(); }
  /* is a request of ANOTHER tab running there? The shared copy alone can be a closed tab's leftover: the web server is asked */
  async function working(id){ try{ const l=JSON.parse(localStorage.getItem(FLIGHT)); if(!l||l.sid!==id||!l.task) return false; const st=await api.state(l.task); return !!st.exists&&!st.done&&!st.cancelled; }catch{ return false; } }
  // one session: the first click asks, a second one within 4 s deletes it
  async function removeSession(s){ if(clearing||(s.id===sid&&busy())) return; if(doomed!==s.id){ clearTimeout(doomT); doomed=s.id; doomT=setTimeout(()=>{ doomed=null; if(!drawer.hidden) drawSessions(); },4000); drawSessions(); return; }
    clearTimeout(doomT); doomed=null; clearing=true; buttons(); drawSessions();
    if(await working(s.id)){ clearing=false; buttons(); drawSessions(); snote.textContent='Ghost is working in that conversation, in another tab.'; return; }
    try{ await api.forget(s.id); forgetQ(s.id); list=list?.filter(x=>x.id!==s.id)??null; if(s.id===sid){ Q=[]; flight.drop(l=>l.sid===s.id); const t=changed(), led=sid===current; endEdit(true); anew(); if(led) lead(); if(t) putBack(t,'Your edit, not sent'); show(false); } clearing=false; buttons(); drawSessions(); }
    catch(e){ clearing=false; buttons(); drawSessions(); snote.textContent='That session could not be deleted: '+e.message; } }
  async function readSessions(){ const n=++asked; if(list) drawSessions(); else snote.textContent='Loading'; try{ const r=await api.sessions(); if(n!==asked) return; if(r.enabled===false){ list=null; wipe.hidden=true; slist.replaceChildren(); snote.textContent='Sessions are turned off on the agent.'; return; } list=[...(r.sessions||[])]; for(const [id,tabs] of Object.entries(queues())){ const first=Object.values(tabs).flat().find(q=>q?.text); if(first&&!list.some(s=>s.id===id)) list.push({id,title:first.text,updated_at:Date.now()/1000,message_count:0,unsent:true}); }
      for(const [id,title] of X.waiting()) if(!list.some(s=>s.id===id)) list.push({id,title,updated_at:Date.now()/1000,message_count:0,unsent:true}); list.sort((a,b)=>b.updated_at-a.updated_at); drawSessions(); }catch(e){ if(n===asked){ list=null; wipe.hidden=true; slist.replaceChildren(); snote.textContent='The sessions could not be loaded: '+e.message; } } }
  function drawerTo(v){ if(drawer.hidden===!v) return; drawer.hidden=!v; tab.setAttribute('aria-expanded',v); unsure(); if(v) readSessions(); else asked++; }
  async function openSession(id){ if(busy()) return; if(id===sid&&history.length&&history.length===list?.find(x=>x.id===id)?.message_count){ drawerTo(false); show(true); return; } const n=++asked; snote.textContent='Opening';
    acted=true; try{ const s=await api.session(id); if(n!==asked) return; if(busy()){ drawSessions(); return; } if(!s&&!queues()[id]&&!X.waiting().some(w=>w[0]===id)){ await readSessions(); snote.textContent='That session no longer exists.'; return; } leave(id); fill(s?.messages); drawerTo(false); show(true); input.focus(); booting=true; try{ await loadQ(); await pickUp(id); await orphans(id); feed?.look(); } finally{ booting=false; } }
    catch(e){ if(n===asked) snote.textContent='That session could not be opened: '+e.message; } }
  // clear all: the first click asks, a second one within 4 s does it; only what the list shows is deleted
  function unsure(){ clearTimeout(sure); sure=0; wipe.classList.remove('sure'); wipe.textContent='Clear all sessions'; }
  wipe.onclick=async()=>{ if(busy()||!list?.length) return; if(!sure){ wipe.classList.add('sure'); wipe.textContent=`Delete all ${list.length}? Click again`; sure=setTimeout(unsure,4000); return; }
    unsure(); clearing=true; buttons(); const gone=[...list]; let failed=0, drawn=performance.now(); drawSessions();
    for(const s of gone){ if(await working(s.id)){ failed++; continue; } try{ await api.forget(s.id); forgetQ(s.id); if(s.id===sid){ Q=[]; flight.drop(l=>l.sid===s.id); } list=list?.filter(x=>x!==s)??null; if(performance.now()-drawn>250){ drawSessions(); drawn=performance.now(); } if(s.id===sid){ const t=changed(), led=sid===current; endEdit(true); anew(); if(led) lead(); if(t) putBack(t,'Your edit, not sent'); show(false); } }catch{ failed++; } }
    clearing=false; buttons(); if(!drawer.hidden) await readSessions(); const more_=(list||[]).filter(s=>!gone.some(g=>g.id===s.id)).length; if(failed) snote.textContent=`${failed} of ${gone.length} could not be deleted.`; else if(more_) snote.textContent=`${gone.length} were deleted. ${more_===1?'This one was':'These were'} not in the list before.`; };
  drawer.addEventListener('pointerleave',e=>{ if(e.pointerType==='mouse'&&sure) unsure(); });
  tab.onclick=()=>drawerTo(drawer.hidden); addEventListener('pointerdown',e=>{ swallow=!drawer.hidden&&!e.target.closest?.('#sessions'); if(swallow) drawerTo(false); },true);
  addEventListener('click',e=>{ if(swallow&&!e.target.closest?.('button,a,input,.tile')) e.stopImmediatePropagation(); swallow=false; },true);   // the click that closed the list does nothing else

  // ----- the microphone button: a click starts or ends a conversation; held down, it records one message and letting go sends it -----
  const HOLD_MS=350; let press=0, pressing=false, wasHeld=false;
  mic.addEventListener('pointerdown',e=>{ wasHeld=false; if(e.button||mic.disabled||rec||asking||C.on()) return; pressing=true; clearTimeout(press); press=setTimeout(()=>{ if(!pressing) return; wasHeld=true; record(); },HOLD_MS); });
  const letGo=()=>{ if(!pressing) return; pressing=false; clearTimeout(press); if(!wasHeld) return; setTimeout(()=>{ wasHeld=false; },50); if(rec) rec.r.stop(); };      /* the click that ends the press comes before the timer */
  for(const t of ['pointerup','pointercancel','blur']) addEventListener(t,letGo);
  mic.addEventListener('contextmenu',e=>e.preventDefault()); mic.addEventListener('keydown',e=>{ if(e.repeat) e.preventDefault(); });
  mic.onclick=()=>{ if(wasHeld){ wasHeld=false; return; } if(rec){ rec.r.stop(); return; } converse(); };
  // A recording waits in the list of everything that was said (converse.js). While it is first asked about the button waits with it
  function heldClip(b,name){ let first=true; const at=Date.now(), over=()=>{ if(!first) return; first=false; asking=false; if(!turn) stage.think(0); hold=''; buttons(); }; asking=true; buttons(); stage.think(1); say('Writing down what you said',60);
    C.add({at,quiet:2,info:{tag:{room}},over,hear:async()=>{ try{ return (await api.hear(b,name)).text; } finally{ over(); } },send(t,i){ if(!t||isWordless(t)){ say('I did not hear any words.'); return; }
      if(i.tag.room!==room) later_(t,'',i.tag.room); else if(i.late&&(isStopWord(t)||endWord(t))) said(t,room,i); else if(editing||sending||clearing||booting||X.busy()) later_(t,'You said this while the page was busy, so it was not sent',room); else if(turn||settling) enqueue(t,true); else if(!send(t,true)) putBack(t,'Not sent yet'); buttons(); }}); }
  async function record(){ if(app||C.on()||rec||asking||sending||editing||clearing||X.busy()) return; chat=cutIn=false; mute(); hush(); asking=true; audio(); let stream=null;
    try{ if(!navigator.mediaDevices?.getUserMedia) throw new Error('The microphone needs the https address.'); stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
      const type=['audio/mp4','audio/webm;codecs=opus','audio/webm'].find(t=>MediaRecorder.isTypeSupported(t)), r=new MediaRecorder(stream,type?{mimeType:type}:{}), an=audio().createAnalyser(), parts=[]; an.fftSize=1024; const src=audio().createMediaStreamSource(stream); src.connect(an);
      r.ondataavailable=e=>{ if(e.data.size) parts.push(e.data); }; r.onstop=async()=>{ const drop=rec?.drop; stream.getTracks().forEach(t=>t.stop()); src.disconnect(); rec=null; mic.setAttribute('aria-pressed','false'); form.classList.remove('rec'); if(drop){ say('The recording was discarded.'); buttons(); return; }
        heldClip(new Blob(parts,{type:r.mimeType}),'voice.'+(/mp4|aac/.test(r.mimeType)?'m4a':'webm')); };
      r.start(); rec={r,an,buf:new Float32Array(1024),peak:.04}; caption.textContent=''; show(talked()); mic.setAttribute('aria-pressed','true'); form.classList.add('rec'); if(!pressing) r.stop(); }      /* let go while the browser was still asking for the microphone */
    catch(e){ stream?.getTracks().forEach(t=>t.stop()); say(micError(e)); asking=false; buttons(); } if(rec) asking=false; }

  // ----- every frame -----
  const status=T=>{ const s=T.steps[T.steps.length-1], t=ago(Date.now()-T.began); return `${s&&!s.done?s.detail||s.label||'Working':'Thinking'} · ${t}`; };
  function pump(){ catchUp(); if(!Q.length||pend.length||busy()||talking()||editing) return; const q=Q.find(x=>x.state==='later'); if(q){ unasked=true; try{ sendQ(q); } finally{ unasked=false; } } }      // it goes out by itself: somebody may still be reading
  setInterval(()=>{ if(!document.hidden) return; C.tick(1); toneNow(); pump(); if(turn?.dirty) flush(turn); },1000);      // a page in the background draws no frames
  function step(dt){ C.tick(dt); toneNow(); if(V) play(V);      /* what came while a message was recorded */ let who=null, level=0, bright=null; if(shown!==busy()||heard!==ear()) buttons(); pump(); if(!drawer.hidden&&list&&drawnBusy!==busy()) drawSessions(); if(rec){ who='user'; level=loud(rec); } else if(C.capturing()){ who='user'; level=clamp(C.level()*9); } else if(V?.node){ who='agent'; level=loud(V); bright=tone(V); } if(replies>0){ if((stage.facing?.()??true)||late>LATE_S) replies=Math.max(0,replies-dt); else late+=dt; }
    // a reply is there: being read (also while somebody makes a sound over it) or being written. Without a voice the lips move a little by themselves, until the last second
    const mute_=replies>1&&!talking()&&!((turn?turn.voiced:spoken?.voiced)&&!novoice)&&!stage.calm; lipT+=dt; stage.voice(who,level,mute_?.5+.4*Math.sin(lipT*1.9):bright,!!V?.node||replies>0,mute_?.2+.42*Math.abs(Math.sin(lipT*6.1)*Math.sin(lipT*2.3+1)):0);
    if(REPLY&&(tallT+=dt)>.12){ tallT=0; measureTall(); } if(app&&told_!==talking()) app({reading:told_=talking()}); barT+=dt; while(barT>1/24){ barT-=1/24; BAR.copyWithin(1,0); BAR[0]=level; } if(rec) drawBars(bars,'#e8eef7'); const R=turn||spoken; if(R){ const on=talking()&&R.answering; if(R.cv.hidden===on) R.cv.hidden=!on; if(on) drawBars(R.cv,stage.ink()); }
    holdT-=dt; if(holdT<=0) hold=''; mic.style.setProperty('--lvl',C.on()?clamp(C.level()*9).toFixed(2):0); { const l=C.left(); if(l!=null) mic.style.setProperty('--left',l.toFixed(3)); } const line=rec?'Listening. Let go to send, Esc to discard.':C.capturing()?'Listening':hold||(turn&&!stage.reading()?status(turn):C.live()&&!turn&&!talking()?`Go ahead, I am listening${C.name()?` (${C.name()})`:''}. Click the microphone to end.`:!turn&&input.value.startsWith('/')?'/clear empties this conversation. Anything else is sent as a message.':''); if(note.textContent!==line) note.textContent=line; if(turn&&!turn.answering){ const w=status(turn); if(turn.wait.textContent!==w) turn.wait.textContent=w; }
    if(turn?.dirty&&performance.now()-turn.drawn>pace(turn)) flush(turn);
    if(over>=0&&over!==quiet&&(rest+=dt)>.12) peekMind(over);
    tipT+=dt; if(tipT>=.5){ tipT=0; if(tip&&!tip.T.ended) tipDraw(); }
    for(const c of [...cards]){ if(turn&&(c.tick+=dt)>=1){ c.tick=0; mindSub(c); } if(over>=0) c.left=.4; if(!c.hover&&(c.left-=dt)<=0) close(c); } }
  let tipT=0, told_=false;      // told_: what the app knows about a reply being read aloud here
  // The voice window is as tall as what was said, up to its own limit; Clear hides what is there now, and a redraw does not bring it back
  let tall=0, tallT=0, wiped=0; const rowsNow=()=>[...log.querySelectorAll(':scope>.msg')];
  // `wiped`: so many questions. Rows would not do: the agent's copy lacks the notes among them
  const hideWiped=()=>{ let n=0; rowsNow().forEach(e=>{ if(e.classList.contains('user')) n++; e.classList.toggle('wiped',wiped>0&&n<=wiped); }); };
  function measureTall(){ const k=[...log.children].filter(e=>e.offsetHeight), t=k.length?Math.ceil(k[k.length-1].getBoundingClientRect().bottom-k[0].getBoundingClientRect().top)+28:0; if(t!==tall) app({tall:tall=t}); }
  function relayout(){ pins(); cards.forEach(place); tipDraw(); }
  more.onclick=flip; addEventListener('keydown',e=>{ if(e.key!=='Escape'||document.querySelector('dialog[open]')||X.escape()) return; const n=drop_(); if(n) say('What you said was dropped.',5); if(rec){ rec.drop=true; rec.r.stop(); return; } if(talking()||turn?.voiced&&turn.answering){ silence(); return; }      /* only the voice: what is written stays, and so does a conversation by voice */ app?.({quiet:true});
    if(C.on()){ C.close(); mute(); hush(); say('The conversation ended.'); return; } if(!drawer.hidden){ drawerTo(false); tab.focus(); } else if(tip) tipShut(); else if(cards.length){ quiet=over; clearTiles(true); } else endEdit(); });
  new ResizeObserver(()=>bottom()).observe(log);

  // ----- the other windows (feed.js): this one shows what they ask, add, stop, clear and start, and tells them the same. A followed reply is
  // read from the web server's copy, the way a request is picked up after a reload. It is never read aloud here, and never counts as seen by the owner -----
  const LED='ghost_dash_current', begun=new Set(), pend=[]; let current=null, greet=null, met=false, behind=false, emptied=false, anew_=false, acted=false; const clears=new Map(); const MISSED='missed';      // behind: the agent's copy may have more; MISSED: it has, a request came and went. clears: when each conversation was last cleared; anew_: this one was, while the window was away. acted: something was asked, opened or started here
  try{ current=sessionStorage.getItem(LED)||null; }catch{}
  const setCurrent=id=>{ current=id; try{ sessionStorage.setItem(LED,id); }catch{} };
  // "New" here is new everywhere. Refused while a request runs in the current one: then this conversation is this tab's alone
  function lead(first){ if(!first) acted=true; if(guest()) return; const id=sid; api.lead(id,first).then(d=>{ if(typeof d?.current!=='string') return; const was=current; setCurrent(d.current); if(first&&d.current!==id&&sid===id&&!history.length) go_=was===null||was===id; }).catch(()=>{}); }
  let aim=null;      // the conversation another window of the app shows (`__dash.follow`)
  let feed=null, go_=false;      // to the current conversation, as soon as nothing happens here
  function heard_(e){ if(!e){ pend.splice(0).forEach(freed); greet?.(); return; }      /* no feed: the page starts at once, as one alone */
    if(e.t==='hello'){ for(const [id,at] of Object.entries(e.cleared||{})){ if(met&&id===sid&&clears.get(id)!==at) anew_=true; clears.set(id,at); }
      if(newTab&&!met&&!greet&&!guest()&&e.current&&e.current!==sid&&!acted){ setCurrent(e.current); go_=true; }      /* it came later than boot waits */ else if(e.current) moved(e.current); else if(!guest()) lead(true); greet?.(); waits(e.running); if(met||!booting) behind=behind||true; met=true; return; }
    if(e.t==='current'){ moved(e.sid); return; }
    if(e.t==='running'){ waits(e.running); return; }
    if(e.t==='cleared') clears.set(e.sid,e.at);
    if(e.from===ME||e.sid!==sid||guest()) return;
    if(e.t==='turn'){ if(!booting&&!behind&&!document.hidden) e.least=history.length; follow(e); }      // `least`: it stands there or later; not known while this window is behind. An app that asks does not say its place (`n`)
    else if(e.t==='ended'){ const i=pend.findIndex(p=>p.task===e.task); if(i>=0) freed(pend.splice(i,1)[0]); if(turn?.task!==e.task&&!begun.has(e.task)) behind=MISSED; if(!drawer.hidden) readSessions(); }
    else if(e.t==='added'){ if(turn?.task===e.task){ turn.others.push(String(e.text||'').trim()); drawQ(); } }
    else if(e.t==='handed'){ for(const t of e.texts||[]){ const q=Q.find(q=>q.text===t&&['taken','maybe','back'].includes(q.state)); if(q) dropQ(q); } }
    else if(e.t==='cleared') emptied=true; }
  // a request that leaves the list without being followed here: what was typed for it is not on its way any more
  const freed=f=>{ for(const q of f?.rows||[]) if(Q.includes(q)) setQ(q,'back','Ghost may have read this already'); };
  function moved(id){ const was=current; setCurrent(id); if(guest()||sid===id){ go_=false; return; } if(was===sid&&!greet) go_=true; }
  const writing=()=>!!input.value.trim()||!!editing||X.attached()||!!rec||asking;
  // a request of another window: `f` as the feed tells it
  const waits=l=>{ for(const f of l||[]) if(!begun.has(f.task)&&!pend.some(p=>p.task===f.task)) pend.push(f); };      // which conversation is on the screen by then is looked at then
  function follow(f){ if(guest()) return; waits([f]); catchUp(); }
  // One thing at a time, when nothing happens here. A page nobody sees reads no stream: a browser allows few open ones per server, and Stop needs one
  function catchUp(){ if(busy()||document.hidden) return;
    if(aim){ const id=aim; aim=null; if(id!==sid){ reopen(id); return; } }
    if(emptied){ emptied=anew_=false; const edit=changed(); if(editing) endEdit(true); const t=input.value, id=sid; forgetQ(id); Q=[]; flight.drop(l=>l.sid===id); leave(id); if(t&&!input.value){ input.value=t; buttons(); } if(edit) putBack(edit,'Your edit, not sent'); show(false); say('The conversation was cleared in another window.'); return; }
    if(anew_&&!editing){ anew_=false; reopen(sid); say('The conversation was cleared in another window.'); return; }
    if(go_){ go_=false; if(sid===current||guest()) return; if(writing()){ say('A new conversation was started in another window. What you are writing stays in this one.',8); return; } reopen(current); return; }
    if(editing) return;
    if(behind){ const b=behind; behind=false; if(b===MISSED) looks=LOOKS.slice(); compare(b!==true,Infinity,b===LOOK?1:4); return; }
    const f=pend[0]; if(!f) return; if(f.sid!==sid||begun.has(f.task)){ freed(pend.shift()); return; }
    if(f.text==null){ freed(pend.shift()); return; }                 // not plain text: it is shown when it has ended
    if(f.n!=null&&history.length<f.n&&!f.read){ f.read=true; compare(true,f.n); return; }      // something before it is missing here
    pend.shift(); begun.add(f.task);
    for(const q of [...Q]) if(!q.turn&&q.state!=='back'&&q.text===f.text.trim()) dropQ(q);
    const u=f.cut&&nthAsked(history,f.cut); if(u) cut(u);
    // These words have a reply here already: the agent's copy had it, or it is from an earlier time. When that can't be told, nothing is drawn twice, and the copy is looked at again
    const least=f.n??f.least, at=history.findLastIndex((m,i)=>m.role==='user'&&plain(m.content).trim()===f.text.trim()&&history.slice(i+1).find(x=>x.role!=='user'));
    if(at>=0&&(f.over||at>=(least??0))){ freed(f); if(least==null||at<least){ if(f.over) lookOn(); else begun.delete(f.task); } return; }
    unasked=true; try{ const last=history[history.length-1]; if(!(last?.role==='user'&&plain(last.content)===f.text)){ const m={role:'user',content:f.text}; userMsg(f.text,m); history.push(m); }
      const T=begin(f.text,false,true); T.followed=true; T.task=f.task; T.ask=history[history.length-1]; T.began=f.at||T.began; for(const q of f.rows||[]) if(Q.includes(q)){ q.turn=T; T.typed.push(q.text); } run(T,()=>api.resume(f.task)); } finally{ unasked=false; } }
  // This window was away, or missed something: the agent's copy is shown when it has more. All of it: `any`
  // A reply is stored a moment after it ended, and nobody tells when: looked for again a few times, and nothing waits for that
  const LOOK='look', LOOKS=[1000,2000,4000,8000]; let looks=[], lookT=0;
  const lookOn=()=>{ looks=LOOKS.slice(); behind=behind||LOOK; };
  const later=id=>{ clearTimeout(lookT); if(looks.length) lookT=setTimeout(()=>{ if(sid===id) behind=behind||LOOK; },looks.shift()); };
  async function compare(any,enough=Infinity,times=4){ if(guest()) return; const id=sid, aside=times===1; if(!aside){ booting=true; buttons(); } try{ for(let i=0;i<times;i++){ if(i) await nap(500); let s; try{ s=await api.session(id,8000); }catch{ if(aside) later(id); return; } if(aside&&busy()){ later(id); return; } if(sid!==id||turn) return; if(editing){ behind=any?MISSED:true; return; }
      const copy=(s?.messages||[]).filter(m=>m&&(m.role==='user'||m.role==='assistant')&&plain(m.content)); if(copyIsAhead(copy,history,any)){ looks=[]; refill(s.messages); return; }
      if(copy.length>=enough||i&&enough<Infinity||!any&&(!s||(copyHasLast(copy,history)&&copy.length>=history.length))) return; } if(any&&enough===Infinity) later(id); } finally{ if(!aside){ booting=false; buttons(); } } }
  // The same conversation, drawn anew. What waits, what is being written, attached, said or read aloud stays, and so does the place of somebody who reads further up
  function refill(messages){ const place=pinned?null:log.scrollTop; sync({steps:[],ended:1}); clearTiles(); all=[]; for(const p of [...pics.values(),...oldPics.splice(0)]) p.then(URL.revokeObjectURL,()=>{}); pics.clear(); log.replaceChildren(); mind(null); clearTiles(true); fill(messages); hideWiped(); show(true); if(place!=null){ pinned=false; log.scrollTop=place; } }
  async function reopen(id){ leave(id); booting=true; buttons(); try{ await loadQ(); await load(id); await pickUp(id); await orphans(id); feed?.look(); } finally{ booting=false; buttons(); } if(!history.length) show(false); }
  // another window asked first in this conversation, and this one did not know yet: nothing was sent
  function notFirst(T,f){ T.ended=Date.now(); T.undo=T.took=null; history=history.filter(m=>m!==T.ask); T.bubble?.remove(); T.m.remove(); all=all.filter(x=>x!==T); if(turn===T) turn=null; stage.think(0); mind(null); drafts.set(SENT+sid,null);
    if(T.q&&!T.stopped) setQ(T.q,'later'); else putBack(T.text,T.stopped?'You stopped this one':'Not sent: another window asked first'); if(T.byVoice) say('Another window asked first. What you said waits over the box.',8);
    waits([f]); const p=pend.find(p=>p.task===f.task), rows=Q.filter(q=>q.turn===T); if(p) p.rows=rows; else freed({rows}); buttons(); }

  // ----- opening the page: the saved conversation, and a request that was still running -----
  async function boot(){ booting=true; const greeted=new Promise(r=>{ greet=r; }); feed=openFeed(heard_); if(newTab&&!guest()){ await Promise.race([greeted,nap(1500)]); if(current&&current!==sid) leave(current); } app?.({sid}); greet=null;
    const mine=sid; booting=true; await loadQ(); let missed=await load(mine);
    if(missed) say(`The conversation could not be loaded: ${missed.message.replace(/\.$/,'')}. The page keeps trying.`,8);
    booting=true; try{ if(!missed) missed=await pickUp(mine); await orphans(mine); } finally{ booting=false; }
    // the agent was starting, or the network was not there yet
    while(missed&&missed.status!==401&&sid===mine&&!turn){ await nap(document.hidden?1000:4000); if(document.hidden||busy()) continue; if(sid!==mine||turn) return; missed=history.length?null:await load(mine); if(!missed) missed=await pickUp(mine); } }
  async function load(mine){ try{ const s=await api.session(mine); if(s&&!turn&&sid===mine&&!history.length){ fill(s.messages); if(history.length) show(true); } return null; }catch(e){ return e; } }
  const times=t=>history.filter(m=>m.role==='user'&&plain(m.content).trim()===t.trim()).length;
  // a request of this conversation that was still running when the page was left
  const unanswered=f=>{ if(times(f.text)<(f.n||1)&&!Q.some(q=>q.text===f.text)) putBack(f.text,'There is no answer to this. Ghost may have read it',f.n||1); };      // n: with that many of it in the conversation, it did arrive
  // the copy of the running request that the tabs share may be another tab's, still open: that one is the asker
  const otherTab=async t=>{ await tabName; if(!t||t===tab_) return false; try{ return (await navigator.locks.query()).held.some(l=>l.name==='ghost-dash-'+t); }catch{ return false; } };
  async function pickUp(mine){ if(turn||sid!==mine) return; for(const q of [...Q]) if(q.n&&times(q.text)>=q.n) dropQ(q); const s=drafts.get(SENT+mine), f=flight.get(); if(typeof s?.text==='string'){ drafts.set(SENT+mine,null); unanswered(s); } if(!f||f.sid!==mine||turn||sid!==mine||begun.has(f.task)) return;
    try{ const st=await api.state(f.task); if(turn||sid!==mine) return; if(!st.exists||st.cancelled){ flight.drop(l=>l.task===f.task);
        // nobody has the request any more, and the conversation does not have its question: it is not lost, it waits for a click
        if(!st.exists) unanswered(f);
        return; }
      for(const q of [...Q]) if(!q.turn&&(q.state==='lost'||q.state==='out')&&q.text===f.text) dropQ(q);
      const n=history.length, last=history[n-1]; let k=n-2; while(k>=0&&history[k].role==='user'&&plain(history[k].content)!==f.text) k--;   // messages read on the way stand between
      if(st.done&&!st.error&&last?.role==='assistant'&&k>=0&&history[k].role==='user'){ flight.drop(l=>l.task===f.task);
        for(const m of history.slice(k+1,n-1)){ const q=Q.find(q=>!q.turn&&q.state==='taken'&&q.text===plain(m.content).trim()); if(q) dropQ(q); } return; }
      if(!guest()&&st.done&&!st.error&&!history.some(m=>m.role==='user'&&plain(m.content)===f.text)&&await api.session(mine,5000).then(x=>!x,()=>false)){ flight.drop(l=>l.task===f.task); return; }
      if(turn||sid!==mine) return;
      const theirs=await otherTab(f.tab); if(turn||sid!==mine||begun.has(f.task)) return;
      if(!(last?.role==='user'&&plain(last.content)===f.text)){ const u={role:'user',content:f.text}; userMsg(f.text,u); history.push(u); }
      begun.add(f.task); const T=begin(f.text,false,true); T.followed=theirs; T.task=f.task; T.ask=history[history.length-1]; T.began=f.at||T.began; run(T,()=>api.resume(f.task)); }catch(e){ say('The running request could not be picked up: '+e.message,8); return e; } }
  X=initExtras({wake:()=>setWake(!wanted),form,input,say,sysMsg,changed:buttons,busy,sid:()=>sid,member:guest,history:()=>history,adopt(messages){ if(guest()) leave(uuid()); else anew(); lead(); fill(messages); show(true); }});
  show(false); setSound(); mode(); unbox(true); if(store.get(WAKES)==='1') setWake(true,false); buttons(); window.__dashUI=true; window.__dash={...window.__dash,follow(id){ if(/^[\w-]{1,64}$/.test(id)) aim=id; },hush:silence,stop(){ if(turn) halt(); },wipe(){ wiped=Math.max(0,rowsNow().filter(e=>e.classList.contains('user')).length-(turn?1:0)); hideWiped(); },pdf(p){ const u=_ownApiUrl(p,'/api/download/'); if(u) openPdf(u); }}; return {step:dt=>{ try{ step(dt); }catch(e){ console.error(e); } },hover:i=>{ if(i!==over){ over=i; rest=0; } if(i!==quiet) quiet=-1; },toggle:flip,relayout:()=>{ if(stage.split?.()&&!stage.reading()&&log.childElementCount) show(true); relayout(); buttons(); },boot,lively:()=>!!turn||cards.length>0||talking()||!!rec||asking||C.capturing()};
}
