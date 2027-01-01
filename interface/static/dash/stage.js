import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { createCloud } from './cloud.js?v=7';
import { initUI } from './ui.js?v=57';
import { VIEW, app } from './dom.js?v=5';
import { plainClick } from './live.js?v=26';

const FAIL = new THREE.Color('#ff4150');
// each its own colour, once round the wheel (operator 12-21); boot.js holds the same list for a page without the scene
const TOOLS = [
  ['Web Search','#3d9bff'],['Browser','#5b6cff'],['Dark Web','#9a5cff'],['Knowledge Base','#d64dff'],['Memory','#ff4fd2'],['Vision','#ff4f93'],
  ['Image Generation','#ff4a36'],['Files','#ff9430'],['Projects','#ffd52e'],['Tasks','#a6f03a'],['System','#3cea74'],['Code Sandbox','#2cebe8']];

const N_TOOLS = TOOLS.length;
// what the cloud gathers into while a tool works, one shape for each (operator 12-21)
const FORM = {'Web Search':'search',Browser:'globe','Dark Web':'onion','Knowledge Base':'book',Memory:'graph',Vision:'eye','Image Generation':'frame',Files:'page',Projects:'folder',Tasks:'clock',System:'terminal','Code Sandbox':'code'};
const INK = '#ff1238';
const Q = new URLSearchParams(location.search);
const renderer = new THREE.WebGLRenderer({ antialias:false, powerPreference:'high-performance' });
renderer.toneMapping = THREE.NoToneMapping;
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
const FOV = 27, CAM_Z = 21, VIEW_H = 2*CAM_Z*Math.tan(FOV*Math.PI/360);
const camera = new THREE.PerspectiveCamera(FOV, 1, 1, 120);
const world = new THREE.Group(); scene.add(world);
const U = { uT:{value:0}, uBusy:{value:0}, uThink:{value:0}, uA:{value:new THREE.Color(INK)}, uB:{value:new THREE.Color('#c0052c')}, uFade:{value:1}, uWide:{value:1}, uHum:{value:0}, uHist:{value:null}, uVol:{value:0}, uOut:{value:0}, uPx:{value:1},
  uAnchor:{value:Array.from({length:N_TOOLS},()=>new THREE.Vector3(0,0,1))}, uPull:{value:new Array(N_TOOLS).fill(0)}, uHue:{value:Array.from({length:N_TOOLS},()=>new THREE.Color())} };

// ---------- backdrop ----------
{ const m = new THREE.Mesh(new THREE.PlaneGeometry(2,2), new THREE.ShaderMaterial({ depthTest:false, depthWrite:false,
    uniforms:{ uAsp:{value:1.6}, uCy:{value:0}, uBusy:U.uBusy }, vertexShader:'varying vec2 v; void main(){ v=position.xy; gl_Position=vec4(position.xy,0.,1.); }',
    fragmentShader:`varying vec2 v; uniform float uAsp,uCy; uniform float uBusy;
    float ln(float x,float w){ float f=abs(fract(x-.5)-.5)/max(fwidth(x),1e-5); return 1.-smoothstep(0.,w,f); }
    void main(){ vec2 p=(v-vec2(0.,uCy))*vec2(uAsp,1.)*1.35; float r=length(p);
      vec3 c=mix(vec3(.0105,.0215,.037),vec3(.0032,.0045,.0105),smoothstep(-.9,1.2,v.x*.55-v.y*.55+r*.25));
      c+=vec3(.007,.015,.027)*exp(-r*r*2.4)*(1.+.5*uBusy);
      float g=max(ln(p.x*5.,1.),ln(p.y*5.,1.))*.5;
      
      c+=vec3(.010,.021,.032)*g*smoothstep(1.25,.35,r);
      c=mix(c,vec3(dot(c,vec3(.3,.5,.2)))*vec3(.80,.62,.68),.82);
      gl_FragColor=vec4(c,1.); }` }));
  m.frustumCulled=false; m.renderOrder=0; scene.add(m); U.bg=m.material.uniforms; }

const additive = { transparent:true, depthWrite:false, blending:THREE.AdditiveBlending };
// ---------- voice: a wave that runs into the core when you speak, and out of it when the agent does ----------
const HIST=new Float32Array(96); U.uHist.value=new THREE.DataTexture(HIST,96,1,THREE.RedFormat,THREE.FloatType); U.uHist.value.needsUpdate=true;
{ const P=[],K=[],I=[]; const M=150; for(const side of [-1,1]) for(let k=0;k<4;k++){ const base=P.length/3; for(let i=0;i<=M;i++) for(const e of [-1,1]){ P.push(i/M,e,0); K.push(side,k); } for(let i=0;i<M;i++){ const a=base+i*2; I.push(a,a+1,a+2,a+1,a+3,a+2); } }
  const g=new THREE.BufferGeometry(); g.setAttribute('position',new THREE.Float32BufferAttribute(P,3)); g.setAttribute('aK',new THREE.Float32BufferAttribute(K,2)); g.setIndex(I);
  const o=new THREE.Mesh(g,new THREE.ShaderMaterial({...additive,side:THREE.DoubleSide,uniforms:U,vertexShader:`attribute vec2 aK; uniform sampler2D uHist; uniform float uVol,uOut,uHum; varying vec2 v; varying float vK;
      float amp(float u){ float d=mix(1.-u,u,step(.5,uOut))*70.; float i=floor(d); return mix(texelFetch(uHist,ivec2(int(i),0),0).r,texelFetch(uHist,ivec2(int(i)+1,0),0).r,d-i); }
      vec3 at(float u){ float k=aK.y,dir=mix(1.,-1.,step(.5,uOut)); float a=(.03+amp(u))*uVol*smoothstep(0.,.22,u)*smoothstep(1.,.62,u);
        float y=sin(u*(17.+k*4.5)+dir*uHum*(1.1+.13*k)+k*1.9+aK.x*.4)*(1.-.17*k)+.35*sin(u*(39.-k*5.)+dir*uHum*1.9+k); return vec3(aK.x*(1.25+u*3.05),y*a*.62,.35*(1.-u)); }
      void main(){ float u=position.x; vec3 p=at(u),n=at(u+.004); vec2 t=normalize((n-p).xy*vec2(1.,1.)+vec2(1e-5*aK.x,0.)); p.xy+=vec2(-t.y,t.x)*position.y*(aK.y<.5?.034:.020); v=vec2(u,position.y); vK=aK.y; gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.); }`,
    fragmentShader:`uniform vec3 uA,uB; uniform float uVol,uOut,uFade; varying vec2 v; varying float vK; void main(){ float y=v.y*v.y; vec3 c=mix(vec3(.80,.88,1.),mix(uA,uB,v.x),step(.5,uOut)); float e=exp(-y*3.)*(1.-y);
      gl_FragColor=vec4((c*e*(vK<.5?1.15:.42)+vec3(1.)*exp(-y*30.)*(vK<.5?.45:0.))*uVol*uFade*uFade*uFade*smoothstep(.10,.36,v.x)*smoothstep(1.,.70,v.x),1.); }`})); o.frustumCulled=false; o.renderOrder=3; world.add(o); U.waveMesh=o; }

// ---------- tools ----------
// A tool has no thing of its own on the page (operator 12-26: the boxes were "like extra added props"): while it works the cloud takes its
// shape, and its colour enters the cloud from its side. What it did is behind its dot above the reply (ui.js).
const tools=TOOLS.map(([name,hue],i)=>{ const right=i<6, k=right?i:11-i, anchor=new THREE.Vector3(right?.8:-.8,(2.5-k)*.26,.6).normalize(); U.uAnchor.value[i].copy(anchor);
  return {name,i,anchor,color:new THREE.Color(hue),nodes:[],link:0,grow:0,back:-1,target:0,fail:0,red:0,until:0,landed:false,home:true}; });

const calm=matchMedia('(prefers-reduced-motion: reduce)').matches?.35:1;
const cloud=createCloud(world,U,tools,calm);

// ---------- post ----------
const target=new THREE.WebGLRenderTarget(4,4,{type:THREE.HalfFloatType,samples:4});
const composer=new EffectComposer(renderer,target); composer.addPass(new RenderPass(scene,camera));
const bloom=new UnrealBloomPass(new THREE.Vector2(4,4),.30,.45,.50); composer.addPass(bloom);
composer.addPass(new ShaderPass(new THREE.ShaderMaterial({uniforms:{tDiffuse:{value:null}},vertexShader:'varying vec2 v; void main(){ v=uv; gl_Position=vec4(position.xy,0.,1.); }',
  fragmentShader:`varying vec2 v; uniform sampler2D tDiffuse; void main(){ vec3 c=texture2D(tDiffuse,v).rgb; vec2 p=v*2.-1.; c*=1.-.20*dot(p,p)*.5;
    float m=max(c.r,max(c.g,c.b)); float k=m>.6?(.6+.4*(1.-exp(-(m-.6)/.4)))/m:1.; c*=k; c=mix(c,vec3(max(c.r,max(c.g,c.b))),smoothstep(1.,3.,m)*.6);   // roll off, keep the hue
    c=mix(c*12.92,1.055*pow(max(c,0.),vec3(1./2.4))-.055,step(.0031308,c));
    c+=(fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5)/255.; gl_FragColor=vec4(c,1.); }`})));
const ONLY=VIEW==='cloud';      // the app's small window: the cloud alone, in the middle, at any size
const SIDEWAYS=matchMedia('(min-width:480px) and (max-width:1000px) and (max-height:479px) and (hover:none)'), HELD=ONLY?{matches:false}:matchMedia('(max-width:479px),(max-width:759px) and (min-height:480px),'+SIDEWAYS.media);      // a phone, upright or on its side: the same words as in index.html. Safari keeps the notch out of the width of a phone on its side: 667 to 760 are left
 let reading=false, read=0; let W=1,H=1,CY=0,unit=1,cap=2; function resize(){ W=HELD.matches&&document.getElementById('labels').clientWidth||innerWidth; H=HELD.matches&&document.getElementById('labels').clientHeight||innerHeight; const pr=Math.min(devicePixelRatio,cap); renderer.setPixelRatio(pr); renderer.setSize(W,H); composer.setPixelRatio(pr); composer.setSize(W,H); measure(); layout(); }
let far=.64;      // how far the cloud steps back behind the text
// ---------- a phone, upright or sideways: no room beside the chat ----------
// Only the cloud (operator 12-26: the boxes "are too much clutter"), in both views. Beside a reply it stays where it is and steps back behind the text, as on a desktop.
let PHONE=false, VT=0, EY=0, kb=0, foot=0; const chatEl=document.getElementById('chat'), composerEl=document.getElementById('composer'), captionEl=document.getElementById('caption'), noteEl=document.getElementById('note'), above=['queue','edit','chips'].map(i=>document.getElementById(i));      // what may stand between the line and the message box
const TOP=52;
function phone(){ const top=SIDEWAYS.matches?4:TOP, area=Math.max(60,foot-top-10), u=Math.max(14,Math.min(W/5.1,area/4.7)), cy=top+area/2;      // on its side the buttons above stand beside the cloud. foot: where the line above the message box begins
  view(u,cy); }
// The keyboard of an iPhone does not resize the page: it covers it, slides it up (offsetTop), and makes innerHeight smaller meanwhile. What
// is fixed to all four sides (#labels) keeps the page's true height; the visual viewport is the part one can see. All of it is laid out in that part.
const frame=document.getElementById('labels');
function measure(){ PHONE=HELD.matches; const side=SIDEWAYS.matches; document.body.classList.toggle('phone',PHONE); if(!PHONE){ EY=kb=0; document.body.classList.remove('typing'); return; } const v=window.visualViewport, L=frame.clientHeight||innerHeight, seen=v&&v.scale<1.05?v.height:L; VT=v&&v.scale<1.05?Math.max(0,Math.min(L-seen,v.offsetTop)):0; const lost=Math.max(0,L-seen-VT); kb=L-seen>(side?90:120)||L<(side?200:430)?1:0; const top=side&&kb?4:TOP;      // on its side the keyboard leaves a strip: the buttons above give up their place (index.html)
  const st=document.documentElement.style, put=(k,x)=>st.setProperty(k,Math.round(x)+'px'); put('--seen',seen); put('--kb',lost); put('--vtop',VT); put('--chat',W-24); put('--col',W-64); put('--ctop',VT+top); document.body.classList.toggle('typing',!!kb);
  // Safari counts positions from what is seen, Chromium from the page: only distances are the same in both. The chat ends where the seen part ends.
  const end=chatEl.getBoundingClientRect().bottom, up=e=>end-e.getBoundingClientRect().top, first=above.find(e=>e.offsetHeight)||composerEl; EY=end-seen; const note=noteEl.offsetHeight?up(noteEl)-up(first):0; if(!reading) captionH=up(captionEl)-up(first)-note; foot=seen-up(first)-captionH; put('--foot',lost+up(first)+note); put('--room',seen-up(first)-note-top-14); }      // a note comes and goes: a card stays clear of it, the scene does not jump for it
let captionH=40;
const again=()=>{ const was=PHONE; measure(); if(PHONE||was){ moved=performance.now(); layout(); } }; window.visualViewport?.addEventListener('resize',again); window.visualViewport?.addEventListener('scroll',again); { const o=new ResizeObserver(again); for(const e of [composerEl,captionEl,noteEl,...above]) o.observe(e); }
// a computer: the cloud alone in the middle, what Ghost says on its left, what was asked on its right; a window without room for that has the text over the cloud
let SPLIT=false; const ROOM=1160;
function layout(){ if(ONLY) return view(Math.max(8,Math.min(W,H)/4.7),H/2); SPLIT=!PHONE&&W>=ROOM; document.body.classList.toggle('split',SPLIT); if(PHONE) return phone();
  const u=Math.max(8,Math.min((H-132)/5.5,W/(SPLIT?10.6:6.5))), st=document.documentElement.style; const gap=Math.round(2.9*u); st.setProperty('--gap',gap+'px'); st.setProperty('--col',(SPLIT?Math.min(900,Math.floor((W-40-36-gap)/2))-34:700)+'px'); st.setProperty('--chat',(SPLIT?W-40:Math.min(W-24,820))+'px'); view(u,(H-132)/2+6); }
function view(u,cy){ const z=H/u/(2*Math.tan(FOV*Math.PI/360));
  camera.aspect=W/H; camera.setViewOffset(W,H,0,H/2-cy,W,H); camera.position.set(0,0,z); camera.updateProjectionMatrix(); camera.updateMatrixWorld(); U.uPx.value=u*renderer.getPixelRatio(); U.bg.uAsp.value=camera.aspect; U.bg.uCy.value=1-2*cy/H; CY=cy; unit=u; }
const fit=()=>{ resize(); ui?.relayout(); }; addEventListener('resize',fit); let ui=null; resize();
new ResizeObserver(()=>{ if(HELD.matches&&(frame.clientWidth!==W||frame.clientHeight!==H)) fit(); }).observe(frame);      // a phone being turned may tell of it before the page has its new size

// ---------- state ----------
let thinking=0, clock=0, voice=0;
function start(i){ const c=tools[i]; cloud.form(FORM[c.name],()=>!!c.target); if(!c.target){ if(c.link<.15) c.grow=0; cloud.attach(c); c.landed=false; } c.back=-1; c.target=1; c.fail=0; }
function stop(i,bad){ const c=tools[i]; if(bad){ cloud.touch(c.anchor,1.); c.fail=1; } else { c.back=0; c.home=false; } c.until=clock+(bad?4.5:2.6); }
// the agent's own thinking and its account of the work have no shape of their own: they are the cloud's. The pointer resting on the
// cloud is reported as this number, one past the last tool (operator 12-19: "remove the ball altogether, hovering over the network shows
// thinking / progress"). Where the text lies over the cloud, only while the text is hidden.
const MIND=TOOLS.length, near=(x,y)=>Math.hypot(x-W/2,y-CY)<1.7*unit;
const id=n=>n==='Mind'?MIND:TOOLS.findIndex(t=>t[0]===n);
const ptr=new THREE.Vector2(0,0), ptrE=new THREE.Vector2(0,0); let over=-1;
addEventListener('pointermove',e=>{ if(e.pointerType==='touch') return;      /* a finger does not hover */ ptr.set(e.clientX/W*2-1,1-(e.clientY-EY)/H*2); const t=e.target, free=!t.closest?.('#sessions,#alerts,#chat,.tile,dialog')||SPLIT&&t.id==='log', on=free&&near(e.clientX,e.clientY-EY);
  over=on&&!ONLY&&(SPLIT||!reading)?MIND:-1; document.body.style.cursor=on&&!SPLIT?'pointer':''; ui?.hover(over); });
document.addEventListener('pointerleave',()=>{ over=-1; ui?.hover(-1); });
// A click on the cloud shows the conversation. The way back is the same gesture where the cloud now lies under the text (operator 12-19:
// "clicking on the cloud is going to the reply but the opposite doesn't happen"): beside a reply, a plain click on EMPTY space, the gaps of
// the conversation and the page around it, shows the stage again. Text, links, buttons, charts and code keep their clicks, and a click that
// ends or drops a text selection is not one.
renderer.domElement.addEventListener('click',()=>{});      // Safari on an iPhone sends no click at all for a touch on something nobody listens to: the cloud could hide the conversation but not bring it back
let down=null; const picked=()=>String(getSelection?.()||'')!=='';
addEventListener('pointerdown',e=>{ down={x:e.clientX,y:e.clientY,sel:picked()}; },true);
const emptyOfLog=t=>t.id==='log'||!!t.classList?.contains('msg');      // the conversation's own gaps: its scroller and a message's row, never what is written in it
addEventListener('click',e=>{ if(ONLY) return; const t=e.target, plain=plainClick(down,e.clientX,e.clientY,picked());
  if(reading&&plain&&!(PHONE&&kb)&&emptyOfLog(t)){ ui.toggle(); return; }
  if(e.composedPath().some(n=>n.matches?.('#sessions,#alerts,#chat,.tile,dialog,button,a,input,textarea,select,summary,[role=button]'))) return;      /* the path as it was at the click: a button that draws itself anew has already dropped the icon that was hit */ if(plain) ui.toggle(); });

const ease=(a,b,rate,dt)=>a+(b-a)*(1-Math.exp(-rate*dt));
function step(dt){ clock+=dt; 
  ui.step(dt); const talk=voiceWho?1:0; if(voiceWho) U.uOut.value=voiceWho==='agent'?1:0; U.uVol.value=ease(U.uVol.value,talk,talk?6:3.5,dt); U.waveMesh.visible=U.uVol.value>.01;
  histT+=dt; while(histT>1/60){ histT-=1/60; HIST.copyWithin(1,0); HIST[0]+=(voiceLevel-HIST[0])*.45; } U.uHist.value.needsUpdate=true;
  voice=ease(voice,voiceLevel,voiceLevel>voice?16:8,dt); U.uHum.value+=dt*(6+5*voice)*calm;
  const any=tools.some(c=>c.target); U.uBusy.value=ease(U.uBusy.value,Math.max(thinking,any?.8:0),1.3,dt); const B=U.uBusy.value; U.uThink.value=ease(U.uThink.value,thinking?(any?.4:1):0,thinking&&!any?1.1:1.6,dt); const K=U.uThink.value;
  U.uT.value+=dt*(1+.5*B+.6*K)*calm; cloud.step(dt,{busy:B,think:K,voice,hist:HIST,out:U.uOut.value>.5,vol:U.uVol.value,speaks:aloud,mouth:voiceWho==='agent'?voice:voiceWho?0:lips,bright});
  ptrE.x=ease(ptrE.x,ptr.x,2.5,dt); ptrE.y=ease(ptrE.y,ptr.y,2.5,dt); world.rotation.set(-ptrE.y*.03*(1-.8*read),ptrE.x*.04*(1-.8*read),0); world.updateMatrixWorld();
  { const to=reading?1:0, v=dt/(calm<1?.05:1.05); read=read<to?Math.min(to,read+v):Math.max(to,read-v); const s=read*read*(3-2*read); far=ease(far,B>.05?.50:.64,1.6,dt); U.uFade.value=1-(SPLIT?0:far*s); }      // behind the text: dimmer at rest than at work
  for(const c of tools){
    if(c.until&&clock>=c.until){ c.until=0; c.target=0; }
    c.link=ease(c.link,c.target,c.target?7:2.6,dt); if(c.link<.02&&!c.target) c.fail=0; c.red=ease(c.red,c.fail&&(c.target||c.link>.05)?1:0,9,dt); U.uHue.value[c.i].copy(c.color).lerp(FAIL,c.red);
    if(c.target) c.grow=ease(c.grow,1.15,2.6,dt); else if(c.link<.01) c.grow=0;
    if(c.back>=0){ c.back+=dt/.62; if(c.back>=1&&!c.home){ c.home=true; cloud.arrive(c,1); cloud.touch(c.anchor,.5*calm); } if(c.back>1.35) c.back=-1; }
    const p=U.uPull.value, v=ease(p[c.i],Math.min(1,c.grow*1.4)*c.link,6,dt); p[c.i]=v<.002?0:v; if(c.target&&!c.landed&&c.grow>.75){ c.landed=true; cloud.touch(c.anchor,-.45*calm); } }
}
// ---------- chat, tiles and voice ----------
let voiceWho=null, voiceLevel=0, bright=.5, aloud=false, lips=0, histT=0;
const coreBox=()=>{ const r=2.0*U.uPx.value/renderer.getPixelRatio(); return {x:W/2-r,y:CY-r,w:r*2,h:r*2}; };
ui=initUI({ calm:calm<1, id, name:i=>i===MIND?'Mind':TOOLS[i][0], color:n=>n==='Mind'?INK:TOOLS[id(n)][1], ink:()=>INK, W:()=>W, H:()=>H,
  facing:cloud.facing, split:()=>SPLIT, reading:()=>reading, read:v=>{ reading=v&&!ONLY; document.body.classList.toggle('reading',reading); if(PHONE){ measure(); layout(); } }, core:coreBox, said:()=>cloud.speak(calm), start:i=>{ tools[i].until=0; start(i); }, stop, think:v=>thinking=v, voice:(w,l,b,a,m=0)=>{ if(performance.now()<appVoice) return; voiceWho=w; voiceLevel=l; bright=b??bright; aloud=a; lips=m; } });
let appVoice=0;
if(ONLY){ addEventListener('click',()=>app?.({chat:true}));
  // the app's own voice: who makes a sound ('agent', 'user' or ''), and how loud (0 to 1). It tells so several times a second; when it stops, the page's own rules apply again
  window.__dash={...window.__dash,voice(who,level){ voiceWho=who||null; voiceLevel=Math.max(0,Math.min(1,+level||0)); bright=.5; aloud=who==='agent'; lips=0; appVoice=who?performance.now()+400:0; }}; }
step(1/60); ui.boot();
let last=0, slow=0, moved=performance.now(); window.__fps=0;
for(const t of ['pointermove','pointerdown','keydown','wheel']) addEventListener(t,()=>{ moved=performance.now(); },{passive:true,capture:true});
// Nothing happening: the scene is drawn 30 times a second, and 10 when the window is not the one in use. It shares
// the graphics card with whatever else runs on this computer (on the agent's own host, the model). `?fps=full` turns this off.
const moving=()=>thinking>0||!!voiceWho||U.uVol.value>.01||cloud.shaped()||(read>0&&read<1)||performance.now()-moved<3000||tools.some(c=>c.target||c.link>.03||c.until)||ui.lively();
const FULL=Q.get('fps')==='full';
if(Q.has('at')){ const T=+Q.get('at'); for(let t=0;t<T;t+=1/60) step(1/60); composer.render(); window.__ready=true; }
else requestAnimationFrame(function loop(n){ const idle=!FULL&&!moving(), gap=idle?(document.hasFocus()?1000/30:1000/10):0; if(n-last<gap-2){ requestAnimationFrame(loop); return; } const dt=Math.min(idle?.1:.05,(n-last)/1000||.016); window.__fps+=(1000/Math.max(1,n-last)-window.__fps)*.05; if(document.hidden||idle||n-last>400) slow=0; else slow=Math.max(0,slow+(n-last>24?1:-1)); if(slow>90&&cap>.8){ slow=0; cap=Math.min(cap,devicePixelRatio)*.75; resize(); } last=n; step(dt); composer.render(); window.__ready=true; requestAnimationFrame(loop); });
