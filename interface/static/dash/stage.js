import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { createCloud } from './cloud.js?v=6';
import { initUI } from './ui.js?v=42';
import { plainClick } from './live.js?v=19';

const FAIL = new THREE.Color('#ff4150');
const ICON = {
  search:'M11 3a8 8 0 1 0 0 16 8 8 0 0 0 0-16zM21 21l-4.3-4.3',
  globe:'M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z',
  onion:'M12 2C12 6 3 8 3 14.5a9 7.5 0 0 0 18 0C21 8 12 6 12 2zM12 8c0 2-5 3.500-5 7a5 4 0 0 0 10 0c0-3.500-5-5-5-7zM12 13v3',
  book:'M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2zM22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z',
  graph:'M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM4 3a2 2 0 1 0 0 4 2 2 0 0 0 0-4zM20 3a2 2 0 1 0 0 4 2 2 0 0 0 0-4zM4 17a2 2 0 1 0 0 4 2 2 0 0 0 0-4zM20 17a2 2 0 1 0 0 4 2 2 0 0 0 0-4zM5.600 6.300l4 3.700M18.400 6.300l-4 3.700M5.600 17.700l4-3.700M18.400 17.700l-4-3.700',
  eye:'M1 12s4-8 11-8 11 8 11 8-4 8-11 8S1 12 1 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
  image:'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2zM8.500 7a1.500 1.500 0 1 0 0 3 1.500 1.500 0 0 0 0-3zM21 15l-5-5L5 21',
  file:'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M16 13H8M16 17H8',
  folder:'M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z',
  clock:'M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM12 6v6l4 2',
  terminal:'M4 17l6-6-6-6M12 19h8', code:'M16 18l6-6-6-6M8 6l-6 6 6 6' };
// clockwise from just right of the top
// each its own colour, once round the wheel (operator 12-21); boot.js holds the same list for a page without the scene
const TOOLS = [
  ['Web Search','#3d9bff','search','radar'],['Browser','#5b6cff','globe','radar'],['Dark Web','#9a5cff','onion','radar'],
  ['Knowledge Base','#d64dff','book','nodes'],['Memory','#ff4fd2','graph','nodes'],['Vision','#ff4f93','eye','pixels'],
  ['Image Generation','#ff4a36','image','pixels'],['Files','#ff9430','file','text'],['Projects','#ffd52e','folder','text'],
  ['Tasks','#a6f03a','clock','text'],['System','#3cea74','terminal','circuit'],['Code Sandbox','#2cebe8','code','circuit']];

const N_CUBES = TOOLS.length;
// what the cloud gathers into: the icon on the cube, one for each (operator 12-21)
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
const U = { uT:{value:0}, uBusy:{value:0}, uThink:{value:0}, uA:{value:new THREE.Color(INK)}, uB:{value:new THREE.Color('#c0052c')}, uFade:{value:1}, uDim:{value:1}, uWide:{value:0}, uHum:{value:0}, uHist:{value:null}, uVol:{value:0}, uOut:{value:0}, uPx:{value:1},
  uAnchor:{value:Array.from({length:N_CUBES},()=>new THREE.Vector3(0,0,1))}, uPull:{value:new Array(N_CUBES).fill(0)}, uHue:{value:Array.from({length:N_CUBES},()=>new THREE.Color())} };
let seed = 7; const rnd = () => { seed = (seed*1664525+1013904223)>>>0; return seed/4294967296; };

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

// ---------- cubes ----------
// Two arcs, six boxes each, one on either side of the page. A box never leaves its place: the chat column is cut to fit between the arcs.
let HALF=.3; const SPREAD=.93;
const geo=(()=>{ const r=.15,g=new THREE.BoxGeometry(2,2,2,14,14,14),p=g.attributes.position,n=g.attributes.normal,v=new THREE.Vector3(),i=new THREE.Vector3();
  for(let k=0;k<p.count;k++){ v.fromBufferAttribute(p,k);
    // pull the grid toward the edges, so the rounding has vertices to work with
    for(const a of ['x','y','z']) v[a]=Math.sign(v[a])*Math.pow(Math.abs(v[a]),.45);
    i.copy(v).clampScalar(-1+r,1-r); v.sub(i).normalize(); n.setXYZ(k,v.x,v.y,v.z); v.multiplyScalar(r).add(i); p.setXYZ(k,v.x,v.y,v.z); }
  return g; })();
const tex=(size,draw)=>{ const c=document.createElement('canvas'); c.width=c.height=size; const x=c.getContext('2d'); x.fillStyle='#000'; x.fillRect(0,0,size,size); x.strokeStyle=x.fillStyle='#fff'; x.lineCap=x.lineJoin='round'; draw(x,size);
  const t=new THREE.CanvasTexture(c); t.anisotropy=8; t.generateMipmaps=true; t.minFilter=THREE.LinearMipmapLinearFilter; return t; };
const iconTex=n=>tex(256,x=>{ x.scale(256/28,256/28); x.translate(2,2); x.lineWidth=1.7; x.stroke(new Path2D(ICON[n])); });
const PAT={
  radar:(x,s)=>{ x.lineWidth=5; for(let i=1;i<6;i++){ x.globalAlpha=1-i*.14; x.beginPath(); x.arc(s*.5,s*.5,i*s*.085,0,7); x.stroke(); } x.globalAlpha=.5; x.lineWidth=3; x.beginPath(); x.moveTo(s*.5,s*.05);x.lineTo(s*.5,s*.95);x.moveTo(s*.05,s*.5);x.lineTo(s*.95,s*.5);x.stroke(); x.globalAlpha=1; x.beginPath(); x.arc(s*.5,s*.5,12,0,7); x.fill(); },
  circuit:(x,s)=>{ x.lineWidth=5; const g=s/16; for(let k=0;k<26;k++){ let a=1+Math.floor(rnd()*14),b=1+Math.floor(rnd()*14); x.globalAlpha=.45+rnd()*.55; x.beginPath(); x.arc(a*g,b*g,7,0,7); x.fill(); x.beginPath(); x.moveTo(a*g,b*g); for(let q=0;q<3;q++){ const m=Math.floor(rnd()*5)-2; if(q%2) a=Math.min(15,Math.max(1,a+m)); else b=Math.min(15,Math.max(1,b+m)); x.lineTo(a*g,b*g); } x.stroke(); } x.globalAlpha=1; x.strokeRect(s*.36,s*.36,s*.28,s*.28); },
  text:(x,s)=>{ x.lineWidth=15; for(let k=0;k<8;k++){ x.globalAlpha=.4+rnd()*.6; let a=s*.16; const y=s*(.16+k*.097), end=s*(k%4==3?.5:.84); while(a<end-20){ const w=Math.min(end-a,s*(.08+rnd()*.25)); x.beginPath();x.moveTo(a,y);x.lineTo(a+w,y);x.stroke(); a+=w+30; } } },
  nodes:(x,s)=>{ const p=Array.from({length:9},(_,i)=>[s*(.2+.3*(i%3)+(rnd()-.5)*.17),s*(.2+.3*Math.floor(i/3)+(rnd()-.5)*.17)]); x.lineWidth=5; x.globalAlpha=.6; for(const [a,b] of [[0,1],[1,4],[4,3],[4,5],[5,2],[4,7],[7,8],[3,6],[7,6]]){ x.beginPath();x.moveTo(...p[a]);x.lineTo(...p[b]);x.stroke(); } x.globalAlpha=1; p.forEach((q,i)=>{ x.beginPath(); x.arc(...q,i==4?26:15,0,7); x.fill(); }); },
  pixels:(x,s)=>{ const n=9,g=s*.8/n; for(let i=0;i<n;i++)for(let j=0;j<n;j++){ x.globalAlpha=Math.pow(rnd(),1.6); x.fillRect(s*.1+i*g+3,s*.1+j*g+3,g-6,g-6); } } };
const pats=Object.fromEntries(Object.entries(PAT).map(([k,f])=>[k,tex(512,f)]));
const CUBE_V=`varying vec3 vL; varying vec3 vN; varying vec3 vLC; varying vec3 vWN; varying vec3 vW;
  void main(){ vL=position; vN=normal; vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; vWN=normalize(mat3(modelMatrix)*normal);
    vLC=(inverse(modelMatrix)*vec4(cameraPosition,1.)).xyz; gl_Position=projectionMatrix*viewMatrix*w; }`;
const CUBE_F=`varying vec3 vL; varying vec3 vN; varying vec3 vLC; varying vec3 vWN; varying vec3 vW;
  uniform sampler2D tI,tP; uniform vec3 uC; uniform float uOn,uPh,uBack,uHover,uDim;
  void main(){ vec3 a=abs(vL); float hi=max(a.x,max(a.y,a.z)),lo=min(a.x,min(a.y,a.z)),mid=a.x+a.y+a.z-hi-lo;
    float line=smoothstep(.86,.93,mid), soft=smoothstep(.45,1.,mid);
    vec3 rd=normalize(vL-vLC); float q=length(cross(-vLC,rd)); float glow=exp(-q*q*1.9);       // how close the ray passes to the middle
    vec2 ip=vec2(vL.x+vL.z,(vL.x-vL.z)*.57735)*.70711/.60; float icT=texture2D(tI,ip*.5+.5).r; vec3 an=abs(vN); vec2 uv; float icon=0.,pat=0.; float top=0.;
    if(an.y>an.x&&an.y>an.z){ top=1.; vec2 p=vec2(vL.x+vL.z,vL.x-vL.z)*.70711; p.y*=.57735; p/=.60; icon=icT*step(max(abs(p.x),abs(p.y)),1.); }
    else { uv=(an.x>an.z?vec2(vL.z,vL.y):vec2(vL.x,vL.y))*.5+.5; pat=texture2D(tP,uv).r*smoothstep(1.,.86,mid); }
    vec3 V=normalize(cameraPosition-vW); float fr=pow(1.-abs(dot(normalize(vWN),V)),3.);
    float sweep=.55+.45*sin(uPh*2.2+vL.y*2.6+vL.x*1.3);
    float side=an.x>an.z?.75:1.; float sheen=smoothstep(.55,.0,abs(vL.y*.8+vL.x*.5-vL.z*.35-.55))*(1.-top);
    vec3 grey=vec3(.060,.082,.112); vec3 idle=grey*(top>.5?1.15+.25*vL.x:.42*side-.22*vL.y)+vec3(.05,.07,.095)*sheen*.5+vec3(.16,.21,.27)*line*.62+vec3(.05,.06,.08)*soft*.5+vec3(.1,.13,.16)*fr*.6;
    idle+=vec3(.50,.58,.66)*icon*.75+vec3(.07,.09,.115)*pat*.28; idle*=1.+.45*uHover;
    vec3 lit=uC*(.10+.13*top+.06*side)+uC*glow*.62+uC*soft*.22+mix(uC,vec3(1.),.35)*line*1.05+uC*sheen*.16;
    lit+=mix(uC,vec3(1.),.45)*(icon*1.25+pat*.62*sweep);
    vec3 c=mix(idle,lit,uOn); float al=mix(top>.5?.78:.66,.74,uOn);
    if(uBack>.5){ c=mix(grey*.55+vec3(.06,.08,.1)*line,uC*(.10+.55*line+.25*glow),uOn); al=.85; }
    gl_FragColor=vec4(c*mix(uDim*uDim,uDim,min(1.,uOn*2.)),al); }`;
const iso=new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0),.6155).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,1,0),Math.PI/4));
const labels=document.getElementById('labels'); const cubes=[];
TOOLS.forEach(([name,hue,icon,pat],i)=>{ const right=i<6, row=right?i:11-i, up=1-row/2.5, lean=Math.asin(up*SPREAD), pos=new THREE.Vector3();
  const u={tI:{value:iconTex(icon)},tP:{value:pats[pat]},uC:{value:new THREE.Color()},uOn:{value:0},uPh:{value:i},uHover:{value:0},uDim:U.uDim};
  const g=new THREE.Group(); g.position.copy(pos);
  for(const back of [1,0]){ const m=new THREE.Mesh(geo,new THREE.ShaderMaterial({uniforms:{...u,uBack:{value:back}},vertexShader:CUBE_V,fragmentShader:CUBE_F,transparent:true,depthWrite:false,side:back?THREE.BackSide:THREE.FrontSide})); m.renderOrder=5-back; g.add(m); if(!back) m.userData.i=i, g.userData.hit=m; }
  world.add(g);
  // soft halo behind a lit cube
  const halo=new THREE.Mesh(new THREE.PlaneGeometry(1,1),new THREE.ShaderMaterial({...additive,uniforms:u,vertexShader:'varying vec2 v; void main(){ v=uv*2.-1.; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }',fragmentShader:'varying vec2 v; uniform vec3 uC; uniform float uOn,uDim; void main(){ float r=dot(v,v); gl_FragColor=vec4(uC*uOn*uDim*.20*max(0.,exp(-r*3.8)-.022),1.); }'}));
  halo.scale.setScalar(3.6); halo.position.copy(pos).setZ(-.6); halo.renderOrder=1; world.add(halo);
  const anchor=new THREE.Vector3((right?1:-1)*Math.cos(lean)*.80,Math.sin(lean)*.80,.66).normalize(); U.uAnchor.value[i].copy(anchor);
  const b={...U,uFrom:{value:new THREE.Vector3()},uDir:{value:anchor},uC:u.uC,uPow:{value:0},uGrow:{value:0},uRun:{value:rnd()*9}};
  const el=document.createElement('div'); el.className='l'; const t=document.createElement('b'); t.textContent=name; const s=document.createElement('span'); el.append(t,s); labels.append(el); el.tabIndex=0; el.setAttribute('role','button'); el.setAttribute('aria-label',`${name}: what it did`); el.addEventListener('keydown',e=>{ if(e.key!=='Enter'&&e.key!==' ') return; e.preventDefault(); ui?.clickCube(i); }); 
  cubes.push({name,i,right,t:up,pos,anchor,g,u,b,link:0,el,s,halo,color:new THREE.Color(hue),on:0,target:0,fail:0,dir:1,flow:1,until:0,shake:0,hover:0});
});

const calm=matchMedia('(prefers-reduced-motion: reduce)').matches?.35:1;
const cloud=createCloud(world,U,cubes,calm);

// ---------- post ----------
const target=new THREE.WebGLRenderTarget(4,4,{type:THREE.HalfFloatType,samples:4});
const composer=new EffectComposer(renderer,target); composer.addPass(new RenderPass(scene,camera));
const bloom=new UnrealBloomPass(new THREE.Vector2(4,4),.30,.45,.50); composer.addPass(bloom);
composer.addPass(new ShaderPass(new THREE.ShaderMaterial({uniforms:{tDiffuse:{value:null}},vertexShader:'varying vec2 v; void main(){ v=uv; gl_Position=vec4(position.xy,0.,1.); }',
  fragmentShader:`varying vec2 v; uniform sampler2D tDiffuse; void main(){ vec3 c=texture2D(tDiffuse,v).rgb; vec2 p=v*2.-1.; c*=1.-.20*dot(p,p)*.5;
    float m=max(c.r,max(c.g,c.b)); float k=m>.6?(.6+.4*(1.-exp(-(m-.6)/.4)))/m:1.; c*=k; c=mix(c,vec3(max(c.r,max(c.g,c.b))),smoothstep(1.,3.,m)*.6);   // roll off, keep the hue
    c=mix(c*12.92,1.055*pow(max(c,0.),vec3(1./2.4))-.055,step(.0031308,c));
    c+=(fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5)/255.; gl_FragColor=vec4(c,1.); }`})));
const SIDEWAYS=matchMedia('(min-width:480px) and (max-width:1000px) and (max-height:479px) and (hover:none)'), HELD=matchMedia('(max-width:479px),(max-width:759px) and (min-height:480px),'+SIDEWAYS.media);      // a phone, upright or on its side: the same words as in index.html. Safari keeps the notch out of the width of a phone on its side: 667 to 760 are left
 let reading=false, read=0; let W=1,H=1,CY=0,unit=1,cap=2; function resize(){ W=HELD.matches&&document.getElementById('labels').clientWidth||innerWidth; H=HELD.matches&&document.getElementById('labels').clientHeight||innerHeight; const pr=Math.min(devicePixelRatio,cap); renderer.setPixelRatio(pr); renderer.setSize(W,H); composer.setPixelRatio(pr); composer.setSize(W,H); measure(); layout(); }
const unitS=()=>Math.max(8,Math.min((H-132)/6.5,W/11.2));      // the cloud has the middle to itself: larger than inside the ring
// ---------- where the boxes stand, in pixels: half an ellipse on each side, bowed outward ----------
let far=.64;      // how far the cloud steps back behind the text
// the arcs keep to the cloud, not to the edges of the window; the boxes grow with the window, and the gap between two of them does not
function arcs(u,cy){ const fit=(H-224)/5, px=Math.max(H<440&&W<=1000?Math.max(6.5,Math.min(9,fit/3.1)):15,Math.min(48,fit*.215)), gap=Math.min(fit,px*3.28+52), top=4+H/2-gap*2.5, end=top+gap*5, pad=Math.max(px*1.42+14,Math.min(88,W*.064)), clear=Math.max(px*1.42+12,Math.min(86,W*.06)), lean=W<1000?.1:.22, mid=Math.min(W/2-pad,Math.max(Math.min(u*4.8,816),(280+clear)/(1-lean))), bow=Math.min(210,mid*lean), tip=mid-bow, flat=Math.sqrt(1-SPREAD*SPREAD);
  HALF=px/u; const X=t=>tip+(Math.sqrt(1-t*t*SPREAD*SPREAD)-flat)/(1-flat)*bow, Y=t=>(top+end)/2-t*(end-top)/2;
  for(const c of cubes) c.pos.set((c.right?1:-1)*X(c.t)/u,(cy-Y(c.t))/u,0);
  const chat=W<760?W-24:Math.min(960,2*(tip-clear));      /* a phone has no room beside the chat */ document.documentElement.style.setProperty('--chat',Math.round(chat)+'px');
}
// ---------- a phone, upright or sideways: no room beside the chat ----------
// Only the cloud (operator 12-26: the boxes "are too much clutter"), in both views. Beside a reply it stays where it is and steps back behind the text, as on a desktop.
let PHONE=false, VT=0, EY=0, kb=0, low=0, foot=0; const chatEl=document.getElementById('chat'), composerEl=document.getElementById('composer'), captionEl=document.getElementById('caption'), noteEl=document.getElementById('note'), above=['queue','edit','chips'].map(i=>document.getElementById(i));      // what may stand between the line and the message box
const TOP=52;
function phone(){ const top=SIDEWAYS.matches?4:TOP, area=Math.max(60,foot-top-10), u=Math.max(14,Math.min(W/5.1,area/4.7)), cy=top+area/2;      // on its side the buttons above stand beside the cloud. foot: where the line above the message box begins
  // no boxes: a tool shows as its shape and its colour, which enters from the side its box has on a desktop
  for(const c of cubes){ const k=c.right?c.i:11-c.i; c.anchor.set(c.right?.8:-.8,(2.5-k)*.26,.6).normalize(); U.uAnchor.value[c.i].copy(c.anchor); }
  view(u,cy); }
// The keyboard of an iPhone does not resize the page: it covers it, slides it up (offsetTop), and makes innerHeight smaller meanwhile. What
// is fixed to all four sides (#labels) keeps the page's true height; the visual viewport is the part one can see. All of it is laid out in that part.
const frame=document.getElementById('labels');
function measure(){ PHONE=HELD.matches; const side=SIDEWAYS.matches; document.body.classList.toggle('phone',PHONE); if(!PHONE){ EY=kb=0; document.body.classList.remove('typing'); return; } const v=window.visualViewport, L=frame.clientHeight||innerHeight, seen=v&&v.scale<1.05?v.height:L; VT=v&&v.scale<1.05?Math.max(0,Math.min(L-seen,v.offsetTop)):0; const lost=Math.max(0,L-seen-VT); kb=L-seen>(side?90:120)||L<(side?200:430)?1:0; const top=side&&kb?4:TOP;      // on its side the keyboard leaves a strip: the buttons above give up their place (index.html)
  const st=document.documentElement.style, put=(k,x)=>st.setProperty(k,Math.round(x)+'px'); put('--seen',seen); put('--kb',lost); put('--vtop',VT); put('--chat',W-24); put('--ctop',VT+top); document.body.classList.toggle('typing',!!kb);
  // Safari counts positions from what is seen, Chromium from the page: only distances are the same in both. The chat ends where the seen part ends.
  const end=chatEl.getBoundingClientRect().bottom, up=e=>end-e.getBoundingClientRect().top, first=above.find(e=>e.offsetHeight)||composerEl; EY=end-seen; const note=noteEl.offsetHeight?up(noteEl)-up(first):0; if(!reading) captionH=up(captionEl)-up(first)-note; foot=seen-up(first)-captionH; put('--foot',lost+up(first)+note); put('--room',seen-up(first)-note-top-14); }      // a note comes and goes: a card stays clear of it, the scene does not jump for it
let captionH=40;
const again=()=>{ const was=PHONE; measure(); if(PHONE||was){ moved=performance.now(); layout(); } }; window.visualViewport?.addEventListener('resize',again); window.visualViewport?.addEventListener('scroll',again); { const o=new ResizeObserver(again); for(const e of [composerEl,captionEl,noteEl,...above]) o.observe(e); }
function layout(){ if(PHONE) return phone(); for(const c of cubes){ const l=Math.asin(c.t*SPREAD); c.anchor.set((c.right?1:-1)*Math.cos(l)*.80,Math.sin(l)*.80,.66).normalize(); U.uAnchor.value[c.i].copy(c.anchor); } arcs(unitS(),(H-132)/2+6); view(unitS(),(H-132)/2+6); }
function view(u,cy){ const z=H/u/(2*Math.tan(FOV*Math.PI/360));
  camera.aspect=W/H; camera.setViewOffset(W,H,0,H/2-cy,W,H); camera.position.set(0,0,z); camera.updateProjectionMatrix(); camera.updateMatrixWorld(); U.uPx.value=u*renderer.getPixelRatio(); U.bg.uAsp.value=camera.aspect; U.bg.uCy.value=1-2*cy/H; CY=cy; unit=u; }
const fit=()=>{ resize(); ui?.relayout(); }; addEventListener('resize',fit); let ui=null; resize();
new ResizeObserver(()=>{ if(HELD.matches&&(frame.clientWidth!==W||frame.clientHeight!==H)) fit(); }).observe(frame);      // a phone being turned may tell of it before the page has its new size

// ---------- state ----------
let thinking=0, clock=0, voice=0;
function start(i,text){ const c=cubes[i]; c.el.classList.remove('bad'); cloud.form(FORM[c.name],()=>!!c.target); if(!c.target){ if(c.link<.15) c.b.uGrow.value=0; cloud.attach(c); c.landed=false; } c.b.uBack.value=-1; c.target=1; c.fail=0; c.dir=1; c.s.textContent=text; c.el.classList.add('on'); c.el.style.setProperty('--c','#'+c.color.getHexString()); }
function stop(i,text,bad){ const c=cubes[i]; if(text) c.s.textContent=text; if(!bad){ c.b.uBack.value=0; c.home_=false; } if(bad){ cloud.touch(U.uAnchor.value[i],1.); c.fail=1; c.shake=1; c.el.style.setProperty('--c','#ff4150'); c.el.classList.add('bad'); } c.until=clock+(bad?4.5:2.6); }
// the agent's own thinking and its account of the work have no shape of their own: they are the cloud's. The pointer resting on the
// cloud, in the stage view, is reported as this number, one past the last cube (operator 12-19: "remove the ball altogether, hovering
// over the network shows thinking / progress").
const MIND=TOOLS.length, onCloud=(x,y)=>!reading&&Math.hypot(x-W/2,y-CY)<1.7*unit;
const id=n=>n==='Mind'?MIND:TOOLS.findIndex(t=>t[0]===n);
const ptr=new THREE.Vector2(0,0), ptrE=new THREE.Vector2(0,0), ray=new THREE.Raycaster(); let over=-1;
const pick=()=>{ if(PHONE||low>.5) return -1; ray.setFromCamera(ptr,camera); const h=ray.intersectObjects(cubes.map(c=>c.g.userData.hit),false)[0]; return h?h.object.userData.i:-1; };
addEventListener('pointermove',e=>{ if(e.pointerType==='touch') return;      /* a finger does not hover */ ptr.set(e.clientX/W*2-1,1-(e.clientY-EY)/H*2); over=e.target.closest?.('#sessions,#alerts,#chat,.tile,dialog')?-1:pick(); if(over<0&&!e.target.closest?.('#sessions,#alerts,#chat,.tile,dialog')&&onCloud(e.clientX,e.clientY-EY)) over=MIND; document.body.style.cursor=over>=0||(!e.target.closest?.('#sessions,#alerts,#chat,.tile,dialog')&&Math.hypot(e.clientX-W/2,e.clientY-CY)<1.7*unit)?'pointer':''; ui?.hover(over); });
document.addEventListener('pointerleave',()=>{ over=-1; ui?.hover(-1); });
// A click on the cloud shows the conversation. The way back is the same gesture where the cloud now lies under the text (operator 12-19:
// "clicking on the cloud is going to the reply but the opposite doesn't happen"): beside a reply, a plain click on EMPTY space, the gaps of
// the conversation and the page around it, shows the stage again. Text, links, buttons, charts and code keep their clicks, and a click that
// ends or drops a text selection is not one.
let down=null; const picked=()=>String(getSelection?.()||'')!=='';
addEventListener('pointerdown',e=>{ down={x:e.clientX,y:e.clientY,sel:picked()}; },true);
const emptyOfLog=t=>t.id==='log'||!!t.classList?.contains('msg');      // the conversation's own gaps: its scroller and a message's row, never what is written in it
addEventListener('click',e=>{ const t=e.target, plain=plainClick(down,e.clientX,e.clientY,picked());
  if(reading&&plain&&!(PHONE&&kb)&&emptyOfLog(t)){ ui.toggle(); return; }
  if(e.composedPath().some(n=>n.matches?.('#sessions,#alerts,#chat,.tile,dialog,.l,button,a,input,textarea,select,summary,[role=button]'))) return;      /* the path as it was at the click: a button that draws itself anew has already dropped the icon that was hit */ ptr.set(e.clientX/W*2-1,1-(e.clientY-EY)/H*2); const i=pick();
  if(i<0){ if(plain) ui.toggle(); return; } ui.clickCube(i); });

const ease=(a,b,rate,dt)=>a+(b-a)*(1-Math.exp(-rate*dt)), tmp=new THREE.Vector3(), q=new THREE.Quaternion(), eu=new THREE.Euler(), look=new THREE.Vector3(), FWD=new THREE.Vector3(0,0,1);
function step(dt){ clock+=dt; 
  ui.step(dt); const talk=voiceWho?1:0; if(voiceWho) U.uOut.value=voiceWho==='agent'?1:0; U.uVol.value=ease(U.uVol.value,talk,talk?6:3.5,dt); U.waveMesh.visible=U.uVol.value>.01;
  histT+=dt; while(histT>1/60){ histT-=1/60; HIST.copyWithin(1,0); HIST[0]+=(voiceLevel-HIST[0])*.45; } U.uHist.value.needsUpdate=true;
  voice=ease(voice,voiceLevel,voiceLevel>voice?16:8,dt); U.uHum.value+=dt*(6+5*voice)*calm;
  const any=cubes.some(c=>c.target); U.uBusy.value=ease(U.uBusy.value,Math.max(thinking,any?.8:0),1.3,dt); const B=U.uBusy.value; U.uThink.value=ease(U.uThink.value,thinking?(any?.4:1):0,thinking&&!any?1.1:1.6,dt); const K=U.uThink.value;
  U.uT.value+=dt*(1+.5*B+.6*K)*calm; cloud.step(dt,{busy:B,think:K,voice,hist:HIST,out:U.uOut.value>.5,vol:U.uVol.value,speaks:aloud,mouth:voiceWho==='agent'?voice:voiceWho?0:lips,bright});
  ptrE.x=ease(ptrE.x,ptr.x,2.5,dt); ptrE.y=ease(ptrE.y,ptr.y,2.5,dt); world.rotation.set(-ptrE.y*.03*(1-.8*read),ptrE.x*.04*(1-.8*read),0); world.updateMatrixWorld();
  { const to=reading?1:0, v=dt/(calm<1?.05:1.05); read=read<to?Math.min(to,read+v):Math.max(to,read-v); const s=read*read*(3-2*read); far=ease(far,B>.05?.50:.64,1.6,dt); low=ease(low,H<200?1:0,9,dt); U.uFade.value=1-far*s; U.uDim.value=PHONE||W<760?1-s*.55:1; U.uWide.value=PHONE?1:0; }      // behind the text: dimmer at rest than at work
  for(const c of cubes){ 
    if(c.until&&clock>=c.until){ c.until=0; c.target=0; c.el.classList.remove('on'); }
    c.link=ease(c.link,c.target,c.target?7:2.6,dt); c.on=ease(c.on,c.target&&c.b.uGrow.value>.8?1:!PHONE&&ui.marked(c.i)?.34:0,c.target?7:2.6,dt); c.hover=ease(c.hover,over===c.i?1:0,8,dt); c.shake*=Math.exp(-3*dt);
    c.u.uC.value.copy(c.color).lerp(FAIL,c.failE=ease(c.failE||0,c.fail&&(c.target||c.on>.05)?1:0,9,dt)); c.u.uOn.value=c.on; c.u.uHover.value=c.hover; c.u.uPh.value+=dt*(.3+c.on); if(c.on<.02&&!c.target) c.fail=0;
    const w=clock*calm, fl=0; tmp.copy(c.pos); tmp.x+=Math.sin(w*37)*.05*c.shake; tmp.multiplyScalar(1-.035*c.on); tmp.z+=.5*c.on; c.g.position.copy(tmp); c.halo.position.set(tmp.x,tmp.y,-.6);
    const small=PHONE?0:1-low; c.g.visible=c.halo.visible=small>.02; c.g.scale.setScalar(Math.max(1e-4,HALF*small*(1+.22*c.on+.05*c.hover))); eu.set(0,Math.sin(w*.9+c.i)*.10*c.on,0); look.subVectors(camera.position,tmp).normalize(); c.g.quaternion.setFromUnitVectors(FWD,look).multiply(q.setFromEuler(eu)).multiply(iso);
    const b=c.b; b.uFrom.value.copy(tmp).multiplyScalar(.95); b.uFrom.value.z+=.55;
    c.flow=ease(c.flow,c.until&&!c.fail?2.2:1,4,dt); b.uRun.value+=dt*c.flow*calm; b.uGrow.value=ease(b.uGrow.value,c.target?1.15:b.uGrow.value,2.6,dt); if(b.uBack.value>=0){ b.uBack.value+=dt/.62; if(b.uBack.value>=1&&!c.home_){ c.home_=true; cloud.arrive(c,1); cloud.touch(c.anchor,.5*calm); } if(b.uBack.value>1.35) b.uBack.value=-1; } if(c.link<.01&&!c.target) b.uGrow.value=0;
    const cut=c.fail?Math.max(0,c.shake*1.6-.5)*(.6+.4*Math.sin(clock*55)):1; b.uPow.value=c.link*cut*(1-.42*read)*small; const land=Math.min(1,b.uGrow.value*1.4)*c.link*(c.fail&&!PHONE?Math.min(1,cut+.25):1);      // on a phone the red of a failure is all there is to see of it
    U.uPull.value[c.i]=ease(U.uPull.value[c.i],land,6,dt); if(U.uPull.value[c.i]<.002)U.uPull.value[c.i]=0; U.uHue.value[c.i].copy(c.u.uC.value); if(c.target&&!c.landed&&b.uGrow.value>.75){ c.landed=true; cloud.touch(c.anchor,-.45*calm); } const v=b.uPow.value>.004; c.beam.forEach(o=>o.visible=v);
    // label sits on the outer side of its cube
    tmp.copy(c.g.position).applyMatrix4(world.matrixWorld).project(camera); const x=(tmp.x*.5+.5)*W,y=(.5-tmp.y*.5)*H,px=U.uPx.value/renderer.getPixelRatio(), r=c.g.scale.x*px;
    // the name stands under its box, in every view
    const half=c.el.offsetWidth/2, X=Math.max(half+8,Math.min(W-half-8,x)), Y=y+HALF*px*1.64+7;
    c.box={x:x-r*1.42,y:y-r*1.64,w:r*2.84,h:r*3.28}; c.el.style.transform=`translate(${X.toFixed(1)}px,${Y.toFixed(1)}px) translate(-50%,0)`; }
}
// ---------- chat, tiles and voice ----------
let voiceWho=null, voiceLevel=0, bright=.5, aloud=false, lips=0, histT=0;
const noLabel=document.createElement('div');      // the Mind has no name on the stage: what a card does to its cube's label lands here
const coreBox=()=>{ const r=2.0*U.uPx.value/renderer.getPixelRatio(); return {x:W/2-r,y:CY-r,w:r*2,h:r*2}; };
ui=initUI({ calm:calm<1, id, name:i=>i===MIND?'Mind':TOOLS[i][0], color:n=>n==='Mind'?INK:TOOLS[id(n)][1], ink:()=>INK, W:()=>W, H:()=>H, cube:i=>i===MIND?coreBox():cubes[i].box, label:i=>i===MIND?noLabel:cubes[i].el,
  facing:cloud.facing, reading:()=>reading, read:v=>{ reading=v; document.body.classList.toggle('reading',v); if(PHONE){ measure(); layout(); } }, core:coreBox, said:()=>cloud.speak(calm), start:(i,text)=>{ cubes[i].until=0; start(i,text||''); }, stop:(i,bad,text)=>stop(i,text||'',bad), text:(i,t)=>{ cubes[i].s.textContent=t; }, think:v=>thinking=v, voice:(w,l,b,a,m=0)=>{ voiceWho=w; voiceLevel=l; bright=b??bright; aloud=a; lips=m; } });
step(1/60); ui.boot();
let last=0, slow=0, moved=performance.now(); window.__fps=0;
for(const t of ['pointermove','pointerdown','keydown','wheel']) addEventListener(t,()=>{ moved=performance.now(); },{passive:true,capture:true});
// Nothing happening: the scene is drawn 30 times a second, and 10 when the window is not the one in use. It shares
// the graphics card with whatever else runs on this computer (on the agent's own host, the model). `?fps=full` turns this off.
const moving=()=>thinking>0||!!voiceWho||U.uVol.value>.01||cloud.shaped()||(read>0&&read<1)||performance.now()-moved<3000||cubes.some(c=>c.target||c.on>.03||c.until)||ui.lively();
const FULL=Q.get('fps')==='full';
if(Q.has('at')){ const T=+Q.get('at'); for(let t=0;t<T;t+=1/60) step(1/60); composer.render(); window.__ready=true; }
else requestAnimationFrame(function loop(n){ const idle=!FULL&&!moving(), gap=idle?(document.hasFocus()?1000/30:1000/10):0; if(n-last<gap-2){ requestAnimationFrame(loop); return; } const dt=Math.min(idle?.1:.05,(n-last)/1000||.016); window.__fps+=(1000/Math.max(1,n-last)-window.__fps)*.05; if(document.hidden||idle||n-last>400) slow=0; else slow=Math.max(0,slow+(n-last>24?1:-1)); if(slow>90&&cap>.8){ slow=0; cap=Math.min(cap,devicePixelRatio)*.75; resize(); } last=n; step(dt); composer.render(); window.__ready=true; requestAnimationFrame(loop); });
