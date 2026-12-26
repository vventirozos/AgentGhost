// The neural cloud: nodes on springs, threads between neighbours, signals that travel from node to node.
// It gathers into the icon of a tool when that tool starts, and into a face while Ghost speaks, then falls apart into the cloud again.
import * as THREE from 'three';
export const N = 1500;
const ROW = N, SHAPES = ['globe','code','page','book','clock','eye','frame','search','onion','graph','folder','terminal','face'], MAX_PULSE = 900, LINKS = 9;
// The face: where each node stands in it, from Google's GNM Head model (Apache 2.0, see face.bin.LICENSE.txt). 17 numbers for a node: its
// place, how it moves as the mouth opens, rounds and widens and as the lids close, how much of a feature it is, whether it is of an iris.
// Without the file the cloud works as before and shows no face; the page waits 1.5 s for it at most (index.html asks for it early).
const FACE = SHAPES.indexOf('face'), COLS = 17, param = k => globalThis.location ? new URLSearchParams(location.search).get(k) : null;
const DATA = await Promise.race([fetch(new URL('./face.bin?v=1', import.meta.url)).then(r=>r.ok?r.arrayBuffer():null).then(b=>b?.byteLength===N*COLS*2?new Int16Array(b):null).catch(()=>null), new Promise(r=>setTimeout(r,1500,null))]);
const col = (at,n,k=8000) => Float32Array.from({length:N*n},(_,i)=>DATA?DATA[Math.floor(i/n)*COLS+at+i%n]/k:0);
const OPEN = col(3,3), ROUND = col(6,3), WIDE = col(9,3), FEAT = col(12,1,32000), LID = col(13,3), IRIS = col(16,1,1);
// another cloud at every load (operator 12-26); `?seed=NUMBER` brings one back
let seed = Number(param('seed'))>>>0||1+Math.floor(Math.random()*4e9); const rnd = () => { seed = (seed*1664525+1013904223)>>>0; return seed/4294967296; };
const gauss = () => (rnd()+rnd()+rnd()+rnd()-2)/1.15;

// ---------- where the nodes rest ----------
// uneven lobes with folds between them, denser along the folds: nothing round about the outline
// a lobe is its place and its size: two large ones side by side, one on each flank, one below the middle, and a small one that sticks out anywhere
const LOBES = (()=>{ const j=(m,d)=>m+(rnd()*2-1)*d, f=rnd()<.5?-1:1, u=rnd()<.5?-1:1, a=rnd()*6.2832;
  const L=[[-.62,.36,.10,1.08,.84,.92],[.64,.44,-.12,.98,.76,.86],[1.0,-.24,.16,.80,.60,.70],[-1.08,-.22,-.10,.76,.58,.66],[-.05,-.50,.25,.86,.54,.72]].map(([x,y,z,p,q,r])=>[f*j(x,.26),u*j(y,.26),j(z,.22),j(p,.20),j(q,.18),j(r,.16)]);
  return [...L,[Math.cos(a)*1.25,Math.sin(a),j(0,.2),j(.42,.12),j(.46,.12),.36]]; })(), FOLDS=[rnd(),rnd(),rnd()].map(x=>x*6.2832);
const fold = (x,y,z) => { const a=Math.sin(x*3.1+1.3*Math.sin(y*2.3+z)+FOLDS[0])+Math.sin(y*3.7+1.5*Math.sin(z*2.1+x*1.4)+FOLDS[1])+Math.sin(z*3.3+1.2*Math.sin(x*2.7)+FOLDS[2]); return Math.exp(-a*a*1.5); };
function restCloud(){ const P=new Float32Array(N*3); let n=0, gap=.135, miss=0;
  while(n<N){ const L=LOBES[Math.floor(rnd()*LOBES.length)]; const u=rnd()*2-1,a=rnd()*6.2832,s=Math.sqrt(1-u*u), r=Math.pow(rnd(),.42);
    const x=L[0]+L[3]*r*s*Math.cos(a), y=L[1]+L[4]*r*u, z=L[2]+L[5]*r*s*Math.sin(a);
    if(rnd()>.03+.97*Math.pow(fold(x,y,z),1.8)) continue;
    let ok=true; for(let i=0;i<n&&ok;i++){ const dx=P[i*3]-x,dy=P[i*3+1]-y,dz=P[i*3+2]-z; if(dx*dx+dy*dy+dz*dz<gap*gap) ok=false; }
    if(!ok){ if(++miss>400){ miss=0; gap*=.94; } continue; }
    P[n*3]=x; P[n*3+1]=y; P[n*3+2]=z; n++; }
  for(let i=0;i<N;i++){ P[i*3]*=1.20; P[i*3+1]*=1.30; P[i*3+2]*=1.12; }
  return P; }

// ---------- the shapes ----------
// strokes: [weight-free polylines]; points are spread evenly along them, with a little thickness
const arc=(cx,cy,rx,ry,a,b,m=40)=>Array.from({length:m+1},(_,i)=>{ const t=a+(b-a)*i/m; return [cx+Math.cos(t)*rx,cy+Math.sin(t)*ry,0]; });
// the same drawing as the icon on the cube: its 24-unit square, y down
const icon=(k,lines)=>lines.map(l=>l.map(([x,y])=>[(x-12)*k,(12-y)*k,0]));
const bez=(a,b,c,d,m=24)=>Array.from({length:m+1},(_,i)=>{ const t=i/m,u=1-t; return [0,1].map(q=>u*u*u*a[q]+3*u*u*t*b[q]+3*u*t*t*c[q]+t*t*t*d[q]); });
const drop=(top,c1,c2,y,rx,ry)=>[1,-1].map(s=>bez([12,top],[12,c1],[12+s*(rx-c2[0]),c2[1]],[12+s*rx,y])).concat([arc(12,y,rx,ry,0,3.1416)]);
const DRAW = {
  search:()=>icon(.19,[arc(11,11,8,8,0,6.2832,60),[[16.7,16.7],[21.6,21.6]]]),
  onion:()=>icon(.185,[...drop(2,6,[0,8],14.5,9,7.5),...drop(8,10,[0,11.5],15,5,4),[[12,13],[12,16]]]),
  graph:()=>icon(.2,[arc(12,12,3,3,0,6.2832,30),...[[4,5],[20,5],[4,19],[20,19]].flatMap(([x,y])=>{ const s=x<12?-1:1,v=y<12?-1:1; return [arc(x,y,2,2,0,6.2832,24),[[x-s*1.6,y-v*1.3],[12+s*2.4,12+v*2]]]; })]),
  folder:()=>icon(.185,[[[4,3],[9,3],[11,6],[20,6],...arc(20,8,2,2,-1.5708,0,8),[22,19],...arc(20,19,2,2,0,1.5708,8),[4,21],...arc(4,19,2,2,1.5708,3.1416,8),[2,5],...arc(4,5,2,2,3.1416,4.7124,8)]]),
  terminal:()=>icon(.2,[[[4,17],[10,11],[4,5]],[[12,19],[20,19]]]),
  globe:()=>{ const out=[],R=1.75; for(const la of [-60,-30,0,30,60]){ const f=la*Math.PI/180; out.push(Array.from({length:61},(_,i)=>[R*Math.cos(f)*Math.cos(i/60*6.2832),R*Math.sin(f),R*Math.cos(f)*Math.sin(i/60*6.2832)])); }
    for(let k=0;k<6;k++){ const a=k*Math.PI/6; out.push(Array.from({length:61},(_,i)=>{ const t=i/60*6.2832; return [R*Math.cos(t)*Math.cos(a),R*Math.sin(t),R*Math.cos(t)*Math.sin(a)]; })); } return out; },
  code:()=>[[[-.95,1.15,0],[-2.05,0,0],[-.95,-1.15,0]],[[.95,1.15,0],[2.05,0,0],[.95,-1.15,0]],[[.42,1.45,0],[-.42,-1.45,0]]],
  page:()=>[[[-1.2,1.65,0],[.55,1.65,0],[1.2,1,0],[1.2,-1.65,0],[-1.2,-1.65,0],[-1.2,1.65,0]],[[.55,1.65,0],[.55,1,0],[1.2,1,0]],...[.45,0,-.45,-.9].map((y,i)=>[[-.78,y,0],[i===3?.15:.78,y,0]])],
  book:()=>{ const side=s=>{ const top=Array.from({length:21},(_,i)=>{ const t=i/20; return [s*t*1.95,1.05+.26*Math.sin(t*3.1416)-.10*t,0]; }), low=top.map(([x,y])=>[x,y-2.15,0]); const row=h=>top.slice(4,18).map(([x,y])=>[x,y-h,0]); return [top,low,[top[20],low[20]],row(.55),row(.98),row(1.41)]; }; return [...side(-1),...side(1),[[0,1.05,0],[0,-1.10,0]]]; },
  clock:()=>[arc(0,0,1.75,1.75,0,6.2832,80),[[0,1.15,0],[0,0,0],[.82,-.42,0]],...Array.from({length:12},(_,i)=>{ const a=i*Math.PI/6; return [[Math.cos(a)*1.42,Math.sin(a)*1.42,0],[Math.cos(a)*1.58,Math.sin(a)*1.58,0]]; })],
  eye:()=>[Array.from({length:61},(_,i)=>{ const t=i/60*2-1; return [t*2.2,1.22*Math.pow(1-t*t,.8),0]; }),Array.from({length:61},(_,i)=>{ const t=i/60*2-1; return [t*2.2,-1.22*Math.pow(1-t*t,.8),0]; }),arc(0,0,.82,.82,0,6.2832,50),arc(0,0,.30,.30,0,6.2832,20),...Array.from({length:14},(_,i)=>{ const a=i/14*6.2832; return [[Math.cos(a)*.44,Math.sin(a)*.44,0],[Math.cos(a)*.70,Math.sin(a)*.70,0]]; })],
  frame:()=>[[[-1.95,1.4,0],[1.95,1.4,0],[1.95,-1.4,0],[-1.95,-1.4,0],[-1.95,1.4,0]],arc(-.95,.62,.34,.34,0,6.2832,24),[[-1.95,-.85,0],[-.75,.02,0],[.05,-.72,0],[.95,.48,0],[1.95,-.45,0]]] };
function shapePoints(name){ if(name==='face') return col(0,3); const segs=[]; let total=0; for(const line of DRAW[name]()) for(let i=0;i+1<line.length;i++){ const a=line[i],b=line[i+1],l=Math.hypot(b[0]-a[0],b[1]-a[1],b[2]-a[2]); segs.push([a,b,total,l]); total+=l; }
  const P=new Float32Array(N*3), thick=name==='globe'?.028:name==='code'||name==='terminal'?.10:.045; let s=0;
  for(let i=0;i<N;i++){ const at=(i+.5)/N*total; while(s+1<segs.length&&segs[s+1][2]<=at) s++; const [a,b,o,l]=segs[s], t=(at-o)/l; for(let k=0;k<3;k++) P[i*3+k]=a[k]+(b[k]-a[k])*t+gauss()*thick*(k===2&&name!=='globe'?1.8:1); }
  return P; }

// each node joins its nearest few; a few long threads reach across
function join(P,k,reach,long,may=()=>true){ const seen=new Set(), A=[],B=[]; const add=(i,j)=>{ const key=Math.min(i,j)*N+Math.max(i,j); if(i!==j&&!seen.has(key)){ seen.add(key); A.push(i); B.push(j); } };
  const d2=(i,j)=>{ const x=P[i*3]-P[j*3],y=P[i*3+1]-P[j*3+1],z=P[i*3+2]-P[j*3+2]; return x*x+y*y+z*z; };
  for(let i=0;i<N;i++){ const best=[]; for(let j=0;j<N;j++){ if(j===i) continue; const d=d2(i,j); if(d<reach*reach&&(best.length<k||d<best[k-1][0])){ best.push([d,j]); best.sort((a,b)=>a[0]-b[0]); if(best.length>k) best.pop(); } } best.forEach(b=>add(i,b[1])); }
  for(let g=0,t=0;g<long&&t<90000;t++){ const i=Math.floor(rnd()*N),j=Math.floor(rnd()*N),d=d2(i,j); if(d>.35&&d<1.5&&may(i,j)){ add(i,j); g++; } }
  return [A,B]; }

// the face has the cloud's long threads too, but none that touches a feature or runs over the nose, and no thread from lip to lip or lid to lid
function joinFace(P){ const over=(i,j)=>[.15,.3,.5,.7,.85].some(t=>Math.abs(P[i*3]+(P[j*3]-P[i*3])*t)<.30&&Math.abs(P[i*3+1]+(P[j*3+1]-P[i*3+1])*t-.12)<.62);
  const [A,B]=join(P,4,.46,420,(i,j)=>FEAT[i]<.3&&FEAT[j]<.3&&!over(i,j)), ok=A.map((a,i)=>Math.abs(OPEN[a*3+1]-OPEN[B[i]*3+1])<.05&&Math.abs(LID[a*3+1]-LID[B[i]*3+1])<.09); return [A,B].map(l=>l.filter((_,i)=>ok[i])); }

const COMMON = n => /* glsl */`
precision highp sampler2D;
uniform sampler2D uPos; uniform float uPx,uFade,uT,uMorph,uShape,uBusy,uThink,uFace; uniform vec3 uA,uB;
uniform vec3 uAnchor[${n}]; uniform float uPull[${n}]; uniform vec3 uHue[${n}]; uniform float uWide;
vec4 nd(float i,float row){ return texelFetch(uPos,ivec2(int(i),int(row)),0); }
float setOn(float s){ return s<.5?1.-smoothstep(.15,.75,uMorph):(abs(s-uShape)<.5?smoothstep(.35,.95,uMorph):0.); }
vec3 curve(vec3 a,vec3 b,float s,float t){ vec3 k=vec3(sin(s*61.),cos(s*47.),sin(s*83.+2.)); return mix(a,b,t)+k*distance(a,b)*.42*t*(1.-t)*(1.-.85*uMorph*(1.-.7*uFace)); }
vec3 tint(vec3 p){ return mix(uA,uB,smoothstep(-1.5,1.5,p.x*.75-p.y*.55+.55*sin(p.z*1.7+p.y*1.3+uT*.12))); }
vec3 tool(vec3 c,vec3 p){ vec3 h=vec3(0.); float w=0.; for(int i=0;i<${n};i++){ if(uPull[i]>.002){ vec3 e=p-uAnchor[i]*2.; float d=dot(e,e), k=uPull[i]*exp(-d*.11); h+=uHue[i]*k; w+=k; c=mix(c,uHue[i],uPull[i]*.9*exp(-d*.75)*(1.-uWide)); } } return mix(c,h/max(w,.001),min(w,1.)*.9*uWide); }
// the outline is lit, the inside stays dark until a signal passes
float edge(float i){ return mix(.10,2.2,mix(nd(i,2.).x,1.,smoothstep(.2,.8,uMorph)*(1.-uFace))); }
// in the face that light goes to the features; i is a place in the shape here
float mark(float i){ return mix(1.,mix(.16,2.3,nd(i,2.).y),uFace); }
float deep(float z){ return mix(.22,1.,smoothstep(-1.5,1.35,z)); }
// a ribbon facing the viewer, never thinner than a pixel
vec4 ribbon(vec3 p,vec3 q,float side,float w,out float thin){ vec4 a=modelViewMatrix*vec4(p,1.),b=modelViewMatrix*vec4(q,1.); vec2 t=b.xy-a.xy; t/=max(length(t),1e-5); float h=max(w,.75/uPx); thin=w/h; a.xy+=vec2(-t.y,t.x)*side*h; return projectionMatrix*a; }
`;

export function createCloud(world, U, cubes, calm){
  const n=cubes.length, common=COMMON(n), additive={transparent:true,depthWrite:false,depthTest:false,blending:THREE.CustomBlending,blendSrc:THREE.OneFactor,blendDst:THREE.OneMinusSrcAlphaFactor,side:THREE.DoubleSide};
  const rest=restCloud(), shapes=SHAPES.map(shapePoints);
  // ---------- threads of the cloud and of every shape, in one list ----------
  const EA=[],EB=[],ES=[],EK=[]; const adj=[];
  [rest,...shapes].forEach((P,k)=>{ const [A,B]=k===FACE+1?joinFace(P):k?join(P,3,.34,0):join(P,3,.72,200); const near=Array.from({length:N},()=>[]);
    A.forEach((a,i)=>{ const e=EA.length; EA.push(a); EB.push(B[i]); ES.push(rnd()); EK.push(k); near[a].push(e); near[B[i]].push(e); }); adj.push(near); });
  const size=new Float32Array(N); for(let i=0;i<N;i++){ const hub=adj[0][i].length; size[i]=.020+.030*Math.pow(rnd(),5)+(hub>6?.020:0)+(rnd()>.97?.050:0); }
  // row 2: x how brightly each node is lit: how close it is to the outline as seen from the front, in the face how much of a feature it is; y the latter by place in the shape; z the outline alone. row 0: nodes. row 1: the same nodes in the order the shape wants them
  const data=new Float32Array(N*3*4), tex=new THREE.DataTexture(data,ROW,3,THREE.RGBAFormat,THREE.FloatType); tex.needsUpdate=true;
  Object.assign(U,{uPos:{value:tex},uMorph:{value:0},uShape:{value:0},uFace:{value:0}});
  const add=(g,vs,fs,order,uni=U)=>{ const o=new THREE.Mesh(g,new THREE.ShaderMaterial({...additive,uniforms:uni,vertexShader:common+vs,fragmentShader:fs})); o.frustumCulled=false; o.renderOrder=order; world.add(o); return o; };
  const strip=(M)=>{ const g=new THREE.InstancedBufferGeometry(),p=[],ix=[]; for(let i=0;i<=M;i++){ p.push(i/M,-1,0,i/M,1,0); if(i<M){ const a=i*2; ix.push(a,a+1,a+2,a+1,a+3,a+2); } } g.setAttribute('position',new THREE.Float32BufferAttribute(p,3)); g.setIndex(ix); return g; };
  const quad=()=>{ const g=new THREE.InstancedBufferGeometry(); g.setAttribute('position',new THREE.Float32BufferAttribute([-1,-1,0,1,-1,0,1,1,0,-1,1,0],3)); g.setIndex([0,1,2,0,2,3]); return g; };
  const inst=(a,k)=>new THREE.InstancedBufferAttribute(a instanceof Float32Array?a:new Float32Array(a),k);

  { const g=strip(6),a=[]; EA.forEach((x,i)=>a.push(x,EB[i],ES[i],EK[i])); g.setAttribute('aE',inst(a,4)); g.instanceCount=EA.length;
    add(g,`attribute vec4 aE; varying vec3 vC; varying float vY; void main(){ float on=setOn(aE.w); if(on<.004){ gl_Position=vec4(2.,2.,2.,1.); return; } float row=min(aE.w,1.);
      vec4 a=nd(aE.x,row),b=nd(aE.y,row); float t=position.x; vec3 p=curve(a.xyz,b.xyz,aE.z,t),q=curve(a.xyz,b.xyz,aE.z,t+.02); float L=distance(a.xyz,b.xyz);
      float glow=mix(a.w,b.w,t), thin; gl_Position=ribbon(p,q,position.y,.0068+.004*min(glow,1.5),thin);
      float lim=aE.w<.5||uFace>.004?1.6:.55; float ok=on*(1.-smoothstep(lim*.55,lim,L)); float mid=1.-.45*sin(3.1416*t);
      vec3 c=tool(tint(p),p); vC=(c*(.31+.06*uBusy+.75*glow)+vec3(.5)*glow*glow*.12)*mid*ok*deep(p.z)*thin*(aE.w<.5?mix(edge(aE.x),edge(aE.y),t)*.75+.22+.5*min(glow,1.):mix(mark(aE.x),mark(aE.y),t))*uFade*uFade*(1.+.55*uMorph); vY=position.y; }`,
      'varying vec3 vC; varying float vY; void main(){ gl_FragColor=vec4(vC*(1.-vY*vY),0.); }',3); }
  // fine dust lying along the threads, so the cloud has a body without any loose bits
  { const g=quad(),a=[],o=[]; const M=11000, e0=adj[0]; const last=EK.lastIndexOf(0)+1; for(let i=0;i<M;i++){ const e=Math.floor(rnd()*last); a.push(EA[e],EB[e],ES[e],rnd()); o.push(gauss(),gauss(),gauss(),rnd()); }
    g.setAttribute('aE',inst(a,4)); g.setAttribute('aO',inst(o,4)); g.instanceCount=M;
    { const f0=EK.indexOf(FACE+1),f1=EK.lastIndexOf(FACE+1)+1,f=[]; for(let i=0;i<M;i++){ const e=f0+Math.floor(rnd()*(f1-f0)); f.push(EA[e],EB[e]); } g.setAttribute('aF',inst(f,2)); }      // its thread in the face
    add(g,`attribute vec4 aE,aO; attribute vec2 aF; varying vec3 vC; varying vec2 v; void main(){ vec4 a=nd(aE.x,0.),b=nd(aE.y,0.); float gone=smoothstep(.1,.8,uMorph);
      vec3 p=mix(curve(a.xyz,b.xyz,aE.z,aE.w),a.xyz,gone)+aO.xyz*mix(.075,.028,gone); p+=.02*sin(uT*.7+aO.w*40.+p.yzx*3.); float glow=mix(a.w,b.w,aE.w),lit=edge(aE.x);
      if(uFace>.004){ vec4 fa=nd(aF.x,1.),fb=nd(aF.y,1.); p=mix(p,curve(fa.xyz,fb.xyz,aE.z,aE.w)+aO.xyz*.030,uFace); glow=mix(glow,mix(fa.w,fb.w,aE.w),uFace); lit=mix(lit,.10+.8*mix(mark(aF.x),mark(aF.y),aE.w),uFace); }
      float s=max(.0050+.011*pow(aO.w,9.),.62/uPx); v=position.xy; vec3 c=tool(tint(p),p); float far=mix(1.-smoothstep(.75,1.35,distance(a.xyz,b.xyz)),1.,gone);
      vC=c*(.13+.34*aO.w*aO.w+.50*glow)*(.75+.25*sin(uT*(1.+2.*aO.w)+aO.w*90.))*deep(p.z)*far*uFade*uFade*(.10+.75*lit+.4*min(glow,1.)); vec4 w=modelViewMatrix*vec4(p,1.); w.xy+=position.xy*s*1.6; gl_Position=projectionMatrix*w; }`,
      'varying vec3 vC; varying vec2 v; void main(){ float q=dot(v,v); if(q>1.) discard; gl_FragColor=vec4(vC*exp(-q*2.6)*(1.-q),0.); }',3); }
  // nodes: a bright point with a soft skirt; the skirt opens when a signal arrives
  { const g=quad(),a=[]; for(let i=0;i<N;i++) a.push(i,size[i],rnd()); g.setAttribute('aN',inst(a,3)); g.instanceCount=N;
    add(g,`attribute vec3 aN; varying vec3 vC; varying vec2 v; varying float vG; void main(){ vec4 a=nd(aN.x,0.); vec3 p=a.xyz; float g=a.w; v=position.xy; vG=min(g,1.6); float s=max(aN.y*(1.-.25*uMorph)*.80,.9/uPx)*(2.6+2.4*vG);
      vC=tool(tint(p),p)*(.46+.16*sin(uT*.9+aN.z*50.)+.95*g)*deep(p.z)*uFade*uFade*(max(edge(aN.x),.30*step(.045,aN.y))+.35*min(g,1.)); vec4 w=modelViewMatrix*vec4(p,1.); w.xy+=position.xy*s; gl_Position=projectionMatrix*w; }`,
      `varying vec3 vC; varying vec2 v; varying float vG; void main(){ float q=dot(v,v); if(q>1.) discard; float core=exp(-q*(16.+10.*vG)); gl_FragColor=vec4((vC*(exp(-q*4.5)*.34+core)+vec3(.8)*core*vG*.55*length(vC))*(1.-q),0.); }`,4); }
  // light behind the cloud, and in front of it the dark body: what shows past the body is the aura
  for(const body of [0,1]){ const M=body?900:150, g=quad(),a=[]; for(let i=0;i<M;i++) a.push(body?Math.floor(i*N/M):Math.floor(rnd()*N),body?.20+.13*rnd():.55+.65*rnd(),rnd()); g.setAttribute('aN',inst(a,3)); g.instanceCount=M;
    add(g,`attribute vec3 aN; varying vec3 vC; varying vec2 v; varying float vB; void main(){ vec4 a=nd(aN.x,0.); vec3 p=a.xyz; v=position.xy; float f=uFade*uFade;
      vB=${body?'f*max(1.-smoothstep(.05,.6,uMorph),.95*uFace)*.62':'0.'}; vC=${body?'vec3(.0012,.0003,.0005)':'tool(tint(p),p)*(.062+.014*sin(uT*.8)+.016*uBusy+.040*uThink+.03*min(a.w,1.))*(1.-.66*uMorph*(1.-uFace))*f'};
      vec4 w=modelViewMatrix*vec4(p,1.); w.xy+=position.xy*aN.y${body?'*(1.-.55*nd(aN.x,2.).z)':''}; gl_Position=projectionMatrix*w; }`,
      'varying vec3 vC; varying vec2 v; varying float vB; void main(){ float q=dot(v,v); if(q>1.) discard; float e=exp(-q*3.)*(1.-q); gl_FragColor=vec4(vC*e,vB*min(1.,e*1.5)); }',body?2:1); }
  // signals: short comets running along the threads
  const pA=new Float32Array(MAX_PULSE*4), pB=new Float32Array(MAX_PULSE*3); const pg=strip(7); const atA=inst(pA,4), atB=inst(pB,3); atA.setUsage(THREE.DynamicDrawUsage); atB.setUsage(THREE.DynamicDrawUsage); pg.setAttribute('aE',atA); pg.setAttribute('aT',atB); pg.instanceCount=0;
  add(pg,`attribute vec4 aE; attribute vec3 aT; varying vec3 vC; varying vec2 v; void main(){ float on=setOn(aE.w),row=min(aE.w,1.); vec4 a=nd(aE.x,row),b=nd(aE.y,row); float L=max(distance(a.xyz,b.xyz),.02); float tail=aT.z/L;
      float t=aT.x-tail*(1.-position.x); float sd=aT.y<0.?1.:0.; float s=abs(aT.y); float u=clamp(t,0.,1.); vec3 p=curve(a.xyz,b.xyz,aE.z,sd>.5?1.-u:u),q=curve(a.xyz,b.xyz,aE.z,sd>.5?1.-u-.02:u+.02); float thin;
      gl_Position=ribbon(p,q,position.y,.017,thin); v=vec2(position.x,position.y); vC=mix(tool(tint(p),p),vec3(1.),.30)*s*on*deep(p.z)*step(t,1.)*step(0.,t)*(1.-smoothstep(1.,1.5,L))*uFade*uFade*2.1; }`,
    'varying vec3 vC; varying vec2 v; void main(){ gl_FragColor=vec4(vC*v.x*v.x*exp(-v.y*v.y*3.)*(1.-v.y*v.y),0.); }',5);
  // threads that reach out to a cube: s = 0 in the cloud, 1 at the cube
  const lg=strip(44); { const a=[]; for(let i=0;i<LINKS;i++) a.push(i,rnd(),rnd()); lg.setAttribute('aL',inst(a,3)); lg.instanceCount=LINKS; }
  for(const c of cubes){ const u=c.b; u.uNode={value:new Array(LINKS).fill(0)}; u.uBack={value:-1}; Object.assign(u,{uPos:U.uPos,uMorph:U.uMorph,uShape:U.uShape});
    c.beam=[add(lg,`attribute vec3 aL; uniform float uNode[${LINKS}]; uniform vec3 uFrom,uDir,uC; uniform float uPow,uGrow,uRun,uBack; varying vec3 vC; varying float vY; varying float vP;
      vec3 at(vec3 a,float s){ vec3 k=normalize(cross(uDir,vec3(.2,.3,.93))),m=cross(uDir,k); float w=aL.x*2.399+.25*sin(uRun*.4+aL.y*9.); vec3 side=cos(w)*k+sin(w)*m; float D=distance(a,uFrom);
        vec3 b=a+uDir*D*.42+side*.34*(.4+aL.y),c=uFrom-uDir*D*.30+side*.20*(.3+aL.z),d=uFrom+side*.05; float r=1.-s; return a*r*r*r+b*3.*r*r*s+c*3.*r*s*s+d*s*s*s; }
      void main(){ vec3 a=nd(uNode[int(aL.x)],0.).xyz; float s=position.x; vec3 p=at(a,s),q=at(a,s+.01); float thin; float lead=aL.x<.5?1.:0.;
        float seen=smoothstep(0.,.06,uGrow*1.02-s); float head=exp(-pow((s-uGrow)*14.,2.))*step(uGrow,1.06);
        float f=fract(s*1.15-uRun*(.34+.22*aL.y)+aL.z); float out_=pow(f,11.)*smoothstep(1.,.985,f);
        float b=(s-(1.-uBack))*-1.; float back=uBack<0.?0.:smoothstep(-.30,0.,-abs(s-(1.-uBack)))*step(0.,s-(1.-uBack));
        vP=out_*.9+head*1.6+back*2.4; gl_Position=ribbon(p,q,position.y,(.012+.010*lead)*(1.+.9*min(vP,1.5)),thin); vY=position.y;
        vC=(uC*(.34+.22*lead)+mix(uC,vec3(1.),.45)*vP)*seen*uPow*thin*smoothstep(1.,.97,s)*(.6+.4*smoothstep(0.,.12,s)); }`,
      'varying vec3 vC; varying float vY; varying float vP; void main(){ float y=vY*vY; gl_FragColor=vec4(vC*exp(-y*2.5)*(1.-y),0.); }',6,u)]; c.beam[0].visible=false; }

  // ---------- movement ----------
  const pos=new Float32Array(N*3), vel=new Float32Array(N*3), glow=new Float32Array(N), late=new Float32Array(N), stiff=new Float32Array(N), map=new Int32Array(N), slot=new Int32Array(N).fill(-1);
  pos.set(rest); for(let i=0;i<N;i++){ late[i]=rnd(); stiff[i]=5.2+3.2*rnd(); map[i]=i; slot[i]=i; }
  const pulses=[], grid=new Float32Array(48*48), rim=new Float32Array(N); const queue=[]; let shownAt=-99, shape=-1, morph=0, hold=0, now=0, turn=0, sparkDue=0, idleTurn=0;
  let talked=0, shut=1, sway=0; const mouth=[0,0,.10]; turn=rnd()*6.2832;      // mouth: open, round, wide. shut: the lids
  const hot=[[0,0,0],[0,0,0],[0,0,0]];
  const onShape=()=>shape>=0&&morph>.55;
  function send(e,from,k,hops){ if(pulses.length<MAX_PULSE) pulses.push({e,rev:EB[e]===from,t:0,k,hops}); }
  function fire(node,k,hops,ways=1){ const s=onShape(), key=s?slot[node]:node, near=adj[s?shape+1:0][key]; glow[node]=Math.min(1.7,glow[node]+k*.75); if(!near?.length) return; for(let w=0;w<ways;w++) send(near[Math.floor(rnd()*near.length)],key,k,hops); }
  const toward=(d,out)=>{ const s=[], on=shape>=0&&hold>0; for(let i=0;i<N;i++){ const P=on?shapes[shape]:pos, j=(on?slot[i]:i)*3, x=P[j],y=P[j+1],z=P[j+2]; s.push([x*d.x+y*d.y+z*d.z*.4-.55*Math.hypot(x-d.x*(x*d.x+y*d.y),y-d.y*(x*d.x+y*d.y)),i]); } s.sort((a,b)=>b[0]-a[0]); for(let i=0;i<out;i++) s[i]=s[i*3][1]; return s.slice(0,out); };
  // the nodes nearest the cube take hold of it
  function attach(c){ c.b.uNode.value=toward(c.anchor,LINKS); }
  function touch(d,k){ for(let i=0;i<N;i++){ const a=i*3,f=Math.max(0,pos[a]*d.x+pos[a+1]*d.y)*.9+.1; vel[a]-=d.x*k*f*1.6; vel[a+1]-=d.y*k*f*1.6; } }
  function arrive(c,k){ for(const i of c.b.uNode.value) fire(i,k,12,2); }
  // a sentence was written about a step: signals start all over the cloud at once
  function speak(k=1){ for(let n=0;n<26;n++) fire(Math.floor(rnd()*N),k,10,2); }
  // every tool called gets its icon, in the order they were called: one on screen is cut short for the next, and one
  // that has waited too long is skipped unless its tool still runs
  const WAIT=8, free=()=>shape<0||hold<=0&&morph<=.28;
  function form(name,running){ const k=SHAPES.indexOf(name); if(k<0) return; const held=shape===k&&hold>0;
    if(held&&!queue.length){ hold=Math.max(hold,1.2); return; }
    if(!queue.length&&free()){ gather(k); return; }
    const w=queue.find(q=>q.k===k); if(w){ w.at=now; w.running=running; } else if(!held) queue.push({k,running,at:now});
    hold=Math.min(hold,Math.max(.1,1.9-(now-shownAt))); }
  // nodes fly to the nearest free place: columns left to right, then bottom to top inside each
  function gather(k){ shape=k; shownAt=now; hold=k===FACE?.5:queue.length?1.9:2.5; U.uShape.value=k+1; const T=shapes[k], cols=30, per=N/cols; const order=(P)=>{ const ix=Array.from({length:N},(_,i)=>i).sort((a,b)=>P[a*3]-P[b*3]); for(let c=0;c<cols;c++){ const part=ix.slice(c*per,(c+1)*per).sort((a,b)=>P[a*3+1]-P[b*3+1]); part.forEach((v,j)=>ix[c*per+j]=v); } return ix; };
    const from=order(pos),to=order(T); for(let i=0;i<N;i++){ map[to[i]]=from[i]; slot[from[i]]=to[i]; }
    const used=new Set(); for(const c of cubes) if(c.link>.05){ const want=toward(c.anchor,LINKS); c.b.uNode.value.forEach((n,j)=>{ const o=want[j]; if(o===n||used.has(o)||used.has(n)) return; used.add(n); const a=slot[n],b=slot[o]; slot[n]=b; slot[o]=a; map[b]=n; map[a]=o; }); } }
  function step(dt,o){ now+=dt; const {busy:B,think:K,voice,hist,out,swirl}=o, T=U.uT.value;
    // Ghost speaks: the cloud is a face for as long as that lasts, over the short gap between two sentences too. A tool called meanwhile shows its icon first
    talked=o.speaks&&DATA?1.1:Math.max(0,talked-dt); if(talked>0&&!queue.length){ if(shape===FACE) hold=Math.max(hold,dt+.12); else if(free()) gather(FACE); }
    { const L=Math.max(0,Math.min(1,((o.mouth||0)-.18)/.72)), b=o.bright??.5, to=[.92*Math.pow(L,1.35)*(1-.35*b),.75*L*Math.max(0,1-b*2.4),.10+.38*L*Math.max(0,b*1.7-.7)]; for(let i=0;i<3;i++) mouth[i]+=(to[i]-mouth[i])*(1-Math.exp(-(to[i]>mouth[i]?20:13)*dt)); }
    if(shape>=0){ hold-=dt; const to=hold>0?1:0; morph=to?Math.min(1,morph+dt/.95):Math.max(0,morph-dt/1.25); if(!to&&morph<=0){ shape=-1; } }
    while(queue.length&&free()){ const q=queue.shift(); if(q.running()||now-q.at<WAIT){ gather(q.k); break; } }
    const m=morph*morph*(3-2*morph); U.uMorph.value=m; const face=shape===FACE; U.uFace.value=face?m:0;
    // the eyes open once the face is there and close as it falls apart; it does not blink (operator 12-26)
    const eyes=face&&morph>.96?0:1; shut+=Math.sign(eyes-shut)*Math.min(Math.abs(eyes-shut),dt/(eyes?.30:.45)); const lid=shut*shut*(3-2*shut);
    // the head drifts a little and nods with the voice
    sway+=dt*calm; const fy=.20*Math.sin(sway*.43)+.07*Math.sin(sway*1.07+1), fx=.045*Math.sin(sway*.61+2)+.05*mouth[0], fyc=Math.cos(fy),fys=Math.sin(fy),fxc=Math.cos(fx),fxs=Math.sin(fx);
    turn+=dt*(.10+.05*B+.42*K)*calm*(1-.85*m); idleTurn+=dt*calm*.5;
    // it turns and tips unevenly, and always shows a lopsided side
    const ya=turn+.35*Math.sin(T*.11), xa=.22*Math.sin(T*.09+1)+.10, cy=Math.cos(ya),sy=Math.sin(ya),cx=Math.cos(xa),sx=Math.sin(xa), ga=idleTurn*.9, gc=Math.cos(ga),gs=Math.sin(ga), globe=shape===0, tl=.35,tc=Math.cos(tl),ts=Math.sin(tl);
    hot.forEach((h,i)=>{ const a=T*(.55+.17*i)+i*2.1; h[0]=1.25*Math.cos(a)*Math.sin(a*.37+i); h[1]=.85*Math.sin(a*1.3+i); h[2]=.7*Math.cos(a*.8+i*2); });
    const breathe=1+.022*Math.sin(T*.8)-.04*K, stir=.055+.05*B+.10*K, pulls=cubes.filter(c=>U.uPull.value[c.i]>.01), fade=Math.exp(-2.7*dt), V=voice>.002||o.vol>.02, h=Math.min(dt,1/40);
    for(let i=0;i<N;i++){ const a=i*3, rx=rest[a],ry=rest[a+1],rz=rest[a+2];
      // slow currents run through it: neighbours move together, far parts do not
      let x=rx+stir*(Math.sin(ry*2.1+T*.61)+Math.sin(rz*2.7-T*.43)), y=ry+stir*(Math.sin(rz*2.3+T*.53+1)+Math.sin(rx*1.9-T*.37)), z=rz+stir*(Math.sin(rx*2.2+T*.47+2)+Math.sin(ry*2.5-T*.59));
      const tw=K*.55*Math.sin(T*.9+ry*1.6), ct=Math.cos(tw),st=Math.sin(tw); let X=x*ct+z*st, Z=z*ct-x*st; x=X;z=Z;          // thinking wrings it
      X=x*cy+z*sy; Z=z*cy-x*sy; const Y=y*cx-Z*sx; Z=y*sx+Z*cx; x=X*breathe; y=Y*breathe; z=Z*breathe;
      if(V){ const r=Math.hypot(x,y,z), d=Math.max(0,Math.min(94,(out?r:2.4-r)*17)), q=d|0, l=hist[q]+(hist[q+1]-hist[q])*(d-q), g=1+.26*l*Math.min(1,r*1.6); x*=g;y*=g;z*=g; const lit=l*dt*5.5; if(lit>0) glow[i]=Math.min(1.0,glow[i]+lit*.30); }
      for(const c of pulls){ const n=U.uAnchor.value[c.i],p=U.uPull.value[c.i],d=x*n.x+y*n.y; if(d>0){ const off=Math.hypot(x-n.x*d,y-n.y*d),f=p*d*.30*Math.exp(-off*off*2.2)*(1-m); x+=n.x*f; y+=n.y*f; } }
      let wk=stiff[i]*(1+.35*K);
      if(m>0){ const mi=Math.max(0,Math.min(1,morph*1.55-late[i]*.55)), e=mi*mi*(3-2*mi), s=slot[i]*3, S=shapes[shape]; let tx=S[s],ty=S[s+1],tz=S[s+2]; if(face){ const [mo,mr,mw]=mouth, k=slot[i], c=.026*(1-Math.min(1,FEAT[k]*1.3)); tx+=OPEN[s]*mo+ROUND[s]*mr+WIDE[s]*mw+LID[s]*lid-(IRIS[k]?fy*.26:0); ty+=OPEN[s+1]*mo+ROUND[s+1]*mr+WIDE[s+1]*mw+LID[s+1]*lid; tz+=OPEN[s+2]*mo+ROUND[s+2]*mr+WIDE[s+2]*mw+LID[s+2]*lid;      // the irises stay on whoever looks
          tx+=c*(Math.sin(ty*2.1+T*.61)+Math.sin(tz*2.7-T*.43)); ty+=c*(Math.sin(tz*2.3+T*.53+1)+Math.sin(tx*1.9-T*.37)); const gx=tx*fyc+tz*fys,gz=tz*fyc-tx*fys,gy=ty*fxc-gz*fxs; tz=ty*fxs+gz*fxc; tx=gx; ty=gy; wk+=14*m; } else if(globe){ const gx=tx*gc+tz*gs,gz=tz*gc-tx*gs; tx=gx; const gy=ty*tc-gz*ts; tz=ty*ts+gz*tc; ty=gy; } else { const sw=.16*Math.sin(now*.9); const q=tx; tx=q*Math.cos(sw); tz+=q*Math.sin(sw); }
        const curl=Math.sin(e*3.1416)*.55; x+=(tx-x)*e; y+=(ty-y)*e; z+=(tz-z)*e; const qx=x; x-=y*curl*.35; y+=qx*curl*.35; wk+=e*5; }
      const damp=1.25*wk; for(let q=0;q<2;q++){ const g=h/2; vel[a]+=g*(wk*wk*(x-pos[a])-damp*vel[a]); vel[a+1]+=g*(wk*wk*(y-pos[a+1])-damp*vel[a+1]); vel[a+2]+=g*(wk*wk*(z-pos[a+2])-damp*vel[a+2]); pos[a]+=g*vel[a]; pos[a+1]+=g*vel[a+1]; pos[a+2]+=g*vel[a+2]; }
      glow[i]*=fade; let w=glow[i]; if(K>.02) for(const q of hot){ const dx=pos[a]-q[0],dy=pos[a+1]-q[1],dz=pos[a+2]-q[2]; w+=K*.34*Math.exp(-(dx*dx+dy*dy+dz*dz)*3.2); }
      const k=i*4; data[k]=pos[a];data[k+1]=pos[a+1];data[k+2]=pos[a+2];data[k+3]=w; }
    if(shape>=0) for(let s=0;s<N;s++) data.copyWithin((N+s)*4,map[s]*4,map[s]*4+4);
    // the outline: how crowded the picture is around each node, seen from the front
    { const G=48, c=G/6.4; grid.fill(0); for(let i=0;i<N;i++){ const gx=(pos[i*3]+3.2)*c-.5,gy=(pos[i*3+1]+3.2)*c-.5,x=Math.floor(gx),y=Math.floor(gy),fx=gx-x,fy=gy-y; if(x<1||y<1||x>G-3||y>G-3) continue; const q=y*G+x; grid[q]+=(1-fx)*(1-fy); grid[q+1]+=fx*(1-fy); grid[q+G]+=(1-fx)*fy; grid[q+G+1]+=fx*fy; }
      for(let q=0;q<G*G;q++) grid[q]=Math.min(1,grid[q]*.9);
      for(let i=0;i<N;i++){ const x=Math.max(3,Math.min(G-4,Math.round((pos[i*3]+3.2)*c-.5))),y=Math.max(3,Math.min(G-4,Math.round((pos[i*3+1]+3.2)*c-.5))); let sx=0,sy=0,n=0; for(let v=-3;v<=3;v++)for(let u=-3;u<=3;u++){ const w=grid[(y+v)*G+x+u]; n+=w; sx+=w*u; sy+=w*v; }
        const lean=Math.hypot(sx,sy)/Math.max(n,1e-3), e=Math.max(0,Math.min(1,(lean-.45)/.85)); rim[i]+=(e*e*(3-2*e)-rim[i])*Math.min(1,dt*5); data[(2*N+i)*4]=data[(2*N+i)*4+2]=rim[i]; }
      if(face) for(let i=0;i<N;i++){ const s=slot[i], f=FEAT[s]*(IRIS[s]?Math.max(0,1-shut*1.3):1); data[(2*N+i)*4]=rim[i]+(f-rim[i])*m; data[(2*N+s)*4+1]=f; } }
    tex.needsUpdate=true;
    // signals: a few when resting, a storm when thinking
    sparkDue+=dt*(3+9*B+30*K+(m>.5?26:0)); while(sparkDue>1){ sparkDue--; fire(Math.floor(rnd()*N),.45+.35*rnd()+.2*K,5+Math.floor(rnd()*9+8*K),K>.4&&rnd()>.6?2:1); }
    const speed=(.95+.5*B+1.5*K)*calm, set=onShape()?shape+1:0; let q=0;
    for(let j=0;j<pulses.length;j++){ const p=pulses[j],e=p.e,r=EK[e]?N:0, A=(r+(p.rev?EB[e]:EA[e]))*4, Z=(r+(p.rev?EA[e]:EB[e]))*4; const L=Math.max(.05,Math.hypot(data[A]-data[Z],data[A+1]-data[Z+1],data[A+2]-data[Z+2])); p.t+=dt*speed/L;
      if(p.t>=1){ const to=p.rev?EA[e]:EB[e], node=EK[e]?map[to]:to; glow[node]=Math.min(1.6,glow[node]+p.k*.55); if(p.hops<=0||EK[e]!==set) continue; const near=adj[EK[e]][to]; const ways=K>.3&&pulses.length<420&&rnd()<.22?2:1; let sent=false; for(let w=0;w<ways;w++){ const nx=near[Math.floor(rnd()*near.length)]; if(nx===e&&near.length>1&&w===0){ const alt=near[(near.indexOf(e)+1)%near.length]; if(!sent){ p.e=alt; p.rev=EB[alt]===to; p.t=0; p.k*=.95; p.hops--; sent=true; } } else if(!sent){ p.e=nx; p.rev=EB[nx]===to; p.t=0; p.k*=.95; p.hops--; sent=true; } else send(nx,to,p.k*.8,p.hops-1); } }
      pulses[q++]=p; }
    pulses.length=q; pulses.forEach((p,i)=>{ const e=p.e; pA[i*4]=EA[e];pA[i*4+1]=EB[e];pA[i*4+2]=ES[e];pA[i*4+3]=EK[e]; pB[i*3]=p.t; pB[i*3+1]=p.rev?-p.k:p.k; pB[i*3+2]=.16+.14*K; });
    pg.instanceCount=q; atA.needsUpdate=true; atB.needsUpdate=true; }
  return { step, shaped:()=>shape>=0, facing:()=>shape===FACE&&morph>.9, touch, attach, arrive, speak, form, stats:()=>({threads:EA.length,signals:pulses.length,shape:SHAPES[shape]||'',morph,shut,mouth:[...mouth]}) };
}
