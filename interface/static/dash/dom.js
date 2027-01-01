// Small page helpers for ui.js and extras.js.
export const $=s=>document.querySelector(s);
/** The Mac app shows this page in its own windows: `?view=chat` is the conversation without the cloud, `?view=cloud` the cloud alone, `?view=reply` only what was said, inside the voice window. '' in a browser. */
export const VIEW=(v=>['chat','cloud','reply'].includes(v)?v:'')(new URLSearchParams(globalThis.location?.search||'').get('view'));
/** Tells the app something ({sid}, {reading}, {talk}, {quiet}, {chat}; the voice window also {tall}, {picture}, {pdf}); null where no app listens. */
export const app=(m=>VIEW&&m?o=>{ try{ m.postMessage(o); }catch{ /* the window is closing */ } }:null)(globalThis.webkit?.messageHandlers?.ghost);
export const h=(tag,cls,text)=>{ const e=document.createElement(tag); if(cls) e.className=cls; if(text!=null) e.textContent=text; return e; };
export const icon=(d,n=18)=>{ const s=document.createElementNS('http://www.w3.org/2000/svg','svg'); s.setAttribute('viewBox','0 0 24 24'); s.setAttribute('width',n); s.setAttribute('height',n); s.setAttribute('aria-hidden','true'); const p=document.createElementNS(s.namespaceURI,'path'); p.setAttribute('d',d); s.append(p); return s; };
export const I={ plus:'M12 5v14M5 12h14', copy:'M20 9h-9a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h9a2 2 0 0 0 2-2v-9a2 2 0 0 0-2-2zM5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1', redo:'M23 4v6h-6M20.490 15a9 9 0 1 1-2.120-9.360L23 10', edit:'M17 3a2.828 2.828 0 1 1 4 4L7.500 20.500 2 22l1.500-5.500z', memory:'M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z', bell:'M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9M13.730 21a2 2 0 0 1-3.460 0',
  positive:'M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.280a2 2 0 0 0 2-1.700l1.380-9a2 2 0 0 0-2-2.300zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3', negative:'M10 15v4a3 3 0 0 0 3 3l4-9V2H5.720a2 2 0 0 0-2 1.700l-1.380 9a2 2 0 0 0 2 2.300zM17 2h2.670A2.310 2.310 0 0 1 22 4v7a2.310 2.310 0 0 1-2.330 2H17', mic:'M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3zM19 10v2a7 7 0 0 1-14 0v-2M12 19v3', send:'M12 19V5M5 12l7-7 7 7', stop:'M7 7h10v10H7z', on:'M11 5L6 9H2v6h4l5 4zM15.500 8.500a5 5 0 0 1 0 7M19 5a10 10 0 0 1 0 14', up:'M6 15l6-6 6 6', down:'M6 9l6 6 6-6', off:'M11 5L6 9H2v6h4l5 4zM22 9l-6 6M16 9l6 6', ok:'M20 6L9 17l-5-5', bad:'M18 6L6 18M6 6l12 12' };
// crypto.randomUUID exists only on https and localhost; the page must also start on a plain http address
export const uuid=()=>{ try{ if(typeof crypto.randomUUID==='function') return crypto.randomUUID(); }catch{} const b=crypto.getRandomValues(new Uint8Array(16)); b[6]=b[6]&15|64; b[8]=b[8]&63|128; const x=[...b].map(v=>v.toString(16).padStart(2,'0')).join(''); return `${x.slice(0,8)}-${x.slice(8,12)}-${x.slice(12,16)}-${x.slice(16,20)}-${x.slice(20)}`; };
export const store={ get:k=>{ try{ return localStorage.getItem(k); }catch{ return null; } }, set:(k,v)=>{ try{ v==null?localStorage.removeItem(k):localStorage.setItem(k,v); }catch{} } };

// ----- a reply that grows: `patch(to, from)` changes `to` only where `from` differs. What already stands keeps its elements, and with them a selection,
// a click under way, a code block scrolled sideways, a screen reader's place. An element of ours (a picture, a chart) is never made again: `stands(el)` holds its place in `from` -----
const held=new WeakMap(), ours=new WeakSet();
export const stands=el=>{ const s=h('i'); held.set(s,el); ours.add(el); return s; };
/** Puts our elements where they stand in `root`; `before` is told of each one first, because it may leave a place that is in use. */
export const settle=(root,before)=>{ for(const x of root.querySelectorAll?.('i')||[]) if(held.has(x)){ const o=held.get(x); before?.(o); x.replaceWith(o); } return root; };
export function patch(to,from){ let a=to.firstChild;
  for(const n of [...from.childNodes]){ const b=held.get(n)||n;
    if(a===b){ a=a.nextSibling; continue; }
    if(b===n&&a&&a.nodeName===b.nodeName&&!ours.has(a)){
      if(a.nodeType===3){ if(a.data!==b.data){ let i=0; while(i<a.length&&a.data[i]===b.data[i]) i++; a.replaceData(i,a.length-i,b.data.slice(i)); } }
      else if(a.nodeType===1){ for(const x of b.attributes) if(a.getAttribute(x.name)!==x.value) a.setAttribute(x.name,x.value); for(const x of [...a.attributes]) if(x.name!=='open'&&!b.hasAttribute(x.name)) a.removeAttribute(x.name); patch(a,b); }      // open: a <details> the reader opened
      a=a.nextSibling; continue; }
    settle(b,o=>{ if(o===a) a=a.nextSibling; });      // a picture that stood here moves into `b` (a list that got paragraphs): the place is the next one
    to.insertBefore(b,a); if(b===n&&a&&!ours.has(a)){ const old=a; a=a.nextSibling; old.remove(); } }
  while(a){ const old=a; a=a.nextSibling; old.remove(); } }
