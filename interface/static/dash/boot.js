// Starts the dashboard. The chat does not depend on the picture: when the 3D scene cannot start (no WebGL, a
// graphics driver that gave up, a file that did not load), the page runs without it and says so.
const note = (text) => { const n = document.getElementById('nogl'); n.textContent = text; n.className = 'note'; n.hidden = false; };
// The key first (key.js). A page the server sent without one, in a browser that has none stored, says how to
// open it and loads nothing else: no module that calls the API is even imported.
import { VIEW } from './dom.js?v=5';
import { apiKey, ensureManifest, keyMissing, showKeyNeeded } from '../key.js?v=1.1';
const TEXT = VIEW === 'chat' || VIEW === 'reply';
apiKey();
if (keyMissing()) {
  showKeyNeeded(); window.__ready = true;      // the page is as far as it goes: not the "did not start" note
} else try {
  if (VIEW) document.body.classList.add('only', 'only-' + VIEW); else ensureManifest();
  if (TEXT) await plain();
  else await import('./stage.js?v=65');
} catch (e) {
  console.error(e);
  if (window.__dashUI) note('The 3D scene stopped: ' + (e?.message || e) + '.');      // the chat had started already
  else if (TEXT) note('The page could not start: ' + (e?.message || e) + '.');
  else try {
    await plain();
    note('The 3D scene could not start (' + (e?.message || e) + '), so the page runs without it.');
  } catch (e2) { console.error(e2); note('The page could not start: ' + (e2?.message || e2) + '.'); }
}
// The page without the scene. In the app's chat window the conversation is always shown.
async function plain() {
  const { initUI } = await import('./ui.js?v=57');
  const TOOLS = ['Web Search', 'Browser', 'Dark Web', 'Knowledge Base', 'Memory', 'Vision', 'Image Generation', 'Files', 'Projects', 'Tasks', 'System', 'Code Sandbox'];
  const COLOR = ['#3d9bff', '#5b6cff', '#9a5cff', '#d64dff', '#ff4fd2', '#ff4f93', '#ff4a36', '#ff9430', '#ffd52e', '#a6f03a', '#3cea74', '#2cebe8'];
  const always = TEXT; let reading = false;
  const ui = initUI({ calm: true, id: (n) => TOOLS.indexOf(n), name: (i) => TOOLS[i], color: (n) => COLOR[Math.max(0, TOOLS.indexOf(n))], ink: () => '#ff1238', W: () => innerWidth, H: () => innerHeight,
    reading: () => reading, read: (v) => { reading = v || always; document.body.classList.toggle('reading', reading); },
    core: () => ({ x: innerWidth / 2 - 80, y: innerHeight / 2 - 150, w: 160, h: 160 }), start() {}, stop() {}, think() {}, voice() {} });
  addEventListener('resize', () => ui.relayout());
  let last = performance.now(); requestAnimationFrame(function loop(n) { if (n - last < 30 && !ui.lively()) { requestAnimationFrame(loop); return; } ui.step(Math.min(.05, (n - last) / 1000)); last = n; requestAnimationFrame(loop); });
  setInterval(() => { if (document.hidden) { ui.step(.05); last = performance.now(); } }, 1000);
  ui.boot(); window.__ready = true;
}
