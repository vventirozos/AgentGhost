// Starts the dashboard. The chat does not depend on the picture: when the 3D scene cannot start (no WebGL, a
// graphics driver that gave up, a file that did not load), the page runs without it and says so.
const note = (text) => { const n = document.getElementById('nogl'); n.replaceChildren(text + ' '); const a = document.createElement('a'); a.href = '/'; a.textContent = 'Open the classic view'; n.append(a, '.'); n.className = 'note'; n.hidden = false; };
// The key first (key.js). A page the server sent without one, in a browser that has none stored, says how to
// open it and loads nothing else: no module that calls the API is even imported.
import { apiKey, ensureManifest, keyMissing, showKeyNeeded } from '../key.js?v=1.0';
apiKey();
if (keyMissing()) {
  showKeyNeeded(); window.__ready = true;      // the page is as far as it goes: not the "did not start" note
} else try {
  ensureManifest();
  await import('./stage.js?v=58');
} catch (e) {
  console.error(e);
  if (window.__dashUI) note('The 3D scene stopped: ' + (e?.message || e) + '.');      // the chat had started already
  else try {
    const { initUI } = await import('./ui.js?v=50');
    const TOOLS = ['Web Search', 'Browser', 'Dark Web', 'Knowledge Base', 'Memory', 'Vision', 'Image Generation', 'Files', 'Projects', 'Tasks', 'System', 'Code Sandbox'];
    const COLOR = ['#3d9bff', '#5b6cff', '#9a5cff', '#d64dff', '#ff4fd2', '#ff4f93', '#ff4a36', '#ff9430', '#ffd52e', '#a6f03a', '#3cea74', '#2cebe8'];
    let reading = false;
    const ui = initUI({ calm: true, id: (n) => TOOLS.indexOf(n), name: (i) => TOOLS[i], color: (n) => COLOR[Math.max(0, TOOLS.indexOf(n))], ink: () => '#ff1238', W: () => innerWidth, H: () => innerHeight,
      reading: () => reading, read: (v) => { reading = v; document.body.classList.toggle('reading', v); },
      core: () => ({ x: innerWidth / 2 - 80, y: innerHeight / 2 - 150, w: 160, h: 160 }), start() {}, stop() {}, think() {}, voice() {} });
    addEventListener('resize', () => ui.relayout());
    let last = performance.now(); requestAnimationFrame(function loop(n) { ui.step(Math.min(.05, (n - last) / 1000)); last = n; requestAnimationFrame(loop); });
    setInterval(() => { if (document.hidden) { ui.step(.05); last = performance.now(); } }, 1000);
    ui.boot(); window.__ready = true;
    note('The 3D scene could not start (' + (e?.message || e) + '), so the page runs without it.');
  } catch (e2) { console.error(e2); note('The page could not start: ' + (e2?.message || e2) + '.'); }
}
