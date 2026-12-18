// Starts the dashboard. The chat does not depend on the picture: when the 3D scene cannot start (no WebGL, a
// graphics driver that gave up, a file that did not load), the page runs without it and says so.
const note = (text) => { const n = document.getElementById('nogl'); n.replaceChildren(text + ' '); const a = document.createElement('a'); a.href = '/'; a.textContent = 'Open the classic view'; n.append(a, '.'); n.className = 'note'; n.hidden = false; };
try {
  await import('./stage.js?v=16');
} catch (e) {
  console.error(e);
  if (window.__dashUI) note('The 3D scene stopped: ' + (e?.message || e) + '.');      // the chat had started already
  else try {
    const { initUI } = await import('./ui.js?v=16');
    const TOOLS = ['Web Search', 'Browser', 'Dark Web', 'Knowledge Base', 'Memory', 'Vision', 'Image Generation', 'Files', 'Projects', 'Tasks', 'System', 'Code Sandbox'];
    const COLOR = ['#48b4ff', '#48b4ff', '#48b4ff', '#a566ff', '#a566ff', '#86e07a', '#86e07a', '#ffae57', '#ffae57', '#ffae57', '#2fe0cb', '#2fe0cb'];
    const labels = TOOLS.map(() => document.createElement('div')); let reading = false;
    // where a cube would be: down the two edges of the window, so the tiles still have a side to open on
    const cube = (i) => { const left = i >= 6, row = left ? 11 - i : i; return { x: left ? 24 : innerWidth - 64, y: 90 + row * (innerHeight - 260) / 5, w: 40, h: 40 }; };
    const ui = initUI({ calm: true, id: (n) => TOOLS.indexOf(n), name: (i) => TOOLS[i], color: (n) => COLOR[Math.max(0, TOOLS.indexOf(n))], ink: () => '#ff1238', W: () => innerWidth, H: () => innerHeight,
      cube, label: (i) => labels[i], reading: () => reading, read: (v) => { reading = v; document.body.classList.toggle('reading', v); },
      core: () => ({ x: innerWidth / 2 - 80, y: innerHeight / 2 - 150, w: 160, h: 160 }), start() {}, stop() {}, think() {}, voice() {} });
    addEventListener('resize', () => ui.relayout());
    let last = performance.now(); requestAnimationFrame(function loop(n) { ui.step(Math.min(.05, (n - last) / 1000)); last = n; requestAnimationFrame(loop); });
    setInterval(() => { if (document.hidden) { ui.step(.05); last = performance.now(); } }, 1000);
    ui.boot(); window.__ready = true;
    note('The 3D scene could not start (' + (e?.message || e) + '), so the page runs without it.');
  } catch (e2) { console.error(e2); note('The page could not start: ' + (e2?.message || e2) + '.'); }
}
