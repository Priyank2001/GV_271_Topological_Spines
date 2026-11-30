// Drive headless Brave over CDP and screenshot the viewer for pbmc3k_types.
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const OUT = process.argv[2];
const URL = 'http://127.0.0.1:8137/?debug#pbmc3k_types';
const BRAVE = '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser';
const prof = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'brave-'));
const br = spawn(BRAVE, ['--headless=new', '--remote-debugging-port=9333', `--user-data-dir=${prof}`,
  '--window-size=1500,1000', '--force-device-scale-factor=2', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--no-first-run', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let tabs;
for (let i = 0; i < 50; i++) {
  try { tabs = await (await fetch('http://127.0.0.1:9333/json')).json(); if (tabs.some((t) => t.type === 'page')) break; } catch {}
  await sleep(200);
}
const ws = new WebSocket(tabs.find((t) => t.type === 'page').webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
ws.addEventListener('message', (e) => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => {
  const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.result?.exceptionDetails) console.error('ERR', expr.slice(0, 80), JSON.stringify(r.result.exceptionDetails).slice(0, 400));
  return r.result?.result?.value;
};
const shot = async (name, sel) => {
  await sleep(1200);
  let clip;
  if (sel) {
    const b = await ev(`(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return {x:r.x,y:r.y,w:r.width,h:r.height}; })()`);
    clip = { x: b.x, y: b.y, width: b.w, height: b.h, scale: 1 };
  }
  const r = await send('Page.captureScreenshot', { format: 'png', ...(clip ? { clip } : {}), captureBeyondViewport: !!clip });
  writeFileSync(join(OUT, name), Buffer.from(r.result.data, 'base64'));
  console.log('wrote', name);
};

await send('Page.enable'); await send('Runtime.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1500, height: 1000, deviceScaleFactor: 2, mobile: false });
await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
await send('Page.navigate', { url: URL });
for (let i = 0; i < 100; i++) { if (await ev('!!(window.gv && gv.state.doc && gv.state.vis)')) break; await sleep(200); }
await sleep(2500);
console.log(await ev(`JSON.stringify({ds: gv.state.doc.meta.name, peaks: gv.state.vis.peaks, saddles: gv.state.vis.saddles})`));

const hidePanels = () => ev(`(() => { document.body.classList.add('hide-data', 'hide-side'); window.dispatchEvent(new Event('resize')); return true; })()`);
const setStyle = (v) => ev(`(() => { const s = document.getElementById('style'); s.value = '${v}'; s.dispatchEvent(new Event('change')); return s.value; })()`);
const setThreshold = (t) => ev(`(async () => { const m = await import('/src/persistencePlot.js'); const s = document.getElementById('threshold');
  s.value = String(m.thresholdToSlider(${t}, gv.state.tmax)); s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change'));
  return document.getElementById('thresholdOut').textContent + ' | ' + gv.state.vis.peaks.length + ' peaks'; })()`);
const setHeight = (on) => ev(`(() => { const c = document.getElementById('height'); if (c.checked !== ${on}) c.click(); return c.checked; })()`);
const positions = (name) => ev(`(() => {
  const v = gv.view, vis = gv.state.vis, sec = document.getElementById('spine').getBoundingClientRect();
  const cv = v.renderer.domElement.getBoundingClientRect();
  const P = (node) => { const p = v.nodeScreenPosition(node); return [p.x + cv.x - sec.x, p.y + cv.y - sec.y]; };
  return JSON.stringify({ w: sec.width, h: sec.height,
    peaks: vis.peaks.map((id, i) => ({ id, xy: P({kind: 'peak', index: i}) })),
    saddles: vis.saddles.map((id, i) => ({ id, xy: P({kind: 'saddle', index: i}) })) });
})()`).then((s) => writeFileSync(join(OUT, name), s));
await hidePanels(); await sleep(800);
for (const st of ['nddav', 'fig1']) {
  await setStyle(st);
  await shot(`spine_${st}.png`, '#spine'); await positions(`spine_${st}.json`);
}
await setStyle('nddav');
const j = await ev('gv.state.vis.saddles.indexOf(33)');
await ev(`gv.view.select({kind: 'saddle', index: ${j}})`);
await shot('spine_nddav_saddle33.png', '#spine'); await positions('spine_nddav_saddle33.json');
await ev('gv.view.select(null)');
for (const t of [0.02, 0.06]) {
  console.log(await setThreshold(t));
  await shot(`spine_nddav_t${String(t).replace('.', '')}.png`, '#spine'); await positions(`spine_nddav_t${String(t).replace('.', '')}.json`);
}
ws.close(); br.kill();
