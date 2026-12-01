// Screenshot the malaria case study (talk, case study 2): the flat spine (bands) and the height view.
//
//   python3 web/serve.py 8138 &            # from the repo root
//   node report/talk/screenshots_malaria.mjs report/talk/fig
//   python3 report/talk/make_malaria_case_figure.py
//
// Settings as in the malaria report: threshold 0.19 (the viewer's initial one), style "as in the paper's
// Fig. 1", arcs of merged peaks off, contour size 0.7; height view with slopes "solid mountain".
// Writes cs_malaria_bands.png / _height.png and, for labelling, the peak positions (.json).
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const OUT = process.argv[2] || 'report/talk/fig';
const BASE = 'http://127.0.0.1:8138/?debug';
const BRAVE = '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser';
const prof = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'brave-'));
const br = spawn(BRAVE, ['--headless=new', '--remote-debugging-port=9334', `--user-data-dir=${prof}`,
  '--window-size=1600,1000', '--force-device-scale-factor=2', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--no-first-run', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let tabs;
for (let i = 0; i < 50; i++) {
  try { tabs = await (await fetch('http://127.0.0.1:9334/json')).json(); if (tabs.some((t) => t.type === 'page')) break; } catch {}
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
  await sleep(1500);
  const b = await ev(`(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return {x:r.x,y:r.y,w:r.width,h:r.height}; })()`);
  const r = await send('Page.captureScreenshot', { format: 'png', clip: { x: b.x, y: b.y, width: b.w, height: b.h, scale: 1 }, captureBeyondViewport: true });
  writeFileSync(join(OUT, name), Buffer.from(r.result.data, 'base64'));
  console.log('wrote', name);
};
// peak positions (CSS px inside the section; the screenshot is at 2x)
const positions = (name, viewExpr, sel) => ev(`(() => {
  const v = ${viewExpr}, vis = gv.state.vis, sec = document.querySelector('${sel}').getBoundingClientRect();
  const cv = v.renderer.domElement.getBoundingClientRect();
  const P = (node) => { const p = v.nodeScreenPosition(node); return [p.x + cv.x - sec.x, p.y + cv.y - sec.y]; };
  return JSON.stringify({ w: sec.width, h: sec.height, threshold: gv.state.threshold,
    peaks: vis.peaks.map((id, i) => ({ id, xy: P({kind: 'peak', index: i}) })) });
})()`).then((s) => { writeFileSync(join(OUT, name), s); console.log('wrote', name); });

await send('Page.enable'); await send('Runtime.enable');
await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
await send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1000, deviceScaleFactor: 2, mobile: false });
await send('Page.navigate', { url: `${BASE}#malaria` });
for (let i = 0; i < 150; i++) { if (await ev(`!!(window.gv && gv.state.doc && gv.state.vis && gv.state.doc.meta.name === 'malaria')`)) break; await sleep(200); }
await ev(`(() => { localStorage.clear(); document.body.classList.add('hide-data', 'hide-side'); window.dispatchEvent(new Event('resize')); return true; })()`);
await sleep(2500);
await ev(`(() => {
  const set = (id, v, evName) => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event(evName)); };
  set('style', 'fig1', 'change');
  const arcs = document.getElementById('arcs'); if (arcs.checked) arcs.click();
  set('scale', '0.7', 'input');
  return true; })()`);
console.log(await ev(`JSON.stringify({threshold: gv.state.threshold, peaks: gv.state.vis.peaks.length, saddles: gv.state.vis.saddles.length})`));

await shot('cs_malaria_bands.png', '#spine');
await positions('cs_malaria_bands.json', 'gv.view', '#spine');

await ev(`gv.setMode('height')`);
await sleep(2500);
await ev(`(() => { const s = document.getElementById('heightShape'); s.value = 'solid'; s.dispatchEvent(new Event('change')); return true; })()`);
await shot('cs_malaria_height.png', '#spineH');
await positions('cs_malaria_height.json', 'gv.heightView', '#spineH');

ws.close(); br.kill();
