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
  '--window-size=1700,1050', '--force-device-scale-factor=2', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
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
await send('Emulation.setDeviceMetricsOverride', { width: 1700, height: 1050, deviceScaleFactor: 2, mobile: false });
await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
await send('Page.navigate', { url: URL });
for (let i = 0; i < 100; i++) { if (await ev('!!(window.gv && gv.state.doc && gv.state.vis)')) break; await sleep(200); }
await sleep(2500);
console.log(await ev(`JSON.stringify({ds: gv.state.doc.meta.name, peaks: gv.state.vis.peaks, saddles: gv.state.vis.saddles})`));

const panelMode = async (on) => {
  await send('Emulation.setDeviceMetricsOverride', { width: 1700, height: on ? 2000 : 1050, deviceScaleFactor: 2, mobile: false });
  await ev(`(() => { for (const d of document.querySelectorAll('details[data-sec]')) d.open = ${on} ? !!d.querySelector('#profile') : true; document.querySelector('aside').style.width = ${on} ? '620px' : ''; return true; })()`);
  if (on) await ev(`(() => { const s = document.getElementById('profileShow'); if (s) { s.value = '8'; s.dispatchEvent(new Event('change')); } return true; })()`);
};
const panelShot = async (name) => {
  await sleep(800);
  await ev(`document.getElementById('profile').scrollIntoView({block: 'start'})`);
  await shot(name, '#profile');
};
await shot('viewer_overview.png');
const j = await ev('gv.state.vis.saddles.indexOf(33)');
await ev(`gv.view.select({kind: 'saddle', index: ${j}})`);
await shot('viewer_saddle33.png');
await panelMode(true);
await panelShot('panel_saddle33.png');
const j2 = await ev('gv.state.vis.saddles.indexOf(57)');
await ev(`gv.view.select({kind: 'saddle', index: ${j2}})`);
await panelShot('panel_saddle57.png');
const p = await ev('gv.state.vis.peaks.indexOf(15)');
await ev(`gv.view.select({kind: 'peak', index: ${p}})`);
await panelShot('panel_peak15.png');
await panelMode(false);
await ev('gv.view.select(null)');
await ev(`gv.setMode('parallel')`);
await shot('viewer_parallel.png');
await ev(`gv.setMode('height')`);
await shot('viewer_height.png');
ws.close(); br.kill();
