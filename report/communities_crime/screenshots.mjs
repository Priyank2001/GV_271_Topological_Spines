// Drive headless Brave over CDP and screenshot the viewer for pbmc3k_types.
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const OUT = process.argv[2];
const BASE = 'http://127.0.0.1:8137/?debug';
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
const hidePanels = () => ev(`(() => { document.body.classList.add('hide-data', 'hide-side'); window.dispatchEvent(new Event('resize')); return true; })()`);
const setStyle = (v) => ev(`(() => { const s = document.getElementById('style'); s.value = '${v}'; s.dispatchEvent(new Event('change')); return s.value; })()`);
const setThreshold = (t) => ev(`(async () => { const m = await import('/src/persistencePlot.js'); const s = document.getElementById('threshold');
  s.value = String(m.thresholdToSlider(${t}, gv.state.tmax)); s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change'));
  return document.getElementById('thresholdOut').textContent + ' | ' + gv.state.vis.peaks.length + ' peaks'; })()`);
const positions = (name) => ev(`(() => {
  const v = gv.view, vis = gv.state.vis, sec = document.getElementById('spine').getBoundingClientRect();
  const cv = v.renderer.domElement.getBoundingClientRect();
  const P = (node) => { const p = v.nodeScreenPosition(node); return [p.x + cv.x - sec.x, p.y + cv.y - sec.y]; };
  return JSON.stringify({ w: sec.width, h: sec.height,
    peaks: vis.peaks.map((id, i) => ({ id, xy: P({kind: 'peak', index: i}) })),
    saddles: vis.saddles.map((id, i) => ({ id, xy: P({kind: 'saddle', index: i}) })) });
})()`).then((s) => writeFileSync(join(OUT, name), s));
const viewport = (w, h) => send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 2, mobile: false });
const goto = async (hash, panels = true) => {
  await send('Page.navigate', { url: 'about:blank' }); await sleep(300);
  await send('Page.navigate', { url: `${BASE}#${hash}` });
  const id = hash.split(':')[0];
  for (let i = 0; i < 150; i++) { if (await ev(`!!(window.gv && gv.state.doc && gv.state.vis && gv.state.doc.meta.name === '${id}')`)) break; await sleep(200); }
  await ev(`(() => { localStorage.clear(); document.body.classList.toggle('hide-data', ${!panels}); document.body.classList.toggle('hide-side', ${!panels}); window.dispatchEvent(new Event('resize')); return true; })()`);
  await sleep(2500);
  console.log(hash, await ev(`JSON.stringify({peaks: gv.state.vis.peaks.length, saddles: gv.state.vis.saddles.length})`));
};
const panelMode = async (on) => {
  await viewport(1700, on ? 2000 : 1050);
  await ev(`(() => { for (const d of document.querySelectorAll('details[data-sec]')) d.open = ${on} ? !!d.querySelector('#profile') : true;
    document.querySelector('aside').style.width = ${on} ? '620px' : ''; const s = document.getElementById('profileShow'); if (s) { s.value = '8'; s.dispatchEvent(new Event('change')); } return true; })()`);
};
await send('Page.enable'); await send('Runtime.enable');
await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'light' }] });
await viewport(1500, 1000);
await goto('communities_crime', false);
for (const st of ['nddav', 'fig1']) { await setStyle(st); await shot(`cc_spine_${st}.png`, '#spine'); await positions(`cc_spine_${st}.json`); }
await viewport(1700, 1050);
await goto('communities_crime', true); await setStyle('nddav');
await shot('cc_overview.png');
for (const sid of [24, 60]) {
  const j = await ev(`gv.state.vis.saddles.indexOf(${sid})`);
  console.log('saddle', sid, 'visible index', j);
  await ev(`gv.view.select({kind: 'saddle', index: ${j}})`);
  await panelMode(false); await shot(`cc_viewer_saddle${sid}.png`);
  await panelMode(true); await sleep(800);
  await ev(`document.getElementById('profile').scrollIntoView({block: 'start'})`);
  await shot(`cc_panel_saddle${sid}.png`, '#profile');
  await panelMode(false);
}
ws.close(); br.kill();
