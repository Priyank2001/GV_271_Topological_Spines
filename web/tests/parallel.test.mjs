// Tests the parallel-coordinates principal-component axes (parallel.js, parallelView.js):
// the components, the axes drawn at the start (PC1-PC3 and f), and sorting by variance.
// Run from the repo root:  node --import ./web/tests/register.mjs --test web/tests
import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.window = { devicePixelRatio: 1 };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.requestAnimationFrame = () => 0;      // no frame loop: the tests call flush by hand

const PC = await import('../src/parallel.js');
const { ParallelView } = await import('../src/parallelView.js');

const W = 800, H = 600;

/** A deterministic uniform generator in [0, 1). */
function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
}

/** A coords file (base64 little-endian uint16 per axis, as web/build_data.py writes). */
function coordsFile(names, cols, meanings = {}) {
  const n = cols[0].length;
  const axes = names.map((name, a) => {
    const x = cols[a];
    let min = Infinity, max = -Infinity;
    for (const v of x) { if (v < min) min = v; if (v > max) max = v; }
    const buf = Buffer.alloc(2 * n);
    for (let i = 0; i < n; i++) buf.writeUInt16LE(Math.round(((x[i] - min) / (max - min || 1)) * 65535), 2 * i);
    return { name, min, max, data: buf.toString('base64'), ...(meanings[name] ? { meaning: meanings[name] } : {}) };
  });
  return { num_points: n, axes };
}

/**
 * Five coordinates listed smallest variance first: e (sd 0.1), d (0.5), c (1), b and a (3,
 * almost the same direction). Two peaks split by the sign of a.
 */
function fixture(name = 'toy') {
  const n = 600, r = rng(7);
  const u = () => 2 * r() - 1;
  const cols = [[], [], [], [], []];
  const values = [], region = [];
  for (let i = 0; i < n; i++) {
    const t = u(), e = 0.1 * u(), d = 0.5 * u(), c = u(), b = 3 * t + 0.3 * u(), a = 3 * t + 0.3 * u();
    [e, d, c, b, a].forEach((x, k) => cols[k].push(x));
    values.push(1 - Math.abs(Math.abs(a) - 2) / 5);
    region.push(a < 0 ? 0 : 1);
  }
  const doc = { meta: { name, kind: 'pointcloud', num_points: n, value_range: [Math.min(...values), Math.max(...values)] },
                data: { values }, region, peaks: [{ value: 0.9 }, { value: 1 }] };
  const vis = { peaks: [0, 1], owner: Int32Array.from([0, 1]) };
  const meanings = { a: { text: 'tracks phi (R² 0.73)', low_tag: 'alpha phi', high_tag: 'beta phi' },
                     b: { text: 'tracks psi', low_tag: 'helical psi', high_tag: 'extended psi' } };
  return { doc, vis, coords: coordsFile(['e', 'd', 'c', 'b', 'a'], cols, meanings) };
}

function view() {
  const overlay = { style: {}, width: 0, height: 0, addEventListener() {}, remove() {},
                    getBoundingClientRect: () => ({ left: 0, top: 0, width: W, height: H }) };
  const renderer = { domElement: { style: {}, remove() {} }, setPixelRatio() {}, setSize() {}, setClearColor() {},
                     render() {}, dispose() {} };
  const container = { clientWidth: W, clientHeight: H, appendChild() {} };
  const axesSeen = [];
  const pv = new ParallelView(container, { onAxes: (a) => axesSeen.push(a) }, { renderer, overlay });
  pv.setTheme({ bg: [1, 1, 1], text: '#000', muted: '#666', accent: '#00f', context: '#999' });
  return { pv, axesSeen };
}

function load(pv, { doc, vis, coords }) {
  pv.setGraph(doc); pv.setCoords(coords); pv.setVisible(vis); pv.setActive(true); pv.flush();
}

const corr = (x, y) => {
  const n = x.length, mx = x.reduce((s, v) => s + v, 0) / n, my = y.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; syy += (y[i] - my) ** 2; }
  return sxy / Math.sqrt(sxx * syy);
};

test('pcaColumns: components in [0, 1], largest share first, shares of every coordinate', () => {
  const { doc, coords } = fixture();
  const { columns } = PC.baseColumns(doc, coords);
  const pcs = PC.pcaColumns(columns);
  assert.equal(pcs.length, 5);
  assert.deepEqual(pcs.map((c) => c.key), ['pc:0', 'pc:1', 'pc:2', 'pc:3', 'pc:4']);
  assert.ok(pcs.every((c) => c.kind === 'pca' && Math.min(...c.v) === 0 && Math.max(...c.v) === 1));
  for (let k = 1; k < pcs.length; k++) assert.ok(pcs[k - 1].share >= pcs[k].share);
  assert.ok(pcs[0].share > 0.9, `PC1 carries a and b: ${pcs[0].share}`);
  assert.match(pcs[0].attrs, /^\+[ab] \+[ab]$/);
  const coordCols = columns.filter((c) => c.kind === 'coord');
  assert.ok(Math.abs(coordCols.reduce((s, c) => s + c.share, 0) - 1) < 1e-9);
  assert.ok(coordCols.find((c) => c.label === 'a').share > coordCols.find((c) => c.label === 'e').share);
});

test('pcaColumns: inputs that already are components come back as themselves (covariance, not correlation)', () => {
  // uncorrelated columns: a correlation PCA would give every component 1/d of the variance
  const n = 800, r = rng(3), sd = [0.2, 4, 1, 2.5];
  const cols = sd.map(() => []);
  for (let i = 0; i < n; i++) sd.forEach((s, k) => cols[k].push(s * (2 * r() - 1)));
  const doc = { meta: { name: 'pcs', kind: 'pointcloud', num_points: n }, data: { values: cols[0].map(() => 0.5) } };
  const { columns } = PC.baseColumns(doc, coordsFile(['p4', 'p1', 'p3', 'p2'], cols));
  const pcs = PC.pcaColumns(columns);
  const byLabel = (l) => columns.find((c) => c.label === l);
  assert.ok(Math.abs(corr(pcs[0].v, byLabel('p1').v)) > 0.98);
  assert.ok(Math.abs(corr(pcs[1].v, byLabel('p2').v)) > 0.98);
  assert.ok(Math.abs(pcs[0].share - byLabel('p1').share) < 0.03);
});

test('pcaColumns: three or fewer coordinates get no components', () => {
  const { doc } = fixture();
  const coords = coordsFile(['x', 'y', 'z'], [[0, 1, 2], [2, 0, 1], [1, 1, 0]]);
  const small = { ...doc, meta: { ...doc.meta, num_points: 3 }, data: { values: [0, 1, 0.5] } };
  assert.deepEqual(PC.pcaColumns(PC.baseColumns(small, coords).columns), []);
});

test('defaultHidden and axisOrder', () => {
  const { doc, coords } = fixture();
  const { columns } = PC.baseColumns(doc, coords);
  const all = [...PC.pcaColumns(columns), ...columns];
  const hidden = PC.defaultHidden(all);
  const shown = [...all.map((c) => c.key), 'peak'].filter((k) => !hidden.has(k));
  assert.deepEqual(shown, ['pc:0', 'pc:1', 'pc:2', 'value']);
  assert.equal(PC.defaultHidden(columns).size, 0, 'no components: everything is drawn');
  assert.deepEqual(PC.axisOrder(all, false).slice(5), ['c:e', 'c:d', 'c:c', 'c:b', 'c:a', 'value']);
  const sorted = PC.axisOrder(all, true);
  assert.deepEqual(sorted.slice(0, 5), ['pc:0', 'pc:1', 'pc:2', 'pc:3', 'pc:4']);
  assert.deepEqual(new Set(sorted.slice(5, 7)), new Set(['c:a', 'c:b']));
  assert.deepEqual(sorted.slice(7), ['c:c', 'c:d', 'c:e', 'value']);
});

test('view: a dataset starts with PC1-PC3 and f; the menu lists coordinates by variance', () => {
  const { pv, axesSeen } = view();
  const fx = fixture();
  load(pv, fx);
  assert.equal(pv.order.join(), 'pc:0,pc:1,pc:2,value');
  assert.equal(pv.bufA, 4);
  const menu = axesSeen.at(-1);
  assert.deepEqual(menu.filter((a) => a.shown).map((a) => a.key), ['pc:0', 'pc:1', 'pc:2', 'value']);
  const dims = menu.filter((a) => a.kind === 'coord').map((a) => a.key);
  assert.deepEqual(dims.slice(2), ['c:c', 'c:d', 'c:e']);
  assert.ok(menu.find((a) => a.key === 'pc:0').share > 0.9 && menu.find((a) => a.key === 'peak').share === null);

  // sorting off: the file's order; nothing drawn moves
  pv.setSortByVariance(false);
  assert.deepEqual(axesSeen.at(-1).filter((a) => a.kind === 'coord').map((a) => a.key), ['c:e', 'c:d', 'c:c', 'c:b', 'c:a']);
  assert.equal(pv.order.join(), 'pc:0,pc:1,pc:2,value');

  // a coordinate shown again goes after the components, before f
  pv.setSortByVariance(true);
  pv.setAxisShown('c:c', true); pv.setAxisShown('peak', true); pv.flush();
  assert.equal(pv.order.join(), 'pc:0,pc:1,pc:2,c:c,value,peak');

  // the same dataset by another method keeps the choice; the default button goes back
  pv.setGraph({ ...fx.doc }); pv.setCoords(fx.coords); pv.setVisible(fx.vis); pv.flush();
  assert.ok(pv.order.includes('c:c'));
  pv.showDefaultAxes(); pv.flush();
  assert.equal(pv.order.join(), 'pc:0,pc:1,pc:2,value');

  // another dataset starts afresh
  pv.showAllAxes(); pv.flush();
  load(pv, fixture('other'));
  assert.equal(pv.order.join(), 'pc:0,pc:1,pc:2,value');
});

test('pcSemantics: attribute names, what they mean, and what high and low values stand for', () => {
  const loadings = [
    { label: 'a', weight: 0.8, text: 'tracks phi (R² 0.73)', lowTag: 'alpha phi', highTag: 'beta phi' },
    { label: 'b', weight: -0.5, text: 'tracks psi', lowTag: 'helical psi', highTag: 'extended psi' },
    { label: 'c', weight: 0.3, text: null, lowTag: null, highTag: null },
  ];
  const s = PC.pcSemantics('PC1', 0.66, loadings);
  assert.equal(s.attrs, '+a −b');
  assert.equal(s.sense, 'tracks phi');
  assert.equal(s.high, 'beta phi; helical psi', 'a negative loading takes the low tag for the high end');
  assert.equal(s.low, 'alpha phi; extended psi');
  assert.match(s.description, /^PC1: 66\.0% of the variance\nmade mostly of\n  \+ a \(weight 0\.80\): tracks phi \(R² 0\.73\)\n  − b/);
  assert.match(s.description, /\n  \+ c \(weight 0\.30\)\n/);
  const bare = PC.pcSemantics('PC2', 0.1, [{ label: 'x', weight: 1, text: null, lowTag: null, highTag: null }]);
  assert.equal(bare.attrs, '+x');
  assert.equal(bare.sense, null);
  assert.equal(bare.high, null);
});

test('pcaColumns: a component is named after its attributes and their meaning', () => {
  const { doc, coords } = fixture();
  const pcs = PC.pcaColumns(PC.baseColumns(doc, coords).columns);
  const pc1 = pcs[0];
  assert.deepEqual(new Set(pc1.loadings.slice(0, 2).map((r) => r.label)), new Set(['a', 'b']));
  assert.ok(pc1.loadings.every((r) => r.weight > 0), 'a and b rise together');
  assert.match(pc1.attrs, /^\+[ab] \+[ab]$/);
  assert.match(pc1.sense, /^tracks (phi|psi)$/);
  assert.equal(new Set(pc1.high.split('; ')).size, 2);
  assert.ok(pc1.high.includes('beta phi') && pc1.high.includes('extended psi'));
  assert.ok(pc1.low.includes('alpha phi') && pc1.low.includes('helical psi'));
});

test('view: the menu carries each component\'s attributes; their lines take room at the top', () => {
  const { pv, axesSeen } = view();
  load(pv, fixture());
  const pc1 = axesSeen.at(-1).find((a) => a.key === 'pc:0');
  assert.match(pc1.attrs, /^\+[ab] \+[ab]$/);
  assert.match(pc1.description, /^PC1: \d+\.\d% of the variance\n/);
  const coordA = axesSeen.at(-1).find((a) => a.key === 'c:a');
  assert.equal(coordA.description, 'tracks phi (R² 0.73)');
  const value = pv.columns().find((c) => c.key === 'value'), top = value.v.indexOf(Math.max(...value.v));
  const yTopWithPcs = pv.yPx(value, top);
  pv.showAllAxes(); for (const a of pv.axes()) if (a.kind === 'pca') pv.setAxisShown(a.key, false);
  pv.flush();
  assert.ok(yTopWithPcs > pv.yPx(value, top), 'no component drawn: the plot starts higher');
});
