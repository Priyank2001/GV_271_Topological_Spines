// Peak profile statistics (src/profile.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import { profileColumns, peakProfile, peakSaddleTop, orderRows, reading, peakReading, PROFILE_BINS, STRONG_D } from '../src/profile.js';

// Six points in 2-D: peak 0 owns the first three (x1 high, x2 like everyone), peak 1 the rest.
function fixture() {
  const enc = (xs, lo, hi) => {                       // the coords file's uint16-base64 encoding
    let s = '';
    for (const x of xs) { const u = Math.round(((x - lo) / (hi - lo)) * 65535); s += String.fromCharCode(u & 255, u >> 8); }
    return btoa(s);
  };
  const x1 = [9, 10, 11, 0, 1, 2], x2 = [0, 5, 10, 0, 5, 10];
  const doc = {
    meta: { num_points: 6, kind: 'points', value_range: [0, 1] },
    data: { values: Float32Array.from([1, 0.9, 0.8, 0.5, 0.4, 0.3]) },
    region: [0, 0, 0, 1, 1, 1],
  };
  const coords = { num_points: 6, axes: [
    { name: 'x1', min: 0, max: 11, data: enc(x1, 0, 11) },
    { name: 'x2', min: 0, max: 10, data: enc(x2, 0, 10) },
  ] };
  const vis = { peaks: [0, 1], owner: Int32Array.from([0, 1]) };
  return { doc, coords, vis };
}

test('a peak region: its size, medians and ranges in the original units', () => {
  const { doc, coords, vis } = fixture();
  const { columns } = profileColumns(doc, coords);
  const p = peakProfile(columns, doc, vis, 0);
  assert.equal(p.n, 3);
  assert.equal(p.total, 6);
  const x1 = p.rows.find((r) => r.label === 'x1');
  assert.ok(Math.abs(x1.median - 10) < 0.01, `median ${x1.median}`);
  assert.ok(x1.q05 > 8.9 && x1.q95 < 11.01);
  assert.equal(x1.hist.length, PROFILE_BINS);
  assert.equal(x1.hist.reduce((a, b) => a + b, 0), 3);
});

test('the dimension that sets a peak apart comes first', () => {
  const { doc, coords, vis } = fixture();
  const { columns } = profileColumns(doc, coords);
  const p = peakProfile(columns, doc, vis, 0);
  const x1 = p.rows.find((r) => r.label === 'x1'), x2 = p.rows.find((r) => r.label === 'x2');
  assert.ok(x1.d > 0.9, `x1 effect size ${x1.d}`);          // peak 0 sits high on x1
  assert.ok(Math.abs(x2.d) < 0.01, `x2 effect size ${x2.d}`); // and like everyone on x2
  const shown = orderRows(p.rows);
  assert.equal(shown[0].kind, 'value');                       // the value always first
  assert.equal(shown[1].label, 'x1');
  assert.equal(orderRows(p.rows, { limit: 1 }).length, 2);    // value + 1 coordinate
  assert.deepEqual(orderRows(p.rows, { sort: 'order' }).map((r) => r.label).slice(1), ['x1', 'x2']);
});

// Meanings from the coords file (axis.meaning): what a row says about the peak.
function withMeanings() {
  const f = fixture();
  f.coords.axes[0].meaning = { text: 'tracks psi', low: 'psi near 0: helical', high: 'psi near 150: extended',
                               low_tag: 'helical psi', high_tag: 'extended psi' };
  f.coords.axes[1].meaning = { text: 'a bond, nearly constant' };     // no ends: nothing to read
  return f;
}

test('a row with a meaning reads as the end its region leans to, only for a large effect', () => {
  const { doc, coords, vis } = withMeanings();
  const { columns } = profileColumns(doc, coords);
  const hi = peakProfile(columns, doc, vis, 0).rows.find((r) => r.label === 'x1');   // d > 0.9
  assert.equal(hi.meaning.text, 'tracks psi');
  assert.deepEqual(reading(hi), { side: 'high', text: 'psi near 150: extended', tag: 'extended psi' });
  const lo = peakProfile(columns, doc, vis, 1).rows.find((r) => r.label === 'x1');   // d < -0.9
  assert.equal(reading(lo).tag, 'helical psi');
  assert.equal(reading({ ...hi, d: STRONG_D - 0.01 }), null);                         // small effect: no claim
  const x2 = peakProfile(columns, doc, vis, 0).rows.find((r) => r.label === 'x2');
  assert.equal(reading({ ...x2, d: 2 }), null);                                       // no ends in the meaning
  assert.equal(reading({ ...x2, meaning: null, d: 2 }), null);                        // no meaning at all
});

test('the peak summary lists distinct tags, strongest first, and is empty without a signature', () => {
  const rows = [
    { kind: 'value', d: 5, meaning: null },
    { kind: 'coord', d: -1.1, meaning: { text: 'a', low: 'psi 0', low_tag: 'helical psi' } },
    { kind: 'coord', d: -2.0, meaning: { text: 'b', low: 'psi -5', low_tag: 'helical psi' } },
    { kind: 'coord', d: 1.5, meaning: { text: 'c', high: 'phi -150', high_tag: 'extended phi' } },
    { kind: 'coord', d: 0.3, meaning: { text: 'd', high: 'x', high_tag: 'weak' } },
  ];
  assert.deepEqual(peakReading(rows), ['helical psi', 'extended phi']);
  assert.deepEqual(peakReading(rows, { max: 1 }), ['helical psi']);
  assert.deepEqual(peakReading(rows.map((r) => ({ ...r, d: r.d / 10 }))), []);
});

test('only above its saddle: the region keeps the points above the highest saddle of the peak', () => {
  const { doc, coords, vis } = fixture();
  doc.saddles = [{ value: 0.85 }, { value: 0.2 }];
  const v = { ...vis, saddles: [0, 1], saddleEnds: [[0, 1], [1, 1]] };      // a self-loop saddle does not count
  assert.equal(peakSaddleTop(doc, v, 0), 0.85);
  assert.equal(peakSaddleTop(doc, v, 1), 0.85);
  assert.equal(peakSaddleTop(doc, { ...v, saddleEnds: [[1, 1], [1, 1]] }, 0), null);
  const { columns } = profileColumns(doc, coords);
  const p = peakProfile(columns, doc, v, 0, { above: 0.85 });                 // f = 1, 0.9 stay; 0.8 goes
  assert.equal(p.n, 2);
  assert.equal(p.total, 6);
  const x1 = p.rows.find((r) => r.label === 'x1');
  assert.ok(Math.abs(x1.median - 9.5) < 0.01, `median ${x1.median}`);
  assert.equal(peakProfile(columns, doc, v, 0, { above: null }).n, 3);        // off: the whole region
});

test('features beside the coordinates are profile rows; untagged readings stay out of the summary', () => {
  const { doc, coords, vis } = fixture();
  const enc = (xs) => btoa(xs.map((x) => { const u = Math.round(x / 5 * 65535); return String.fromCharCode(u & 255, u >> 8); }).join(''));
  coords.features = [{ name: 'CD79A', min: 0, max: 5, data: enc([5, 4, 5, 0, 0, 1]),
                       meaning: { text: 'marker gene of B cell', high: 'CD79A high: B cell marker', high_tag: 'B cell markers' } }];
  coords.axes[0].meaning = { text: 'a PC', high: 'leans to the + side' };              // a contrast: no tag
  const { columns } = profileColumns(doc, coords);
  const f = columns.find((c) => c.label === 'CD79A');
  assert.equal(f.kind, 'feature');
  const p = peakProfile(columns, doc, vis, 0);
  const row = p.rows.find((r) => r.label === 'CD79A');
  assert.ok(row.d > 0.8 && Math.abs(row.median - 5) < 0.01);
  assert.equal(reading(p.rows.find((r) => r.label === 'x1')).tag, null);               // shown on its row only
  assert.deepEqual(peakReading(p.rows), ['B cell markers']);
});

test('d compares the region with the other points, so a region that is most of the data keeps its signal', () => {
  // ten points: the first eight are the region (x = 1), the other two have x = 0
  const n = 10, x = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0];
  const enc = btoa(x.map((v) => String.fromCharCode(v ? 255 : 0, v ? 255 : 0)).join(''));
  const doc = { meta: { num_points: n, kind: 'points', value_range: [0, 1] },
                data: { values: Float32Array.from(x.map((v, i) => 1 - i / 20)) }, region: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1] };
  const coords = { num_points: n, axes: [{ name: 'x', min: 0, max: 1, data: enc }] };
  const { columns } = profileColumns(doc, coords);
  const r = peakProfile(columns, doc, { peaks: [0, 1], owner: Int32Array.from([0, 1]) }, 0).rows.find((q) => q.label === 'x');
  // mean 1 against the rest's 0, over the all-points sd of 0.4: d = 2.5 (against all points it would be 0.5)
  assert.ok(Math.abs(r.d - 2.5) < 1e-6, `d ${r.d}`);
  const all = { peaks: [0], owner: Int32Array.from([0, 0]) };                 // one region holds everything
  assert.equal(peakProfile(columns, doc, all, 0).rows.find((q) => q.label === 'x').d, 0);
});
