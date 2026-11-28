// Run from the repo root:  node --test web/tests
// Paper-style spine (src/contours.js): a saddle whose value the isovalue thinning dropped must still be
// reached by the contour of its peak at the nearest drawn level above it, not pinch off short of it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { simplify } from '../src/simplify.js';
import { regionHistograms, buildContours, spineScale } from '../src/contours.js';

// Peak 0 (global maximum) with two children, peaks 1 and 2. Saddle A joins 0-1 at 0.605 and saddle B
// joins 0-2 at 0.600. The levels keep 0.605 and drop 0.600 (closer than the 0.02 gap), so B has no
// contour of its own.
const doc = {
  meta: { value_range: [0, 1], dimensions: 2 },
  peaks: [
    { value: 1.0, persistence: null, parent: -1, size: 5 },
    { value: 0.8, persistence: 0.2, parent: 0, size: 4 },
    { value: 0.8, persistence: 0.2, parent: 0, size: 4 },
  ],
  saddles: [
    { value: 0.605, peaks: [0, 1], persistence: 0.195 },
    { value: 0.6, peaks: [0, 2], persistence: 0.2 },
  ],
  // one point per voxel-like sample: region = owning peak, values as given
  region: [0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2],
  data: { values: [0.95, 0.9, 0.85, 0.7, 0.62, 0.79, 0.6, 0.5, 0.79, 0.6, 0.5] },
};
const peakXY = [[0, 0], [-1, 0.5], [1, 0.5]];
const saddleXY = [[-0.5, 0.25], [0.5, 0.25]];

test('a saddle without its own isovalue is reached by the contour of the level just above it', () => {
  const vis = simplify(doc, 0);
  const h = regionHistograms(doc, vis);
  const sc = spineScale(doc, vis, h, 'saddle');
  const out = buildContours(doc, vis, h, peakXY, saddleXY, {
    rs: 0.02 / sc.ref, exponent: 1, gap: 0.02, shape: 'paper',
    colorOf: () => [0.5, 0.5, 0.5], bg: [1, 1, 1], edge: [0, 0, 0], z0: 0, zRange: 1,
  });
  assert.ok(out.levels.includes(0.605), `level 0.605 is drawn (levels: ${out.levels})`);
  assert.ok(!out.levels.includes(0.6), 'the saddle value 0.6 is not a level of its own');

  // Peak 0's band at 0.605 runs down its link to saddle B and pinches to a point there.
  const band = out.shapes.find((sh) => sh.i === 0 && Math.abs(sh.c - 0.605) < 1e-12);
  assert.ok(band, 'peak 0 has a band at 0.605');
  const [bx, by] = saddleXY[1];
  let nearest = Infinity;
  for (let k = band.start * 9; k < band.end * 9; k += 3) {
    nearest = Math.min(nearest, Math.hypot(out.positions[k] - bx, out.positions[k + 1] - by));
  }
  assert.ok(nearest < 1e-9, `band reaches saddle B (gap ${nearest.toExponential(2)})`);
});
