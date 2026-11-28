// Peak profile: what the points of one peak's region look like, dimension by dimension.
//
// For every column of the field (the original coordinates x1..xd of a point cloud, or x, y, z
// of a grid voxel, and the value f; see ``baseColumns`` in parallel.js) it compares the points
// of the region with all points: a histogram of each, the region's median and 5-95 % range,
// and how far the region sits from the rest (``d``: the region's mean minus the mean of all other
// points, in units of the spread of all points, an effect size; comparing with the rest and not
// with all points keeps a region that is most of the data from washing out its own signal). Sorting by |d| puts first the dimensions that set
// this peak apart, which is what a user asks of a peak ("what characterises it?").
//
// Meanings: a coords file can say what each dimension stands for (``axis.meaning``: ``text``, and
// what its ``low`` / ``high`` values stand for, with short ``low_tag`` / ``high_tag`` names; written
// by pipeline/dimension_meaning.py). ``reading`` turns a row into a statement ("short here: helical
// psi") only when the effect is large (|d| >= STRONG_D); ``peakReading`` collects those statements
// into the peak's one-line summary. The numbers stay on screen: the meaning is how to read them.
//
// No drawing here (main.js draws the panel), so it can be tested on its own.

import { baseColumns, decodeAxis } from './parallel.js';

export const PROFILE_BINS = 24;
/** Effect size from which a row is called "strong" (Cohen's large effect) and its meaning is read. */
export const STRONG_D = 0.8;

/**
 * The columns of ``doc`` with the statistics of all points: mean, standard deviation and a
 * histogram over the normalised range [0, 1]. ``coords``: a parsed coords file or null.
 */
export function profileColumns(doc, coords = null) {
  const { columns, note } = baseColumns(doc, coords);
  // per-point features that are not coordinates (e.g. marker-gene expression beside principal
  // components): extra profile rows, kind 'feature'; not used for clustering
  const n = doc.meta.num_points;
  for (const a of coords?.features ?? []) {
    columns.push({ key: `f:${a.name}`, label: a.name, v: decodeAxis(a.data, n), lo: a.min, hi: a.max,
                   kind: 'feature', meaning: a.meaning ?? null });
  }
  for (const c of columns) {
    const n = c.v.length;
    let s = 0, s2 = 0;
    const hist = new Float64Array(PROFILE_BINS);
    for (let i = 0; i < n; i++) {
      const x = c.v[i];
      s += x; s2 += x * x;
      hist[Math.min(PROFILE_BINS - 1, Math.max(0, Math.floor(x * PROFILE_BINS)))]++;
    }
    c.mean = n ? s / n : 0;
    c.std = n ? Math.sqrt(Math.max(0, s2 / n - c.mean * c.mean)) : 0;
    c.hist = hist;
  }
  return { columns, note };
}

/** Value ``q`` (0..1) of the sorted array ``a`` (linear between neighbours). */
function quantile(a, q) {
  if (!a.length) return NaN;
  const x = q * (a.length - 1), i = Math.floor(x), f = x - i;
  return i + 1 < a.length ? a[i] * (1 - f) + a[i + 1] * f : a[i];
}

/**
 * The value of the highest visible saddle of visible peak ``k``: where its contour first joins
 * another peak's. Above it lies the part of the region that belongs to this peak alone (what the
 * spine draws inside the pinch). Null when the peak has no visible saddle.
 */
export function peakSaddleTop(doc, vis, k) {
  let top = null;
  vis.saddleEnds.forEach(([a, b], j) => {
    if ((a === k || b === k) && a !== b) {
      const v = doc.saddles[vis.saddles[j]].value;
      if (top === null || v > top) top = v;
    }
  });
  return top;
}

/**
 * Profile of visible peak ``k`` (index into ``vis.peaks``): its region's points in every column.
 * ``above``: only the region's points with f above this value (e.g. ``peakSaddleTop``); they are
 * then compared with all other points. For a function given as data (not a density) most of a
 * region is low ground that only drains to the peak; this profiles the peak itself.
 * Returns ``{ n, total, rows }``; each row: ``{ key, label, kind, lo, hi, hist, all, mean, median,
 * q05, q95, d, spread }`` with mean/median/q05/q95 in the column's own units, ``d`` the effect
 * size (mean of the profiled points minus the mean of all other points, over the standard
 * deviation of all points; 0 when there are no other points) and
 * ``spread`` the region's standard deviation over that of all points (< 1: concentrated).
 */
export function peakProfile(columns, doc, vis, k, { above = null } = {}) {
  const region = doc.region, owner = vis.owner, n = doc.meta.num_points;
  const values = doc.data?.values;
  const cut = above !== null && values ? above : null;   // only the points with f above this (see peakSaddleTop)
  const members = [];
  for (let i = 0; i < n; i++) if (owner[region[i]] === k && (cut === null || values[i] > cut)) members.push(i);
  const rows = columns.map((c) => {
    const span = c.hi - c.lo;
    const vals = new Float32Array(members.length);
    const hist = new Float64Array(PROFILE_BINS);
    let s = 0, s2 = 0;
    members.forEach((i, j) => {
      const x = c.v[i];
      vals[j] = x; s += x; s2 += x * x;
      hist[Math.min(PROFILE_BINS - 1, Math.max(0, Math.floor(x * PROFILE_BINS)))]++;
    });
    vals.sort();
    const m = members.length ? s / members.length : NaN;
    const sd = members.length ? Math.sqrt(Math.max(0, s2 / members.length - m * m)) : NaN;
    // mean of all other points, from the mean of all points (both in the normalised 0..1 units)
    const restMean = n > members.length ? (n * c.mean - s) / (n - members.length) : c.mean;
    const toUnits = (x) => c.lo + x * span;
    return {
      key: c.key, label: c.label, kind: c.kind, lo: c.lo, hi: c.hi, hist, all: c.hist, meaning: c.meaning ?? null,
      mean: toUnits(m), median: toUnits(quantile(vals, 0.5)),
      q05: toUnits(quantile(vals, 0.05)), q95: toUnits(quantile(vals, 0.95)),
      d: c.std > 1e-12 && n > members.length ? (m - restMean) / c.std : 0,
      spread: c.std > 1e-12 ? sd / c.std : 1,
    };
  });
  return { n: members.length, total: n, rows };
}

/**
 * What a row says about the peak, from its dimension's meaning: ``{ side: 'low'|'high', text, tag }``
 * when the region sits clearly low or high on it (|d| >= ``strong``) and the meaning names that
 * end; otherwise null (no meaning, a small effect, or a dimension whose ends mean nothing).
 */
export function reading(row, strong = STRONG_D) {
  const m = row?.meaning;
  if (!m || !(Math.abs(row.d) >= strong)) return null;
  const side = row.d < 0 ? 'low' : 'high';
  if (!m[side]) return null;
  return { side, text: m[side], tag: m[`${side}_tag`] ?? null };   // no tag: shown on its row, not summed up
}

/**
 * The peak's one-line summary: the distinct tags of its strongest readings, strongest first
 * (at most ``max``). Empty when no dimension with a meaning sets the region apart. Readings
 * without a tag (e.g. a principal component, whose position is only a contrast) stay out.
 */
export function peakReading(rows, { strong = STRONG_D, max = 3 } = {}) {
  const tags = [];
  const sorted = rows.filter((r) => r.kind !== 'value').sort((a, b) => Math.abs(b.d) - Math.abs(a.d));
  for (const r of sorted) {
    const x = reading(r, strong);
    if (x?.tag && !tags.includes(x.tag)) tags.push(x.tag);
    if (tags.length >= max) break;
  }
  return tags;
}

/** The rows to show: the value first, then the coordinates by |d| (or in their own order). */
export function orderRows(rows, { sort = 'distinctive', limit = Infinity } = {}) {
  const value = rows.filter((r) => r.kind === 'value');
  let rest = rows.filter((r) => r.kind !== 'value');
  if (sort === 'distinctive') rest = [...rest].sort((a, b) => Math.abs(b.d) - Math.abs(a.d));
  return [...value, ...rest.slice(0, limit)];
}
