// Principal component analysis of the original coordinates, in the browser (the PCA 3D mode).
//
// Input: the coordinate columns of the peak profile (``profileColumns``: per column ``v``, the
// values normalised to [0, 1], with ``mean`` and ``std``). Each column is standardised (mean 0,
// standard deviation 1) before the covariance is taken, so a dimension with a large range does not
// take over the first components just because of its units: this is PCA of the correlation matrix.
// A constant column carries no information and is left out.
//
// The covariance matrix is d x d (d <= a few hundred here) and its eigenvectors are found with the
// cyclic Jacobi method, which is exact for symmetric matrices and needs no library. Scores (a
// point's position along a component) are computed on demand, one component at a time.
//
// No drawing here, so it can be tested on its own.

/**
 * PCA of ``columns`` (each {v, mean, std, label, key}).
 *
 * ``standardize: false`` takes the covariance in the data's own units instead (each column
 * needs ``lo`` and ``hi``, the range its ``v`` maps back to). Use it when the columns already
 * are principal components (pbmc3k's PC1..PC50): they are uncorrelated, so their correlation
 * matrix is the identity and every component would explain the same 1/d of the variance.
 * @returns {{ dims: object[], components: {index: number, variance: number, ratio: number,
 *            vector: Float64Array}[], score: (k: number) => Float32Array } | null}
 *   null when fewer than two columns vary.
 */
export function pca(columns, { standardize = true } = {}) {
  const dims = columns.filter((c) => c.std > 1e-12 && c.v?.length);
  const d = dims.length;
  if (d < 2) return null;
  const n = dims[0].v.length;

  // covariance of the standardised columns (upper triangle, then mirrored)
  const C = new Float64Array(d * d);
  const z = new Float64Array(d);
  const mean = dims.map((c) => c.mean);
  const inv = dims.map((c) => (standardize ? 1 / c.std : c.hi - c.lo));   // v -> standard or data units
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < d; a++) z[a] = (dims[a].v[i] - mean[a]) * inv[a];
    for (let a = 0; a < d; a++) {
      const za = z[a], row = a * d;
      for (let b = a; b < d; b++) C[row + b] += za * z[b];
    }
  }
  for (let a = 0; a < d; a++) {
    for (let b = a; b < d; b++) { C[a * d + b] /= n; C[b * d + a] = C[a * d + b]; }
  }

  const { values, vectors } = jacobiEigen(C, d);
  const order = [...values.keys()].sort((p, q) => values[q] - values[p]);
  const total = values.reduce((s, x) => s + Math.max(0, x), 0) || 1;
  const components = order.map((j, index) => {
    const vector = new Float64Array(d);
    for (let a = 0; a < d; a++) vector[a] = vectors[a * d + j];
    // a deterministic sign: the largest loading is positive
    let big = 0;
    for (let a = 1; a < d; a++) if (Math.abs(vector[a]) > Math.abs(vector[big])) big = a;
    if (vector[big] < 0) for (let a = 0; a < d; a++) vector[a] = -vector[a];
    const variance = Math.max(0, values[j]);
    return { index, variance, ratio: variance / total, vector };
  });

  const cache = new Map();
  /** Position of every point along component ``k`` (0-based), in standard (or data) units. */
  function score(k) {
    if (cache.has(k)) return cache.get(k);
    const w = components[k].vector, out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let a = 0; a < d; a++) s += (dims[a].v[i] - mean[a]) * inv[a] * w[a];
      out[i] = s;
    }
    cache.set(k, out);
    return out;
  }
  return { dims, components, score };
}

/**
 * The dimensions that weigh most in component ``comp``: [{label, weight}] by |weight|, at most
 * ``max``, leaving out loadings below ``minShare`` of the largest.
 */
export function topLoadings(result, comp, max = 3, minShare = 0.25) {
  const w = result.components[comp].vector;
  const rows = [...w].map((weight, a) => ({ label: result.dims[a].label, weight }))
    .sort((p, q) => Math.abs(q.weight) - Math.abs(p.weight));
  const top = Math.abs(rows[0]?.weight ?? 0);
  return rows.filter((r) => Math.abs(r.weight) >= minShare * top).slice(0, max);
}

/**
 * Eigenvalues and eigenvectors of the symmetric ``d`` x ``d`` matrix ``A`` (row-major; not
 * modified). Cyclic Jacobi rotations until the off-diagonal part vanishes.
 * @returns {{values: number[], vectors: Float64Array}} column j of ``vectors`` belongs to values[j]
 */
export function jacobiEigen(A, d) {
  const a = Float64Array.from(A);
  const V = new Float64Array(d * d);
  for (let i = 0; i < d; i++) V[i * d + i] = 1;
  let scale = 0;
  for (let i = 0; i < d * d; i++) scale += a[i] * a[i];
  const tol = 1e-22 * (scale || 1);
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < d; p++) for (let q = p + 1; q < d; q++) off += a[p * d + q] ** 2;
    if (off <= tol) break;
    for (let p = 0; p < d; p++) {
      for (let q = p + 1; q < d; q++) {
        const apq = a[p * d + q];
        if (Math.abs(apq) < 1e-300) continue;
        const app = a[p * d + p], aqq = a[q * d + q];
        const theta = (aqq - app) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < d; k++) {          // columns p and q
          const akp = a[k * d + p], akq = a[k * d + q];
          a[k * d + p] = c * akp - s * akq;
          a[k * d + q] = s * akp + c * akq;
        }
        for (let k = 0; k < d; k++) {          // rows p and q
          const apk = a[p * d + k], aqk = a[q * d + k];
          a[p * d + k] = c * apk - s * aqk;
          a[q * d + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < d; k++) {
          const vkp = V[k * d + p], vkq = V[k * d + q];
          V[k * d + p] = c * vkp - s * vkq;
          V[k * d + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const values = [];
  for (let i = 0; i < d; i++) values.push(a[i * d + i]);
  return { values, vectors: V };
}
