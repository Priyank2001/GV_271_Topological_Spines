"""
Depth-1 QAOA for weighted MaxCut: can the extremum graph of a COARSE sample find the best angles when
"best grid point, then local search" does not?

    CUDA_VISIBLE_DEVICES=1 python -m qaoa.study          # ~10 min: ground truth (cached) + all strategies

Literature: the p = 1 landscape r(gamma, beta) oscillates faster as weights, density and size grow, so a coarse
grid followed by local minimisation returns wrong optima (arXiv 2501.16419); local optimisers from random starts
get trapped (arXiv 2402.10188; Bittel & Kliesch 2021).

Instances (n = 12 qubits, N_INST seeds per class):
    reg3      unweighted 3-regular graphs (control: two symmetric optima)
    er_w3     Erdos-Renyi p = 0.5, integer weights 1..3
    er_w10    Erdos-Renyi p = 0.5, integer weights 1..10 (rugged: ~20 maxima, the best one at small gamma)
Domain: gamma in [0, pi], beta in [0, pi/2] (a fundamental domain for integer weights).

Ground truth r*: 1025 x 513 grid, extremum graph of r on it, every maximum (persistence >= 1e-4) refined by the
local optimiser; r* = the best. Success of a strategy = its final r >= r* - 1e-6.

Every strategy ends with the SAME local optimiser (L-BFGS-B in the box, exact gradients); they differ only in
where it starts. Cost = samples + every function/gradient evaluation of the optimiser.
    random-S      S uniform random starts
    grid-best     coarse grid (2m-1) x m, start at its best point (the usual recipe)
    grid-top3     start at its 3 best points
    eg-K          same grid: extremum graph of r -> its maxima (persistence >= TAU); each one's height and
                  position re-estimated by a quadratic fit to its 18 nearest samples (no new evaluations);
                  start at the K maxima with the highest INTERPOLATED height (K = 1, 3)
    eg-raw-K      as eg-K but ranked by the raw sample value (isolates what the interpolation adds)
"""
from __future__ import annotations

import json
import time

import networkx as nx
import numpy as np
from scipy.optimize import minimize

from landscape.minima_refine import interpolate
from landscape.sampling import Box, grid
from pipeline.extremum_graph import extremum_graph
from pipeline.neighbor_graph import freudenthal_grid_graph

from . import RESULTS, WORK
from .sim import QAOA

N = 12
N_INST = 20
CLASSES = {"reg3": None, "er_w3": 3, "er_w10": 10}
BOX = Box(np.array([0.0, 0.0]), np.array([np.pi, np.pi / 2]))
DENSE = (1025, 513)
GRIDS = (7, 9, 11, 13, 17, 21)       # m: grid (2m - 1) x m, equal spacing pi / (2m - 2) on both axes
TAU = 1e-3                           # persistence threshold in r
SUCCESS = 1e-6
RANDOM_S = (1, 3, 10, 30)


def instance(cls: str, seed: int) -> QAOA:
    if cls == "reg3":
        G = nx.random_regular_graph(3, N, seed=seed)
        E = np.array(G.edges())
        return QAOA(N, E, np.ones(len(E)))
    G = nx.gnp_random_graph(N, 0.5, seed=seed)
    E = np.array(G.edges())
    w = np.random.default_rng(seed).integers(1, CLASSES[cls] + 1, len(E)).astype(float)
    return QAOA(N, E, w)


# ---------------------------------------------------------------------------------------------
class Counted:
    """The objective as the optimiser sees it (maximise r), counting evaluations."""

    def __init__(self, q: QAOA):
        self.q, self.n = q, 0

    def local(self, x0) -> tuple[np.ndarray, float]:
        def fg(x):
            self.n += 1
            r, g = self.q.value_and_grad(x)
            return -r, -g
        res = minimize(fg, np.clip(x0, BOX.lo, BOX.hi), jac=True, method="L-BFGS-B",
                       bounds=list(zip(BOX.lo, BOX.hi)), options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 300})
        return res.x, float(-res.fun)


def maxima(x: np.ndarray, r: np.ndarray, shape) -> list:
    """Maxima of r on the grid (persistence >= TAU) with raw and interpolated heights and positions."""
    lo, hi = float(r.min()), float(r.max())
    eg = extremum_graph((r - lo) / (hi - lo), freudenthal_grid_graph(shape))
    pers = eg.peak_persistence * (hi - lo)
    out = []
    for i in np.flatnonzero(~(pers < TAU)):
        v = int(eg.peaks[i])
        it = interpolate(x, r, v)
        out.append({"v": v, "raw": float(r[v]), "x_raw": x[v], "x_int": np.clip(it["x"], BOX.lo, BOX.hi),
                    "interp": max(float(r[v]), it["f_fit"]) if it["used"] else float(r[v]), "used": it["used"]})
    return out


def ground_truth(cls: str, seed: int) -> dict:
    f = WORK / f"truth_{cls}_{seed}.json"
    if f.exists():
        return json.loads(f.read_text())
    q = instance(cls, seed)
    x = grid(BOX, DENSE)
    r = q.ratio(x)
    M = maxima(x, r, DENSE)
    c = Counted(q)
    refined = sorted((c.local(m["x_raw"]) for m in M), key=lambda t: -t[1])
    out = {"class": cls, "seed": seed, "maxcut": q.maxcut, "r_star": refined[0][1], "x_star": refined[0][0].tolist(),
           "dense_max": float(r.max()), "n_maxima": len(M),
           "maxima": [{"x": t[0].tolist(), "r": t[1]} for t in refined]}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------
def run_instance(cls: str, seed: int) -> list:
    T = ground_truth(cls, seed)
    q = instance(cls, seed)
    rows = []

    def record(method, m, starts, n_samples, extra=None):
        c = Counted(q)
        finals = [c.local(s) for s in starts]
        best = max(finals, key=lambda t: t[1])
        rows.append({"class": cls, "seed": seed, "method": method, "m": m, "evals": n_samples + c.n,
                     "samples": n_samples, "r": best[1], "x": best[0].tolist(), "gap": T["r_star"] - best[1],
                     "success": bool(best[1] >= T["r_star"] - SUCCESS), **(extra or {})})

    rng = np.random.default_rng(1000 + seed)
    for S in RANDOM_S:
        record(f"random-{S}", None, rng.uniform(BOX.lo, BOX.hi, (S, 2)), 0)
    for m in GRIDS:
        shape = (2 * m - 1, m)
        x = grid(BOX, shape)
        r = q.ratio(x)
        n = len(x)
        order = np.argsort(-r)
        record("grid-best", m, x[order[:1]], n)
        record("grid-top3", m, x[order[:3]], n)
        M = maxima(x, r, shape)
        # does the top-ranked maximum lie in the global optimum's basin? (refine it, compare with r*)
        for K in (1, 3):
            by_int = sorted(M, key=lambda d: -d["interp"])[:K]
            by_raw = sorted(M, key=lambda d: -d["raw"])[:K]
            record(f"eg-{K}", m, [d["x_int"] for d in by_int], n, {"n_maxima": len(M)})
            record(f"eg-raw-{K}", m, [d["x_raw"] for d in by_raw], n, {"n_maxima": len(M)})
        # interpolation alone (no local search): one evaluation at the best interpolated point
        top = max(M, key=lambda d: d["interp"])
        r_int = float(q.ratio(top["x_int"][None])[0])
        rows.append({"class": cls, "seed": seed, "method": "eg-interp-only", "m": m, "evals": n + 1, "samples": n,
                     "r": r_int, "gap": T["r_star"] - r_int, "success": bool(r_int >= T["r_star"] - SUCCESS),
                     "grid_best_gap": T["r_star"] - float(r.max())})
    return rows


def summarise(rows: list) -> list:
    out = []
    keys = sorted({(r["class"], r["method"], r["m"]) for r in rows}, key=lambda k: (k[0], k[1], k[2] or 0))
    for cls, method, m in keys:
        R = [r for r in rows if r["class"] == cls and r["method"] == method and r["m"] == m]
        out.append({"class": cls, "method": method, "m": m, "n": len(R),
                    "success": float(np.mean([r["success"] for r in R])),
                    "evals_mean": float(np.mean([r["evals"] for r in R])),
                    "gap_median": float(np.median([r["gap"] for r in R])),
                    "gap_max": float(np.max([r["gap"] for r in R]))})
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="*", default=list(CLASSES))
    ap.add_argument("--merge", action="store_true", help="only merge the per-class row files")
    a = ap.parse_args()
    t0 = time.time()
    if not a.merge:
        for cls in a.classes:
            rows = []
            for seed in range(N_INST):
                rows += run_instance(cls, seed)
            (WORK / f"rows_{cls}.json").write_text(json.dumps(rows))
            print(f"{cls}: done ({time.time() - t0:.0f}s)", flush=True)
        if len(a.classes) < len(CLASSES):
            return
    rows = [r for cls in CLASSES for r in json.loads((WORK / f"rows_{cls}.json").read_text())]
    truths = [ground_truth(c, s) for c in CLASSES for s in range(N_INST)]
    S = summarise(rows)
    (RESULTS / "qaoa_p1_benchmark.json").write_text(json.dumps({"settings": {
        "n": N, "instances_per_class": N_INST, "dense": DENSE, "grids": GRIDS, "tau": TAU, "success": SUCCESS},
        "truths": truths, "summary": S, "rows": rows}, indent=1))
    for s in S:
        print(f"{s['class']:7s} {s['method']:15s} m={str(s['m']):4s} success {s['success']:.2f}  evals "
              f"{s['evals_mean']:7.0f}  gap median {s['gap_median']:.1e} max {s['gap_max']:.3f}")


if __name__ == "__main__":
    main()
