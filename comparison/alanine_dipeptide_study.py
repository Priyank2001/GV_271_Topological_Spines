"""
Alanine dipeptide: does the extremum graph tell the physics of a small peptide?

    python3 -m comparison.alanine_dipeptide_study

Writes, in comparison/results/:
  * alanine_dipeptide_study_numbers.md  every table the study quotes
  * alanine_dipeptide_study.json        the same numbers, machine-readable
  * alanine_dipeptide_study.png         Ramachandran map of basins and saddles; rates vs barriers
The written study, which reads these numbers, is alanine_dipeptide_study.md. About a minute.

Data: data/alanine_dipeptide/alanine_dipeptide_md.npz (scripts/alanine_dipeptide_md.py: amber14,
OBC2 implicit water, 300 K, 30 ns, 15,000 frames 2 ps apart). The graph is the viewer's
(scripts/add_alanine_dipeptide.py): every 3rd frame, the 45 heavy-atom distances, kNN k = 15,
f = density of shapes, or -F/kT from the phi/psi histogram (10 degree bins).

Two things never go into the graph; they are used only to read it or to test it:
  * the Ramachandran labels (regions of phi, psi), to name the basins;
  * the time order of the frames, to count the transitions the molecule actually made.

Questions, one per part of the graph
  1. peaks         -> are they the known stable shapes (alpha-R, PPII, beta)?
  2. saddles       -> where does each transition cross the Ramachandran plane?
  3. loop          -> are there really two separate routes out of alpha-R?
  4. saddle height -> does a higher saddle mean more transitions? (rate ~ exp(-barrier / kT))
  5. persistence   -> does a deeper basin hold the molecule longer?
  6. small peaks   -> hidden shapes, e.g. C7eq (the favourite shape in vacuum)?
  7. distances     -> which atom distances mark each shape?
Stability: k in 10..30; three disjoint frame subsets (offset 0, 1, 2); each half of the run.

Transitions are counted with cores ("transition-based assignment"): a frame belongs to the last
core it visited, so quick recrossings of a barrier are not counted. The main cores are the
graph's own (the points of a basin above every saddle out of it); circles on the Ramachandran
plane (radius 20, 30, 40 degrees) are a cross-check that does not use the graph. Uncertainties:
95 % intervals from a block bootstrap over 1 ns blocks of the run.
"""
from __future__ import annotations

import collections
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.neighbor_graph import NeighborGraph, knn_graph  # noqa: E402
from pipeline.extremum_graph import extremum_graph  # noqa: E402
from pipeline.dimension_meaning import backbone_meanings, circular_mean, ramachandran_region  # noqa: E402
from comparison.variants import scalar_values  # noqa: E402

SRC = ROOT / "data" / "alanine_dipeptide" / "alanine_dipeptide_md.npz"
OUT = ROOT / "comparison" / "results"
DT_PS, EVERY, K, BIN = 2.0, 3, 15, 10.0       # as scripts/add_alanine_dipeptide.py
TAU_DENSITY, TAU_KT = 0.08, 1.0                # the viewer's thresholds
KS, OFFSETS = (10, 15, 20, 30), (0, 1, 2)
CORE_RADII = (20, 30, 40)
BLOCK_FRAMES, N_BOOT = 500, 2000               # 1 ns blocks
STATES = ("alpha-R", "PPII", "beta")
C7EQ = (-83.0, 73.0)                           # phi, psi of C7eq in vacuum (internal C7 hydrogen bond)

z = np.load(SRC, allow_pickle=True)
POS, PHI, PSI = z["pos"], z["phi"], z["psi"]
ATOMS = [str(a) for a in z["heavy"]]
PAIRS = list(combinations(range(len(ATOMS)), 2))
NAMES = [f"{ATOMS[i]}-{ATOMS[j]}" for i, j in PAIRS]
LABEL = np.array([ramachandran_region(a, b) for a, b in zip(PHI, PSI)])
NF = len(PHI)
EDGES = np.arange(-180, 180 + BIN, BIN)
RNG = np.random.default_rng(0)


# ---- building blocks ------------------------------------------------------------------------
def distances(pos: np.ndarray) -> np.ndarray:
    """(frames, 45) heavy-atom distances in angstrom (positions are in nm)."""
    return (np.stack([np.linalg.norm(pos[:, i] - pos[:, j], axis=1) for i, j in PAIRS], axis=1)
            * 10.0).astype(np.float32)


def knn_density(P: np.ndarray, k: int = K) -> np.ndarray:
    """-log of the mean distance to the k nearest other shapes (the viewer's f)."""
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(P.astype(np.float64)).kneighbors(P.astype(np.float64))
    return -np.log(d[:, 1:].mean(1))


def bin_of(phi, psi):
    i = np.clip(np.digitize(phi, EDGES) - 1, 0, len(EDGES) - 2)
    j = np.clip(np.digitize(psi, EDGES) - 1, 0, len(EDGES) - 2)
    return i, j


def log_hist(phi, psi) -> np.ndarray:
    """ln P(phi, psi) per bin (-inf where empty): -F / kT up to a constant."""
    H, _, _ = np.histogram2d(phi, psi, bins=[EDGES, EDGES])
    with np.errstate(divide="ignore"):
        return np.log(H / H.sum())


def angdiff(a, b):
    return (np.asarray(a) - b + 180.0) % 360.0 - 180.0


def spine(g: NeighborGraph, raw: np.ndarray, tau: float | None = None, kT: bool = False) -> dict:
    """Extremum graph of raw on g, simplified at tau (or at TAU_KT kT when raw is in kT)."""
    v = scalar_values(raw, g, 0)
    eg = extremum_graph(v, g)
    span, lo = float(raw.max() - raw.min()), float(raw.min())
    s = eg.simplify(TAU_KT / span if kT else tau)
    return dict(v=v, eg=eg, s=s, span=span, lo=lo, kT=kT)


def names_of(region: np.ndarray, labels: np.ndarray, n: int):
    """Majority Ramachandran label of each basin (primes if two basins share one) and its share."""
    out, purity, seen = [], [], collections.Counter()
    for p in range(n):
        t, c = collections.Counter(labels[region == p]).most_common(1)[0]
        seen[t] += 1
        out.append(t + "'" * (seen[t] - 1))
        purity.append(c / max(1, (region == p).sum()))
    return out, purity


def pair_key(a: str, b: str) -> str:
    order = {s: i for i, s in enumerate(STATES)}
    a, b = sorted((a, b), key=lambda x: (order.get(x.rstrip("'"), 9), x))
    return f"{a} -- {b}"


def saddle_rows(sp: dict, names: list[str], phi, psi) -> list[dict]:
    s, span = sp["s"], sp["span"]
    rows = []
    for i in range(s.num_saddles):
        a, b = (int(x) for x in s.saddle_peaks[i])
        vx = int(s.saddles[i])
        rows.append(dict(
            pair=pair_key(names[a], names[b]), a=names[a], b=names[b],
            value=float(s.saddle_values[i]), value_raw=float(s.saddle_values[i] * span + sp["lo"]),
            kind="merge" if s.saddle_is_merge[i] else "loop", phi=float(phi[vx]), psi=float(psi[vx]),
            barrier={names[a]: float((s.peak_values[a] - s.saddle_values[i]) * span),
                     names[b]: float((s.peak_values[b] - s.saddle_values[i]) * span)}))
    return rows


def peak_rows(sp: dict, names, purity, phi, psi) -> list[dict]:
    s, span = sp["s"], sp["span"]
    rows = []
    for p in np.argsort(-s.region_size):
        vx = int(s.peaks[p])
        pers = s.peak_persistence[p]
        rows.append(dict(name=names[p], n=int(s.region_size[p]), purity=float(purity[p]),
                         persistence=None if not np.isfinite(pers) else float(pers),
                         persistence_raw=None if not np.isfinite(pers) else float(pers * span),
                         height=float(s.peak_values[p]), height_raw=float(s.peak_values[p] * span + sp["lo"]),
                         phi=float(phi[vx]), psi=float(psi[vx])))
    return rows


# ---- 1-3, 6, 7: the reference graph -------------------------------------------------------
def reference():
    fr = np.arange(0, NF, EVERY)
    P = distances(POS[fr])
    phi, psi, lab = PHI[fr], PSI[fr], LABEL[fr]
    dens = knn_density(P)
    lh = log_hist(phi, psi)
    negF = lh[bin_of(phi, psi)]
    g = knn_graph(P, K)
    sd = spine(g, dens, TAU_DENSITY)
    sf = spine(g, negF, kT=True)
    out = dict(frames=fr, P=P, phi=phi, psi=psi, label=lab, g=g, density=sd, free=sf)
    for key, sp in (("density", sd), ("free", sf)):
        s = sp["s"]
        nm, pur = names_of(s.region, lab, s.num_peaks)
        sp["names"], sp["purity"] = nm, pur
        sp["peaks"] = peak_rows(sp, nm, pur, phi, psi)
        sp["saddles"] = saddle_rows(sp, nm, phi, psi)
        keep = lab != "other"
        sp["ari"] = float(adjusted_rand_score(lab, s.region))
        sp["ari_no_other"] = float(adjusted_rand_score(lab[keep], s.region[keep]))
    # where the density count of peaks stays at 3: between the weakest kept and strongest dropped peak
    pers = np.sort(np.where(np.isfinite(sd["eg"].peak_persistence), sd["eg"].peak_persistence, np.inf))[::-1]
    out["gap"] = dict(kept_weakest=float(pers[sd["s"].num_peaks - 1]), dropped_strongest=float(pers[sd["s"].num_peaks]))
    return out


def small_peaks(ref) -> dict:
    """Density peaks below the threshold (persistence 0.02 .. TAU): where they are and which basin absorbs them."""
    eg, s, nm = ref["density"]["eg"], ref["density"]["s"], ref["density"]["names"]
    phi, psi, lab = ref["phi"], ref["psi"], ref["label"]
    rows = []
    for p in range(eg.num_peaks):
        pr = eg.peak_persistence[p]
        if 0.02 <= pr < TAU_DENSITY:
            vx = int(eg.peaks[p])
            rows.append(dict(persistence=float(pr), n=int(eg.region_size[p]), phi=float(phi[vx]), psi=float(psi[vx]),
                             label=str(lab[vx]), basin=nm[int(s.region[vx])]))
    rows.sort(key=lambda r: -r["persistence"])
    other = lab == "other"
    v = ref["density"]["v"]
    ar_pp = [r for r in ref["density"]["saddles"] if r["pair"] == "alpha-R -- PPII"]
    c7 = np.hypot(angdiff(phi, C7EQ[0]), angdiff(psi, C7EQ[1])) <= 20
    return dict(
        rows=rows, by_label=dict(collections.Counter(r["label"] for r in rows)),
        other=dict(n=int(other.sum()), share=float(other.mean()),
                   phi=circular_mean(phi[other]), psi=circular_mean(psi[other]),
                   f_median=float(np.median(v[other])), f_q90=float(np.quantile(v[other], 0.9)),
                   saddle_alpha_ppii=ar_pp[0]["value"] if ar_pp else None,
                   lowest_peak=float(min(r["height"] for r in ref["density"]["peaks"]))),
        c7eq_within_20deg=dict(n=int(c7.sum()), share=float(c7.mean()),
                               f_median=float(np.median(v[c7])) if c7.any() else None,
                               peaks=[r for r in rows if abs(angdiff(r["phi"], C7EQ[0])) <= 20
                                      and abs(angdiff(r["psi"], C7EQ[1])) <= 20]),
        raw_peaks=int(eg.num_peaks))


def marker_distances(ref, top: int = 3) -> dict:
    P = ref["P"].astype(np.float64)
    s, nm = ref["density"]["s"], ref["density"]["names"]
    meanings = backbone_meanings(P, NAMES, ref["phi"], ref["psi"], ends={
        "ACE:C-ALA:C": "the end atoms of phi (C-N-CA-C)", "ALA:N-NME:N": "the end atoms of psi (N-CA-C-N)"})
    out = {}
    for p in range(s.num_peaks):
        m = s.region == p
        a, b = P[m], P[~m]
        sd = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2))
        d = (a.mean(0) - b.mean(0)) / np.maximum(sd, 1e-9)
        rows = []
        for j in np.argsort(-np.abs(d))[:top]:
            mn = meanings.get(NAMES[j], {})
            rows.append(dict(distance=NAMES[j], d=float(d[j]), mean_in=float(a[:, j].mean()), mean_out=float(b[:, j].mean()),
                             meaning=mn.get("text", ""), tag=mn.get("high_tag" if d[j] > 0 else "low_tag", "")))
        out[nm[p]] = rows
    return out


# ---- 4, 5: dynamics --------------------------------------------------------------------------
def milestone(core: np.ndarray) -> np.ndarray:
    """Transition-based assignment: each frame gets the last core it visited (-1 before the first)."""
    t = np.arange(len(core))
    last = np.maximum.accumulate(np.where(core >= 0, t, -1))
    return np.where(last >= 0, core[np.maximum(last, 0)], -1)


def count(state: np.ndarray, n: int):
    """Per 1 ns block: transitions (blocks, n, n) and frames in each state (blocks, n)."""
    nb = int(np.ceil(len(state) / BLOCK_FRAMES))
    N = np.zeros((nb, n, n))
    T = np.zeros((nb, n))
    blk = np.arange(len(state)) // BLOCK_FRAMES
    ok = state >= 0
    np.add.at(T, (blk[ok], state[ok]), 1)
    ch = np.flatnonzero((state[1:] != state[:-1]) & (state[:-1] >= 0)) + 1
    np.add.at(N, (blk[ch], state[ch - 1], state[ch]), 1)
    return N, T


def rates(N, T):
    """Totals -> transitions per ns of the pair (both ways), rate i->j per ns spent in i, lifetimes (ps)."""
    Nt, Tt = N.sum(0), T.sum(0) * DT_PS / 1000.0          # counts; ns in each state
    with np.errstate(divide="ignore", invalid="ignore"):
        k = Nt / Tt[:, None]
        life = Tt * 1000.0 / Nt.sum(1)
    flux = (Nt + Nt.T) / Tt.sum()
    return Nt, Tt, k, life, flux


def boot(N, T, fn):
    """95 % block-bootstrap interval of fn(N, T) (same shape as fn's output)."""
    nb = N.shape[0]
    draws = []
    for _ in range(N_BOOT):
        b = RNG.integers(0, nb, nb)
        draws.append(fn(N[b], T[b]))
    draws = np.array(draws, dtype=float)
    return np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)


def kramers_points(sf, names_d, match, k):
    """(barrier kT from the free-energy graph, ln rate per ns, label) for every directed pair with a saddle."""
    pts = []
    rows = {r["pair"]: r for r in sf["saddles"]}
    for i, a in enumerate(names_d):
        for j, b in enumerate(names_d):
            if i == j or not k[i, j] > 0:
                continue
            r = rows.get(pair_key(sf["names"][match[i]], sf["names"][match[j]]))
            if r is None:
                continue
            pts.append((r["barrier"][sf["names"][match[i]]], float(np.log(k[i, j])), f"{a} -> {b}"))
    return pts


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, icept = np.polyfit(x, y, 1)
    return float(slope), float(icept)


def dynamics(ref) -> dict:
    sd, sf = ref["density"], ref["free"]
    s, v, nm = sd["s"], sd["v"], sd["names"]
    n = s.num_peaks
    # every one of the 15,000 frames takes the basin and f of its nearest graph shape (45-D)
    Q = distances(POS).astype(np.float64)
    nn = NearestNeighbors(n_neighbors=1).fit(ref["P"].astype(np.float64)).kneighbors(Q, return_distance=False)[:, 0]
    basin, f = s.region[nn], v[nn]
    level = np.array([s.saddle_values[(s.saddle_peaks == p).any(1)].max() for p in range(n)])
    core = np.where(f > level[basin], basin, -1)
    state = milestone(core)
    N, T = count(state, n)
    Nt, Tt, k, life, flux = rates(N, T)
    flux_lo, flux_hi = boot(N, T, lambda a, b: rates(a, b)[4])
    k_lo, k_hi = boot(N, T, lambda a, b: rates(a, b)[2])
    life_lo, life_hi = boot(N, T, lambda a, b: rates(a, b)[3])

    # density basins <-> free-energy basins (same points): best Jaccard
    match = []
    for p in range(n):
        a = s.region == p
        jac = [(a & (sf["s"].region == q)).sum() / (a | (sf["s"].region == q)).sum() for q in range(sf["s"].num_peaks)]
        match.append(int(np.argmax(jac)))

    pts = kramers_points(sf, nm, match, k)
    slope, icept = fit([p[0] for p in pts], [p[1] for p in pts])
    rho = spearmanr([p[0] for p in pts], [p[1] for p in pts])[0]

    def boot_slope(a, b):
        kk = rates(a, b)[2]
        q = kramers_points(sf, nm, match, kk)
        return fit([x[0] for x in q], [x[1] for x in q])[0] if len(q) >= 3 else np.nan
    slope_lo, slope_hi = boot(N, T, boot_slope)

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            key = pair_key(nm[i], nm[j])
            sdr = next((r for r in sd["saddles"] if r["pair"] == key), None)
            sfr = next((r for r in sf["saddles"] if r["pair"] == pair_key(sf["names"][match[i]], sf["names"][match[j]])), None)
            pairs.append(dict(pair=key, transitions=int(Nt[i, j] + Nt[j, i]), there=int(Nt[i, j]), back=int(Nt[j, i]),
                              per_ns=float(flux[i, j]), per_ns_ci=[float(flux_lo[i, j]), float(flux_hi[i, j])],
                              saddle_density=sdr["value"] if sdr else None, kind=sdr["kind"] if sdr else None,
                              saddle_kT=sfr["value_raw"] if sfr else None))
    pairs.sort(key=lambda r: -r["per_ns"])
    with_s = [r for r in pairs if r["saddle_density"] is not None and r["saddle_kT"] is not None]
    fx_slope = fit([r["saddle_kT"] for r in with_s], [np.log(r["per_ns"]) for r in with_s])[0] if len(with_s) >= 2 else None

    # escape barrier of each basin (free-energy graph): the lowest barrier to any neighbour;
    # lifetime predicted up to one shared prefactor: 1 / sum over exits of exp(-barrier)
    states = []
    for p in range(n):
        q = match[p]
        bars = [r["barrier"][sf["names"][q]] for r in sf["saddles"] if sf["names"][q] in (r["a"], r["b"])]
        pred = 1.0 / sum(np.exp(-b) for b in bars) if bars else None
        pers = next(r for r in sd["peaks"] if r["name"] == nm[p])["persistence"]
        persF = next(r for r in sf["peaks"] if r["name"] == sf["names"][q])["persistence_raw"]
        states.append(dict(name=nm[p], ns=float(Tt[p]), share=float(Tt[p] / Tt.sum()), lifetime_ps=float(life[p]),
                           lifetime_ci=[float(life_lo[p]), float(life_hi[p])], exits=int(Nt[p].sum()),
                           escape_kT=float(min(bars)) if bars else None, predicted_rel=pred,
                           persistence_density=pers, persistence_kT=persF,
                           height_density=next(r for r in sd["peaks"] if r["name"] == nm[p])["height"]))
    shortest = min(s["lifetime_ps"] for s in states)
    pmin = min(s["predicted_rel"] for s in states if s["predicted_rel"])
    for s in states:
        s["lifetime_rel"] = s["lifetime_ps"] / shortest
        s["predicted_rel"] = s["predicted_rel"] / pmin if s["predicted_rel"] else None
    # equilibrium: no net circulation around the loop (as many i -> j as j -> i)
    circulation = {pair_key(nm[i], nm[j]): int(Nt[i, j] - Nt[j, i]) for i in range(n) for j in range(i + 1, n)}

    # where each transition crosses: the highest-free-energy frame between leaving core i and reaching core j
    negF_all = log_hist(PHI, PSI)[bin_of(PHI, PSI)]
    t_all = np.arange(NF)
    last_in = [np.maximum.accumulate(np.where(core == p, t_all, -1)) for p in range(n)]
    ch = np.flatnonzero((state[1:] != state[:-1]) & (state[:-1] >= 0)) + 1
    tops = collections.defaultdict(list)
    for t in ch:
        i = state[t - 1]
        t0 = last_in[i][t - 1]
        seg = np.arange(t0, t + 1)
        top = seg[np.argmin(negF_all[seg])]
        tops[pair_key(nm[i], nm[state[t]])].append((PHI[top], PSI[top], t - t0))
    crossings = {}
    for key, L in tops.items():
        a = np.array(L)
        crossings[key] = dict(n=len(L), phi=circular_mean(a[:, 0]), psi=circular_mean(a[:, 1]),
                              phi_q=[float(np.quantile(a[:, 0], q)) for q in (0.25, 0.75)],
                              psi_q=[float(np.quantile(a[:, 1], q)) for q in (0.25, 0.75)],
                              path_ps_median=float(np.median(a[:, 2]) * DT_PS))
    # alpha-R -> (PPII or beta): the phi at which psi turns, to tell the two routes apart
    routes = {}
    for key in ("alpha-R -- PPII", "alpha-R -- beta"):
        if key in tops:
            a = np.array(tops[key])
            routes[key] = dict(n=len(a), phi_median=float(np.median(a[:, 0])),
                               share_phi_below_minus120=float(np.mean(a[:, 0] < -120)))

    return dict(core_levels={nm[p]: float(level[p]) for p in range(n)},
                core_share=float((core >= 0).mean()), assigned_ns=float(Tt.sum()),
                pairs=pairs, flux_slope_per_kT=fx_slope,
                kramers=dict(points=[dict(barrier_kT=p[0], ln_rate_per_ns=p[1], move=p[2]) for p in pts],
                             slope=slope, slope_ci=[float(slope_lo), float(slope_hi)], intercept=icept, spearman=float(rho)),
                states=states, crossings=crossings, routes=routes, circulation=circulation,
                raw_label_changes={pair_key(a, b): int(c) for (a, b), c in collections.Counter(
                    tuple(sorted((x, y))) for x, y in zip(LABEL[:-1], LABEL[1:]) if x != y and "other" not in (x, y)).items()},
                _state=state, _names=nm)


def ramachandran_cores() -> dict:
    """Cross-check without the graph: circular cores around each state's most visited bin."""
    lh = log_hist(PHI, PSI)
    centres = {}
    for st in STATES:
        m = LABEL == st
        H, _, _ = np.histogram2d(PHI[m], PSI[m], bins=[EDGES, EDGES])
        i, j = np.unravel_index(np.argmax(H), H.shape)
        centres[st] = (float(EDGES[i] + BIN / 2), float(EDGES[j] + BIN / 2))
    out = dict(centres=centres, radii={})
    for R in CORE_RADII:
        core = np.full(NF, -1)
        for s_i, st in enumerate(STATES):
            c = centres[st]
            core[np.hypot(angdiff(PHI, c[0]), angdiff(PSI, c[1])) <= R] = s_i
        state = milestone(core)
        N, T = count(state, len(STATES))
        Nt, Tt, k, life, flux = rates(N, T)
        lo, hi = boot(N, T, lambda a, b: rates(a, b)[4])
        out["radii"][R] = dict(
            pairs={pair_key(STATES[i], STATES[j]): dict(transitions=int(Nt[i, j] + Nt[j, i]), per_ns=float(flux[i, j]),
                                                        per_ns_ci=[float(lo[i, j]), float(hi[i, j])])
                   for i in range(3) for j in range(i + 1, 3)},
            lifetimes_ps={STATES[i]: float(life[i]) for i in range(3)})
    return out


# ---- the textbook picture: the free-energy map on the Ramachandran plane itself -----------------
MAP_SIGMAS = (0, 10)          # degrees of periodic Gaussian smoothing of the 2-D histogram
MAP_FLOOR = 0.05              # counts: a floor for bins no frame comes near (keeps ln finite)


def ramachandran_map() -> dict:
    """Extremum graph of ln P(phi, psi) on the periodic 36 x 36 grid of 10-degree bins (all 15,000
    frames), raw and smoothed. Reports the main map (smoothed) at 1 kT, and how deep the beta
    basin is on each map before simplification."""
    from scipy.ndimage import gaussian_filter
    H, _, _ = np.histogram2d(PHI, PSI, bins=[EDGES, EDGES])
    nb = H.shape[0]
    ids = np.arange(nb * nb).reshape(nb, nb)
    e = [np.stack([ids.ravel(), np.roll(np.roll(ids, -di, 0), -dj, 1).ravel()], 1) for di, dj in ((1, 0), (0, 1), (1, 1))]
    g = NeighborGraph.from_edges(nb * nb, np.concatenate(e))         # periodic Freudenthal grid (torus)
    centre = (EDGES[:-1] + BIN / 2)
    phi, psi = np.repeat(centre, nb), np.tile(centre, nb)
    lab = np.array([ramachandran_region(a, b) for a, b in zip(phi, psi)])
    out = dict(visited_bins=int((H > 0).sum()), beta_depth_kT={}, sigma=MAP_SIGMAS[-1])
    for sig in MAP_SIGMAS:
        Hs = np.maximum(gaussian_filter(H, sig / BIN, mode="wrap") if sig else H, MAP_FLOOR)
        vals = np.log(Hs / Hs.sum()).ravel()
        sp = spine(g, vals, kT=True)
        eg = sp["eg"]
        beta = [p for p in range(eg.num_peaks) if lab[eg.peaks[p]] == "beta"]
        best = max(beta, key=lambda p: eg.peak_persistence[p]) if beta else None
        out["beta_depth_kT"][sig] = None if best is None else float(eg.peak_persistence[best] * sp["span"])
        if sig == MAP_SIGMAS[-1]:
            s = sp["s"]
            nm = [str(lab[int(s.peaks[p])]) for p in range(s.num_peaks)]
            out["peaks"] = [dict(name=nm[p], phi=float(phi[s.peaks[p]]), psi=float(psi[s.peaks[p]]),
                                 minus_F=float(s.peak_values[p] * sp["span"] + sp["lo"]),
                                 persistence_kT=None if not np.isfinite(s.peak_persistence[p])
                                 else float(s.peak_persistence[p] * sp["span"])) for p in range(s.num_peaks)]
            out["saddles"] = saddle_rows(sp, nm, phi, psi)
    return out


# ---- stability ---------------------------------------------------------------------------------
EXPECTED_ORDER = ["PPII -- beta", "alpha-R -- PPII", "alpha-R -- beta"]


def top_three(raw, g, lab, phi, psi, min_loop_relief=0.5):
    """The graph simplified to its three most persistent peaks (no fixed threshold)."""
    v = scalar_values(raw, g, 0)
    eg = extremum_graph(v, g, min_loop_relief=min_loop_relief)
    span = float(raw.max() - raw.min())
    pers = np.sort(np.where(np.isfinite(eg.peak_persistence), eg.peak_persistence, np.inf))[::-1]
    s = eg.simplify((pers[2] + pers[3]) / 2)
    nm, _ = names_of(s.region, lab, s.num_peaks)
    sp = dict(v=v, eg=eg, s=s, span=span, lo=float(raw.min()))
    return dict(names=nm, third=float(pers[2] * span), fourth=float(pers[3] * span), region=s.region,
                saddles={r["pair"]: r for r in saddle_rows(sp, nm, phi, psi)})


def summary_of(P, phi, psi, k) -> dict:
    """Stability of one setting. Peaks: the three most persistent; the alpha-R -- beta saddle is
    looked for both with the default loop filter (relief >= 0.5) and without it."""
    lab = np.array([ramachandran_region(a, b) for a, b in zip(phi, psi)])
    g = knn_graph(P, k)
    out = {}
    for key, raw in (("density", knn_density(P)), ("free", log_hist(phi, psi)[bin_of(phi, psi)])):
        t = top_three(raw, g, lab, phi, psi)
        t0 = top_three(raw, g, lab, phi, psi, min_loop_relief=0.0)
        span = float(raw.max() - raw.min())
        tau = TAU_KT / span if key == "free" else TAU_DENSITY
        n_at = int(extremum_graph(scalar_values(raw, g, 0), g).simplify(tau).num_peaks)
        three = sorted(t["names"]) == sorted(STATES)
        vals = {p: (t0["saddles"][p]["value"] if p in t0["saddles"] else None) for p in EXPECTED_ORDER}
        ab = t0["saddles"].get("alpha-R -- beta")
        out[key] = dict(
            peaks=t["names"], three_states=three, ari=float(adjusted_rand_score(lab, t["region"])),
            third=t["third"], fourth=t["fourth"], peaks_at_threshold=n_at,
            saddles=vals,
            same_order=three and None not in vals.values() and
            vals["PPII -- beta"] > vals["alpha-R -- PPII"] > vals["alpha-R -- beta"],
            alpha_beta_found=three and ab is not None,
            alpha_beta_kept=three and "alpha-R -- beta" in t["saddles"])
    return out


def stability() -> dict:
    rows = []
    for off in OFFSETS:
        fr = np.arange(off, NF, EVERY)
        P = distances(POS[fr])
        for k in KS:
            rows.append(dict(setting=f"frames {off}::3, k = {k}", **summary_of(P, PHI[fr], PSI[fr], k)))
    half = NF // 2
    for name, fr in (("first 15 ns", np.arange(0, half, EVERY)), ("last 15 ns", np.arange(half, NF, EVERY))):
        rows.append(dict(setting=f"{name}, k = {K}", **summary_of(distances(POS[fr]), PHI[fr], PSI[fr], K)))
    return dict(rows=rows)


# ---- report ----------------------------------------------------------------------------------
def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def figure(ref, dyn, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sd = ref["density"]
    colours = {"alpha-R": "#d1495b", "PPII": "#00798c", "beta": "#edae49"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    a = ax[0]
    for p, nm in enumerate(sd["names"]):
        m = sd["s"].region == p
        a.scatter(ref["phi"][m], ref["psi"][m], s=3, alpha=0.35, color=colours.get(nm, "grey"), label=f"basin {nm}")
    for r in sd["peaks"]:
        a.scatter(r["phi"], r["psi"], marker="*", s=260, color=colours.get(r["name"], "grey"), edgecolor="k", zorder=5)
    for r in sd["saddles"]:
        a.scatter(r["phi"], r["psi"], marker="X", s=140, color="white" if r["kind"] == "loop" else "k", edgecolor="k", zorder=6)
        a.annotate(f"{r['pair'].replace(' -- ', '–')}\n{r['value']:.2f} ({r['kind']})", (r["phi"], r["psi"]),
                   textcoords="offset points", xytext=(8, -4), fontsize=8)
    a.set_xlim(-180, 0); a.set_ylim(-180, 180)
    a.set_xlabel("phi (degrees)"); a.set_ylabel("psi (degrees)")
    a.set_title("Graph basins on the Ramachandran plane\n(★ peak, ✕ saddle: black merge, white loop)", fontsize=10)
    a.legend(loc="lower left", fontsize=8, markerscale=4)
    b = ax[1]
    pts = dyn["kramers"]["points"]
    x = np.array([p["barrier_kT"] for p in pts]); y = np.array([p["ln_rate_per_ns"] for p in pts])
    b.scatter(x, y, color="k", zorder=3)
    nudge = {"alpha-R -> PPII": (10, -16, "left"), "beta -> alpha-R": (-8, -4, "right"), "PPII -> alpha-R": (6, 6, "left")}
    for p in pts:
        dx, dy, ha = nudge.get(p["move"], (6, 3, "left"))
        b.annotate(p["move"], (p["barrier_kT"], p["ln_rate_per_ns"]), textcoords="offset points", xytext=(dx, dy),
                   fontsize=8, ha=ha)
    xs = np.linspace(x.min() - 0.2, x.max() + 0.2, 10)
    kr = dyn["kramers"]
    b.plot(xs, kr["slope"] * xs + kr["intercept"], color="#00798c",
           label=f"fit: slope {kr['slope']:.2f} per kT")
    b.plot(xs, -(xs - x.mean()) + y.mean(), "--", color="grey", label="slope −1 (rate ∝ e^(−barrier/kT))")
    b.set_xlabel("barrier read from the graph (kT)"); b.set_ylabel("ln (transitions per ns spent in the start state)")
    b.set_title("Saddle height vs transitions counted in the trajectory", fontsize=10)
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ref = reference()
    sm = small_peaks(ref)
    mk = marker_distances(ref)
    dyn = dynamics(ref)
    rc = ramachandran_cores()
    rm = ramachandran_map()
    st = stability()

    sd, sf = ref["density"], ref["free"]
    L = ["# alanine_dipeptide study: the numbers", "",
         "Generated by `python3 -m comparison.alanine_dipeptide_study`; read in `alanine_dipeptide_study.md`.",
         f"Run: {NF:,} frames, {NF * DT_PS / 1000:.0f} ns, one frame per {DT_PS:.0f} ps. Graph: every {EVERY}rd frame "
         f"({len(ref['frames']):,} shapes), 45 heavy-atom distances, kNN k = {K}. Thresholds: density {TAU_DENSITY} of the range, "
         f"free energy {TAU_KT:.0f} kT.", "",
         "Time in each Ramachandran region (all frames): " + ", ".join(
             f"{s} {np.mean(LABEL == s):.1%}" for s in ("alpha-R", "PPII", "beta", "alpha-L", "other") if (LABEL == s).any()) + ".", ""]
    for key, title in (("density", "f = density of shapes (45-D)"), ("free", "f = -free energy from phi/psi (kT)")):
        sp = ref[key]
        u = " (kT)" if sp["kT"] else ""
        L += [f"## 1. Peaks, {title}", "",
              f"| Peak = mostly | Shapes | Largest region | Height{u} | Persistence{u} | Peak at phi, psi |", "|---|---|---|---|---|---|"]
        for r in sp["peaks"]:
            h = r["height_raw"] if sp["kT"] else r["height"]
            pr = "highest" if r["persistence"] is None else fmt(r["persistence_raw"] if sp["kT"] else r["persistence"], 2 if sp["kT"] else 3)
            L.append(f"| {r['name']} | {r['n']} | {r['purity']:.0%} | {fmt(h)} | {pr} | {r['phi']:.0f}, {r['psi']:.0f} |")
        L += ["", f"Agreement with the Ramachandran labels (adjusted Rand index): {sp['ari']:.2f}; "
                  f"without the 2 % 'other' frames {sp['ari_no_other']:.2f}.", ""]
        L += [f"## 2. Saddles, {title}", "",
              f"| Link | Saddle{u} | Kind | At phi, psi | Barrier from each side{u} |", "|---|---|---|---|---|"]
        for r in sorted(sp["saddles"], key=lambda r: -r["value"]):
            val = r["value_raw"] if sp["kT"] else r["value"]
            bar = ", ".join(f"{k} {fmt(v)}" for k, v in r["barrier"].items()) if sp["kT"] else \
                ", ".join(f"{k} {fmt(v / sp['span'])}" for k, v in r["barrier"].items())
            L.append(f"| {r['pair']} | {fmt(val)} | {r['kind']} | {r['phi']:.0f}, {r['psi']:.0f} | {bar} |")
        L.append("")
    g = ref["gap"]
    L += [f"Density: 3 peaks for every threshold from {g['dropped_strongest']:.3f} to {g['kept_weakest']:.3f} "
          f"(weakest kept / strongest dropped = {g['kept_weakest'] / g['dropped_strongest']:.1f}).", ""]

    L += ["## Reference: the free-energy map on the Ramachandran plane itself", "",
          f"Extremum graph of ln P(phi, psi) on the periodic 36 x 36 grid of 10-degree bins (a torus), all {NF:,} frames "
          f"({rm['visited_bins']} bins visited), smoothed with a {rm['sigma']}-degree Gaussian, simplified at 1 kT. "
          "No 45-D distances, no kNN graph.", "",
          "| Peak | At phi, psi | -F (kT) | Persistence (kT) |", "|---|---|---|---|"]
    for r in rm["peaks"]:
        L.append(f"| {r['name']} | {r['phi']:.0f}, {r['psi']:.0f} | {r['minus_F']:.2f} | "
                 f"{'highest' if r['persistence_kT'] is None else fmt(r['persistence_kT'])} |")
    L += ["", "| Link | Saddle -F (kT) | Kind | At phi, psi |", "|---|---|---|---|"]
    for r in sorted(rm["saddles"], key=lambda r: -r["value"]):
        L.append(f"| {r['pair']} | {r['value_raw']:.2f} | {r['kind']} | {r['phi']:.0f}, {r['psi']:.0f} |")
    L += ["", "Depth of the beta basin on this map before simplification (its persistence): " + ", ".join(
        f"{fmt(v)} kT ({'raw' if s == 0 else f'smoothed {s} degrees'})" for s, v in rm["beta_depth_kT"].items())
          + ". Below 1 kT, so at 1 kT beta joins PPII here.", ""]

    L += ["## 3-4. Transitions counted in the trajectory (time order never used by the graph)", "",
          f"Cores = the graph's own: frames whose nearest graph shape lies in a basin above every saddle out of it "
          f"(levels: {', '.join(f'{k} {v:.2f}' for k, v in dyn['core_levels'].items())}); {dyn['core_share']:.0%} of frames "
          f"are in a core. A frame belongs to the last core it visited. 95 % intervals: block bootstrap, 1 ns blocks.", "",
          "| Link | Transitions (there / back) | Per ns | 95 % interval | Saddle (density) | Saddle (kT) | Kind |",
          "|---|---|---|---|---|---|---|"]
    for r in dyn["pairs"]:
        L.append(f"| {r['pair']} | {r['transitions']} ({r['there']} / {r['back']}) | {r['per_ns']:.2f} | "
                 f"{r['per_ns_ci'][0]:.2f}–{r['per_ns_ci'][1]:.2f} | {fmt(r['saddle_density'])} | {fmt(r['saddle_kT'])} | {r['kind'] or '—'} |")
    L += ["", f"ln(transitions per ns) vs saddle height in kT: slope {fmt(dyn['flux_slope_per_kT'])} per kT "
              "(1 if every pass had the same prefactor).",
          "Net circulation (transitions there minus back): " + ", ".join(f"{k} {v:+d}" for k, v in dyn["circulation"].items())
          + " (0 at equilibrium).", "",
          "Raw changes of the Ramachandran label between consecutive frames (no cores, counts every recrossing): "
          + ", ".join(f"{k} {v}" for k, v in sorted(dyn["raw_label_changes"].items(), key=lambda kv: -kv[1])) + ".", "",
          "Directed rates vs the barrier read from the free-energy graph (peak minus saddle, kT):", "",
          "| Move | Barrier (kT) | ln(rate per ns) |", "|---|---|---|"]
    for p in sorted(dyn["kramers"]["points"], key=lambda p: p["barrier_kT"]):
        L.append(f"| {p['move']} | {p['barrier_kT']:.2f} | {p['ln_rate_per_ns']:.2f} |")
    kr = dyn["kramers"]
    L += ["", f"Fit: ln rate = {kr['intercept']:.2f} {kr['slope']:+.2f} x barrier (95 % interval of the slope "
              f"{kr['slope_ci'][0]:.2f} to {kr['slope_ci'][1]:.2f}); Spearman {kr['spearman']:.2f}. "
              "Arrhenius / Kramers with equal prefactors predicts slope -1.", ""]

    L += ["### Where the transitions cross (the highest-free-energy frame of each transition path)", "",
          "| Link | Paths | phi | psi | phi, middle half | psi, middle half | Path length (median) |", "|---|---|---|---|---|---|---|"]
    for key in sorted(dyn["crossings"], key=lambda k: -dyn["crossings"][k]["n"]):
        c = dyn["crossings"][key]
        L.append(f"| {key} | {c['n']} | {c['phi']:.0f} | {c['psi']:.0f} | {c['phi_q'][0]:.0f} to {c['phi_q'][1]:.0f} | "
                 f"{c['psi_q'][0]:.0f} to {c['psi_q'][1]:.0f} | {c['path_ps_median']:.0f} ps |")
    L += ["", "Routes out of alpha-R: " + "; ".join(
        f"{k}: {v['n']} transitions, median phi at the crossing {v['phi_median']:.0f}, "
        f"{v['share_phi_below_minus120']:.0%} cross at phi < -120" for k, v in dyn["routes"].items()) + ".", ""]

    L += ["## 5. Height, persistence and lifetime", "",
          "| State | Peak height (density) | Time share | Mean stay (ps) | 95 % interval | Exits | Persistence (density) | "
          "Persistence (kT) | Lowest barrier out (kT) | Stay vs beta: measured | predicted from barriers |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in dyn["states"]:
        L.append(f"| {r['name']} | {r['height_density']:.3f} | {r['share']:.0%} | {r['lifetime_ps']:.0f} | "
                 f"{r['lifetime_ci'][0]:.0f}–{r['lifetime_ci'][1]:.0f} | "
                 f"{r['exits']} | {'highest' if r['persistence_density'] is None else fmt(r['persistence_density'], 3)} | "
                 f"{'highest' if r['persistence_kT'] is None else fmt(r['persistence_kT'])} | {fmt(r['escape_kT'])} | "
                 f"{r['lifetime_rel']:.1f} | {fmt(r['predicted_rel'], 1)} |")
    L += ["", "Predicted stay: 1 / (sum over the saddles out of the state of exp(-barrier / kT)), barriers from the "
              "free-energy graph, one shared prefactor; shown relative to beta.", ""]

    L += ["## Cross-check: cores on the Ramachandran plane (no graph)", "",
          "Circles around each state's most visited bin: " + ", ".join(
              f"{k} ({v[0]:.0f}, {v[1]:.0f})" for k, v in rc["centres"].items()) + ".", "",
          "| Radius | " + " | ".join(f"{p} per ns" for p in EXPECTED_ORDER) + " | Mean stay alpha-R / PPII / beta (ps) |",
          "|---|---|---|---|---|"]
    for R, x in rc["radii"].items():
        L.append(f"| {R}° | " + " | ".join(
            f"{x['pairs'][p]['per_ns']:.2f} ({x['pairs'][p]['per_ns_ci'][0]:.2f}–{x['pairs'][p]['per_ns_ci'][1]:.2f})" for p in EXPECTED_ORDER)
            + " | " + " / ".join(f"{x['lifetimes_ps'][s]:.0f}" for s in STATES) + " |")
    L.append("")

    L += ["## 6. Below the threshold (density peaks with persistence 0.02 to 0.08)", "",
          f"{len(sm['rows'])} small peaks of {sm['raw_peaks']} raw ones; at their own peak point they are "
          + ", ".join(f"{k} {v}" for k, v in sorted(sm["by_label"].items(), key=lambda kv: -kv[1])) + ".", "",
          "| Persistence | Shapes | Peak at phi, psi | Region there | Absorbed by |", "|---|---|---|---|---|"]
    for r in sm["rows"]:
        L.append(f"| {r['persistence']:.3f} | {r['n']} | {r['phi']:.0f}, {r['psi']:.0f} | {r['label']} | {r['basin']} |")
    o, c7 = sm["other"], sm["c7eq_within_20deg"]
    L += ["", f"'other' frames: {o['n']} ({o['share']:.1%}), centred at phi {o['phi']:.0f}, psi {o['psi']:.0f}; their density "
              f"f has median {o['f_median']:.2f} (90th percentile {o['f_q90']:.2f}); the alpha-R -- PPII saddle is at "
              f"{fmt(o['saddle_alpha_ppii'])}, the lowest main peak at {o['lowest_peak']:.2f}.",
          f"Within 20 degrees of C7eq ({C7EQ[0]:.0f}, {C7EQ[1]:.0f}): {c7['n']} shapes ({c7['share']:.1%}), median f "
          f"{fmt(c7['f_median'])}; small peaks there: {len(c7['peaks'])}.", ""]

    L += ["## 7. Distances that mark each basin (effect size d, basin vs the rest)", ""]
    for nm, rows in mk.items():
        L.append(f"* **{nm}**: " + "; ".join(
            f"{r['distance']} {r['mean_in']:.2f} vs {r['mean_out']:.2f} Å (d {r['d']:+.1f}; {r['meaning']}"
            + (f"; {r['tag']}" if r["tag"] else "") + ")" for r in rows))
    L.append("")

    L += ["## Stability", "",
          "Each setting keeps its three most persistent peaks (no fixed threshold). Gap: persistence of the third peak / "
          "of the fourth. Order: PPII–beta > alpha-R–PPII > alpha-R–beta, with the alpha-R–beta saddle looked for "
          "without the loop filter. Kept: the default loop filter (relief >= 0.5) keeps the alpha-R–beta loop. "
          f"Peaks at threshold: the count at the viewer's threshold ({TAU_DENSITY} / {TAU_KT:.0f} kT).", "",
          "| Setting | Density: three strongest | Gap | ARI | Saddles PPII–beta / alpha-R–PPII / alpha-R–beta | Order | Loop kept | "
          "Peaks at 0.08 | Free energy: three strongest | Third peak (kT) | Peaks at 1 kT |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    yes = lambda b: "yes" if b else "no"  # noqa: E731
    for r in st["rows"]:
        d, f = r["density"], r["free"]
        sv = " / ".join(fmt(d["saddles"][p]) for p in EXPECTED_ORDER)
        L.append(f"| {r['setting']} | {', '.join(d['peaks'])} | {d['third'] / d['fourth']:.1f} | {d['ari']:.2f} | {sv} | "
                 f"{yes(d['same_order'])} | {yes(d['alpha_beta_kept'])} | {d['peaks_at_threshold']} | "
                 f"{', '.join(f['peaks'])} | {f['third']:.2f} | {f['peaks_at_threshold']} |")
    n_all = len(st["rows"])
    cnt = lambda key, field: sum(bool(r[key][field]) for r in st["rows"])  # noqa: E731
    gaps = [r["density"]["third"] / r["density"]["fourth"] for r in st["rows"]]
    L += ["",
          f"Density: the three strongest peaks are alpha-R, PPII, beta in {cnt('density', 'three_states')}/{n_all} settings "
          f"(gap {min(gaps):.1f} to {max(gaps):.1f}); saddle order holds in {cnt('density', 'same_order')}/{n_all}; the "
          f"alpha-R–beta saddle exists in {cnt('density', 'alpha_beta_found')}/{n_all} and survives the loop filter in "
          f"{cnt('density', 'alpha_beta_kept')}/{n_all}; exactly 3 peaks at the fixed threshold in "
          f"{sum(r['density']['peaks_at_threshold'] == 3 for r in st['rows'])}/{n_all}.",
          f"Free energy: the three strongest peaks are alpha-R, PPII, beta in {cnt('free', 'three_states')}/{n_all}; "
          f"exactly 3 peaks at 1 kT in {sum(r['free']['peaks_at_threshold'] == 3 for r in st['rows'])}/{n_all}.", ""]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "alanine_dipeptide_study_numbers.md").write_text("\n".join(L) + "\n")
    figure(ref, dyn, OUT / "alanine_dipeptide_study.png")

    def clean(sp):
        return {k: sp[k] for k in ("peaks", "saddles", "ari", "ari_no_other", "span", "names")}
    doc = dict(reference=dict(density=clean(sd), free=clean(sf), gap=ref["gap"]),
               ramachandran_map=rm, dynamics={k: v for k, v in dyn.items() if not k.startswith("_")},
               ramachandran_cores=rc, small_peaks=sm, marker_distances=mk, stability=st)
    (OUT / "alanine_dipeptide_study.json").write_text(json.dumps(doc, indent=1, default=float))
    print("\n".join(L))
    print(f"wrote {OUT / 'alanine_dipeptide_study_numbers.md'}, .json, .png")


if __name__ == "__main__":
    main()
