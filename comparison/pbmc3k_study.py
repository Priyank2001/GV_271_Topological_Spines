"""
pbmc3k: does the extremum graph tell the known biology of blood cells?

    python3 -m comparison.pbmc3k_study

Writes, in comparison/results/:
  * pbmc3k_study_numbers.md  every table the study quotes
  * pbmc3k_study.json        the same numbers, machine-readable
  * pbmc3k_study.png         expression along the two highest links
The written study, which reads these numbers, is pbmc3k_study.md. About a minute.

Data: data/pbmc3k_types/pbmc3k_counts.npz (10x PBMC 3k). The graph is the viewer's
(scripts/add_pbmc3k.py, reproduced here with sparse matrices): quality control, 2,000 variable
genes, kNN graph (k = 15) on 20 principal components, f = density (-log mean distance to the 15
nearest cells in the first 10 components), threshold 0.04.

Never used to build the graph: the reference cell types (clusters of the same data, so agreement
with them is partly circular), the literature marker genes, the lineage tree, the doublet scores.

Questions, one per part of the graph
  1. peaks         -> the known cell types? marked by the textbook marker genes?
  2. merge order   -> the blood lineage tree (lymphoid: T, NK, B; myeloid: monocytes, DC)?
  3. saddles       -> who sits on each link: real in-between cells, or artefacts
                      (low-RNA cells, doublets, platelets)?
  4. removal test  -> which links survive removing each kind of suspect cell?
  5. high links    -> known continua: classical -> non-classical monocytes; CD8 T <-> NK?
  6. persistence   -> how distinct a type is (genes that differ from its neighbour)?
  7. small peaks   -> hidden subtypes (naive / memory T, ...)?
  8. peak height   -> how common a type is?
Stability: k in 10..30, graph on 10/20/30 components, three 80 % subsamples.

Doublet score: Scrublet's idea, implemented here (no scrublet package): add the raw counts of
random pairs of cells, put the simulated doublets through the same normalisation and components,
and score each real cell by the share of simulated doublets among its 26 nearest neighbours.
Scores and RNA content are compared within each basin (percentiles), since cell types differ in
both (dendritic cells are large; platelets are small).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sps
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.neighbor_graph import knn_graph  # noqa: E402
from pipeline.extremum_graph import extremum_graph  # noqa: E402

SRC = ROOT / "data" / "pbmc3k_types" / "pbmc3k_counts.npz"
OUT = ROOT / "comparison" / "results"
N_HVG, NPC, DPC, K, TAU = 2000, 20, 10, 15, 0.04          # as scripts/add_pbmc3k.py
TAU_SMALL = 0.02
LEIDEN = {"0": "CD4 T", "1": "CD14 monocyte", "2": "B", "3": "CD8 T", "4": "FCGR3A monocyte",
          "5": "NK", "6": "Dendritic", "7": "Megakaryocyte"}
ORDER = ["T", "NK", "B", "CD14 mono", "FCGR3A mono", "DC", "platelet"]
SHORT = {"CD4 T": "T", "CD8 T": "T", "NK": "NK", "B": "B", "CD14 monocyte": "CD14 mono",
         "FCGR3A monocyte": "FCGR3A mono", "Dendritic": "DC", "Megakaryocyte": "platelet"}
LINEAGE = {"T": "lymphoid", "NK": "lymphoid", "B": "lymphoid",
           "CD14 mono": "myeloid", "FCGR3A mono": "myeloid", "DC": "myeloid", "platelet": "myeloid"}
# Textbook markers (Seurat PBMC 3k tutorial, plus standard lineage genes); never used to build anything.
CANON = {"T": ["CD3D", "CD3E", "IL7R", "CCR7", "CD8A", "CD8B"],
         "NK": ["GNLY", "NKG7", "GZMB", "PRF1", "FCGR3A"],
         "B": ["MS4A1", "CD79A", "CD79B", "CD19"],
         "CD14 mono": ["CD14", "LYZ", "S100A8", "S100A9"],
         "FCGR3A mono": ["FCGR3A", "MS4A7"],
         "DC": ["FCER1A", "CST3", "CLEC10A", "CD1C"],
         "platelet": ["PPBP", "PF4"]}
# Programs read at the saddles: mean log expression of a few lineage genes, and who should express them.
PROGRAMS = {"T": (["CD3D", "CD3E"], ["T"]),
            "B": (["MS4A1", "CD79A", "CD79B"], ["B"]),
            "monocyte": (["LYZ", "S100A9", "FCN1"], ["CD14 mono", "FCGR3A mono"]),
            "cytotoxic": (["GNLY", "NKG7"], ["NK", "T"]),
            "CD16": (["FCGR3A", "MS4A7"], ["FCGR3A mono", "NK"]),
            "DC": (["FCER1A", "CLEC10A"], ["DC"]),
            "platelet": (["PPBP", "PF4"], [])}
GRADIENTS = {"CD14 mono -- FCGR3A mono": ["CD14", "LYZ", "S100A8", "FCGR3A", "MS4A7", "CDKN1C"],
             "T -- NK": ["CD3D", "IL7R", "CD8A", "GZMK", "GZMH", "GNLY", "NKG7", "FCGR3A"]}
CO = {"CD14 mono -- FCGR3A mono": ("CD14", "FCGR3A"), "T -- NK": ("CD3D", "NKG7")}
# Genes that tell known subtypes apart, read in the small peaks: naive T (CCR7), naive B (TCL1A), MAIT
# cells (SLC4A10, KLRB1, ZBTB16), GZMK+ CD8 T / CD56-bright NK (GZMK, XCL1, low FCGR3A), HLA class II,
# and the immediate-early "stress" genes (JUN, ZFP36).
SMALL_GENES = ("CCR7", "TCL1A", "SLC4A10", "KLRB1", "ZBTB16", "GZMK", "XCL1", "FCGR3A", "HLA-DRA", "JUN", "ZFP36")
N_BINS = 8
KS, NPCS, SUBSAMPLES = (10, 15, 20, 30), (10, 20, 30), 3
RNG = np.random.default_rng(0)


# ---- data: the viewer's recipe -----------------------------------------------------------------
def lognorm(M):
    s = np.asarray(M.sum(1)).ravel()
    return sps.csr_matrix(sps.diags(1e4 / s) @ M).log1p()


def load() -> dict:
    z = np.load(SRC, allow_pickle=True)
    n, m = (int(x) for x in z["shape"])
    C = sps.csr_matrix((z["data"].astype(np.float32), z["indices"], z["indptr"]), shape=(n, m))
    genes = np.array(z["genes"]).astype(str)
    det = np.diff(C.indptr)
    tot = np.asarray(C.sum(1)).ravel()
    mito = np.asarray(C[:, np.char.startswith(genes, "MT-")].sum(1)).ravel() / tot
    kc = (det >= 200) & (det < 2500) & (mito < 0.05)
    kg = np.asarray((C[kc] > 0).sum(0)).ravel() >= 3
    Craw = C[kc][:, kg].tocsr()
    genes = genes[kg]
    X = lognorm(Craw).toarray().astype(np.float64)
    mu, var = X.mean(0), X.var(0)
    log_disp = np.log(np.maximum(np.where(mu > 0, var / np.maximum(mu, 1e-12), 0), 1e-12))
    lm = np.log1p(mu)
    bins = np.digitize(lm, np.linspace(lm.min(), lm.max(), 20))
    nd = np.zeros_like(log_disp)
    for b in np.unique(bins):
        mm = bins == b
        sd = log_disp[mm].std()
        nd[mm] = (log_disp[mm] - log_disp[mm].mean()) / (sd if sd > 0 else 1)
    hvg = np.argsort(-np.where((mu > 0.0125) & (mu < 3), nd, -np.inf))[:N_HVG]
    Zs = np.clip((X[:, hvg] - mu[hvg]) / np.sqrt(var[hvg]), -10, 10)
    zmean = Zs.mean(0)
    U, S, Vt = np.linalg.svd(Zs - zmean, full_matrices=False)
    PC = U * S
    ctype = np.array([LEIDEN.get(str(c), "") for c in np.array(z["leiden"])[kc]], dtype=object)   # plain str labels
    return dict(Craw=Craw, X=X, genes=genes, gi={g: j for j, g in enumerate(genes)}, hvg=hvg, mu=mu, var=var,
                zmean=zmean, Vt=Vt, PC=PC, det=det[kc], tot=tot[kc], ctype=ctype,
                short=np.array([SHORT.get(c, c) for c in ctype], dtype=object))


def raw_density(Q: np.ndarray, k: int = K) -> np.ndarray:
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(Q).kneighbors(Q)
    return -np.log(d[:, 1:].mean(1))


def doublet_scores(D) -> np.ndarray:
    """Share of simulated doublets among each cell's neighbours (Scrublet's idea, k = 0.5 sqrt(N))."""
    N = D["Craw"].shape[0]
    a, b = RNG.integers(0, N, 2 * N), RNG.integers(0, N, 2 * N)
    ok = a != b
    sim = lognorm(D["Craw"][a[ok]] + D["Craw"][b[ok]])[:, D["hvg"]].toarray()
    Zd = np.clip((sim - D["mu"][D["hvg"]]) / np.sqrt(D["var"][D["hvg"]]), -10, 10) - D["zmean"]
    Pd = Zd @ D["Vt"][:NPC].T
    allp = np.vstack([D["PC"][:, :NPC], Pd])
    is_sim = np.r_[np.zeros(N, bool), np.ones(len(Pd), bool)]
    k = int(round(0.5 * np.sqrt(N)))
    idx = NearestNeighbors(n_neighbors=k + 1).fit(allp).kneighbors(D["PC"][:, :NPC], return_distance=False)[:, 1:]
    return is_sim[idx].mean(1)


def within(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Percentile (0..1) of x inside each group."""
    out = np.zeros(len(x))
    for t in np.unique(group):
        m = group == t
        out[m] = (rankdata(x[m]) - 0.5) / m.sum()
    return out


# ---- graph helpers -----------------------------------------------------------------------------
def spine(PCsub, fraw, k=K, npc=NPC, tau=TAU, scale=None):
    lo, hi = scale if scale else (fraw.min(), fraw.max())
    f = (fraw - lo) / (hi - lo)
    g = knn_graph(PCsub[:, :npc].astype(np.float32), k)
    eg = extremum_graph(f, g)
    return dict(f=f, g=g, eg=eg, s=eg.simplify(tau))


def peak_name(labels: np.ndarray) -> tuple[str, float]:
    """Majority short label; 'T' covers CD4 and CD8 T. Returns name and the share of the majority Leiden label."""
    c = collections.Counter(labels)
    (t, n), = c.most_common(1)
    return t, n / len(labels)


def name_peaks(s, short, ctype):
    names, purity = [], []
    for p in range(s.num_peaks):
        m = s.region == p
        t, _ = peak_name(short[m])
        names.append(t)
        purity.append(collections.Counter(ctype[m]).most_common(1)[0][1] / m.sum())
    seen = collections.Counter()
    for i, t in enumerate(names):
        seen[t] += 1
        if seen[t] > 1:
            names[i] = t + "'" * (seen[t] - 1)
    return names, purity


def pair_key(a, b):
    o = {t: i for i, t in enumerate(ORDER)}
    a, b = sorted((a, b), key=lambda x: (o.get(x.rstrip("'"), 99), x))
    return f"{a} -- {b}"


def relation(a, b):
    la, lb = LINEAGE.get(a.rstrip("'")), LINEAGE.get(b.rstrip("'"))
    return f"within {la}" if la == lb else "across lineages"


def effect_sizes(X, a, b):
    """Cohen's d of every gene, cells a vs cells b (boolean masks)."""
    A, B = X[a], X[b]
    sd = np.sqrt(((len(A) - 1) * A.var(0, ddof=1) + (len(B) - 1) * B.var(0, ddof=1)) / (len(A) + len(B) - 2))
    return (A.mean(0) - B.mean(0)) / np.where(sd > 0, sd, np.inf)


def merge_tree(s, names):
    """Merges in order (highest saddle first): which groups join, at what height."""
    parent = list(range(s.num_peaks))
    members = {i: [names[i]] for i in range(s.num_peaks)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    steps = []
    for i in np.argsort(-s.saddle_values):
        if not s.saddle_is_merge[i]:
            continue
        a, b = (find(int(x)) for x in s.saddle_peaks[i])
        if a == b:
            continue
        steps.append(dict(height=float(s.saddle_values[i]), left=sorted(members[a]), right=sorted(members[b])))
        parent[b] = a
        members[a] = members[a] + members.pop(b)
    return steps


def lineage_checks(saddles):
    """Is every link inside a lineage higher than every link across lineages? None if one side is empty."""
    within_v = [r["value"] for r in saddles if r["relation"].startswith("within")]
    across_v = [r["value"] for r in saddles if r["relation"] == "across lineages"]
    return dict(lowest_within=min(within_v) if within_v else None, highest_across=max(across_v) if across_v else None,
                separated=(min(within_v) > max(across_v)) if within_v and across_v else None,
                inversions=sum(w < a for w in within_v for a in across_v), pairs=len(within_v) * len(across_v))


# ---- the study ---------------------------------------------------------------------------------
def main():
    D = load()
    X, genes, gi, ctype, short = D["X"], D["genes"], D["gi"], D["ctype"], D["short"]
    N = len(ctype)
    expr = lambda gname: X[:, gi[gname]] if gname in gi else np.zeros(N)  # noqa: E731
    fraw = raw_density(D["PC"][:, :DPC])
    scale = (fraw.min(), fraw.max())
    ref = spine(D["PC"], fraw)
    s, g, f, eg = ref["s"], ref["g"], ref["f"], ref["eg"]
    names, purity = name_peaks(s, short, ctype)
    region = s.region
    rname = np.array(names, dtype=object)[region]
    q = doublet_scores(D)
    qp, gp, up = within(q, region), within(D["det"].astype(float), region), within(D["tot"], region)

    # ---- 1. peaks
    peaks = []
    for p in np.argsort(-s.region_size):
        m = region == p
        d = effect_sizes(X, m, ~m)
        pct = (X[m] > 0).mean(0)
        d_ok = np.where(pct >= 0.25, d, -np.inf)
        top = np.argsort(-d_ok)[:20]
        canon = CANON.get(names[p].rstrip("'"), [])
        ranks = {c: int(np.flatnonzero(np.argsort(-d_ok) == gi[c])[0]) + 1 for c in canon if c in gi}
        pers = s.peak_persistence[p]
        peaks.append(dict(name=names[p], n=int(m.sum()), purity=float(purity[p]),
                          labels=dict(collections.Counter(ctype[m]).most_common(3)),
                          persistence=None if not np.isfinite(pers) else float(pers), height=float(s.peak_values[p]),
                          top_genes=[str(genes[j]) for j in top[:6]], canon_in_top20=[c for c in canon if c in gi and ranks[c] <= 20],
                          canon_ranks=ranks))
    ct_merged = np.where(np.isin(ctype, ["CD4 T", "CD8 T"]), "T", ctype)
    agreement = dict(ari=float(adjusted_rand_score(ctype, region)), ari_t_merged=float(adjusted_rand_score(ct_merged, region)))
    mk = ctype == "Megakaryocyte"
    platelets = dict(n=int(mk.sum()), basins=dict(collections.Counter(rname[mk])), f_median=float(np.median(f[mk])),
                     genes_median=float(np.median(D["det"][mk])), k=K,
                     ppbp_detected={nm: float((expr("PPBP")[region == p] > 0).mean()) for p, nm in enumerate(names)})

    # ---- 2. links and the merge tree
    prog = {k: np.mean([expr(x) for x in v[0]], 0) for k, v in PROGRAMS.items()}
    prog_thr = {k: float(np.quantile(prog[k][~np.isin(rname, v[1])], 0.95)) for k, v in PROGRAMS.items()}
    saddles = []
    for i in np.argsort(-s.saddle_values):
        a, b = (int(x) for x in s.saddle_peaks[i])
        sv = int(s.saddles[i])
        nb = np.r_[sv, g.neighbors(sv)]
        saddles.append(dict(
            pair=pair_key(names[a], names[b]), value=float(s.saddle_values[i]),
            kind="merge" if s.saddle_is_merge[i] else "loop", relation=relation(names[a], names[b]),
            relief=float(s.saddle_relief[i]),
            saddle_cell=dict(label=str(ctype[sv]), basin=names[region[sv]], genes=int(D["det"][sv]), umi=float(D["tot"][sv]),
                             genes_pct=float(gp[sv]), doublet_pct=float(qp[sv])),
            nbhd=dict(n=len(nb), labels=dict(collections.Counter(ctype[nb]).most_common(3)), f_median=float(np.median(f[nb])),
                      genes_pct=float(np.median(gp[nb])), umi_pct=float(np.median(up[nb])), doublet_pct=float(np.median(qp[nb])),
                      programs={k: float((prog[k][nb] > prog_thr[k]).mean()) for k in PROGRAMS})))
    tree = merge_tree(s, names)
    lineage = lineage_checks(saddles)

    # ---- 4. removal test (scale of f fixed to the full data's, threshold 0.04)
    plt_like = (prog["platelet"] > prog_thr["platelet"]) & np.all(
        [prog[k] <= prog_thr[k] for k in PROGRAMS if k != "platelet"], axis=0)
    low_rna = gp < 0.05
    dbl = qp > 0.95
    removals = {"none": np.zeros(N, bool), "platelet-like cells": plt_like, "low-RNA cells (bottom 5 % of genes, per basin)": low_rna,
                "doublet-like cells (top 5 % of score, per basin)": dbl, "all three": plt_like | low_rna | dbl}
    removal = {}
    for label, drop in removals.items():
        idx = np.flatnonzero(~drop)
        sp_ = spine(D["PC"][idx], raw_density(D["PC"][idx, :DPC]), scale=scale)
        nm = match_names(sp_["s"], idx, region, names)
        removal[label] = dict(removed=int(drop.sum()), removed_labels=dict(collections.Counter(ctype[drop]).most_common()),
                              peaks=nm, saddles={pair_key(nm[a], nm[b]): dict(value=float(sp_["s"].saddle_values[i]),
                                                 kind="merge" if sp_["s"].saddle_is_merge[i] else "loop")
                                                 for i, (a, b) in enumerate(sp_["s"].saddle_peaks)})

    # ---- 5. gradients along the two highest links
    gradients = {}
    for key, gl in GRADIENTS.items():
        a_name, b_name = key.split(" -- ")
        pa, pb = names.index(a_name), names.index(b_name)
        m = (region == pa) | (region == pb)
        A, B = D["PC"][s.peaks[pa], :NPC], D["PC"][s.peaks[pb], :NPC]
        t = np.clip(((D["PC"][:, :NPC] - A) @ (B - A)) / ((B - A) @ (B - A)), 0, 1)
        edges = np.linspace(0, 1, N_BINS + 1)
        b_of = np.clip(np.digitize(t, edges) - 1, 0, N_BINS - 1)
        c1, c2 = CO[key]
        rows = []
        for bi in range(N_BINS):
            mm = m & (b_of == bi)
            if not mm.any():
                continue
            rows.append(dict(bin=f"{edges[bi]:.2f}-{edges[bi + 1]:.2f}", n=int(mm.sum()),
                             mean={x: float(expr(x)[mm].mean()) for x in gl},
                             both=float(((expr(c1) > 0) & (expr(c2) > 0))[mm].mean()),
                             labels=dict(collections.Counter(ctype[mm]).most_common(3)),
                             f_median=float(np.median(f[mm])), doublet_pct=float(np.median(qp[mm])),
                             genes_pct=float(np.median(gp[mm]))))
        gradients[key] = dict(genes=gl, both=f"{c1}+ {c2}+", rows=rows)
    # T side of the T -- NK boundary: CD8 share
    pt, pn = names.index("T"), names.index("NK")
    E = g.edges
    cross = ((region[E[:, 0]] == pt) & (region[E[:, 1]] == pn)) | ((region[E[:, 0]] == pn) & (region[E[:, 1]] == pt))
    bc = np.unique(E[cross].ravel())
    t_side = bc[region[bc] == pt]
    t_cells = t_side[np.isin(ctype[t_side], ["CD4 T", "CD8 T"])]
    t_basin_t = (region == pt) & np.isin(ctype, ["CD4 T", "CD8 T"])
    t_nk = dict(cross_edges=int(cross.sum()), t_side=int(len(t_side)), t_side_t_cells=int(len(t_cells)),
                t_side_cd8=float(np.mean(ctype[t_cells] == "CD8 T")) if len(t_cells) else None,
                t_basin_cd8=float(np.mean(ctype[t_basin_t] == "CD8 T")),
                t_side_labels=dict(collections.Counter(ctype[t_side])))
    pc, pf = names.index("CD14 mono"), names.index("FCGR3A mono")
    cross_m = ((region[E[:, 0]] == pc) & (region[E[:, 1]] == pf)) | ((region[E[:, 0]] == pf) & (region[E[:, 1]] == pc))
    bm = np.unique(E[cross_m].ravel())
    core_m = ((region == pc) | (region == pf)) & ~np.isin(np.arange(N), bm)
    mono = dict(cross_edges=int(cross_m.sum()), boundary=int(len(bm)),
                both_boundary=float(((expr("CD14") > 0) & (expr("FCGR3A") > 0))[bm].mean()),
                both_rest=float(((expr("CD14") > 0) & (expr("FCGR3A") > 0))[core_m].mean()),
                umi_boundary=float(np.median(D["tot"][bm])), umi_cd14=float(np.median(D["tot"][(region == pc) & core_m])),
                umi_fcgr3a=float(np.median(D["tot"][(region == pf) & core_m])),
                doublet_pct_boundary=float(np.median(qp[bm])))

    # ---- 6. persistence vs distinctness
    distinct = []
    for p in range(s.num_peaks):
        par = int(s.peak_parent[p])
        if par < 0:
            continue
        d = effect_sizes(X, region == p, region == par)
        distinct.append(dict(name=names[p], persistence=float(s.peak_persistence[p]), merges_into=names[par],
                             genes_d1=int((np.abs(d) >= 1).sum()), genes_d2=int((np.abs(d) >= 2).sum())))
    distinct.sort(key=lambda r: -r["persistence"])
    rho_distinct = float(spearmanr([r["persistence"] for r in distinct], [r["genes_d1"] for r in distinct])[0])

    # ---- 7. small peaks (0.02 <= persistence < 0.04)
    s2 = eg.simplify(TAU_SMALL)
    small = []
    for p in range(s2.num_peaks):
        pers = s2.peak_persistence[p]
        if not (TAU_SMALL <= pers < TAU):
            continue
        m = s2.region == p
        host = names[region[s2.peaks[p]]]
        hm = (region == region[s2.peaks[p]]) & ~m
        d = effect_sizes(X, m, hm)
        pct = (X[m] > 0).mean(0)
        top = np.argsort(-np.where(pct >= 0.25, d, -np.inf))[:4]
        small.append(dict(host=host, n=int(m.sum()), persistence=float(pers), labels=dict(collections.Counter(ctype[m]).most_common(2)),
                          up_vs_host=[f"{genes[j]} ({d[j]:+.1f})" for j in top],
                          share={x: float((expr(x)[m] > 0).mean()) for x in SMALL_GENES},
                          share_rest_of_basin={x: float((expr(x)[hm] > 0).mean()) for x in SMALL_GENES}))
    small.sort(key=lambda r: (r["host"], -r["persistence"]))

    # ---- 8. height vs abundance
    heights = [dict(name=r["name"], n=r["n"], share=r["n"] / N, height=r["height"]) for r in peaks]
    rho_height = float(spearmanr([r["n"] for r in heights], [r["height"] for r in heights])[0])

    # ---- stability
    stab = []
    settings = [(k, npc, None) for k in KS for npc in NPCS] + [(K, NPC, r) for r in range(SUBSAMPLES)]
    for k, npc, rep in settings:
        idx = np.arange(N) if rep is None else np.sort(RNG.choice(N, int(0.8 * N), replace=False))
        sp_ = spine(D["PC"][idx], raw_density(D["PC"][idx, :DPC]), k=k, npc=npc)
        nm = match_names(sp_["s"], idx, region, names)
        rows = [dict(pair=pair_key(nm[a], nm[b]), value=float(sp_["s"].saddle_values[i]),
                     kind="merge" if sp_["s"].saddle_is_merge[i] else "loop", relation=relation(nm[a], nm[b]))
                for i, (a, b) in enumerate(sp_["s"].saddle_peaks)]
        rows = [r for r in rows if "?" not in r["pair"]]
        top = max(rows, key=lambda r: r["value"]) if rows else None
        stab.append(dict(setting=(f"k = {k}, {npc} components" if rep is None else f"80 % subsample {rep + 1}"),
                         peaks=nm, found=sorted(set(nm) & set(names)), highest=top["pair"] if top else None,
                         lineage=lineage_checks(rows), root_split=root_split(merge_tree(sp_["s"], nm))))

    doc = dict(n_cells=N, labels=dict(collections.Counter(ctype)), agreement=agreement, peaks=peaks, platelets=platelets,
               saddles=saddles, merge_tree=tree, lineage=lineage, programs_threshold=prog_thr, removal=removal,
               gradients=gradients, t_nk_boundary=t_nk, monocyte_boundary=mono, distinctness=distinct,
               distinct_spearman=rho_distinct, small_peaks=small, heights=heights, height_spearman=rho_height,
               stability=stab, doublet_score_quantiles={str(qq): float(np.quantile(q, qq)) for qq in (0.5, 0.9, 0.95, 0.99)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pbmc3k_study.json").write_text(json.dumps(doc, indent=1, default=float))
    figure(gradients, OUT / "pbmc3k_study.png")
    L = report(doc, names)
    (OUT / "pbmc3k_study_numbers.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {OUT / 'pbmc3k_study_numbers.md'}, .json, .png")


def match_names(s, idx, ref_region, ref_names):
    """Name each peak of a graph on cells idx by the reference basin it overlaps best (Jaccard >= 0.5), else '?'."""
    out = []
    for p in range(s.num_peaks):
        mem = idx[s.region == p]
        best, bj = None, 0.0
        for r in range(len(ref_names)):
            rm = np.flatnonzero(ref_region == r)
            j = len(np.intersect1d(mem, rm)) / len(np.union1d(mem, rm))
            if j > bj:
                best, bj = r, j
        out.append(ref_names[best] if bj >= 0.5 else f"?{ref_names[best]}")
    seen = collections.Counter()
    for i, t in enumerate(out):
        seen[t] += 1
        if seen[t] > 1:
            out[i] = t + "'" * (seen[t] - 1)
    return out


def root_split(tree):
    """The last merge that joins two groups of named peaks (unmatched '?' fragments are ignored)."""
    for step in reversed(tree):
        left = [x for x in step["left"] if not x.startswith("?")]
        right = [x for x in step["right"] if not x.startswith("?")]
        if left and right:
            la = {LINEAGE.get(x.rstrip("'")) for x in left}
            lb = {LINEAGE.get(x.rstrip("'")) for x in right}
            return "lymphoid / myeloid" if len(la) == 1 and len(lb) == 1 and la != lb else \
                f"{'+'.join(left)} / {'+'.join(right)}"
    return None


# ---- report ------------------------------------------------------------------------------------
def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def report(doc, names):
    L = ["# pbmc3k study: the numbers", "",
         "Generated by `python3 -m comparison.pbmc3k_study`; read in `pbmc3k_study.md`.",
         f"{doc['n_cells']:,} cells after quality control; kNN graph k = {K} on {NPC} components; f = density "
         f"on {DPC} components; threshold {TAU}. Reference types (clusters of this data): "
         + ", ".join(f"{k} {v}" for k, v in sorted(doc["labels"].items(), key=lambda kv: -kv[1])) + ".", ""]
    a = doc["agreement"]
    L += ["## 1. Peaks", "",
          "| Peak | Cells | Purity | Reference labels | Persistence | Height | Top genes (vs the rest) | Textbook markers in the top 20 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in doc["peaks"]:
        L.append(f"| {r['name']} | {r['n']} | {r['purity']:.0%} | {', '.join(f'{k} {v}' for k, v in r['labels'].items())} | "
                 f"{'highest' if r['persistence'] is None else fmt(r['persistence'], 3)} | {r['height']:.3f} | {', '.join(r['top_genes'])} | "
                 f"{', '.join(r['canon_in_top20']) or '—'} (of {', '.join(f'{k} #{v}' for k, v in r['canon_ranks'].items())}) |")
    pl = doc["platelets"]
    L += ["", f"Agreement with the reference types (adjusted Rand index): {a['ari']:.2f}; with CD4 T and CD8 T as one type "
              f"{a['ari_t_merged']:.2f}.",
          f"Platelets (megakaryocyte label): {pl['n']} cells (fewer than k = {pl['k']}), median {pl['genes_median']:.0f} genes, "
          f"median f {pl['f_median']:.2f}; in basins {pl['basins']}. PPBP detected in: "
          + ", ".join(f"{k} {v:.0%}" for k, v in pl["ppbp_detected"].items()) + ".", ""]

    L += ["## 2. Links and the merge tree", "",
          "| Link | Saddle | Kind | Relation | Relief |", "|---|---|---|---|---|"]
    for r in doc["saddles"]:
        L.append(f"| {r['pair']} | {r['value']:.2f} | {r['kind']} | {r['relation']} | {r['relief']:.2f} |")
    lin = doc["lineage"]
    L += ["", "Merge tree (merge saddles, highest first): " + "; ".join(
        f"{'+'.join(st['left'])} with {'+'.join(st['right'])} at {st['height']:.2f}" for st in doc["merge_tree"]) + ".",
          f"Lowest link inside a lineage {fmt(lin['lowest_within'])}, highest link across lineages {fmt(lin['highest_across'])}: "
          f"{'separated' if lin['separated'] else 'not separated'} ({lin['inversions']} of {lin['pairs']} pairs inverted).", ""]

    L += ["## 3. Who sits on each link (the saddle cell and its 15+ graph neighbours)", "",
          "Percentiles are within each cell's basin (0.5 = typical for its type). A program counts as expressed by a cell "
          "above the 95th percentile of cells that should not express it; the share of the neighbourhood is shown.", "",
          "| Link | Saddle | Saddle cell (label, basin) | Its genes / doublet pct | Neighbourhood labels | Genes pct | UMI pct | Doublet pct | Programs (share ≥ 30 %) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in doc["saddles"]:
        c, nb = r["saddle_cell"], r["nbhd"]
        progs = ", ".join(f"{k} {v:.0%}" for k, v in sorted(nb["programs"].items(), key=lambda kv: -kv[1]) if v >= 0.3) or "—"
        L.append(f"| {r['pair']} | {r['value']:.2f} {r['kind']} | {c['label']} ({c['basin']}) | {c['genes']} genes, pct {c['genes_pct']:.2f} / "
                 f"{c['doublet_pct']:.2f} | {', '.join(f'{k} {v}' for k, v in nb['labels'].items())} | {nb['genes_pct']:.2f} | "
                 f"{nb['umi_pct']:.2f} | {nb['doublet_pct']:.2f} | {progs} |")
    L.append("")

    L += ["## 4. Removal test: which links survive without each kind of suspect cell", "",
          "Same recipe on the remaining cells, f on the full data's scale, threshold 0.04. Platelet-like: platelet genes "
          "high and no other lineage program high.", ""]
    pairs = [r["pair"] for r in doc["saddles"]]
    extra = sorted({p for x in doc["removal"].values() for p in x["saddles"]} - set(pairs))
    hdr = pairs + extra
    L += ["| Link | " + " | ".join(doc["removal"]) + " |", "|---|" + "---|" * len(doc["removal"])]
    for p in hdr:
        cells = []
        for x in doc["removal"].values():
            v = x["saddles"].get(p)
            cells.append("—" if v is None else f"{v['value']:.2f} {v['kind'][0]}")
        L.append(f"| {p} | " + " | ".join(cells) + " |")
    L += ["| *cells removed* | " + " | ".join(str(x["removed"]) for x in doc["removal"].values()) + " |",
          "| *peaks* | " + " | ".join(", ".join(x["peaks"]) for x in doc["removal"].values()) + " |", "",
          "Removed, by reference label: " + "; ".join(f"{k}: {v['removed_labels']}" for k, v in doc["removal"].items() if v["removed"]) + ".", ""]

    L += ["## 5. Along the two highest links", ""]
    for key, gr in doc["gradients"].items():
        L += [f"### {key}", "", "Cells of the two basins, ordered by their position on the line between the two peaks (0 = first peak).", "",
              "| Position | Cells | " + " | ".join(gr["genes"]) + f" | {gr['both']} | Labels | f | Doublet pct | Genes pct |",
              "|---|---|" + "---|" * len(gr["genes"]) + "---|---|---|---|---|"]
        for r in gr["rows"]:
            L.append(f"| {r['bin']} | {r['n']} | " + " | ".join(f"{r['mean'][x]:.2f}" for x in gr["genes"])
                     + f" | {r['both']:.0%} | {', '.join(f'{k} {v}' for k, v in r['labels'].items())} | {r['f_median']:.2f} | "
                       f"{r['doublet_pct']:.2f} | {r['genes_pct']:.2f} |")
        L.append("")
    m, t = doc["monocyte_boundary"], doc["t_nk_boundary"]
    L += [f"CD14 mono -- FCGR3A mono border: {m['cross_edges']} graph edges cross it, {m['boundary']} cells on it; CD14+ FCGR3A+ "
          f"{m['both_boundary']:.0%} on the border vs {m['both_rest']:.0%} in the rest of the two basins; median UMI on the border "
          f"{m['umi_boundary']:.0f} (CD14 mono {m['umi_cd14']:.0f}, FCGR3A mono {m['umi_fcgr3a']:.0f}; a doublet would have about the sum); "
          f"doublet pct {m['doublet_pct_boundary']:.2f}.",
          f"T -- NK border: {t['cross_edges']} edges; T-basin cells on it {t['t_side']} ({t['t_side_labels']}); of its "
          f"{t['t_side_t_cells']} T cells, CD8 T {fmt(t['t_side_cd8'] * 100 if t['t_side_cd8'] is not None else None, 0)} % "
          f"(of all T cells in the T basin: {t['t_basin_cd8']:.0%}).", ""]

    L += ["## 6. Persistence vs distinctness", "",
          "| Peak | Persistence | Merges into | Genes with \\|d\\| ≥ 1 | ≥ 2 |", "|---|---|---|---|---|"]
    for r in doc["distinctness"]:
        L.append(f"| {r['name']} | {r['persistence']:.3f} | {r['merges_into']} | {r['genes_d1']} | {r['genes_d2']} |")
    L += ["", f"Spearman (persistence, genes with |d| ≥ 1): {doc['distinct_spearman']:.2f}.", ""]

    L += [f"## 7. Small peaks (persistence {TAU_SMALL} to {TAU})", "",
          "Share of cells expressing each gene: in the small peak / in the rest of its basin.", "",
          "| Inside | Cells | Persistence | Labels | Up vs the rest of its basin (d) | " + " | ".join(SMALL_GENES) + " |",
          "|---|---|---|---|---|" + "---|" * len(SMALL_GENES)]
    for r in doc["small_peaks"]:
        sh, sr = r["share"], r["share_rest_of_basin"]
        L.append(f"| {r['host']} | {r['n']} | {r['persistence']:.3f} | {', '.join(f'{k} {v}' for k, v in r['labels'].items())} | "
                 f"{', '.join(r['up_vs_host'])} | " + " | ".join(f"{sh[x]:.0%} / {sr[x]:.0%}" for x in SMALL_GENES) + " |")
    L.append("")

    L += ["## 8. Peak height vs how common the type is", "",
          "| Peak | Cells | Share | Height |", "|---|---|---|---|"]
    for r in doc["heights"]:
        L.append(f"| {r['name']} | {r['n']} | {r['share']:.1%} | {r['height']:.3f} |")
    L += ["", f"Spearman (cells, height): {doc['height_spearman']:.2f}.", ""]

    L += ["## Stability", "",
          "Peaks named by the reference basin they overlap best (Jaccard ≥ 0.5; '?' = no match). Lineage: is every link "
          "inside a lineage higher than every link across lineages? Root: the last merge of the tree.", "",
          "| Setting | Peaks | Highest link | Within > across | Root split |", "|---|---|---|---|---|"]
    for r in doc["stability"]:
        li = r["lineage"]
        sep = "n/a (no link of one kind)" if li["separated"] is None else \
            "yes" if li["separated"] else f"no ({li['inversions']}/{li['pairs']} inverted)"
        L.append(f"| {r['setting']} | {', '.join(r['peaks'])} | {r['highest']} | {sep} | {r['root_split']} |")
    n = len(doc["stability"])
    six = sum(set(r["found"]) == set(names) for r in doc["stability"])
    hi = sum(r["highest"] == "CD14 mono -- FCGR3A mono" for r in doc["stability"])
    sep = sum(r["lineage"]["separated"] is True for r in doc["stability"])
    sep_n = sum(r["lineage"]["separated"] is not None for r in doc["stability"])
    root = sum(r["root_split"] == "lymphoid / myeloid" for r in doc["stability"])
    L += ["", f"All six peaks found in {six}/{n}; CD14 mono -- FCGR3A mono the highest link in {hi}/{n}; within > across in "
              f"{sep}/{sep_n} (the rest have no link of one kind); root split lymphoid / myeloid in {root}/{n}.", ""]
    return L


def figure(gradients, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.0))
    for a, (key, gr) in zip(ax, gradients.items()):
        x = [np.mean([float(v) for v in r["bin"].split("-")]) for r in gr["rows"]]
        for gname in gr["genes"]:
            y = [r["mean"][gname] for r in gr["rows"]]
            a.plot(x, y, marker="o", ms=3, label=gname)
        top = max(max(r["mean"].values()) for r in gr["rows"])
        a.plot(x, [r["both"] * top for r in gr["rows"]], "k--", lw=1,
               label=f"share of cells {gr['both']} (0 to 100 % = 0 to {top:.1f})")
        left, right = key.split(" -- ")
        a.set_xlabel(f"position between the peaks: {left} (0) → {right} (1)")
        a.set_ylabel("mean log expression")
        a.set_title(key.replace(" -- ", " → "), fontsize=10)
        a.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
