#!/usr/bin/env python3
"""Figures for report/pbmc3k_saddle (the pbmc3k_types saddle explainer).

    python3 report/pbmc3k_saddle/make_figures.py

Reads only project files: generator/datasets/pbmc3k_types/* and web/data/pbmc3k_types.json
(the viewer's graph). Writes PNGs to report/pbmc3k_saddle/fig/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.neighbor_graph import knn_graph  # noqa: E402

OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)
D = ROOT / "generator/datasets/pbmc3k_types"
P = np.load(D / "points.npy"); f = np.load(D / "values.npy"); F = np.load(D / "features.npy")
truth = json.loads((D / "truth.json").read_text())
genes = truth["feature_names"]
cls = truth["point_classes"][0]; TN = cls["names"]; lab = np.array(cls["values"])
doc = json.loads((ROOT / "web/data/pbmc3k_types.json").read_text())
G = knn_graph(P, 15)
g = lambda name: F[:, genes.index(name)]

TH = 0.04
pk = {p["id"]: p for p in doc["peaks"]}
def owner(r):
    while pk[r]["persistence"] is not None and pk[r]["persistence"] < TH:
        r = pk[r]["parent"]
    return r
own = np.array([owner(r) for r in doc["region"]])
KEPT = [0, 12, 11, 32, 30, 15]
NAME = {0: "T (CD4+CD8)", 12: "CD14 mono", 11: "B", 32: "DC", 30: "NK", 15: "FCGR3A mono"}
# the viewer's legend colours for the six peak regions
COL = {0: "#d73a31", 12: "#3b7fd9", 11: "#b5cf2f", 32: "#7cc43f", 30: "#3fd3b0", 15: "#7b45d8"}
SADDLES = [33, 55, 57, 66, 68, 69, 70, 71, 72]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})

emb = np.array(doc["data"]["embeddings"]["tsne"], dtype=float).reshape(-1, 2)

# ---- fig 1: t-SNE by peak region and by reference type ------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
for k in KEPT:
    m = own == k
    ax[0].scatter(*emb[m].T, s=4, c=COL[k], label=f"peak {k}: {NAME[k]} ({m.sum()})", lw=0)
    c = emb[m].mean(0)
for sid in SADDLES:
    s = doc["saddles"][sid]
    ax[0].scatter(*emb[s["vertex"]], marker="s", s=40, c="#e08a00" if not s["is_merge"] else "#333",
                  edgecolor="white", lw=0.8, zorder=5)
    ax[0].annotate(str(sid), emb[s["vertex"]], xytext=(4, 4), textcoords="offset points", fontsize=7)
ax[0].set_title("Six peak regions at threshold 0.04\n(squares: saddle cells; grey = merge, orange = loop)")
ax[0].legend(fontsize=7, markerscale=3, loc="lower left", frameon=False)
tcol = plt.cm.tab10(np.arange(len(TN)))
for i, t in enumerate(TN):
    m = lab == i
    ax[1].scatter(*emb[m].T, s=4, color=tcol[i], label=f"{t} ({m.sum()})", lw=0)
ax[1].set_title("Reference cell types (never used to build the graph)")
ax[1].legend(fontsize=7, markerscale=3, loc="lower left", frameon=False)
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.savefig(OUT / "f1_tsne.png"); plt.close(fig)

# ---- fig 2: the persistence (merge) diagram -----------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.6))
xs = {k: i for i, k in enumerate([0, 30, 11, 12, 15, 32])}
for k in KEPT:
    p = pk[k]; x = xs[k]
    low = p["value"] - p["persistence"] if p["persistence"] is not None else 0.0
    ax.plot([x, x], [low, p["value"]], c=COL[k], lw=6, solid_capstyle="butt", alpha=0.85)
    ax.scatter(x, p["value"], s=80, c=COL[k], zorder=4, edgecolor="k", lw=0.5)
    pers = "global max" if p["persistence"] is None else f"pers {p['persistence']:.3f}"
    ax.text(x, p["value"] + 0.025, f"{NAME[k]}\n{pers}", ha="center", fontsize=8)
for sid in SADDLES:
    s = doc["saddles"][sid]; a, b = (owner(q) for q in s["peaks"])
    xa, xb = xs[a], xs[b]
    ax.plot([xa, xb], [s["value"]] * 2, ls="-" if s["is_merge"] else ":",
            c="#222" if s["is_merge"] else "#e08a00", lw=1.6 if s["is_merge"] else 1.1)
    ax.text((xa + xb) / 2, s["value"] + 0.008, f"s{sid} {s['value']:.2f}", fontsize=7, ha="center",
            color="#222" if s["is_merge"] else "#b06a00")
ax.set_xticks([]); ax.set_xlim(-0.6, 5.6); ax.set_ylim(0.1, 1.12)
ax.set_ylabel("f = density")
ax.set_title("Peaks (dots) and the saddles that join them (lines at the saddle's height)\n"
             "thick bar = persistence: how far a peak rises above the saddle that merges it away")
fig.savefig(OUT / "f2_merge.png"); plt.close(fig)

# ---- fig 3: superlevel sets of the two monocyte basins ------------------------------------
S33 = doc["saddles"][33]; SV = S33["vertex"]; SVAL = S33["value"]
mono = np.isin(own, [12, 15])
def components(cut):
    idx = np.flatnonzero((f > cut) & mono); sub = set(idx.tolist()); seen = set(); comps = []
    for v in idx:
        if v in seen: continue
        st, c = [v], []; seen.add(v)
        while st:
            u = st.pop(); c.append(u)
            for w in G.neighbors(u):
                if w in sub and w not in seen: seen.add(w); st.append(w)
        comps.append(c)
    return sorted(comps, key=len, reverse=True)
cuts = np.linspace(0.70, 0.89, 120)
ncomp = [len([c for c in components(t) if len(c) >= 3]) for t in cuts]
fig = plt.figure(figsize=(11, 4.2))
a0 = fig.add_subplot(1, 3, 1)
a0.step(cuts, ncomp, where="post", c="k")
a0.axvline(SVAL, c="#e08a00", ls="--"); a0.text(SVAL, max(ncomp) - 0.3, f" saddle 33\n f = {SVAL:.3f}", color="#b06a00", fontsize=8, va="top")
a0.text(0.835, 3.05, "small sub-peaks\n(persistence < 0.04,\nhidden at the default)", fontsize=7, ha="center", va="bottom", color="#555")
a0.set_ylim(0, 3.9)
a0.set_xlabel("height cut t"); a0.set_ylabel("hills with >= 3 cells (f > t)")
a0.set_title("Lowering the water level:\ntwo hills become one at the saddle")
box = emb[mono]; lo, hi = np.percentile(box, 1, 0), np.percentile(box, 99, 0)
pad = 0.08 * (hi - lo); lo, hi = lo - pad, hi + pad
for j, (cut, ttl) in enumerate([(SVAL + 0.001, f"f > {SVAL + 0.001:.3f}: two separate hills"),
                                (SVAL - 0.001, f"f > {SVAL - 0.001:.3f}: one hill")]):
    a = fig.add_subplot(1, 3, j + 2)
    a.scatter(*emb[mono].T, s=4, c="#ddd", lw=0)
    for ci, c in enumerate(components(cut)[:3]):
        c = np.array(c); colr = [COL[12], COL[15], "#999"][ci] if j == 0 else "#444"
        if j == 0: colr = COL[own[c[0]]] if len(c) > 2 else "#999"
        a.scatter(*emb[c].T, s=14, c=colr, lw=0)
    a.scatter(*emb[SV], marker="s", s=70, c="#e08a00", edgecolor="k", zorder=5)
    a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_xticks([]); a.set_yticks([])
    a.set_title(ttl, fontsize=9)
fig.suptitle("Monocyte basins (CD14 blue, FCGR3A purple) in t-SNE; orange square = saddle cell 1766", fontsize=10, y=1.02)
fig.savefig(OUT / "f3_superlevel.png"); plt.close(fig)

# ---- fig 4: the climb from the saddle cell up to both peaks -------------------------------
def ascend(v, target):
    path = [v]
    while True:
        nb = G.neighbors(v)
        if len(path) == 1: nb = nb[own[nb] == target]
        hi_ = nb[f[nb] > f[v]]
        if not len(hi_): return path
        v = hi_[np.argmax(f[hi_])]; path.append(v)
chain = ascend(SV, 12)[::-1] + ascend(SV, 15)[1:]
GS = [("CD14", COL[12], "-"), ("LYZ", COL[12], "--"), ("S100A8", COL[12], ":"),
      ("FCGR3A", COL[15], "-"), ("MS4A7", COL[15], "--")]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
x = np.arange(len(chain)); si = chain.index(SV)
a1.plot(x, f[chain], "o-", c="k"); a1.axvline(si, c="#e08a00", ls="--")
a1.set_ylabel("f"); a1.set_title("Steepest-ascent path: CD14 side  <-  saddle cell  ->  FCGR3A peak")
for name, c, ls in GS:
    a2.plot(x, g(name)[chain], ls, marker="o", c=c, label=name, lw=2)
a2.axvline(si, c="#e08a00", ls="--")
a2.set_xticks(x, [f"{v}\n{TN[lab[v]].replace(' monocyte', ' mono')}" for v in chain], fontsize=7)
a2.set_ylabel("log expression"); a2.legend(ncol=5, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.savefig(OUT / "f4_path.png"); plt.close(fig)

# ---- fig 5: the split itself, both hills above the saddle --------------------------------
A = np.flatnonzero((f > SVAL) & (own == 12)); B = np.flatnonzero((f > SVAL) & (own == 15))
rows = ["FCGR3A", "LYZ", "S100A8", "S100A9", "CD14", "MS4A7"]
fig, axs = plt.subplots(2, 3, figsize=(10, 4.8))
for a, name in zip(axs.flat, rows):
    v = g(name); bins = np.linspace(0, v.max() + 1e-6, 20)
    a.hist(v[A], bins, color=COL[12], alpha=0.6, density=True, label=f"CD14 hill ({len(A)})")
    a.hist(v[B], bins, color=COL[15], alpha=0.6, density=True, label=f"FCGR3A hill ({len(B)})")
    a.axvline(v[SV], c="#e08a00", ls="--", lw=2, label="saddle cell")
    pooled = np.sqrt((len(A) * v[A].var() + len(B) * v[B].var()) / (len(A) + len(B)))
    a.set_title(f"{name}   d = {(v[A].mean() - v[B].mean()) / pooled:+.2f}", fontsize=9)
    a.set_yticks([])
axs[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("Cells above the saddle height (f > 0.810), split into the two hills that meet at saddle 33", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "f5_split.png"); plt.close(fig)

# ---- fig 6: what sits on the border, and the contrast with the T-B saddle ----------------
E = G.edges
def border(a, b):
    cross = E[((own[E[:, 0]] == a) & (own[E[:, 1]] == b)) | ((own[E[:, 0]] == b) & (own[E[:, 1]] == a))]
    return np.unique(cross), len(cross)
bd, ncross = border(12, 15)
both = (g("CD14") > 0) & (g("FCGR3A") > 0)
inner = np.setdiff1d(np.flatnonzero(mono), bd)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
a1.bar(["border cells\n(%d)" % len(bd), "rest of both\nbasins (%d)" % len(inner)],
       [100 * both[bd].mean(), 100 * both[inner].mean()], color=["#e08a00", "#999"])
a1.set_ylabel("% CD14+ FCGR3A+ (intermediate)")
a1.set_title(f"Saddle 33: {ncross} graph edges cross the border")
mk = ["CD3D", "IL7R", "CD79A", "MS4A1", "LYZ", "FCGR3A", "S100A8"]
xx = np.arange(len(mk)); w = 0.38
a2.bar(xx - w / 2, [g(m)[SV] for m in mk], w, color="#e08a00", label="saddle 33 cell (mono, f 0.81)")
a2.bar(xx + w / 2, [g(m)[doc["saddles"][57]["vertex"]] for m in mk], w, color="#555", label="saddle 57 cell (T-B, f 0.64)")
a2.set_xticks(xx, mk, fontsize=8); a2.set_ylabel("log expression")
v57 = doc["saddles"][57]["vertex"]
a2.text(1.5, 1.2, f"saddle 57 cell (a B-labelled cell):\nevery marker = 0, only {int((F[v57] > 0).sum())} of {F.shape[1]}\n"
        f"marker genes detected (saddle 33: {int((F[SV] > 0).sum())})", ha="center", fontsize=8, color="#333")
a2.set_title("Saddle cells compared: an in-between cell vs an empty cell")
a2.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "f6_border.png"); plt.close(fig)

json.dump({"border_cells": int(len(bd)), "cross_edges": int(ncross), "dp_border": float(both[bd].mean()),
           "dp_inner": float(both[inner].mean()), "nA": int(len(A)), "nB": int(len(B)), "chain": [int(v) for v in chain]},
          open(OUT / "numbers.json", "w"), indent=1)
print("figures in", OUT)

# ---- fig 7: the network: peaks = cell types, edges = saddles ------------------------------
# edge width ~ saddle height (how closely two types are connected); label = the genes that
# separate the two hills above the saddle (the viewer's saddle split, genes only)
from matplotlib.patches import FancyBboxPatch  # noqa: E402,F401

def split_genes(sid, a, b, top=2):
    s = doc["saddles"][sid]
    A = np.flatnonzero((f > s["value"]) & (own == a)); B = np.flatnonzero((f > s["value"]) & (own == b))
    if len(A) < 5 or len(B) < 5:
        A = np.flatnonzero(own == a); B = np.flatnonzero(own == b)
    ds = []
    for j, name in enumerate(genes):
        va, vb = F[A, j], F[B, j]
        pooled = np.sqrt((len(A) * va.var() + len(B) * vb.var()) / (len(A) + len(B)))
        sd = max(pooled, 0.02 * F[:, j].std(), 1e-12)
        ds.append(((va.mean() - vb.mean()) / sd, name))
    ds.sort()
    hiA = [n for d_, n in ds[::-1][:top] if d_ > 0.8]
    hiB = [n for d_, n in ds[:top] if d_ < -0.8]
    return hiA, hiB, max(abs(ds[0][0]), abs(ds[-1][0]))

POS = {0: (-1.15, 0.0), 30: (-1.75, 1.15), 11: (-1.55, -1.25),
       12: (1.05, -0.05), 15: (1.55, 1.2), 32: (1.55, -1.25)}
LONG = {0: "T cells\n(CD4+CD8)", 30: "NK", 11: "B", 12: "CD14\nmono", 15: "FCGR3A\nmono", 32: "DC"}
# where each node's "cells, persistence" caption goes (away from the edges)
CAP = {0: (-0.48, 0.0, "right"), 30: (0.0, 0.45, "center"), 11: (0.0, -0.48, "center"),
       12: (-0.4, -0.42, "center"), 15: (0.0, 0.46, "center"), 32: (0.0, -0.46, "center")}
fig, ax = plt.subplots(figsize=(11.2, 6.4))
ax.axvspan(-3.0, -0.05, color="#d73a31", alpha=0.04); ax.axvspan(-0.05, 3.2, color="#3b7fd9", alpha=0.04)
ax.text(-2.9, 1.9, "LYMPHOID", fontsize=11, color="#a33", weight="bold", alpha=0.7)
ax.text(3.1, 1.9, "MYELOID", fontsize=11, color="#2a5fa8", weight="bold", alpha=0.7, ha="right")
# label offsets (perpendicular nudges) chosen by hand so labels don't collide
NUDGE = {33: (1.0, 0.05), 55: (-0.85, 0.0), 57: (-0.9, 0.0), 66: (1.0, -0.05), 68: (0.14, 0.22),
         69: (0.02, 0.37), 70: (0.0, -0.1), 71: (0.05, -0.16), 72: (-0.2, 0.12)}
for sid in SADDLES:
    s = doc["saddles"][sid]; a, b = (owner(q) for q in s["peaks"])
    (x1, y1), (x2, y2) = POS[a], POS[b]
    merge = s["is_merge"]
    curve = {72: 0.35, 70: -0.25, 71: -0.12, 68: 0.0}.get(sid, 0.0)
    xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
    nx_, ny_ = -(y2 - y1), (x2 - x1); L = np.hypot(nx_, ny_); nx_, ny_ = nx_ / L, ny_ / L
    cx, cy = xm + curve * nx_ * 1.6, ym + curve * ny_ * 1.6
    t = np.linspace(0, 1, 60)
    bx = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
    by = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2
    w = 1 + 16 * s["value"] ** 2
    ax.plot(bx, by, color="#333" if merge else "#e08a00", lw=w if merge else max(1.2, w * 0.35),
            ls="-" if merge else (0, (3, 2)), alpha=0.85 if merge else 0.8, zorder=1, solid_capstyle="round")
    hiA, hiB, dmax = split_genes(sid, a, b)
    lx, ly = bx[30] + NUDGE[sid][0], by[30] + NUDGE[sid][1]
    head = f"saddle {sid}: f {s['value']:.2f}, pers {s['persistence']:.3f}"
    if merge:
        body = f"{NAME[a].split(' (')[0]}: {', '.join(hiA) or '-'}\n{NAME[b].split(' (')[0]}: {', '.join(hiB) or '-'}"
        ax.text(lx, ly, head + "\n" + body, fontsize=9.6, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888", lw=0.6, alpha=0.95))
    else:
        ax.text(lx, ly, f"loop {sid}: f = {s['value']:.2f}", fontsize=8.8, ha="center", va="center", color="#a66400",
                zorder=4, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
for k, (x, y) in POS.items():
    n = int((own == k).sum())
    ax.scatter(x, y, s=2000 + 1.8 * n, c=COL[k], edgecolor="k", lw=1.2, zorder=3)
    pers = "global max" if pk[k]["persistence"] is None else f"pers {pk[k]['persistence']:.3f}"
    ax.text(x, y, LONG[k], ha="center", va="center", fontsize=10 if k in (0, 15) else 11, weight="bold", zorder=5,
            color="white" if k in (0, 12, 15) else "black")
    dx, dy, ha = CAP[k]
    ax.text(x + dx, y + dy, f"{n} cells\n{pers}", ha=ha, va="center", fontsize=9.2, zorder=5, color="#333")
ax.set_xlim(-3.0, 3.2); ax.set_ylim(-1.95, 2.1); ax.set_aspect("equal"); ax.axis("off")
ax.plot([], [], c="#333", lw=8, label="merge saddle (thicker = higher = more closely connected)")
ax.plot([], [], c="#e08a00", lw=1.5, ls=(0, (3, 2)), label="loop saddle (low; doublets / platelets)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=10)
fig.savefig(OUT / "f7_network.png"); plt.close(fig)
print("network figure written")
