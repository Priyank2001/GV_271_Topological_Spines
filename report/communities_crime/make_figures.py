#!/usr/bin/env python3
"""Figures and numbers for report/communities_crime (the PBMC-style saddle analysis on UCI
Communities and Crime).

    python3 report/communities_crime/make_figures.py

Reads only project files: generator/datasets/communities_crime/*, web/data/communities_crime*.json
(the viewer's graph and its variants) and web/data/pbmc3k_types.json (for one comparison).
Writes fig/*.png and fig/numbers.json.
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.neighbor_graph import knn_graph  # noqa: E402

OUT = Path(__file__).parent / "fig"; OUT.mkdir(exist_ok=True)
D = ROOT / "generator/datasets/communities_crime"
P = np.load(D / "points.npy"); f = np.load(D / "values.npy").astype(float)
truth = json.loads((D / "truth.json").read_text())
dims = truth["dimension_names"]; ids = [s.replace("city", "").replace("town", "").replace("borough", "") for s in truth["sample_ids"]]
region_cls = truth["point_classes"][0]; RL = np.array(region_cls["values"]); RN = region_cls["names"]
doc = json.loads((ROOT / "web/data/communities_crime.json").read_text())
pk = {p["id"]: p for p in doc["peaks"]}
TH = doc["meta"]["initial_threshold"]
G = knn_graph(P, 15)
col = lambda name: P[:, dims.index(name)]

def owner(r, th=TH):
    while pk[r]["persistence"] is not None and pk[r]["persistence"] < th:
        r = pk[r]["parent"]
    return r
own = np.array([owner(r) for r in doc["region"]])
KEPT = sorted(set(own.tolist()), key=lambda k: -pk[k]["value"])
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
PAL = plt.cm.tab20(np.linspace(0, 1, 20))
PCOL = {k: PAL[i % 20] for i, k in enumerate(KEPT)}
NUM = {}

# ---- hill sizes: how many communities stand above each peak's own merge saddle -----------
hill = {}
for k in KEPT:
    p = pk[k]
    lvl = 0.0 if p["persistence"] is None else p["value"] - p["persistence"]
    hill[k] = int(((own == k) & (f > lvl)).sum())
NUM["peaks"] = [{"id": k, "city": truth["sample_ids"][pk[k]["vertex"]], "f": pk[k]["value"],
                 "persistence": pk[k]["persistence"], "region_size": int((own == k).sum()), "hill": hill[k],
                 "region_median_f": float(np.median(f[own == k]))} for k in KEPT]

# ---- fig 1: t-SNE coloured by f and by peak region -----------------------------------------
emb = np.array(doc["data"]["embeddings"]["tsne"], float).reshape(-1, 2)
fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
sc = ax[0].scatter(*emb.T, c=f, s=6, cmap="viridis", lw=0)
plt.colorbar(sc, ax=ax[0], fraction=0.04, label="f = violent crimes per capita (0..1)")
for k in KEPT:
    v = pk[k]["vertex"]
    ax[0].scatter(*emb[v], marker="*", s=160, c="red", edgecolor="k", lw=0.6, zorder=5)
    ax[0].annotate(ids[v].split(",")[0], emb[v], xytext=(4, 3), textcoords="offset points", fontsize=7)
ax[0].set_title("f over the 1,994 communities (t-SNE of the 100 attributes);\nstars = the 12 peaks at threshold 0.25")
for k in KEPT:
    m = own == k
    ax[1].scatter(*emb[m].T, s=6 if k != 0 else 4, color=PCOL[k], lw=0,
                  label=f"peak {k}: {ids[pk[k]['vertex']].split(',')[0]} ({m.sum()})", alpha=0.9 if k else 0.35)
ax[1].legend(fontsize=6.5, markerscale=2.5, loc="lower left", ncol=2, frameon=False)
ax[1].set_title("Peak regions: one region holds 77% of the communities")
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.savefig(OUT / "cc_tsne.png"); plt.close(fig)

# ---- fig 2: one mountain and spikes (hill sizes), with PBMC for contrast --------------------
pb = json.loads((ROOT / "web/data/pbmc3k_types.json").read_text()); pbk = {p["id"]: p for p in pb["peaks"]}
pbf = np.array(pb["data"]["values"])
def pown(r):
    while pbk[r]["persistence"] is not None and pbk[r]["persistence"] < 0.04: r = pbk[r]["parent"]
    return r
pbo = np.array([pown(r) for r in pb["region"]])
pb_hill = sorted([int(((pbo == k) & (pbf > (0 if pbk[k]["persistence"] is None else pbk[k]["value"] - pbk[k]["persistence"]))).sum())
                  for k in set(pbo.tolist())], reverse=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 1.3]})
y = np.arange(len(KEPT))
ax[0].barh(y, [(own == k).sum() for k in KEPT], color="#cfd8e3", label="communities in the peak's region")
ax[0].barh(y, [hill[k] for k in KEPT], color="#d9534f", label="communities above the peak's own saddle (the hill)")
ax[0].set_xscale("log"); ax[0].invert_yaxis()
ax[0].set_yticks(y, [f"{ids[pk[k]['vertex']]}  (f {pk[k]['value']:.2f}, pers {('max' if pk[k]['persistence'] is None else format(pk[k]['persistence'], '.2f'))})" for k in KEPT], fontsize=8)
for i, k in enumerate(KEPT):
    ax[0].text(max(hill[k], 1) * 1.15, i, str(hill[k]), va="center", fontsize=8, color="#a33")
ax[0].legend(fontsize=8, frameon=False, loc="lower right"); ax[0].set_xlabel("communities (log scale)")
ax[0].set_title("Communities and Crime: 11 of 12 peaks are spikes of 1-4 communities")
ax[1].bar(range(len(pb_hill)), pb_hill, color="#3b7fd9")
ax[1].set_yscale("log"); ax[1].set_xticks([]); ax[1].set_title("PBMC 3k, same measure:\nevery peak is a hill of 13-1,473 cells", fontsize=9)
for i, h in enumerate(pb_hill): ax[1].text(i, h * 1.1, str(h), ha="center", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "cc_hills.png"); plt.close(fig)
NUM["pbmc_hills"] = pb_hill

# ---- fig 3: no plateau: peaks vs threshold, and vs k / variants -----------------------------
def curve(d):
    ps = [p["persistence"] for p in d["peaks"]]
    ts = np.linspace(0, 0.6, 241)
    return ts, [sum(1 for q in ps if q is None or q >= t) for t in ts]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ts, c1 = curve(doc); ax[0].step(ts, c1, where="post", c="#d9534f", label="Communities and Crime")
vr = pb["meta"]["value_range"]; ts2, c2 = curve(pb); ax[0].step(ts2, c2, where="post", c="#3b7fd9", label="PBMC 3k")
ax[0].axvline(TH, c="#d9534f", ls=":"); ax[0].axvline(0.04, c="#3b7fd9", ls=":")
ax[0].axvspan(0.031, 0.056, color="#3b7fd9", alpha=0.12)
ax[0].text(0.06, 7.2, "PBMC plateau:\n6 peaks, 0.031-0.056", color="#2a5fa8", fontsize=8)
ax[0].set_yscale("log"); ax[0].set_xlabel("persistence threshold"); ax[0].set_ylabel("peaks kept")
ax[0].legend(frameon=False, fontsize=9); ax[0].set_title("Peaks vs threshold (default thresholds dotted)")
ks, nk = [], []
for fn in glob.glob(str(ROOT / "web/data/communities_crime.ours_k*.json")):
    k = int(fn.split("ours_k")[1].split(".")[0]); d = json.loads(Path(fn).read_text())
    ks.append(k); nk.append(sum(1 for p in d["peaks"] if p["persistence"] is None or p["persistence"] >= TH))
ks, nk = zip(*sorted(zip(ks + [15], nk + [len(KEPT)])))
ax[1].plot(ks, nk, "o-", c="#d9534f"); ax[1].scatter([15], [len(KEPT)], s=120, facecolor="none", edgecolor="k", zorder=5)
ax[1].text(15.8, len(KEPT) + 1.2, "viewer (k = 15)", fontsize=8)
for lab, fn in [("standardised", "ours_std"), ("Gabriel graph", "ours_gabriel")]:
    d = json.loads((ROOT / f"web/data/communities_crime.{fn}.json").read_text())
    n = sum(1 for p in d["peaks"] if p["persistence"] is None or p["persistence"] >= TH)
    ax[1].axhline(n, ls=":", c="gray"); ax[1].text(52, n, f" {lab}: {n}", fontsize=8, va="center")
ax[1].set_xlabel("k (nearest neighbours)"); ax[1].set_ylabel(f"peaks with persistence >= {TH}")
ax[1].set_title("The count follows k: 53 at k = 4, 3 at k = 40\n(f smoothed 3 times: 1 real peak)")
fig.tight_layout(); fig.savefig(OUT / "cc_counts.png"); plt.close(fig)
NUM["peaks_vs_k"] = dict(zip(map(int, ks), map(int, nk)))

# ---- fig 4: what a spike is: each spike community vs its 15 nearest neighbours ---------------
spikes = [k for k in KEPT if k != 0]
fig, ax = plt.subplots(figsize=(12, 3.8))
for i, k in enumerate(spikes):
    v = pk[k]["vertex"]; nb = G.neighbors(v)
    ax.scatter(np.full(len(nb), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(nb)), f[nb], s=12, c="#888", zorder=2)
    ax.scatter(i, f[v], marker="*", s=200, c="#d9534f", edgecolor="k", zorder=3)
ax.set_xticks(range(len(spikes)), [ids[pk[k]["vertex"]] for k in spikes], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("f (violent crime)"); ax.set_title("Each spike peak (star) against its 15 nearest communities (grey): one high value among low neighbours")
fig.savefig(OUT / "cc_spikes.png"); plt.close(fig)

# ---- saddle split helper (as web/src/profile.js saddleSplit) ---------------------------------
def split_rows(A, B, sv):
    rows = []
    for j, name in enumerate(dims):
        va, vb = P[A, j], P[B, j]
        pooled = np.sqrt((len(A) * va.var() + len(B) * vb.var()) / (len(A) + len(B)))
        sd = max(pooled, 0.02 * P[:, j].std(), 1e-12)
        rows.append(dict(name=name, d=float((va.mean() - vb.mean()) / sd), medA=float(np.median(va)),
                         medB=float(np.median(vb)), at=float(P[sv, j])))
    return sorted(rows, key=lambda r: -abs(r["d"]))

def hist_fig(A, B, sv, rows, labA, labB, colA, colB, title, fname):
    fig, axs = plt.subplots(2, 3, figsize=(11, 4.8))
    for a, r in zip(axs.flat, rows[:6]):
        v = col(r["name"]); bins = np.linspace(0, 1, 21)
        a.hist(v[A], bins, color=colA, alpha=0.6, density=True, label=labA)
        a.hist(v[B], bins, color=colB, alpha=0.6, density=True, label=labB)
        a.axvline(v[sv], c="#e08a00", ls="--", lw=2, label="saddle community")
        a.set_title(f"{r['name']}   d = {r['d']:+.2f}", fontsize=9); a.set_yticks([])
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)

def ascend(v, target):
    path = [v]
    while True:
        nb = G.neighbors(v)
        if len(path) == 1: nb = nb[own[nb] == target]
        hi = nb[f[nb] > f[v]]
        if not len(hi): return path
        v = hi[np.argmax(f[hi])]; path.append(v)

# ---- saddle 24: main body vs the West Hollywood peak -----------------------------------------
s24 = doc["saddles"][24]; sv24 = s24["vertex"]
A = np.flatnonzero(own == 0); B = np.flatnonzero(own == 11)
r24 = split_rows(A, B, sv24)
hist_fig(A, B, sv24, r24, f"peak 0 region ({len(A)})", f"peak 11 region ({len(B)})", "#d9534f", "#7cb342",
         "Saddle 24 (f 0.75): only 2 communities stand above it on the peak-11 side, so the whole regions are compared",
         "cc_split24.png")
chain = ascend(sv24, 0)[::-1] + ascend(sv24, 11)[1:]
W = ["OwnOccMedVal", "perCapInc", "PctPopUnderPov", "PctIlleg", "racepctblack", "racePctHisp"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 5.4), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
x = np.arange(len(chain)); si = chain.index(sv24)
a1.plot(x, f[chain], "o-", c="k"); a1.axvline(si, c="#e08a00", ls="--"); a1.set_ylabel("f")
a1.set_title("Walking over saddle 24: peak 0 side  <-  North Miami (saddle)  ->  West Hollywood")
for name, c_ in zip(W, ["#2e7d32", "#43a047", "#c62828", "#8e24aa", "#6d4c41", "#f9a825"]):
    a2.plot(x, col(name)[chain], "o-", c=c_, label=name, lw=2)
a2.axvline(si, c="#e08a00", ls="--"); a2.set_ylabel("attribute (UCI 0..1)")
a2.set_xticks(x, [ids[v] for v in chain], fontsize=8)
a2.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.savefig(OUT / "cc_walk24.png"); plt.close(fig)
NUM["saddle24"] = {"f": s24["value"], "persistence": s24["persistence"], "community": truth["sample_ids"][sv24],
                   "above_A": int(((f > s24["value"]) & (own == 0)).sum()), "above_B": int(((f > s24["value"]) & (own == 11)).sum()),
                   "above_B_ids": [truth["sample_ids"][i] for i in np.flatnonzero((f > s24["value"]) & (own == 11))],
                   "chain": [[truth["sample_ids"][v], float(f[v])] + [float(col(n)[v]) for n in W] for v in chain],
                   "chain_cols": W, "rows": r24[:10],
                   "B_region_states": Counter(truth["point_classes"][1]["names"][s] for s in np.array(truth["point_classes"][1]["values"])[B]).most_common(5)}

# ---- saddle 60: main body vs the Plant City / Texas peak (both hills >= 5) ---------------------
s60 = doc["saddles"][60]; sv60 = s60["vertex"]
A = np.flatnonzero((f > s60["value"]) & (own == 0)); B = np.flatnonzero((f > s60["value"]) & (own == 15))
r60 = split_rows(A, B, sv60)
hist_fig(A, B, sv60, r60, f"peak 0 hill ({len(A)})", f"peak 15 hill ({len(B)})", "#d9534f", "#ff9800",
         "Saddle 60 (f 0.52): the high-crime communities on each side, compared", "cc_split60.png")
NUM["saddle60"] = {"f": s60["value"], "persistence": s60["persistence"], "community": truth["sample_ids"][sv60],
                   "nA": len(A), "nB": len(B), "B_ids": [[truth["sample_ids"][i], float(f[i])] for i in B],
                   "A_urban": float((col("pctUrban")[A] == 1).mean()), "B_urban": float((col("pctUrban")[B] == 1).mean()),
                   "rows": r60[:10],
                   "A_regions": Counter(RN[x] for x in RL[A]).most_common(4), "B_regions": Counter(RN[x] for x in RL[B]).most_common(4)}

# ---- the neighbourhood graph follows pctUrban ------------------------------------------------
u = col("pctUrban"); nbr = np.array([G.neighbors(i)[:15] for i in range(len(f))], dtype=object)
both = (u == 0) | (u == 1)
same = np.mean([np.mean(u[G.neighbors(i)] == u[i]) for i in np.flatnonzero(both)])
NUM["pctUrban"] = {"zero": int((u == 0).sum()), "one": int((u == 1).sum()), "between": int(((u > 0) & (u < 1)).sum()),
                   "neighbours_same_class": float(same), "chance": float((u[both] == 0).mean() ** 2 + (u[both] == 1).mean() ** 2)}
NUM["ties"] = {"unique_f": int(len(np.unique(f))), "f_eq_1": int((f == 1).sum())}
(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
print("wrote figures and numbers.json")
