#!/usr/bin/env python3
"""Talk figures:
  1. bg_concept.png: what an extremum graph is, on a small 2-D field.
  2. motiv_projections.png: why 2-D projections (PCA, t-SNE) fall short on 20-D PBMC 3k.

    python3 report/talk/make_talk_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.neighbor_graph import freudenthal_grid_graph  # noqa: E402
from pipeline.extremum_graph import extremum_graph  # noqa: E402

OUT = Path(__file__).parent / "fig"; OUT.mkdir(exist_ok=True)
n = 121
x = np.linspace(-3, 3, n); X, Y = np.meshgrid(x, x)
bumps = [(-1.4, 0.9, 1.0, 0.75), (1.3, 1.1, 0.8, 0.7), (0.2, -1.3, 0.62, 0.65)]
F = sum(h * np.exp(-((X - a) ** 2 + (Y - b) ** 2) / (2 * s ** 2)) for a, b, h, s in bumps)
F = F + 0.002 * X                       # break exact symmetries
eg = extremum_graph(F.reshape(-1), freudenthal_grid_graph((n, n)))
simple = eg.simplify(0.05)
P = simple.peaks; S = simple.saddles
xy = lambda v: (X.reshape(-1)[v], Y.reshape(-1)[v])

plt.rcParams.update({"font.size": 11})
fig = plt.figure(figsize=(15, 4.6))
# (a) the field as a surface
a = fig.add_subplot(1, 3, 1, projection="3d", computed_zorder=False)
a.plot_surface(X, Y, F, cmap="viridis", rstride=3, cstride=3, lw=0, antialiased=True)
for v in P:
    a.scatter(*xy(v), F.reshape(-1)[v] + 0.03, c="red", s=50, depthshade=False)
for v in S:
    a.scatter(*xy(v), F.reshape(-1)[v] + 0.03, c="orange", marker="X", s=70, depthshade=False)
a.set_title("(a) a scalar field f: peaks (red), saddles (orange)")
a.set_xticks([]); a.set_yticks([]); a.set_zticks([]); a.view_init(38, -60)
# (b) basins + extremum graph
b = fig.add_subplot(1, 3, 2)
cols = ListedColormap(["#f4a6a6", "#a6c8f4", "#b9e4a8", "#f4dea6"][: len(P)])
reg = simple.region.reshape(n, n)
b.imshow(reg, origin="lower", extent=[-3, 3, -3, 3], cmap=cols, alpha=0.85)
b.contour(X, Y, F, levels=12, colors="k", linewidths=0.4, alpha=0.5)
for i, s in enumerate(S):
    for p in simple.saddle_peaks[i]:
        b.plot(*zip(xy(s), xy(P[p])), c="k", lw=2)
for v in P: b.scatter(*xy(v), c="red", s=80, zorder=5, edgecolor="k")
for v in S: b.scatter(*xy(v), c="orange", marker="X", s=110, zorder=5, edgecolor="k")
b.set_title("(b) basins (steepest ascent) + extremum graph")
b.set_xticks([]); b.set_yticks([])
# (c) persistence along the height axis
c = fig.add_subplot(1, 3, 3)
order = np.argsort(-simple.peak_values)
for j, i in enumerate(order):
    top = simple.peak_values[i]
    pers = simple.peak_persistence[i]
    low = top - pers if np.isfinite(pers) else 0
    c.plot([j, j], [low, top], lw=10, c=["#d9534f", "#3b7fd9", "#4caf50"][j % 3], solid_capstyle="butt")
    c.text(j, top + 0.02, "global max" if not np.isfinite(pers) else f"pers {pers:.2f}", ha="center", fontsize=10)
for i, s in enumerate(S):
    c.axhline(simple.saddle_values[i], ls="--", c="orange", lw=1)
    c.text(len(P) - 0.45, simple.saddle_values[i] + 0.01, f"saddle {simple.saddle_values[i]:.2f}", fontsize=9, color="#b06a00")
c.set_xlim(-0.6, len(P) + 0.2); c.set_ylim(0, 1.12); c.set_xticks([]); c.set_ylabel("f")
c.set_title("(c) persistence = peak height − saddle height")
for sp in ("top", "right"): c.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "bg_concept.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"{len(P)} peaks, {len(S)} saddles -> fig/bg_concept.png")

# ---- Motivation figure: 2-D PCA vs t-SNE on 20-D PBMC 3k ----------------------------------
doc = json.loads((ROOT / "web/data/pbmc3k_types.json").read_text())
truth = json.loads((ROOT / "generator/datasets/pbmc3k_types/truth.json").read_text())
cls = truth["point_classes"][0]
tnames = cls["names"]
labels = np.array(cls["values"])
pca = np.array(doc["data"]["embeddings"]["pca"], dtype=float).reshape(-1, 2)
tsne = np.array(doc["data"]["embeddings"]["tsne"], dtype=float).reshape(-1, 2)

# Consistent, high-contrast palette matching the talk's cell-type story
palette = {
    "CD4 T": "#d73a31",
    "CD8 T": "#f28e2b",
    "NK": "#2bb69c",
    "B": "#a3be24",
    "CD14 monocyte": "#3b7fd9",
    "FCGR3A monocyte": "#7b45d8",
    "Dendritic": "#54a24b",
    "Megakaryocyte": "#7f7f7f",
}
short_names = {
    "CD4 T": "CD4 T",
    "CD8 T": "CD8 T",
    "NK": "NK",
    "B": "B",
    "CD14 monocyte": "CD14 mono",
    "FCGR3A monocyte": "FCGR3A mono",
    "Dendritic": "DC",
    "Megakaryocyte": "Platelet",
}

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
for ax, emb, title in [
    (axes[0], pca, "2-D PCA (linear)\nmerges overlapping types"),
    (axes[1], tsne, "t-SNE (non-linear)\ndistorts distances, hides links"),
]:
    for i, name in enumerate(tnames):
        m = labels == i
        ax.scatter(emb[m, 0], emb[m, 1], s=7, alpha=0.82, lw=0,
                   color=palette[name], label=short_names[name])
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#94a3b8")

# Annotate overlap in PCA (CD14 mono, FCGR3A mono, DC)
m_myeloid = np.isin(labels, [tnames.index("CD14 monocyte"), tnames.index("FCGR3A monocyte")])
cx, cy = pca[m_myeloid].mean(axis=0)
axes[0].annotate(
    "CD14 + FCGR3A\nmonocytes overlap",
    xy=(cx, cy), xytext=(cx + 0.05, cy - 0.55),
    fontsize=8.5, fontweight="bold", color="#1e293b",
    bbox=dict(boxstyle="round,pad=0.25", fc="#fff7ed", ec="#ea580c", lw=0.9),
    arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.3),
)

# Annotate missing topology in t-SNE
c_t = tsne[labels == tnames.index("CD4 T")].mean(axis=0)
c_b = tsne[labels == tnames.index("B")].mean(axis=0)
c_m = tsne[labels == tnames.index("CD14 monocyte")].mean(axis=0)
c_f = tsne[labels == tnames.index("FCGR3A monocyte")].mean(axis=0)
for p1, p2 in [(c_t, c_b), (c_t, c_m), (c_m, c_f)]:
    axes[1].plot([p1[0], p2[0]], [p1[1], p2[1]], ls="--", lw=1.1, color="#64748b", alpha=0.85)
    mx, my = (p1 + p2) / 2
    axes[1].text(mx, my, "?", ha="center", va="center", fontsize=10, fontweight="bold",
                 color="#b91c1c",
                 bbox=dict(boxstyle="circle,pad=0.14", fc="white", ec="#dc2626", lw=0.9))

handles, leg_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, leg_labels, loc="lower center", ncol=4, frameon=False,
           fontsize=8.8, markerscale=2.3, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=[0, 0.11, 1, 1], w_pad=1.4)
fig.savefig(OUT / "motiv_projections.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("wrote -> fig/motiv_projections.png")
