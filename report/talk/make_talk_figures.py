#!/usr/bin/env python3
"""Background figure for the talk: what an extremum graph is, on a small 2-D field.

    python3 report/talk/make_talk_figures.py

The graph is computed with the project's own pipeline (Freudenthal grid graph + extremum_graph).
Writes fig/bg_concept.png.
"""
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
print(f"{len(P)} peaks, {len(S)} saddles -> fig/bg_concept.png")
