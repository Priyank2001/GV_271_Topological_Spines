#!/usr/bin/env python3
"""Visual explanation of the two saddle problems and how our pipeline solves them.

Run from repo root:
    .venv/bin/python report/talk/make_saddle_visual.py

Writes report/talk/fig/saddle_problems_visual.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipeline.backends import NumpyBackend  # noqa: E402
from pipeline.extremum_graph import extremum_graph  # noqa: E402
from pipeline.neighbor_graph import NeighborGraph, freudenthal_grid_graph  # noqa: E402

OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)


def upper_link_pieces(rank: np.ndarray, g: NeighborGraph, v: int) -> int:
    nb = g.neighbors(v)
    hi = nb[rank[nb] > rank[v]]
    if len(hi) <= 1:
        return len(hi)
    hi_set = set(hi.tolist())
    seen, comps = set(), 0
    for u in hi.tolist():
        if u in seen:
            continue
        comps += 1
        stack = [u]
        seen.add(u)
        while stack:
            c = stack.pop()
            for w in g.neighbors(c).tolist():
                if w in hi_set and w not in seen:
                    seen.add(w)
                    stack.append(w)
    return comps


def build_ring_field(n: int = 121):
    x = np.linspace(-3.8, 3.8, n)
    X, Y = np.meshgrid(x, x)
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    F = np.zeros_like(X)
    for i, th in enumerate(angles):
        cx, cy = 2.2 * np.cos(th), 2.2 * np.sin(th)
        h = 1.0 - 0.015 * i
        F += h * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * 0.72 ** 2))
    F += 0.001 * X - 0.0007 * Y
    return x, X, Y, F


def plot_ring_panel(ax, X, Y, F, eg, pl_flags, title, subtitle, highlight_bad=False):
    n = X.shape[0]
    basin_cols = ListedColormap([
        "#f6d6d6", "#d6e6f6", "#d9efd4", "#f7ecd0", "#e6d8f2", "#d4efef"
    ])
    reg = eg.region.reshape(n, n)
    extent = [X.min(), X.max(), Y.min(), Y.max()]
    ax.imshow(reg, origin="lower", extent=extent, cmap=basin_cols, alpha=0.9)
    ax.contour(X, Y, F, levels=11, colors="#555555", linewidths=0.45, alpha=0.55)

    xf, yf = X.ravel(), Y.ravel()
    xy = lambda v: (xf[v], yf[v])

    # Draw edges: valid vs false bowl-floor links
    for i, s in enumerate(eg.saddles):
        is_valid = pl_flags[i]
        p0, p1 = eg.saddle_peaks[i]
        sx, sy = xy(s)
        for p in (p0, p1):
            px, py = xy(eg.peaks[p])
            if is_valid:
                ax.plot([sx, px], [sy, py], color="#1f2937", lw=2.1, zorder=3)
            else:
                ax.plot([sx, px], [sy, py], color="#dc2626", lw=2.0, ls="--", zorder=4)

    # Draw peaks
    for idx, v in enumerate(eg.peaks):
        px, py = xy(v)
        ax.scatter(px, py, c="#1d4ed8", s=78, edgecolor="white", linewidth=1.2, zorder=6)

    # Draw saddles
    for i, v in enumerate(eg.saddles):
        sx, sy = xy(v)
        if pl_flags[i]:
            ax.scatter(sx, sy, c="#f59e0b", marker="X", s=105, edgecolor="#1f2937",
                       linewidth=0.8, zorder=7)
        else:
            ax.scatter(sx, sy, c="#dc2626", marker="X", s=125, edgecolor="white",
                       linewidth=0.9, zorder=8)

    # Highlight the bowl floor region
    circle = plt.Circle((0, 0), 0.58, fill=False,
                        edgecolor="#dc2626" if highlight_bad else "#15803d",
                        lw=1.5, ls=":", zorder=5)
    ax.add_patch(circle)
    if highlight_bad:
        ax.annotate(
            "Bowl floor (min)\n3 false saddles:\nPL-valid = False,\nrelief ≤ 0.03",
            xy=(0.06, -0.06), xytext=(-3.55, -3.45),
            fontsize=8.5, color="#991b1b", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3, connectionstyle="arc3,rad=-0.15"),
            zorder=9,
        )
    else:
        ax.annotate(
            "Clean bowl floor:\nupper-link (2+ pieces)\n+ uphill arcs + relief ≥ 0.5",
            xy=(0.0, -0.58), xytext=(-3.55, -3.45),
            fontsize=8.5, color="#166534", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdf4", ec="#15803d", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.3, connectionstyle="arc3,rad=-0.15"),
            zorder=9,
        )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=18)
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.2, color="#334155")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_edgecolor("#cbd5e1")


def plot_pstar_panel(ax, xs, ys, x_smooth, y_smooth, eg, kept_saddles, title, subtitle, is_broken):
    # Profile curve
    ax.fill_between(x_smooth, 0, y_smooth, color="#e2e8f0", alpha=0.55, zorder=1)
    ax.plot(x_smooth, y_smooth, color="#64748b", lw=1.6, zorder=2)

    # Threshold line note
    labels = ["A\n(9.5)", "s3\n(3.0)", "B\n(7.0)", "s1\n(6.0)", "C\n(8.0)", "s2\n(5.0)", "D\n(10.0)"]
    # Node roles at t = 4.0:
    # surviving peaks: 0 (A), 6 (D); hidden peaks: 2 (B), 4 (C)
    # saddles: 1 (s3, p=6.5), 3 (s1, p=1.0), 5 (s2, p=3.0)
    surviving = {0, 6}
    hidden = {2, 4}
    saddle_nodes = {1: ("s3", 6.5), 3: ("s1", 1.0), 5: ("s2", 3.0)}

    # Draw arcs along the mountain profile
    # Each saddle connects (v-1) and (v+1)
    for sv in (1, 3, 5):
        lo_x, hi_x = xs[sv - 1], xs[sv + 1]
        mask = (x_smooth >= lo_x) & (x_smooth <= hi_x)
        if sv in kept_saddles:
            col = "#0d9488" if not is_broken else "#ea580c"
            ax.plot(x_smooth[mask], y_smooth[mask], color=col, lw=4.0, zorder=4)
        else:
            ax.plot(x_smooth[mask], y_smooth[mask], color="#dc2626", lw=2.2, ls=":", alpha=0.85, zorder=3)

    # Draw vertices
    for v in range(7):
        if v in surviving:
            ax.scatter(xs[v], ys[v], c="#1d4ed8", s=110, edgecolor="white", lw=1.4, zorder=7)
            ax.text(xs[v], ys[v] + 0.45, labels[v], ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color="#1e3a8a")
        elif v in hidden:
            ax.scatter(xs[v], ys[v], c="white", s=95, edgecolor="#475569", lw=1.8, ls="--", zorder=7)
            ax.text(xs[v], ys[v] + 0.42, labels[v] + "\n(hidden)", ha="center", va="bottom",
                    fontsize=8, color="#475569")
        else:
            name, pval = saddle_nodes[v]
            in_kept = v in kept_saddles
            fc = "#f59e0b" if in_kept else "#fee2e2"
            ec = "#1f2937" if in_kept else "#dc2626"
            ax.scatter(xs[v], ys[v], c=fc, marker="X", s=115, edgecolor=ec, lw=1.0, zorder=7)
            pstar_val = pval if (is_broken and v in (3, 5)) else 6.5
            tag = f"{name}\np={pval:.1f}, p*={pstar_val:.1f}"
            y_off = -0.65 if v != 1 else -0.65
            ax.text(xs[v], ys[v] + y_off, tag, ha="center", va="top",
                    fontsize=8, color="#991b1b" if not in_kept else "#0f172a",
                    fontweight="bold" if not in_kept else "normal")

    if is_broken:
        # Highlight stranded endpoint at hidden peak B (arrow routes cleanly left of s1)
        ax.annotate(
            "Link from s3 stops dead at hidden peak B!\n(s1, s2 dropped since p* < 4.0;\nno ridge reaches surviving peak D)",
            xy=(xs[2] - 0.03, ys[2] - 0.25), xytext=(2.05, 0.85),
            fontsize=8.3, color="#991b1b", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.34", fc="#fef2f2", ec="#dc2626", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4, connectionstyle="arc3,rad=-0.22"),
            zorder=9,
        )
        # Red gap badge
        ax.text(4.0, 6.55, "MISSING RIDGE", ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#dc2626",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#dc2626", lw=0.8, alpha=0.92),
                zorder=8)
    else:
        ax.annotate(
            "Unbroken ridge A → D through hidden B, C\n(backward undo pass sets\np*(s1) = p*(s2) = 6.5 ≥ 4.0)",
            xy=(xs[4] - 0.05, ys[4] - 0.35), xytext=(2.25, 0.85),
            fontsize=8.3, color="#115e59", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.34", fc="#f0fdfa", ec="#0d9488", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#0d9488", lw=1.4, connectionstyle="arc3,rad=-0.12"),
            zorder=9,
        )

    ax.set_xlim(-0.55, 6.55)
    ax.set_ylim(0.2, 11.9)
    ax.set_ylabel("field value f", fontsize=9)
    ax.set_xticks([])
    ax.set_title(title, fontsize=11, fontweight="bold", pad=18)
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.2, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_edgecolor("#94a3b8")
    ax.spines["bottom"].set_edgecolor("#94a3b8")


def main():
    # --- Row 1 data: 2D 6-peak ring computed with actual pipeline ---
    n = 121
    _, X, Y, F = build_ring_field(n)
    g = freudenthal_grid_graph((n, n))
    rank = NumpyBackend().total_order(F.ravel())

    eg_old = extremum_graph(F.ravel(), g, min_loop_relief=0.0, saddles="passes").simplify(0.05)
    eg_new = extremum_graph(F.ravel(), g, min_loop_relief=0.5, saddles="anyeg").simplify(0.05)

    pl_old = [upper_link_pieces(rank, g, int(v)) >= 2 for v in eg_old.saddles]
    pl_new = [upper_link_pieces(rank, g, int(v)) >= 2 for v in eg_new.saddles]

    # --- Row 2 data: 4-peak 1D chain computed with actual pipeline ---
    xs = np.arange(7, dtype=float)
    ys = np.array([9.5, 3.0, 7.0, 6.0, 8.0, 5.0, 10.0])
    g1d = NeighborGraph.from_edges(7, np.array([[i, i + 1] for i in range(6)]))
    eg1d = extremum_graph(ys, g1d, min_loop_relief=0.0, saddles="passes")
    assert eg1d.arc_mask(4.0).all()

    interp = PchipInterpolator(xs, ys)
    x_smooth = np.linspace(0, 6, 400)
    y_smooth = interp(x_smooth)

    # --- Compose 2x2 figure ---
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), gridspec_kw={"height_ratios": [1.15, 0.95]})
    fig.patch.set_facecolor("white")

    # Row 1: Bowl-floor saddles
    plot_ring_panel(
        axes[0, 0], X, Y, F, eg_old, pl_old,
        title="Problem 1 — Before (basin-boundary passes)",
        subtitle=f"{eg_old.num_peaks} peaks, {eg_old.num_saddles} saddles ({sum(pl_old)}/{len(pl_old)} PL-valid): unrelated basins linked at bowl floor",
        highlight_bad=True,
    )
    plot_ring_panel(
        axes[0, 1], X, Y, F, eg_new, pl_new,
        title="Problem 1 — After (AnyEG upper-link + uphill arcs + relief)",
        subtitle=f"{eg_new.num_peaks} peaks, {eg_new.num_saddles} saddles ({sum(pl_new)}/{len(pl_new)} PL-valid): exact 6-cycle",
        highlight_bad=False,
    )

    # Row 2: p* ridge connectivity at threshold t = 4.0
    plot_pstar_panel(
        axes[1, 0], xs, ys, x_smooth, y_smooth, eg1d,
        kept_saddles={1},  # Algorithm 1 leaves s1 (p*=1) and s2 (p*=3) < 4.0
        title="Problem 2 — Paper's Algorithm 1 for p* (t = 4.0)",
        subtitle="Only reversed dead path marked → s1, s2 dropped; link ends in mid-air",
        is_broken=True,
    )
    plot_pstar_panel(
        axes[1, 1], xs, ys, x_smooth, y_smooth, eg1d,
        kept_saddles={1, 3, 5},  # Exact two-pass p* keeps all three (p*=6.5 >= 4.0)
        title="Problem 2 — Our exact two-pass p* (t = 4.0)",
        subtitle="Forward cancel + backward undo marks all needed edges → 0 stranded",
        is_broken=False,
    )

    # Shared legend at bottom
    handles = [
        plt.Line2D([], [], color="#1d4ed8", marker="o", ls="none", markersize=8, label="Surviving peak"),
        plt.Line2D([], [], color="#475569", marker="o", mfc="white", ls="none", markersize=8, label="Merged (hidden) peak"),
        plt.Line2D([], [], color="#f59e0b", marker="X", mec="#1f2937", ls="none", markersize=9, label="Valid / drawn saddle"),
        plt.Line2D([], [], color="#dc2626", marker="X", ls="--", lw=1.8, markersize=9, label="False / dropped saddle or broken ridge"),
        plt.Line2D([], [], color="#0d9488", lw=3.5, label="Exact p* ridge through merged peaks"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True,
               facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=9, bbox_to_anchor=(0.5, 0.005))

    fig.tight_layout(rect=[0, 0.065, 1, 1], h_pad=2.2, w_pad=1.6)
    out_path = OUT / "saddle_problems_visual.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
