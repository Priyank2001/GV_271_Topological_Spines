"""
Figures of the sharpness study (``python3 -m landscape.sharpness_study plot``), from the cached samples and
``comparison/results/loss_landscape_sharpness.json``:

    loss_landscape_sharpness_hero.png/.svg   MNIST, 2 x 3: rows f_train / f_test, columns underfit / good / overfit
    loss_landscape_sharpness_datasets.png    3 x 3: MNIST, digits, PBMC 3k x the three stages
    loss_landscape_sharpness_metrics.png     basin width vs lambda_max, stress-test drops, rise of L with radius

Every spine and contour map of one task uses ONE value range and ONE set of isovalues
(``sharpness_study.shared_levels``: 20 evenly spaced values of f = -log L over the range of all six
landscapes of the task, the viewer's NDDAV levels), so peak heights and contour widths are comparable.

The spine of a one-peak landscape (every landscape here has one peak and no saddle) is drawn as the viewer's
NDDAV style draws it: per isovalue c below the peak, a circle around the peak whose radius is proportional to
V(c)^(2/d) = V(c) (d = 2), V(c) = the share of the peak's region (kNN extremum graph, Sobol points) with f > c.
"""
from __future__ import annotations

import json
import textwrap

import numpy as np

from . import sharpness_study as S

CMAP = "Spectral_r"         # cool = high loss, warm = low loss
STAR = dict(marker="*", s=90, c="#ffd200", edgecolors="black", linewidths=0.7, zorder=9)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    return plt


def results() -> dict:
    return json.loads((S.RESULTS / "loss_landscape_sharpness.json").read_text())


def row_of(res: dict, task: str, stage: str) -> dict:
    return next(r for r in res["rows"] if r["task"] == task and r["stage"] == stage)


def spine_volumes(task: S.Task, stage: str, split: str, levels: np.ndarray) -> tuple[np.ndarray, float]:
    """V(c) for every level (share of the global peak's region above c) and the peak's value f_max."""
    from pipeline.extremum_graph import extremum_graph
    from pipeline.neighbor_graph import knn_graph
    s = S.samples(task, stage, "plane", "sobol")
    f = -np.log(s[split]["loss"])
    lo, hi = float(f.min()), float(f.max())
    eg = extremum_graph((f - lo) / (hi - lo), knn_graph(s["x"], S.K))
    mine = eg.region == 0                                  # region of the global peak (id 0)
    top = float(f[eg.peaks[0]])
    V = np.array([(f[mine] > c).sum() / len(f) for c in levels])
    return V, top


def draw_spine(ax, task, stage, split, levels, norm, cmap, label=True, inner=True):
    """Nested NDDAV-style contours of the one peak at the shared isovalues; with ``inner``, also the two inner
    contours the widths measure (L = L_min + 0.1 solid, + 0.25 dashed; white). Returns V."""
    from matplotlib.patches import Circle
    V, top = spine_volumes(task, stage, split, levels)
    for c, v in zip(levels, V):
        if c >= top or v <= 0:
            continue
        ax.add_patch(Circle((0, 0), v, facecolor=cmap(norm(c)), edgecolor="black", linewidth=0.4, zorder=2))
    if inner:
        Lmin = np.exp(-top)
        Vi, _ = spine_volumes(task, stage, split, -np.log(Lmin + np.array(S.WIDTH_DELTAS)))
        for v, ls in zip(Vi, ("-", "--")):
            ax.add_patch(Circle((0, 0), v, facecolor="none", edgecolor="white", linewidth=2.6, zorder=3))
            ax.add_patch(Circle((0, 0), v, facecolor="none", edgecolor="black", linewidth=1.3, linestyle=ls, zorder=4))
    ax.scatter([0], [0], marker="o", s=26, c=[cmap(norm(top))], edgecolors="black", linewidths=0.8, zorder=5)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")
    if label:
        n = int(((levels < top) & (V > 0)).sum())
        ax.text(0, -1.06, f"peak L = {np.exp(-top):.3g}  ·  {n}/{len(levels)} rings", ha="center", va="top", fontsize=8.5)
    return V


def draw_map(ax, task, stage, split, levels, norm, cmap, hi):
    """Filled contour map of f on the 65 x 65 grid with the task's shared isovalues."""
    s = S.samples(task, stage, "plane", "grid")
    n = S.N_GRID
    U, W = (s["x"][:, i].reshape(n, n) for i in (0, 1))
    Z = -np.log(s[split]["loss"]).reshape(n, n)
    bounds = list(levels) + [hi + 1e-9]
    ax.contourf(U, W, Z, levels=bounds, cmap=cmap, norm=norm, extend="neither")
    ax.contour(U, W, Z, levels=levels, colors="black", linewidths=0.3, alpha=0.5)
    zmax = Z.max()
    inner = sorted(-np.log(np.exp(-zmax) + np.array(S.WIDTH_DELTAS)))
    ax.contour(U, W, Z, levels=inner, colors="white", linewidths=2.4)
    ax.contour(U, W, Z, levels=inner, colors="black", linewidths=1.1, linestyles=["--", "-"])
    ax.scatter([0], [0], **{**STAR, "s": 55})
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)


def level_colorbar(fig, ax_or_cax, levels, norm, cmap, hi, horizontal=False, cax=True):
    import matplotlib as mpl
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    kw = dict(cax=ax_or_cax) if cax else dict(ax=ax_or_cax)
    cb = fig.colorbar(sm, orientation="horizontal" if horizontal else "vertical", **kw)
    ticks = list(levels) + [hi]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{np.exp(-t):.2g}" for t in ticks])
    cb.ax.tick_params(labelsize=7.5)
    cb.set_label("loss L at each shared isovalue (f = -log L; warm = low loss)", fontsize=8.5)
    return cb


# ---------------------------------------------------------------------------------------------
def hero(res: dict) -> list:
    plt = _mpl()
    from matplotlib import colors
    task = S.TASKS["mnist"]
    levels = S.shared_levels(task)
    lo, hi = S.shared_range(task)
    norm = colors.Normalize(lo, hi)
    cmap = plt.get_cmap(CMAP)
    fig = plt.figure(figsize=(15, 9.4))
    outer = fig.add_gridspec(3, 3, left=0.06, right=0.9, top=0.84, bottom=0.015, hspace=0.16, wspace=0.07,
                             height_ratios=[1, 1, 0.42])
    for j, stage in enumerate(S.STAGES):
        r = row_of(res, "mnist", stage)
        for i, split in enumerate(S.SPLITS):
            cell = outer[i, j].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.04)
            a1, a2 = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
            draw_spine(a1, task, stage, split, levels, norm, cmap)
            draw_map(a2, task, stage, split, levels, norm, cmap, hi)
            w = r[f"plane_{split}"]
            a2.set_title(f"width +0.1: {w['width_0.1']:.1%}", fontsize=8.5, fontweight="normal", pad=3)
            if i == 0:
                a1.set_title(S.STAGE_LABEL[stage] + f"  (epoch {r['epoch']})", fontsize=13, loc="left", x=0.0, pad=8)
            if j == 0:
                a1.text(-1.38, 0, ("TRAIN loss\n(noisy labels,\nwhat SGD fits)" if split == "train"
                                   else "TEST loss\n(clean labels)"), rotation=90, ha="center", va="center",
                        fontsize=11.5, fontweight="bold")
        ax = fig.add_subplot(outer[2, j])
        ax.axis("off")
        txt = (f"Test acc {r['test_acc']:.1%}    gap L_test − L_train {r['gap']:+.2f}\n"
               f"Basin width {r['plane_train']['width_0.1']:.0%} train / {r['plane_test']['width_0.1']:.0%} test"
               f"  ·  λ_max {r['lambda_max']:.1f} (local)\n"
               f"INT8 {-100 * r['int8_drop']:+.1f} pt  ·  weight noise {-100 * r['noise0.2_drop']:+.1f} pt  ·  "
               f"input noise {-100 * r['input_noise_drop']:+.1f} pt")
        ax.text(0.0, 0.95, txt, va="top", ha="left", fontsize=9.6, linespacing=1.55, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.45", fc="#f6f6f6", ec="#bbbbbb"))
    cax = fig.add_axes([0.915, 0.3, 0.012, 0.52])
    level_colorbar(fig, cax, levels[::2], norm, cmap, hi)
    m = res["tasks"]["mnist"]
    fig.suptitle("How training reshapes the loss basin: MNIST MLP 784-64-64-10, "
                 f"{m['n']['train']:,} training images with {m['flipped']} wrong labels (15%)", x=0.06, ha="left",
                 fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.06, 0.935, "Each cell: topological spine of f = −log L (left: one ring per shared isovalue, radius ∝ share "
             "of the box above it, as the viewer's NDDAV style) and the contour map of the same plane (right).\n"
             "Bold rings / lines: the inner contours L = L_min + 0.1 (solid) and + 0.25 (dashed); 'basin width' = the "
             "share of the box inside the solid one.\n"
             "Li et al.'s plane θ + a·d₁ + b·d₂, (a, b) ∈ [−1, 1]², filter-normalised random directions (same seed for "
             "every stage). ONE value range and 20 shared isovalues for all six panels; ★ = the network.\nReadouts: "
             "accuracy drops on the clean test set (weight noise σ = 0.2 of each row's norm; input noise 0.5 sd).",
             fontsize=9.4, va="top", color="#333", linespacing=1.45)
    outs = []
    for ext in ("png", "svg"):
        p = S.RESULTS / f"loss_landscape_sharpness_hero.{ext}"
        fig.savefig(p, dpi=220 if ext == "png" else None)
        outs.append(p)
    plt.close(fig)
    return outs


def datasets(res: dict):
    plt = _mpl()
    from matplotlib import colors
    names = S.MAIN_TASKS
    fig = plt.figure(figsize=(15, 11.4))
    outer = fig.add_gridspec(len(names), 4, left=0.075, right=0.93, top=0.88, bottom=0.03, hspace=0.3, wspace=0.08,
                             width_ratios=[1, 1, 1, 0.05])
    cmap = plt.get_cmap(CMAP)
    for i, name in enumerate(names):
        task = S.TASKS[name]
        levels = S.shared_levels(task)
        lo, hi = S.shared_range(task)
        norm = colors.Normalize(lo, hi)
        for j, stage in enumerate(S.STAGES):
            r = row_of(res, name, stage)
            cell = outer[i, j].subgridspec(1, 2, wspace=0.02)
            for k, split in enumerate(S.SPLITS):
                ax = fig.add_subplot(cell[k])
                draw_spine(ax, task, stage, split, levels, norm, cmap, label=False)
                V, top = spine_volumes(task, stage, split, levels)
                ax.set_title(f"{split}: L = {np.exp(-top):.2g}, width {r[f'plane_{split}']['width_0.1']:.0%}",
                             fontsize=8.6, fontweight="normal", pad=1)
            ax0 = fig.add_subplot(cell[:])
            ax0.axis("off")
            ax0.text(0.5, -0.07, f"test acc {r['test_acc']:.1%}  ·  gap {r['gap']:+.2f}  ·  noise σ=0.2 "
                     f"{-100 * r['noise0.2_drop']:+.1f} pt", transform=ax0.transAxes, ha="center", va="top", fontsize=9)
            if i == 0:
                ax0.set_title(S.STAGE_LABEL[stage], fontsize=13.5, pad=16)
        lab = res["tasks"][name]["label"]
        pos = outer[i, 0].get_position(fig)
        fig.text(0.03, 0.5 * (pos.y0 + pos.y1), "\n".join(textwrap.wrap(lab, 26)),
                 rotation=90, va="center", ha="center", fontsize=11, fontweight="bold")
        cax = fig.add_subplot(outer[i, 3])
        cb = level_colorbar(fig, cax, levels[::2], norm, cmap, hi)
        cb.set_label("L (shared levels)", fontsize=8)
    fig.suptitle("Same progression on three datasets: low and wide → higher, wide, train ≈ test → tallest but "
                 "pinched train core, collapsed test basin", x=0.02, ha="left", fontsize=13.5, fontweight="bold",
                 y=0.985)
    fig.text(0.02, 0.952, "Spine of f_train (left) and f_test (right) per stage, drawn as the viewer's NDDAV style; one "
             "value range and one set of 20 isovalues per row (dataset). Bold rings: L_min + 0.1 (solid) / + 0.25 "
             "(dashed);\n'width' = share of the box inside the solid one. 15% wrong training labels, plain SGD "
             "without weight decay.", fontsize=9.6, color="#333", va="top", linespacing=1.4)
    p = S.RESULTS / "loss_landscape_sharpness_datasets.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def metrics(res: dict):
    plt = _mpl()
    tasks = [t for t in res["tasks"] if t not in S.CONTROL_TASKS]
    col = {"mnist": "#1f77b4", "mnist_logreg": "#9467bd", "digits": "#2ca02c", "pbmc3k": "#d62728"}
    short = {"mnist": "MNIST MLP", "mnist_logreg": "MNIST log. reg. (convex)", "digits": "digits MLP",
             "pbmc3k": "PBMC 3k MLP"}
    mk = {"underfit": "o", "good": "s", "overfit": "^"}
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.8))
    plt.subplots_adjust(left=0.045, right=0.99, top=0.74, bottom=0.12, wspace=0.3)

    def series(ax, yfn, ylabel, title, logy=False, xs=None):
        for t in tasks:
            rs = [row_of(res, t, s) for s in S.STAGES]
            x = [r["plane_train"]["width_0.1"] for r in rs]
            y = [yfn(r) for r in rs]
            ax.plot(x, y, "-", c=col[t], lw=1.2, alpha=0.7)
            for xi, yi, s in zip(x, y, S.STAGES):
                ax.scatter(xi, yi, marker=mk[s], s=60, c=col[t], edgecolors="black", linewidths=0.6, zorder=5)
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("spine basin width: share of box with L_train ≤ L_min + 0.1", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title("\n".join(textwrap.wrap(title, 46)), fontsize=10.5, loc="left")
        ax.grid(alpha=0.3, which="both")

    series(axes[0], lambda r: r["lambda_max"], "top Hessian eigenvalue λ_max (train loss)",
           "(a) Local sharpness λ_max does NOT track the basin: it falls at overfit in 3/4 tasks "
           "(saturated softmax at L ≈ 0)", logy=True)
    for t in tasks:
        rs = [row_of(res, t, s) for s in S.STAGES]
        axes[0].plot([r["plane_train"]["width_0.1"] for r in rs], [r["lambda_max_fn"] for r in rs], ":", c=col[t], lw=1)
        for r, s in zip(rs, S.STAGES):
            axes[0].scatter(r["plane_train"]["width_0.1"], r["lambda_max_fn"], marker=mk[s], s=40, facecolors="none",
                            edgecolors=col[t], linewidths=1.0, zorder=5)
    axes[0].text(0.02, 0.02, "filled: λ_max(H)   hollow, dotted: λ_max(DHD), filter-normalised",
                 transform=axes[0].transAxes, fontsize=8)
    series(axes[1], lambda r: 100 * r["noise0.2_drop"], "test-accuracy drop (pt)",
           "(b) Narrower basin → larger drop under weight noise (σ = 0.2 of each row's norm; filled) and input "
           "noise (hollow)")
    for t in tasks:
        rs = [row_of(res, t, s) for s in S.STAGES]
        axes[1].plot([r["plane_train"]["width_0.1"] for r in rs], [100 * r["input_noise_drop"] for r in rs], ":",
                     c=col[t], lw=1)
        for r, s in zip(rs, S.STAGES):
            axes[1].scatter(r["plane_train"]["width_0.1"], 100 * r["input_noise_drop"], marker=mk[s], s=40,
                            facecolors="none", edgecolors=col[t], linewidths=1.0, zorder=5)
    series(axes[2], lambda r: 100 * r["int4_drop"], "test-accuracy drop (pt)",
           "(c) Quantisation: INT4 (filled) hurts most at overfit; INT8 (hollow) is harmless at every stage")
    for t in tasks:
        rs = [row_of(res, t, s) for s in S.STAGES]
        for r, s in zip(rs, S.STAGES):
            axes[2].scatter(r["plane_train"]["width_0.1"], 100 * r["int8_drop"], marker=mk[s], s=40, facecolors="none",
                            edgecolors=col[t], linewidths=1.0, zorder=5)
    axes[2].axhline(0, c="#888", lw=0.8)
    ax = axes[3]
    sig = res["settings"]["noise_sigmas"]
    for t in tasks:
        for s, ls in (("good", "-"), ("overfit", "--")):
            r = row_of(res, t, s)
            ax.plot(sig, [max(r[f"noise{x:g}_dloss_train"], 1e-5) for x in sig], ls, c=col[t], marker=mk[s], ms=5, lw=1.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("weight-noise radius σ (fraction of each row's norm)", fontsize=9)
    ax.set_ylabel("mean rise of L_train", fontsize=9.5)
    ax.set_xticks(sig, [f"{x:g}" for x in sig])
    ax.minorticks_off()
    ax.set_title("\n".join(textwrap.wrap("(d) Rise of L_train with weight-noise radius: overfit (dashed) rises above good "
                                         "(solid) at large radius in all tasks; for MNIST and digits it is FLATTER at "
                                         "small radius, which is all λ_max sees", 46)),
                 fontsize=10.5, loc="left")
    ax.grid(alpha=0.3, which="both")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], c=col[t], lw=2, label=short[t]) for t in tasks] + \
              [Line2D([], [], marker=mk[s], ls="", mfc="#999", mec="black", ms=8, label=S.STAGE_LABEL[s]) for s in S.STAGES]
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.985))
    fig.text(0.5, 0.905, "Lines of each colour run underfit → good → overfit. Widths from the 65 × 65 grid of the "
             "filter-normalised random plane; drops on the clean test set.", ha="center", fontsize=9.5, color="#333")
    p = S.RESULTS / "loss_landscape_sharpness_metrics.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_all() -> None:
    res = results()
    for p in hero(res) + [datasets(res), metrics(res)]:
        print(f"wrote {p}")


if __name__ == "__main__":
    plot_all()
