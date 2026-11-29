"""
Figures of the QAOA p = 1 benchmark (``python -m qaoa.plot``), from comparison/results/qaoa_p1_benchmark.json:

    qaoa_p1_success.png      success rate vs evaluations spent, per class and strategy
    qaoa_p1_landscape.png    one rugged instance: the landscape, its extremum graph, the coarse grid, where the
                             usual recipe and the extremum graph each end up
"""
from __future__ import annotations

import json

import numpy as np

from . import RESULTS
from . import study as Q

COL = {"grid-best": "#d62728", "grid-top3": "#ff7f0e", "eg-1": "#1f77b4", "eg-3": "#17becf",
       "eg-raw-1": "#9467bd", "eg-raw-3": "#2ca02c", "random": "#7f7f7f"}
LABEL = {"grid-best": "best grid point → local search (usual recipe)", "grid-top3": "3 best grid points → local search",
         "eg-1": "extremum graph, top maximum by interpolated height", "eg-3": "extremum graph, top 3 maxima (interp.)",
         "eg-raw-1": "extremum graph, top maximum by raw sample value",
         "eg-raw-3": "extremum graph, top 3 maxima (raw heights)", "random": "random starts (1, 3, 10, 30)"}
CLASS_LABEL = {"reg3": "unweighted 3-regular (control)", "er_w3": "dense, weights 1–3", "er_w10": "dense, weights 1–10"}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    return plt


def success_figure(res: dict):
    plt = _mpl()
    S = res["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    plt.subplots_adjust(left=0.05, right=0.99, top=0.78, bottom=0.12, wspace=0.06)
    for ax, cls in zip(axes, Q.CLASSES):
        for meth in ("grid-best", "grid-top3", "eg-1", "eg-raw-3", "eg-3"):
            R = sorted([s for s in S if s["class"] == cls and s["method"] == meth], key=lambda s: s["m"])
            ax.plot([s["evals_mean"] for s in R], [s["success"] for s in R], "-o", c=COL[meth], lw=2, ms=5,
                    label=LABEL[meth], zorder=3 if meth.startswith("eg") else 2)
        R = sorted([s for s in S if s["class"] == cls and s["method"].startswith("random")],
                   key=lambda s: s["evals_mean"])
        ax.plot([s["evals_mean"] for s in R], [s["success"] for s in R], "--s", c=COL["random"], lw=1.5, ms=5,
                label=LABEL["random"])
        for s in sorted([s for s in S if s["class"] == cls and s["method"] == "grid-best"], key=lambda s: s["m"]):
            ax.annotate(f"{2 * s['m'] - 1}×{s['m']}", (s["evals_mean"], -0.04), ha="center", fontsize=7.5,
                        color="#666", annotation_clip=False)
        ax.set_xscale("log")
        ax.set_ylim(-0.08, 1.04)
        ax.set_title(CLASS_LABEL[cls] + f"  ({res['settings']['instances_per_class']} graphs, n = "
                     f"{res['settings']['n']})", fontsize=11, loc="left")
        ax.set_xlabel("evaluations spent (grid samples + local search), mean", fontsize=9)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("share of graphs where the global optimum r* is found")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("QAOA p = 1 angle search: success vs cost (grid sizes marked under each curve)", x=0.05, ha="left",
                 fontsize=14, fontweight="bold", y=0.99)
    p = RESULTS / "qaoa_p1_success.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def landscape_figure(res: dict, cls: str, seed: int, m: int):
    """One instance on the (2m-1) x m grid: the 3 best grid points vs the 3 highest extremum-graph maxima as
    starts for the same local optimiser."""
    plt = _mpl()
    from landscape.sampling import grid
    from pipeline.extremum_graph import extremum_graph
    from pipeline.neighbor_graph import freudenthal_grid_graph
    q = Q.instance(cls, seed)
    T = Q.ground_truth(cls, seed)
    dense = (513, 257)
    X = grid(Q.BOX, dense)
    Z = q.ratio(X).reshape(dense)
    G, B = X[:, 0].reshape(dense), X[:, 1].reshape(dense)
    shape = (2 * m - 1, m)
    x = grid(Q.BOX, shape)
    rc = q.ratio(x)
    eg = extremum_graph((rc - rc.min()) / (rc.max() - rc.min()), freudenthal_grid_graph(shape))
    M = sorted(Q.maxima(x, rc, shape), key=lambda d: -d["raw"])
    rows = {r_["method"]: r_ for r_ in res["rows"] if r_["class"] == cls and r_["seed"] == seed and r_["m"] == m}
    fig, ax = plt.subplots(figsize=(13, 7.4))
    plt.subplots_adjust(left=0.07, right=0.93, top=0.82, bottom=0.09)
    im = ax.contourf(G, B, Z, levels=30, cmap="Spectral_r")
    ax.contour(G, B, Z, levels=30, colors="black", linewidths=0.25, alpha=0.4)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("approximation ratio r (warm = better)")
    ax.scatter(*x.T, s=9, c="black", zorder=4, label=f"coarse grid {shape[0]}×{shape[1]} ({len(x)} samples)")
    top = np.argsort(-rc)[:3]
    nb = len(set(eg.region[top].tolist()))
    ax.scatter(*x[top].T, marker="s", s=130, facecolors="none", edgecolors="#d62728", linewidths=2.2, zorder=7,
               label=f"3 best grid points (they span {nb} basin{'s' if nb > 1 else ''})")
    ax.scatter(*np.array([d["x_raw"] for d in M[:3]]).T, marker="o", s=210, facecolors="none", edgecolors="#1f77b4",
               linewidths=2.2, zorder=6, label="3 highest extremum-graph maxima (3 distinct basins)")
    ax.scatter(*rows["grid-top3"]["x"], marker="X", s=200, c="#d62728", edgecolors="white", zorder=8,
               label=f"best end from the 3 grid points: r = {rows['grid-top3']['r']:.4f}")
    ax.scatter(*rows["eg-raw-3"]["x"], marker="*", s=420, c="#ffd200", edgecolors="black", zorder=9,
               label=f"best end from the 3 maxima: r = {rows['eg-raw-3']['r']:.4f}")
    ax.scatter(*T["x_star"], marker="o", s=28, c="white", edgecolors="black", zorder=10,
               label=f"global optimum r* = {T['r_star']:.4f}")
    ax.set_xlabel("γ (cost-layer angle)")
    ax.set_ylabel("β (mixer angle)")
    ax.set_xlim(Q.BOX.lo[0], Q.BOX.hi[0])
    ax.set_ylim(Q.BOX.lo[1], Q.BOX.hi[1])
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.93)
    fig.suptitle(f"One graph where it helps: the 3 best grid points cover {nb} basin{'s' if nb > 1 else ''}; the "
                 "global peak is sampled only on its slope", x=0.07, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.07, 0.93, f"QAOA p = 1, weighted MaxCut ({CLASS_LABEL[cls]}, n = {Q.N}, seed {seed}); "
             f"{T['n_maxima']} local maxima on the dense 1025 × 513 grid.\nBoth strategies use the same {len(x)} "
             "samples and the same local optimiser (L-BFGS-B); only the 3 starting points differ.",
             fontsize=9.5, color="#333", va="top", linespacing=1.4)
    p = RESULTS / "qaoa_p1_landscape.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def pick_case(res: dict):
    """An er_w10 instance and grid where eg-raw-3 succeeds and grid-top3 fails (the smallest such grid)."""
    R = {(r["class"], r["seed"], r["m"], r["method"]): r for r in res["rows"]}
    for m in sorted(Q.GRIDS):
        for seed in range(res["settings"]["instances_per_class"]):
            a, b = R.get(("er_w10", seed, m, "eg-raw-3")), R.get(("er_w10", seed, m, "grid-top3"))
            if a and b and a["success"] and not b["success"]:
                return "er_w10", seed, m
    return None


if __name__ == "__main__":
    res = json.loads((RESULTS / "qaoa_p1_benchmark.json").read_text())
    print("wrote", success_figure(res))
    case = pick_case(res)
    print("case", case)
    if case:
        print("wrote", landscape_figure(res, *case))
