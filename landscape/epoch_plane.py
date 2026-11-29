"""
All epochs of one training run in ONE picture: the extremum graphs of f_train and f_test on the plane through
the underfit, good and overfit networks, with every checkpoint of the run projected onto it.

    MNIST_ROOT=... python -m landscape.epoch_plane          # samples (cached), graphs, figure, json

Why a shared plane. The sharpness study draws each snapshot in its own Li et al. plane around its own weights,
so every snapshot sits at (0, 0) of a different picture and the three graphs cannot be overlaid. The loss
L(theta) itself does not change during training; training moves theta. So "all epochs in one plot" means one
landscape that contains the networks: the affine plane through theta_1, theta_11 and theta_300 (the three
stages of ``sharpness_study``), with an orthonormal basis so that distances are true weight-space distances:

    origin = theta_good,  e1 = (theta_overfit - theta_good) / |.|,  e2 = (theta_underfit - theta_good) minus
    its e1 part, normalised.

The three stage networks lie exactly on the plane. The other checkpoints (epoch 0..300) are projected onto it
(least squares; they leave the plane), so the figure also shows the loss ON the plane at each projected point
against the true loss of that checkpoint.

Graphs: f = -log L on 8,192 Sobol points, kNN (k = 15) extremum graph, persistence in -log L, peaks below
TAU = 0.01 marked as noise (as in the sharpness study); a 121-column PL grid is the check and the contour map.
Colours: ONE range and 20 shared isovalues over both functions, as in ``plot_sharpness``.

Output: comparison/results/loss_landscape_epoch_plane.{png,svg,json}
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from . import sharpness_study as S
from .evaluator import LossEvaluator
from .sampling import Box, grid, sobol
from .subspace import ParamLayout, Subspace, flatten

TASK = S.TASKS["mnist"]
OUT = S.SHARP / TASK.name / "epoch_plane"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MARGIN = 0.25              # box = bounding box of the projected trajectory + MARGIN x its larger side, each side
NX = 121                   # grid columns (rows follow the box's aspect: square cells)
N_SOBOL, K, TAU = S.N_SOBOL, S.K, S.TAU
N_LEVELS = 20
STAGE_MARK = {"underfit": "o", "good": "s", "overfit": "^"}


# ---------------------------------------------------------------------------------------------
# the plane and the trajectory
# ---------------------------------------------------------------------------------------------
def checkpoints() -> tuple[list, torch.Tensor]:
    ck = S.SHARP / TASK.name / "checkpoints"
    states = [torch.load(ck / f"epoch_{e:04d}.pt", weights_only=True) for e in range(TASK.epochs + 1)]
    return states, torch.stack([flatten(s).double() for s in states])


def plane(states: list, thetas: torch.Tensor, stages: dict) -> Subspace:
    g, o, u = (thetas[stages[s]] for s in ("good", "overfit", "underfit"))
    e1 = (o - g) / (o - g).norm()
    e2 = (u - g) - ((u - g) @ e1) * e1
    e2 = e2 / e2.norm()
    basis = torch.stack([e1, e2])
    anchors = ((torch.stack([u, g, o]) - g) @ basis.T).numpy()
    return Subspace(g.float(), basis.float(), ParamLayout.of(states[0]), anchors)


def project(sub: Subspace, thetas: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(T, 2) plane coordinates of every checkpoint and the distance of each from the plane (weight units)."""
    B, D = sub.basis.double(), thetas - sub.origin.double()
    C = D @ B.T
    return C.numpy(), (D - C @ B).norm(dim=1).numpy()


def box_of(coords: np.ndarray) -> Box:
    lo, hi = coords.min(0), coords.max(0)
    pad = MARGIN * (hi - lo).max()
    return Box(lo - pad, hi + pad)


def grid_shape(box: Box) -> tuple[int, int]:
    return NX, int(round((NX - 1) * box.size[1] / box.size[0])) + 1


# ---------------------------------------------------------------------------------------------
# sampling (cached)
# ---------------------------------------------------------------------------------------------
def evaluate(sub: Subspace, x: np.ndarray, d: dict) -> dict:
    out = {}
    for s in S.SPLITS:
        ev = LossEvaluator(S.model_for(TASK, d), S.split(d, s), sub, l2=0.0, device=DEVICE, param_batch=64,
                           image_batch=2000)
        r = ev.chunked(x, progress=False)
        out[s] = {"loss": r["loss"], "acc": r["acc"]}
    return out


def samples(sub: Subspace, box: Box, which: str, d: dict, x: np.ndarray | None = None) -> dict:
    f = OUT / f"{which}.npz"
    if f.exists():
        z = np.load(f)
        return {"x": z["x"], **{s: {"loss": z[f"{s}_loss"], "acc": z[f"{s}_acc"]} for s in S.SPLITS}}
    if x is None:
        x = grid(box, grid_shape(box)) if which == "grid" else sobol(box, N_SOBOL, 0)
    t0 = time.time()
    out = {"x": x, **evaluate(sub, x, d)}
    print(f"  {which}: {len(x):,} points, {time.time() - t0:.0f}s", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x, **{f"{s}_{k}": out[s][k] for s in S.SPLITS for k in ("loss", "acc")})
    return out


# ---------------------------------------------------------------------------------------------
# extremum graphs
# ---------------------------------------------------------------------------------------------
def ascend(G, f: np.ndarray, start: int) -> list:
    """Steepest-ascent path on the neighbour graph from ``start`` to a local maximum."""
    path = [start]
    while True:
        nb = G.neighbors(path[-1])
        j = nb[np.argmax(f[nb])]
        if f[j] <= f[path[-1]]:
            return path
        path.append(int(j))


def graph(x: np.ndarray, loss: np.ndarray, which: str, box: Box) -> dict:
    from pipeline.extremum_graph import extremum_graph
    from pipeline.neighbor_graph import freudenthal_grid_graph, knn_graph
    f = -np.log(loss)
    lo, hi = float(f.min()), float(f.max())
    G = freudenthal_grid_graph(grid_shape(box)) if which == "grid" else knn_graph(x, K)
    eg = extremum_graph((f - lo) / (hi - lo), G)
    pers = eg.peak_persistence * (hi - lo)
    keep = ~(pers < TAU)                                  # roots have persistence inf
    unit = box.normalise(x)
    peaks = [{"x": x[v].round(4).tolist(), "loss": float(loss[v]),
              "persistence": None if not np.isfinite(p) else float(p), "noise": bool(not k),
              "on_boundary": bool(((unit[v] < 0.01) | (unit[v] > 0.99)).any()), "region": int(eg.region_size[i])}
             for i, (v, p, k) in enumerate(zip(eg.peaks, pers, keep))]
    saddles = []
    for j, v in enumerate(eg.saddles):
        a, b = (int(p) for p in eg.saddle_peaks[j])
        row = {"x": x[v].round(4).tolist(), "loss": float(loss[v]), "peaks": [a, b],
               "between_real_peaks": bool(keep[a] and keep[b]), "arcs": []}
        if row["between_real_peaks"] and which == "sobol":
            nb = G.neighbors(v)
            for p in (a, b):                            # one ascending arc into each of the two regions
                side = nb[eg.region[nb] == p]
                start = int(side[np.argmax(f[side])]) if len(side) else int(v)
                row["arcs"].append(x[[int(v)] + ascend(G, f, start)].round(4).tolist())
        saddles.append(row)
    return {"peaks": int(keep.sum()), "peaks_all": len(peaks), "saddles": sum(s["between_real_peaks"] for s in saddles),
            "saddles_all": len(saddles), "peak_rows": peaks, "saddle_rows": saddles}


def load_plane() -> Subspace:
    """The plane of the figure (origin theta_11, rows e1, e2), rebuilt from the checkpoints."""
    states, thetas = checkpoints()
    return plane(states, thetas, S.run_meta(TASK)["stages"])


def weights_at(sub: Subspace, a: float, b: float) -> dict:
    """Plane point (a, b) -> the network's weights (a state_dict): theta = theta_11 + a e1 + b e2.
    This is exactly the network whose loss was computed at that sample."""
    theta = sub.params(torch.tensor([[a, b]], dtype=torch.float32))[0]
    return {k: v.clone() for k, v in sub.layout.unflatten(theta).items()}


# ---------------------------------------------------------------------------------------------
# the best network on the plane: back from plane coordinates to weights
# ---------------------------------------------------------------------------------------------
def best_on_plane(sub: Subspace, box: Box, d: dict, by: str) -> dict:
    """Minimise L_by over the plane: start at the lowest of the Sobol samples, refine with Nelder-Mead on the
    TRUE loss (not an interpolation of the samples), then rebuild the network theta = origin + a e1 + b e2 and
    evaluate it on every split. ``by="val"`` is the fair choice (clean validation split, as early stopping);
    ``by="test"`` peeks at the test set and is an oracle bound only."""
    from scipy.optimize import minimize
    ss = samples(sub, box, "sobol", d)
    if by == "val":
        f = OUT / "sobol_val.npz"
        if not f.exists():
            ev = LossEvaluator(S.model_for(TASK, d), S.split(d, "val"), sub, l2=0.0, device=DEVICE, param_batch=64,
                               image_batch=1000)
            np.savez(f, loss=ev.chunked(ss["x"], progress=False)["loss"])
        L0 = np.load(f)["loss"]
    else:
        L0 = ss[by]["loss"]
    ev = LossEvaluator(S.model_for(TASK, d), S.split(d, by), sub, l2=0.0, device=DEVICE, param_batch=1,
                       image_batch=10000)
    x0 = ss["x"][int(L0.argmin())]
    opt = minimize(lambda x: float(ev(x[None])["loss"][0]), x0, method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400})
    theta = sub.params(torch.as_tensor(opt.x[None], dtype=torch.float32))[0]
    state = {k: v.clone() for k, v in sub.layout.unflatten(theta).items()}
    torch.save(state, OUT / f"best_by_{by}.pt")
    model = S.model_for(TASK, d)
    model.load_state_dict(state)
    clean = S.Split(S.split(d, "train").x, torch.as_tensor(d["y_train_clean"]).long())
    ev_all = {s: S.evaluate(model, S.split(d, s)) for s in ("train", "val", "test")}
    ev_all["train_clean_labels"] = S.evaluate(model, clean)
    return {"by": by, "x": opt.x.round(5).tolist(), "x_sobol": x0.round(4).tolist(), "sobol_min": float(L0.min()),
            "refined_min": float(opt.fun), "evals": int(opt.nfev), "weight_norm": float(theta.double().norm()),
            "file": str(OUT / f"best_by_{by}.pt"),
            **ev_all}


# ---------------------------------------------------------------------------------------------
def compute() -> dict:
    meta = S.run_meta(TASK)
    stages, curve = meta["stages"], meta["curve"]
    d = S.make_data(TASK)
    states, thetas = checkpoints()
    sub = plane(states, thetas, stages)
    coords, off = project(sub, thetas)
    box = box_of(coords)
    sg = samples(sub, box, "grid", d)
    ss = samples(sub, box, "sobol", d)
    traj = samples(sub, box, "trajectory", d, x=coords)            # the plane's loss at each projected point
    res = {"task": TASK.name, "stages": stages, "box": box.to_dict(), "grid_shape": list(grid_shape(box)),
           "n_sobol": N_SOBOL, "k": K, "tau": TAU,
           "plane": "origin theta_good; e1 -> theta_overfit; e2 -> theta_underfit (orthonormal, weight units)",
           "anchors": {s: sub.anchors[i].round(4).tolist() for i, s in enumerate(("underfit", "good", "overfit"))},
           "trajectory": [{"epoch": e, "x": coords[e].round(4).tolist(), "off_plane": float(off[e]),
                           "weight_norm": float(thetas[e].norm()),
                           "true": {s: curve[e][s]["loss"] for s in S.SPLITS},
                           "plane": {s: float(traj[s]["loss"][e]) for s in S.SPLITS}} for e in range(len(coords))],
           "graphs": {}}
    for s in S.SPLITS:
        res["graphs"][s] = graph(ss["x"], ss[s]["loss"], "sobol", box)
        gc = graph(sg["x"], sg[s]["loss"], "grid", box)
        res["graphs"][s]["grid_check"] = {k: gc[k] for k in ("peaks", "peaks_all", "saddles", "saddles_all")}
        res["graphs"][s]["grid_check"]["peak_xy"] = [r["x"] for r in gc["peak_rows"] if not r["noise"]]
    res["best"] = {by: best_on_plane(sub, box, d, by) for by in ("val", "test")}
    res["checkpoints"] = {s: {"epoch": stages[s], **{k: curve[stages[s]][k] for k in
                                                     ("train", "val", "test", "train_clean_labels")}}
                          for s in S.STAGES}
    for by, b in res["best"].items():
        print(f"best by {by}: x = {b['x']} (Sobol {b['x_sobol']}, L_{by} {b['sobol_min']:.4f} -> {b['refined_min']:.4f}"
              f", {b['evals']} evals) | train L {b['train']['loss']:.3f} acc {b['train']['acc']:.3f} (clean labels "
              f"{b['train_clean_labels']['acc']:.3f}) | val L {b['val']['loss']:.3f} | test L {b['test']['loss']:.3f} "
              f"acc {b['test']['acc']:.4f} | |theta| {b['weight_norm']:.2f}")
    for s, c in res["checkpoints"].items():
        print(f"{s} (epoch {c['epoch']}): train L {c['train']['loss']:.3f} acc {c['train']['acc']:.3f} (clean "
              f"{c['train_clean_labels']['acc']:.3f}) | val L {c['val']['loss']:.3f} | test L {c['test']['loss']:.3f} "
              f"acc {c['test']['acc']:.4f}")
    vals = [-np.log(z[s]["loss"]) for z in (sg, ss) for s in S.SPLITS]
    res["neg_log_loss_range"] = [float(min(v.min() for v in vals)), float(max(v.max() for v in vals))]
    (S.RESULTS / "loss_landscape_epoch_plane.json").write_text(json.dumps(res, indent=1))
    for s in S.SPLITS:
        g = res["graphs"][s]
        print(f"f_{s}: {g['peaks']} peaks ({g['peaks_all']} before tau), {g['saddles']} saddles; grid check "
              f"{g['grid_check']['peaks']} / {g['grid_check']['saddles']}; peaks at "
              + ", ".join(f"{r['x']} L={r['loss']:.4g}" for r in g["peak_rows"] if not r["noise"]))
    return res


# ---------------------------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------------------------
def plot(res: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors, patheffects as pe
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})

    sg = np.load(OUT / "grid.npz")
    nx, ny = res["grid_shape"]
    U, W = (sg["x"][:, i].reshape(nx, ny) for i in (0, 1))
    lo, hi = res["neg_log_loss_range"]
    levels = lo + np.arange(N_LEVELS) * (hi - lo) / N_LEVELS
    norm, cmap = colors.Normalize(lo, hi), plt.get_cmap("Spectral_r")
    stages = res["stages"]
    T = res["trajectory"]
    P = np.array([t["x"] for t in T])
    ep = {v: k for k, v in stages.items()}
    halo = [pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()]

    fig = plt.figure(figsize=(16, 10.2))
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.955, top=0.84, bottom=0.07, hspace=0.22, wspace=0.12,
                          height_ratios=[1, 0.45], width_ratios=[1, 1, 0.025])
    for j, split in enumerate(S.SPLITS):
        ax = fig.add_subplot(gs[0, j])
        Z = -np.log(sg[f"{split}_loss"]).reshape(nx, ny)
        ax.contourf(U, W, Z, levels=list(levels) + [hi + 1e-9], cmap=cmap, norm=norm)
        ax.contour(U, W, Z, levels=levels, colors="black", linewidths=0.3, alpha=0.45)
        g = res["graphs"][split]
        # arcs and saddles
        for r in g["saddle_rows"]:
            if not r["between_real_peaks"]:
                continue
            for arc in r["arcs"]:
                a = np.array(arc)
                ax.plot(*a.T, c="black", lw=2.0, zorder=5, path_effects=halo)
            ax.scatter(*r["x"], marker="D", s=70, c=[cmap(norm(-np.log(r["loss"])))], edgecolors="black",
                       linewidths=1.0, zorder=7)
            ax.annotate(f"saddle L={r['loss']:.3g}", r["x"], xytext=(6, -12), textcoords="offset points", fontsize=8.5,
                        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")], zorder=9)
        # peaks
        n = sum(r["region"] for r in g["peak_rows"])
        for r in g["peak_rows"]:
            if r["noise"]:
                ax.scatter(*r["x"], marker="o", s=14, facecolors="none", edgecolors="#555", linewidths=0.7, zorder=6)
                continue
            ax.scatter(*r["x"], marker="o", s=60 + 120 * r["region"] / n, c=[cmap(norm(-np.log(r["loss"])))],
                       edgecolors="black", linewidths=1.6, zorder=8)
            ax.annotate(f"maximum of f: L_{split} = {r['loss']:.2g}" + ("  (box edge)" if r["on_boundary"] else ""),
                        r["x"], xytext=(8, -20) if split == "train" else (0, 14), textcoords="offset points",
                        fontsize=9, fontweight="bold", ha="right" if split == "train" else "center",
                        va="top" if split == "train" else "bottom", path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
                        zorder=9)
        # the training run
        ax.plot(*P.T, c="#222", lw=1.3, zorder=10, path_effects=[pe.Stroke(linewidth=3, foreground="white"),
                                                                 pe.Normal()])
        ax.scatter(*P.T, s=6, c="#222", zorder=10)
        for e in (0, 3, 5, 20, 50, 100):
            ax.annotate(f"{e}", P[e], xytext=(-4, 6) if e else (-14, -3), textcoords="offset points", fontsize=8,
                        color="#222", path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], zorder=11)
        for s in S.STAGES:
            e = stages[s]
            ax.scatter(*P[e], marker=STAGE_MARK[s], s=150, c="white", edgecolors="black", linewidths=1.8, zorder=12)
            t = T[e]
            ax.annotate(f"{S.STAGE_LABEL[s]}, epoch {e}\nL_{split} = {t['true'][split]:.3g}", P[e],
                        xytext={"underfit": (10, 8), "good": (10, -30), "overfit": (8, 34)}[s],
                        textcoords="offset points", fontsize=9, ha="left" if s != "overfit" else "center",
                        path_effects=[pe.withStroke(linewidth=2.8, foreground="white")], zorder=13)
        if "best" in res:                               # the network rebuilt from the val-chosen plane point
            b = res["best"]["val"]
            ax.scatter(*b["x"], marker="*", s=330, c="#ffd200", edgecolors="black", linewidths=1.1, zorder=14)
            if split == "test":
                ax.annotate(f"★ chosen on the plane by VAL loss\nL_test = {b['test']['loss']:.3f}, acc "
                            f"{b['test']['acc']:.1%}\n(early stop: {res['checkpoints']['good']['test']['loss']:.3f}, "
                            f"{res['checkpoints']['good']['test']['acc']:.1%})", b["x"], xytext=(150, -84),
                            textcoords="offset points", fontsize=8.8, ha="center",
                            arrowprops=dict(arrowstyle="-", color="#333", lw=0.8),
                            path_effects=[pe.withStroke(linewidth=2.8, foreground="white")], zorder=15)
        ax.set_aspect("equal")
        ax.set_xlim(res["box"]["lo"][0], res["box"]["hi"][0])
        ax.set_ylim(res["box"]["lo"][1], res["box"]["hi"][1])
        ax.set_xlabel("e₁: good → overfit (weight-space units)", fontsize=9)
        if j == 0:
            ax.set_ylabel("e₂: good → underfit (orthogonalised)", fontsize=9)
        ax.tick_params(labelsize=8)
        gc = g["grid_check"]
        ax.set_title(("TRAIN loss (noisy labels, what SGD fits)" if split == "train" else "TEST loss (clean labels)")
                     + f"\n{g['peaks']} maximum, {g['saddles']} saddle (kNN, τ = {TAU});  PL-grid check: "
                       f"{gc['peaks']} / {gc['saddles']}", fontsize=11.5, loc="left")
    import matplotlib as mpl
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    ticks = list(levels[::2]) + [hi]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{np.exp(-t):.2g}" for t in ticks])
    cb.ax.tick_params(labelsize=7.5)
    cb.set_label("loss L (f = −log L, one scale for both panels; warm = low)", fontsize=8.5)

    # how faithful the plane is along the run
    bottom = gs[1, :2].subgridspec(1, 2, width_ratios=[2.2, 1], wspace=0.18)
    ax = fig.add_subplot(bottom[0])
    E = np.arange(len(T))
    col = {"train": "#1f77b4", "test": "#d62728"}
    for s in S.SPLITS:
        ax.plot(E, [t["true"][s] for t in T], "-", c=col[s], lw=2, label=f"true L_{s} of the checkpoint")
        ax.plot(E, [t["plane"][s] for t in T], "--", c=col[s], lw=1.5,
                label=f"L_{s} on the plane at its projection")
    for s in S.STAGES:
        ax.axvline(stages[s], c="#888", lw=0.9, ls=":")
        ax.text(stages[s], 1.02, f"{S.STAGE_LABEL[s].split(' (')[0]} ({stages[s]})", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8.5)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("log")
    ax.set_xlim(0, TASK.epochs)
    ax.set_xlabel("epoch (log scale after 1)", fontsize=9)
    ax.set_ylabel("loss", fontsize=9)
    ax.grid(alpha=0.3, which="major")
    ax.legend(fontsize=8.5, ncol=2, loc="lower left", frameon=False)
    ax2 = fig.add_subplot(bottom[1])
    ax2.plot(E, [t["off_plane"] for t in T], c="#444", lw=1.6)
    ax2.plot(E, [t["weight_norm"] / 10 for t in T], c="#999", lw=1.2, ls="--")
    for s in S.STAGES:
        ax2.axvline(stages[s], c="#888", lw=0.9, ls=":")
    ax2.set_xscale("symlog", linthresh=1)
    ax2.set_xlim(0, TASK.epochs)
    ax2.set_xlabel("epoch", fontsize=9)
    ax2.set_ylabel("weight-space units", fontsize=9)
    ax2.legend(["distance of the checkpoint from the plane", "|θ| / 10 (for scale)"], fontsize=8, frameon=False,
               loc="upper left")
    ax2.tick_params(labelsize=8)
    ax2.grid(alpha=0.3)

    fig.suptitle("All 300 epochs on one plane: SGD follows the train valley to its floor and walks straight past "
                 "the test basin", x=0.045, ha="left", fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.045, 0.945, f"MNIST MLP 784-64-64-10, 2,000 training images with 15% wrong labels, plain SGD. Plane "
             f"through the underfitted, good and overfitted networks: all three lie on it, and the axes are\n"
             f"orthonormal, so lengths are true weight distances. Black line: every checkpoint, epoch 0 → "
             f"{TASK.epochs}, projected onto the plane (numbers = epochs). Extremum graph of f = −log L on "
             f"{N_SOBOL:,} Sobol points\n(kNN, k = {K}, persistence τ = {TAU}): ● maxima = lowest loss, ◆ saddles "
             f"(none above τ here),\n★ network rebuilt from the plane point of lowest VALIDATION loss. Bottom: true loss of each checkpoint vs the loss the plane shows at its "
             f"projection; they agree where the run lies in the plane (epochs 1, 11 and ≥ 100).", fontsize=9.4,
             va="top", color="#333", linespacing=1.45)
    outs = []
    for ext in ("png", "svg"):
        p = S.RESULTS / f"loss_landscape_epoch_plane.{ext}"
        fig.savefig(p, dpi=200 if ext == "png" else None)
        outs.append(p)
    plt.close(fig)
    return outs


def main() -> None:
    torch.set_num_threads(8)
    res = compute()
    for p in plot(res):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
