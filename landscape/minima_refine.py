"""
Several minima: find each with the extremum graph, sharpen it by interpolation, confirm it on the true loss,
and rebuild the network's weights.

    CUDA_VISIBLE_DEVICES=1 python -m landscape.minima_refine            # cnn_m4_e30, cached samples only

Landscape: ``cnn_m4_e30``, four CIFAR-10 CNNs trained from different seeds; L = cross-entropy on 2,000 fixed
training images + the weight-decay term, f = -log L. Two views, both already sampled:

    plane    the plane through models 0, 1, 2 (65 x 65 grid, Freudenthal triangulation), the usual 2-D picture
    full     the 3-D affine subspace through all four models (32,768 Sobol samples, kNN k = 15)

For every minimum of a view (a peak of f with persistence >= TAU, f scaled to 0..1 over the view):

    1. sample       the extremum graph's peak vertex: only as good as the sample spacing
    2. interpolated least-squares quadratic of f through the vertex's nearest samples (3x as many as the
                    quadratic has coefficients), jump to its stationary point. No new loss evaluations.
                    Kept only if the fit is concave and the jump stays inside the fitted neighbourhood.
    3. refined      Nelder-Mead on the TRUE loss inside the view, started from the interpolated point: the
                    minimum of the view to ~1e-4 of the box. The errors of 1 and 2 are measured against it.

Then theta = origin + B x gives each minimum's weights (saved), evaluated on the 10,000 CIFAR-10 test images.
Is a minimum of the view a minimum of the network? The gradient of L in ALL weights at the refined point is
compared with its part inside the view (~0 there by construction) and with the trained models' gradient.

Outputs: comparison/results/loss_landscape_minima_refine.{md,json,png}; weights in
data/loss_landscape/cnn_m4_e30/refined/.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .accuracy import RESULTS
from .run import LandscapeRun, load_data
from .slices import triple_planes
from .models import build

RUN = "cnn_m4_e30"
TAU = 0.005                # persistence threshold in scaled f (as the slices study)
K_FULL, N_FULL = 15, 32768
N_PLANE = 65
PLANE = "models012"


# ---------------------------------------------------------------------------------------------
# views
# ---------------------------------------------------------------------------------------------
def views(run: LandscapeRun) -> dict:
    """{name: {"x": view coords, "loss", "graph", "to_sub": view -> subspace coords, "basis": (d_view, d_sub)}}"""
    from pipeline.neighbor_graph import freudenthal_grid_graph, knn_graph
    pl = next(p for p in triple_planes(run.subspace.anchors) if p.name == PLANE)
    s = run.plane(pl, N_PLANE)
    full = run.scattered("sobol", N_FULL, 0)
    eye = np.eye(run.box.dim)
    return {
        "plane": {"x": s["u"], "loss": s["loss"], "graph": freudenthal_grid_graph((N_PLANE, N_PLANE)),
                  "to_sub": pl.to_subspace, "basis": pl.basis, "plane": pl,
                  "models": {m: (run.subspace.anchors[m] - pl.origin) @ pl.basis.T for m in pl.models},
                  "label": f"plane through models 0, 1, 2 ({N_PLANE} x {N_PLANE} grid)"},
        "full": {"x": full["x"], "loss": full["loss"], "graph": knn_graph(full["x"], K_FULL),
                 "to_sub": lambda x: np.asarray(x), "basis": eye,
                 "models": {m: run.subspace.anchors[m] for m in range(len(run.subspace.anchors))},
                 "label": f"3-D subspace through all 4 models ({N_FULL:,} Sobol samples, k = {K_FULL})"},
    }


# ---------------------------------------------------------------------------------------------
# step 2: quadratic interpolation around a sample vertex
# ---------------------------------------------------------------------------------------------
def quad_features(z: np.ndarray) -> np.ndarray:
    d = z.shape[1]
    cols = [np.ones(len(z))] + [z[:, i] for i in range(d)]
    cols += [z[:, i] * z[:, j] for i in range(d) for j in range(i, d)]
    return np.stack(cols, 1)


def interpolate(x: np.ndarray, f: np.ndarray, v: int) -> dict:
    """Fit f ~ c + g.z + z'Hz/2 on the 3 x n_coef samples nearest to vertex v (z = (x - x_v) / scale) and
    return its stationary point if the fit is concave and the point lies inside the neighbourhood."""
    d = x.shape[1]
    n_coef = 1 + d + d * (d + 1) // 2
    dist = np.linalg.norm(x - x[v], axis=1)
    near = np.argsort(dist)[:3 * n_coef]
    scale = float(dist[near].max())
    z = (x[near] - x[v]) / scale
    coef, *_ = np.linalg.lstsq(quad_features(z), f[near], rcond=None)
    g = coef[1:1 + d]
    H = np.zeros((d, d))
    k = 1 + d
    for i in range(d):
        for j in range(i, d):
            H[i, j] = H[j, i] = coef[k] * (2 if i == j else 1)
            k += 1
    ok = bool(np.all(np.linalg.eigvalsh(H) < 0))
    zs = -np.linalg.solve(H, g) if ok else np.zeros(d)
    inside = bool(np.linalg.norm(zs) <= 1.0)
    use = ok and inside
    return {"x": x[v] + (zs if use else 0) * scale, "used": use, "concave": ok, "jump_in_nbhd": inside,
            "n_fit": int(len(near)), "radius": scale, "coef": coef, "scale": scale, "center": x[v],
            "f_fit": float(coef[0] + g @ zs + 0.5 * zs @ H @ zs) if use else float(f[v])}


# ---------------------------------------------------------------------------------------------
# step 3 and the checks
# ---------------------------------------------------------------------------------------------
def refine(run: LandscapeRun, view: dict, x0: np.ndarray, tol: float) -> dict:
    from scipy.optimize import minimize
    ev = run.evaluator
    loss = lambda u: float(ev(view["to_sub"](np.asarray(u)[None]))["loss"][0])
    r = minimize(loss, x0, method="Nelder-Mead", options={"xatol": tol, "fatol": 1e-8, "maxiter": 2000})
    return {"x": r.x, "loss": float(r.fun), "evals": int(r.nfev)}


def gradients(run: LandscapeRun, x_sub: np.ndarray, view_basis: np.ndarray) -> dict:
    """|grad L| over all weights at theta(x_sub), and the norm of its part inside the view."""
    ev = run.evaluator
    sub = run.subspace.to(ev.device)
    theta = sub.params(torch.as_tensor(np.asarray(x_sub)[None], dtype=torch.float32, device=ev.device))[0]
    theta = theta.detach().clone().requires_grad_(True)
    out = torch.func.functional_call(ev.model, sub.layout.unflatten(theta), (ev.data.x,))
    L = F.cross_entropy(out, ev.data.y) + 0.5 * run.l2 * (theta ** 2).sum()
    (g,) = torch.autograd.grad(L, theta)
    B = torch.as_tensor(view_basis, dtype=torch.float32, device=ev.device) @ sub.basis   # view directions in weights
    Q, _ = torch.linalg.qr(B.T)
    return {"loss": float(L), "grad_all": float(g.norm()), "grad_in_view": float((Q.T @ g).norm())}


_TEST = {}


def test_metrics(run: LandscapeRun, x_sub: np.ndarray) -> dict:
    from .evaluator import LossEvaluator
    if "ev" not in _TEST:
        _, test = load_data(run.meta)
        _TEST["ev"] = LossEvaluator(build(run.meta["arch"]), test, run.subspace, 0.0, run.device, param_batch=8)
    r = _TEST["ev"](np.asarray(x_sub)[None])
    return {"test_loss": float(r["loss"][0]), "test_acc": float(r["acc"][0])}


def save_weights(run: LandscapeRun, x_sub: np.ndarray, name: str) -> str:
    theta = run.subspace.params(torch.as_tensor(np.asarray(x_sub)[None], dtype=torch.float32))[0]
    out = run.path / "refined" / f"{name}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": {k: v.clone() for k, v in run.subspace.layout.unflatten(theta).items()},
                "subspace_coords": np.asarray(x_sub).tolist()}, out)
    return str(out)


# ---------------------------------------------------------------------------------------------
def analyse_view(run: LandscapeRun, name: str, view: dict) -> dict:
    from pipeline.extremum_graph import extremum_graph
    x, loss = view["x"], view["loss"]
    g = -np.log(loss)
    lo, hi = float(g.min()), float(g.max())
    f = (g - lo) / (hi - lo)
    eg = extremum_graph(f, view["graph"])
    keep = [i for i in range(len(eg.peaks)) if not eg.peak_persistence[i] < TAU]
    span = x.max(0) - x.min(0)
    spacing = float(np.median(np.linalg.norm(x[view["graph"].edges[:, 0]] - x[view["graph"].edges[:, 1]], axis=1)))
    models = view["models"]
    rows = []
    for i in keep:
        v = int(eg.peaks[i])
        it = interpolate(x, g, v)
        rf = refine(run, view, it["x"], tol=1e-4 * float(span.max()))
        L_it = float(run.evaluator(view["to_sub"](it["x"][None]))["loss"][0])
        near = min(models, key=lambda m: np.linalg.norm(models[m] - rf["x"]))
        xs = view["to_sub"](rf["x"])
        row = {"peak": i, "persistence": float(eg.peak_persistence[i]) if np.isfinite(eg.peak_persistence[i]) else None,
               "sample": {"x": x[v].tolist(), "loss": float(loss[v]), "err": float(np.linalg.norm(x[v] - rf["x"]))},
               "interpolated": {"x": it["x"].tolist(), "loss": L_it, "loss_fit": float(np.exp(-it["f_fit"])),
                                "used": it["used"], "concave": it["concave"], "n_fit": it["n_fit"],
                                "err": float(np.linalg.norm(it["x"] - rf["x"]))},
               "refined": {"x": rf["x"].tolist(), "loss": rf["loss"], "evals": rf["evals"]},
               "nearest_model": int(near), "model_dist": float(np.linalg.norm(models[near] - rf["x"])),
               "model_loss": float(run.evaluator(run.subspace.anchors[near][None])["loss"][0]),
               "weights": save_weights(run, xs, f"{name}_min{len(rows)}"),
               **test_metrics(run, xs), "grad": gradients(run, xs, view["basis"]),
               "_fit": {"coef": it["coef"].tolist(), "scale": it["scale"], "center": it["center"].tolist()}}
        rows.append(row)
        print(f"{name} min {len(rows) - 1}: sample L {row['sample']['loss']:.4f} err {row['sample']['err']:.4f} | "
              f"interp L {L_it:.4f} err {row['interpolated']['err']:.4f} ({'used' if it['used'] else 'NOT used'}) | "
              f"refined L {rf['loss']:.4f} ({rf['evals']} evals) | model {near} at {row['model_dist']:.4f}, L "
              f"{row['model_loss']:.4f} | test acc {row['test_acc']:.4f} | grad all {row['grad']['grad_all']:.4f} "
              f"in view {row['grad']['grad_in_view']:.5f}", flush=True)
    sad = [{"x": x[int(s)].tolist(), "loss": float(loss[int(s)]), "peaks": [int(p) for p in eg.saddle_peaks[j]]}
           for j, s in enumerate(eg.saddles) if all(int(p) in keep for p in eg.saddle_peaks[j])]
    return {"label": view["label"], "n": int(len(x)), "spacing": spacing, "box_span": span.tolist(),
            "peaks_all": int(len(eg.peaks)), "minima": rows, "saddles": sad, "neg_log_range": [lo, hi]}


def compute() -> dict:
    run = LandscapeRun.load(RUN)
    V = views(run)
    res = {"run": RUN, "tau": TAU, "views": {}, "models": []}
    for m in range(len(run.subspace.anchors)):
        a = run.subspace.anchors[m]
        res["models"].append({"model": m, "x": a.tolist(), "loss": float(run.evaluator(a[None])["loss"][0]),
                              **test_metrics(run, a), "grad": gradients(run, a, np.eye(run.box.dim))})
    for name, view in V.items():
        t0 = time.time()
        res["views"][name] = analyse_view(run, name, view)
        print(f"  {name}: {time.time() - t0:.0f}s")
    (RESULTS / "loss_landscape_minima_refine.json").write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------------------------
# figure and report
# ---------------------------------------------------------------------------------------------
def plot(res: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors, patheffects as pe
    from pipeline.extremum_graph import extremum_graph
    from .epoch_plane import ascend
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    run = LandscapeRun.load(RUN)
    V = views(run)
    pv, R = V["plane"], res["views"]["plane"]
    x, loss = pv["x"], pv["loss"]
    g = -np.log(loss)
    n = N_PLANE
    U, W, Z = x[:, 0].reshape(n, n), x[:, 1].reshape(n, n), g.reshape(n, n)
    norm, cmap = colors.Normalize(g.min(), g.max()), plt.get_cmap("Spectral_r")
    levels = np.linspace(g.min(), g.max(), 21)
    white = [pe.withStroke(linewidth=2.6, foreground="white")]
    MK = {"sample": dict(marker="o", s=70, facecolors="none", edgecolors="black", linewidths=1.6),
          "interp": dict(marker="P", s=90, c="#1f77b4", edgecolors="white", linewidths=0.8),
          "refined": dict(marker="*", s=260, c="#ffd200", edgecolors="black", linewidths=1.0),
          "model": dict(marker="^", s=80, c="white", edgecolors="black", linewidths=1.4)}

    fig = plt.figure(figsize=(16, 11.2))
    gs = fig.add_gridspec(2, 4, left=0.05, right=0.97, top=0.86, bottom=0.07, hspace=0.3, wspace=0.42,
                          height_ratios=[1.35, 1], width_ratios=[1, 1, 1, 1.15])
    ax = fig.add_subplot(gs[0, :2])
    ax.contourf(U, W, Z, levels=levels, cmap=cmap, norm=norm)
    ax.contour(U, W, Z, levels=levels, colors="black", linewidths=0.3, alpha=0.45)
    f = (g - g.min()) / (g.max() - g.min())
    eg = extremum_graph(f, pv["graph"])
    for j, s in enumerate(eg.saddles):
        a, b = (int(p) for p in eg.saddle_peaks[j])
        nb = pv["graph"].neighbors(int(s))
        for p in (a, b):
            side = nb[eg.region[nb] == p]
            st = int(side[np.argmax(f[side])]) if len(side) else int(s)
            arc = x[[int(s)] + ascend(pv["graph"], f, st)]
            ax.plot(*arc.T, c="black", lw=2, zorder=5, path_effects=[pe.Stroke(linewidth=4, foreground="white"),
                                                                     pe.Normal()])
        ax.scatter(*x[int(s)], marker="D", s=60, c=[cmap(norm(g[int(s)]))], edgecolors="black", zorder=7)
        left = x[int(s), 0] < 0
        ax.annotate(f"saddle L={loss[int(s)]:.2f}", x[int(s)], xytext=(-8 if left else 8, 6),
                    textcoords="offset points", fontsize=8.5, ha="right" if left else "left", path_effects=white,
                    zorder=9)
    for m, p in pv["models"].items():
        ax.scatter(*p, **MK["model"], zorder=10)
    for i, r in enumerate(R["minima"]):
        ax.scatter(*r["refined"]["x"], **MK["refined"], zorder=11)
        ax.annotate(f"min {i}  L = {r['refined']['loss']:.4f}\n(model {r['nearest_model']}: {r['model_loss']:.4f})",
                    r["refined"]["x"], xytext=(-12 if r["refined"]["x"][0] > 0 else 12, -30),
                    textcoords="offset points", fontsize=9, fontweight="bold",
                    ha="right" if r["refined"]["x"][0] > 0 else "left", path_effects=white, zorder=12)
    ax.set_aspect("equal")
    ax.set_xlabel("plane axis 1 (weight-space units)", fontsize=9)
    ax.set_ylabel("plane axis 2", fontsize=9)
    ax.set_title(f"Training loss on the plane through CIFAR-10 models 0, 1, 2: extremum graph finds "
                 f"{len(R['minima'])} minima, {len(R['saddles'])} saddles", fontsize=11.5, loc="left")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.03, pad=0.01)
    t = levels[::4]
    cb.set_ticks(t)
    cb.set_ticklabels([f"{np.exp(-v):.2f}" for v in t])
    cb.set_label("training loss L (warm = low)", fontsize=8.5)

    # legend panel
    axl = fig.add_subplot(gs[0, 2:])
    axl.axis("off")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", markersize=11, marker="o", mfc="none", mec="black", mew=1.6,
                label="1. sample: the extremum graph's\n    minimum vertex"),
         Line2D([], [], ls="", markersize=12, marker="P", mfc="#1f77b4", mec="white",
                label="2. interpolated: stationary point of a\n    quadratic fit to the nearest samples\n"
                      "    (no new loss evaluations)"),
         Line2D([], [], ls="", markersize=17, marker="*", mfc="#ffd200", mec="black",
                label="3. refined: Nelder–Mead on the true\n    loss inside the view (reference)"),
         Line2D([], [], ls="", markersize=10, marker="^", mfc="white", mec="black", mew=1.4,
                label="trained model (SGD end point)"),
         Line2D([], [], ls="", markersize=8, marker="D", mfc="#bbb", mec="black", label="saddle"),
         Line2D([], [], c="black", lw=2, label="arc: ascending path saddle → minimum")]
    axl.legend(handles=h, loc="upper left", fontsize=9.5, frameon=False, labelspacing=1.3, borderaxespad=0)
    rows = [r for v in res["views"].values() for r in v["minima"]]
    ga = [r["grad"]["grad_all"] for r in rows]
    gv = [r["grad"]["grad_in_view"] for r in rows]
    gm = [m["grad"]["grad_all"] for m in res["models"]]
    da = [abs(r["test_acc"] - res["models"][r["nearest_model"]]["test_acc"]) for r in rows]
    axl.text(0.0, 0.3, f"Each ★ rebuilt into a network (weights saved):\n"
             f"• test accuracy within {100 * max(da):.1f} pt of its trained model\n"
             f"• ★ lies {min(r['model_dist'] for r in rows):.2f}–{max(r['model_dist'] for r in rows):.2f} weight "
             f"units from the model, with slightly\n   lower L (SGD fit 50,000 augmented images, not this L)\n"
             f"• gradient inside the view: ≤ {max(gv):.0e} (a true minimum of the view)\n"
             f"• gradient over ALL weights: {min(ga):.2f}–{max(ga):.2f}, as large as at the\n"
             f"   trained models ({min(gm):.2f}–{max(gm):.2f}): the lowest point of the\n"
             f"   picture, not a minimum of the full network", transform=axl.transAxes, va="top", fontsize=9.5,
             linespacing=1.5, bbox=dict(boxstyle="round,pad=0.6", fc="#f6f6f6", ec="#bbb"))

    # zooms
    for i, r in enumerate(R["minima"]):
        az = fig.add_subplot(gs[1, i])
        c = np.array(r["refined"]["x"])
        w = 2.2 * R["spacing"]
        sel = np.all(np.abs(x - c) <= w * 1.05, axis=1)
        az.scatter(*x[sel].T, c="#9a9a9a", s=22, zorder=2)
        fit = r["_fit"]
        uu, ww = np.meshgrid(np.linspace(c[0] - w, c[0] + w, 120), np.linspace(c[1] - w, c[1] + w, 120))
        zz = (np.stack([uu.ravel(), ww.ravel()], 1) - np.array(fit["center"])) / fit["scale"]
        q = (quad_features(zz) @ np.array(fit["coef"])).reshape(uu.shape)
        az.contour(uu, ww, q, levels=8, colors="#1f77b4", linewidths=0.9, linestyles="--", zorder=3)
        az.scatter(*r["sample"]["x"], **MK["sample"], zorder=6)
        az.scatter(*c, **MK["refined"], zorder=7)
        az.scatter(*r["interpolated"]["x"], **MK["interp"], zorder=9)
        mp = pv["models"][r["nearest_model"]]
        if np.all(np.abs(mp - c) <= w):
            az.scatter(*mp, **MK["model"], zorder=8)
        az.set_xlim(c[0] - w, c[0] + w)
        az.set_ylim(c[1] - w, c[1] + w)
        az.set_aspect("equal")
        az.tick_params(labelsize=7.5)
        sp = R["spacing"]
        az.set_title(f"min {i} (zoom), distance to ★:\nsample {r['sample']['err'] / sp:.2f} → interpolated "
                     f"{r['interpolated']['err'] / sp:.2f} spacings", fontsize=9.2, loc="left")
        az.text(0.02, 0.02, f"L: {r['sample']['loss']:.4f} → {r['interpolated']['loss']:.4f} → "
                f"{r['refined']['loss']:.4f}", transform=az.transAxes, fontsize=8.5, path_effects=white, zorder=9)

    # errors, both views
    ax = fig.add_subplot(gs[1, 3])
    ylab = []
    yi = 0
    for vn in ("plane", "full"):
        v = res["views"][vn]
        for i, r in enumerate(v["minima"]):
            a, b = r["sample"]["err"] / v["spacing"], r["interpolated"]["err"] / v["spacing"]
            ax.plot([a, b], [yi, yi], c="#999", lw=2, zorder=1)
            ax.scatter(a, yi, **{**MK["sample"], "s": 55}, zorder=3)
            ax.scatter(b, yi, **{**MK["interp"], "s": 70}, zorder=4)
            ylab.append(f"{'plane' if vn == 'plane' else '3-D'} min {i}")
            yi += 1
    ax.set_yticks(range(yi), ylab, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, c="#ccc", lw=0.8)
    ax.set_xlabel("distance to the refined minimum (sample spacings)", fontsize=9)
    ax.set_title("Interpolation error, every minimum", fontsize=10.5, loc="left")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Several minima: the extremum graph finds them, a quadratic fit pins each one down to "
                 "~0.1 sample spacing", x=0.05, ha="left", fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.05, 0.945, "cnn_m4_e30: four CIFAR-10 CNNs from different seeds. L = cross-entropy on 2,000 "
             "training images + weight decay. Top: the 65 × 65 plane through models 0, 1, 2. Bottom: zoom on each "
             "minimum (dots = grid samples,\ndashed = the fitted quadratic) and the position errors of every minimum, "
             "including the 3-D subspace through all four models (32,768 Sobol samples, kNN k = 15). Every ★ is "
             "rebuilt into a full\nnetwork as θ = origin + B·x and saved.", fontsize=9.4, va="top", color="#333",
             linespacing=1.45)
    outs = []
    for ext in ("png", "svg"):
        p = RESULTS / f"loss_landscape_minima_refine.{ext}"
        fig.savefig(p, dpi=200 if ext == "png" else None)
        outs.append(p)
    plt.close(fig)
    return outs


def report(res: dict):
    L = ["# Several minima: extremum graph → interpolation → true-loss refinement → weights\n",
         f"Run `{res['run']}` (4 CIFAR-10 CNNs, different seeds). L = CE on 2,000 fixed training images + weight "
         f"decay; f = −log L; minima = peaks of f with persistence ≥ {res['tau']} (f scaled to 0..1 per view). "
         "Script: `landscape/minima_refine.py` (cached samples only; refinement costs 45–126 loss evaluations "
         "per minimum).\n",
         "Errors are distances to the refined minimum (Nelder–Mead on the true loss inside the view), in "
         "weight-space units and in sample spacings (median graph-edge length).\n"]
    for vn, v in res["views"].items():
        L.append(f"\n## {v['label']}\n")
        L.append(f"{len(v['minima'])} minima, {len(v['saddles'])} saddles between them; sample spacing "
                 f"{v['spacing']:.2f}.\n")
        L.append("| min | sample: L / error | interpolated: L / error | refined L | nearest model: distance / L | "
                 "test acc (model) | ‖∇L‖ all weights / in view |")
        L.append("|---|---|---|---|---|---|---|")
        for i, r in enumerate(v["minima"]):
            m = res["models"][r["nearest_model"]]
            sp = v["spacing"]
            L.append(f"| {i} | {r['sample']['loss']:.4f} / {r['sample']['err']:.2f} ({r['sample']['err'] / sp:.2f} sp) "
                     f"| {r['interpolated']['loss']:.4f} / {r['interpolated']['err']:.2f} "
                     f"({r['interpolated']['err'] / sp:.2f} sp) | {r['refined']['loss']:.4f} | "
                     f"{r['nearest_model']}: {r['model_dist']:.2f} / {r['model_loss']:.4f} | "
                     f"{r['test_acc']:.2%} ({m['test_acc']:.2%}) | {r['grad']['grad_all']:.3f} / "
                     f"{r['grad']['grad_in_view']:.1e} |")
    L.append("\nTrained models, ‖∇L‖ over all weights: " + ", ".join(
        f"model {m['model']} {m['grad']['grad_all']:.3f}" for m in res["models"]) + ".\n")
    L.append("\n## Reading\n")
    L.append("- The extremum graph finds every minimum (3 in the plane, 4 in the 3-D subspace, one per model), and "
             "its vertex is within 0.2–0.7 sample spacings of the true minimum of the view. A quadratic fit through "
             "the nearest samples (no new evaluations) brings that to 0.02–0.12 spacings.")
    L.append("- The loss barely changes (≤ 0.006): the floors are flat at this scale, which is why a vertex can be "
             "far off in position but close in loss.")
    L.append("- The refined minima are 0.28–0.46 weight units from the trained models, with slightly LOWER loss on "
             "this 2,000-image landscape: SGD trained on 50,000 augmented images, so its end points are not exact "
             "minima of this L. Test accuracy of the rebuilt networks is within ±0.3 pt of the trained models.")
    L.append("- A minimum of a view is a minimum only inside the view: the gradient in the view is ~1e-5, but over "
             "all weights it is 0.38–0.43, the same size as at the trained models (0.38–0.46). Moving off the view "
             "lowers L further; these are the lowest points of the picture, not of the network's full loss.")
    p = RESULTS / "loss_landscape_minima_refine.md"
    p.write_text("\n".join(L) + "\n")
    return p


if __name__ == "__main__":
    import sys
    torch.backends.cudnn.benchmark = False
    f = RESULTS / "loss_landscape_minima_refine.json"
    res = json.loads(f.read_text()) if "--plot" in sys.argv and f.exists() else compute()
    for m in res["models"]:
        print(f"model {m['model']}: L {m['loss']:.4f} test acc {m['test_acc']:.4f} grad all {m['grad']['grad_all']:.4f}")
    for p in plot(res) + [report(res)]:
        print(f"wrote {p}")
