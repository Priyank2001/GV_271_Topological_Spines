"""
Loss landscape of a random network vs the same network trained on MNIST, read with the extremum graph.

    python3 -m landscape.mnist_study train      # 4 MLPs: their random initial weights and the trained weights
    python3 -m landscape.mnist_study sample     # evaluate every landscape below (cached in data/loss_landscape/)
    python3 -m landscape.mnist_study analyse    # extremum graphs -> comparison/results/loss_landscape_mnist.{json,md}
    python3 -m landscape.mnist_study plot       # figure -> comparison/results/loss_landscape_mnist.png
    python3 -m landscape.mnist_study export     # viewer datasets -> generator/datasets/loss_mnist_*/
    python3 web/build_data.py loss_mnist_random_plane loss_mnist_trained_plane loss_mnist_path loss_mnist_random_m4 loss_mnist_trained_m4

The network is an MLP 784-64-64-10 (55,050 weights, no normalisation layers). Seeds 0..3 give four random
initial weight vectors (PyTorch's default init), each trained 20 epochs (SGD, momentum 0.9, cosine lr,
weight decay 5e-4) to ~98% test accuracy. Two runs hold them, so the random and the trained weights go
through exactly the same code:

    mlp_mnist_m4_init   the four random initial weight vectors ("random network")
    mlp_mnist_m4_e20    the same four networks after training

The landscape is the training objective L(theta) = CE on 2,000 fixed training images + (wd/2)||theta||^2
(the weight-decay term makes each trained model a stationary point), and f = -log L, so minima of the
loss are peaks of f. Every view is applied to both runs:

    plane  Li et al.'s picture: theta_0 + a d1 + b d2, (a, b) in [-1, 1]^2, filter-normalised random
           directions (each row of d_i has the norm of the matching row of theta_0). 2-D.
    m4     the 3-D affine subspace through the four networks' weights (box: their bounding box + 30%).

plus one view joining the two: ``path``, the plane through network 0's random init (0, 0) and its trained
weights (1, 0), second axis a filter-normalised random direction scaled to the same length; the training
trajectory (every epoch) is projected onto it.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import ROOT, WORK, mnist
from .models import MLP
from .run import LandscapeRun
from .sampling import Box, grid, sobol
from .subspace import ParamLayout, Subspace, flatten
from .train import Trainer, TrainConfig

INIT_RUN, TRAINED_RUN = "mlp_mnist_m4_init", "mlp_mnist_m4_e20"
RUNS = {"random": INIT_RUN, "trained": TRAINED_RUN}
ARCH = {"name": "MLP", "hidden": [64, 64]}
CONFIG = TrainConfig(epochs=20, batch_size=128, lr=0.05, momentum=0.9, weight_decay=5e-4, augment=False)
MODELS = 4
DIR_SEED = 0               # random directions of the planes (the same seed for the random and the trained network)
N_GRID = 65                # 2-D grids for the figure
N_PLANE, N_M4 = 8192, 32768
K_PLANE, K_M4 = 15, 15
PATH_BOX = Box(np.array([-0.3, -0.7]), np.array([1.3, 0.7]))    # path plane, in units of |trained - init|
RESULTS = ROOT / "comparison" / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------
def train(device: str = DEVICE) -> None:
    train_split, test_split = mnist.load()
    trainer = Trainer(CONFIG, train_split, test_split, device)
    init_dir, out_dir = WORK / INIT_RUN, WORK / TRAINED_RUN
    (out_dir / "trajectory").mkdir(parents=True, exist_ok=True)
    init_dir.mkdir(parents=True, exist_ok=True)
    inits, trained = [], []
    for i in range(MODELS):
        t0 = time.time()
        torch.manual_seed(i)
        model = MLP(hidden=tuple(ARCH["hidden"]))
        init_state = copy.deepcopy(model.state_dict())
        torch.save({"arch": ARCH, "state_dict": init_state}, init_dir / f"model_{i}.pt")
        model.to(device)
        inits.append({"file": f"model_{i}.pt", "seed": i, "train": trainer.evaluate(model, trainer.train),
                      "test": trainer.evaluate(model, trainer.test)})

        def keep(epoch, m, i=i):           # the training trajectory of network 0
            if i == 0:
                torch.save({"arch": ARCH, "state_dict": {k: v.cpu() for k, v in m.state_dict().items()}},
                           out_dir / "trajectory" / f"epoch_{epoch:02d}.pt")

        model = trainer.run(model, seed=i, epochs=CONFIG.epochs, on_epoch=keep)
        rec = {"file": f"model_{i}.pt", "seed": i, "train": trainer.evaluate(model, trainer.train),
               "test": trainer.evaluate(model, trainer.test), "seconds": round(time.time() - t0, 1)}
        torch.save({"arch": ARCH, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                   out_dir / rec["file"])
        trained.append(rec)
        print(f"network {i}: init test acc {inits[-1]['test']['acc']:.3f} loss {inits[-1]['test']['loss']:.3f} -> "
              f"trained test acc {rec['test']['acc']:.4f} loss {rec['test']['loss']:.4f} ({rec['seconds']}s)", flush=True)
    common = {"arch": ARCH, "config": asdict(CONFIG), "dataset": "mnist", "spawn_epoch": 0}
    (init_dir / "models.json").write_text(json.dumps({"run": INIT_RUN, **common, "trained": False,
                                                      "models": inits}, indent=1))
    (out_dir / "models.json").write_text(json.dumps({"run": TRAINED_RUN, **common, "trained": True,
                                                     "models": trained}, indent=1))
    print(f"wrote {init_dir} and {out_dir}")


# ---------------------------------------------------------------------------------------------
# the views
# ---------------------------------------------------------------------------------------------
def load_run(kind: str) -> LandscapeRun:
    return LandscapeRun.load(RUNS[kind], device=DEVICE)


def plane_subspace(run: LandscapeRun, model: int = 0) -> Subspace:
    """Li et al.'s plane around ``model`` (the same random seed for both runs)."""
    return Subspace.li_plane(run.states()[model], seed=DIR_SEED)


def path_subspace() -> tuple[Subspace, float]:
    """Plane through network 0's init (origin) and its trained weights (u = (1, 0)); orthonormal basis scaled
    by L = |trained - init|, so the second axis is a filter-normalised random direction of the same length."""
    init = load_run("random").states()[0]
    done = load_run("trained").states()[0]
    t0, t1 = flatten(init).double(), flatten(done).double()
    d1 = t1 - t0
    length = float(d1.norm())
    r = Subspace.filter_normalised(done, 1, seed=DIR_SEED + 7).basis[0].double()
    r -= (r @ d1) / (d1 @ d1) * d1
    basis = torch.stack([d1, r / r.norm() * length])
    return Subspace(t0.float(), basis.float(), ParamLayout.of(init), np.array([[0.0, 0.0], [1.0, 0.0]])), length


def trajectory_coords() -> np.ndarray:
    """Network 0's weights after every epoch (epoch 0 = init) in path-plane coordinates (least squares,
    the trajectory leaves the plane) and the fraction of each step's displacement the plane does not capture."""
    sub, _ = path_subspace()
    files = sorted((WORK / TRAINED_RUN / "trajectory").glob("epoch_*.pt"))
    thetas = [sub.origin.double()] + [flatten(torch.load(f, weights_only=True)["state_dict"]).double() for f in files]
    T = torch.stack(thetas) - sub.origin.double()
    B = sub.basis.double()
    coef = torch.linalg.lstsq(B.T, T.T).solution.T
    resid = (T - coef @ B).norm(dim=1) / T.norm(dim=1).clamp_min(1e-12)
    return np.c_[coef.numpy(), resid.numpy()]


def sample_view(view: str, kind: str | None, which: str) -> dict:
    """Cached samples of one view. ``which``: "grid" (N_GRID^2 for figures) or "sobol" (for the graph/viewer)."""
    if view == "path":
        run = load_run("trained")
        sub, _ = path_subspace()
        box = PATH_BOX
    else:
        run = load_run(kind)
        if view == "plane":
            sub, box = plane_subspace(run), Box(-np.ones(2), np.ones(2))
        else:
            sub, box = run.subspace, run.box
    ev = run.evaluator if view == "m4" else run.evaluator.with_subspace(sub)
    if which == "grid":
        if box.dim != 2:
            raise ValueError("grids only for 2-D views")
        key, pts = f"{view}_grid{N_GRID}", lambda: grid(box, (N_GRID, N_GRID))
    else:
        n = N_M4 if view == "m4" else N_PLANE
        key, pts = f"{view}_sobol{n}", lambda: sobol(box, n, 0)
    out = run._cached(f"mnist_{key}" + ("" if view != "path" else "_n0"), pts, evaluator=ev)
    out["box"] = box
    return out


VIEWS = [("plane", "random"), ("plane", "trained"), ("path", None), ("m4", "random"), ("m4", "trained")]


def view_name(view: str, kind: str | None) -> str:
    return "loss_mnist_path" if view == "path" else f"loss_mnist_{kind}_{view}"


def sample_all() -> None:
    for view, kind in VIEWS:
        if view != "m4":
            sample_view(view, kind, "grid")
        sample_view(view, kind, "sobol")
    for kind in RUNS:
        load_run(kind).anchors()


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
TAU = 0.01                 # noise threshold in -log L units: a 1% change of the loss (the same for every view)
KS = (8, 15, 30)


def view_subspace(view: str, kind: str | None) -> tuple[LandscapeRun, Subspace]:
    if view == "path":
        return load_run("trained"), path_subspace()[0]
    run = load_run(kind)
    return run, (plane_subspace(run) if view == "plane" else run.subspace)


@torch.no_grad()
def predictions(run: LandscapeRun, sub: Subspace, x: np.ndarray) -> dict:
    """At subspace points x: weight norm, mean top softmax probability and mean output entropy (nats) on the
    evaluation images. Entropy ln 10 = 2.303 means the network predicts every class with probability 1/10."""
    ev = run.evaluator.with_subspace(sub)
    theta = ev.sub.params(torch.as_tensor(np.asarray(x), dtype=torch.float32, device=ev.device))
    p = torch.softmax(ev._logits(theta, ev.data.x), -1)                   # (b, n, C)
    ent = -(p * p.clamp_min(1e-30).log()).sum(-1).mean(1)
    return {"weight_norm": theta.double().norm(dim=1).cpu().numpy(), "top_prob": p.max(-1).values.mean(1).cpu().numpy(),
            "entropy": ent.cpu().numpy()}


def graph_of(s: dict, which: str, k: int):
    from pipeline.extremum_graph import extremum_graph
    from pipeline.neighbor_graph import freudenthal_grid_graph, knn_graph
    g = -np.log(s["loss"])
    lo, hi = float(g.min()), float(g.max())
    G = freudenthal_grid_graph((N_GRID, N_GRID)) if which == "grid" else knn_graph(s["x"], k)
    return extremum_graph((g - lo) / (hi - lo), G), hi - lo


def describe_graph(view, kind, s, which, k, anchors=None) -> dict:
    """Peaks and saddles of one view, persistence in -log L units; noise (< TAU) counted but marked."""
    eg, scale = graph_of(s, which, k)
    box, x = s["box"], s["x"]
    pers = eg.peak_persistence * scale
    unit = box.normalise(x)
    out = {"view": view_name(view, kind), "sampling": which, "k": None if which == "grid" else k, "n": int(len(x)),
           "peaks_all": int(len(eg.peaks)), "saddles_all": int(len(eg.saddles)),
           "peaks": int((pers >= TAU).sum()), "peak_rows": [], "saddle_rows": []}
    keep = pers >= TAU
    for i, v in enumerate(eg.peaks):
        row = {"x": x[v].round(4).tolist(), "loss": float(s["loss"][v]), "acc": float(s["acc"][v]),
               "persistence": None if not np.isfinite(pers[i]) else float(pers[i]), "noise": bool(not keep[i]),
               "on_boundary": bool(((unit[v] < 0.02) | (unit[v] > 0.98)).any()),
               "region": int(eg.region_size[i])}
        if anchors is not None and len(anchors):
            d = np.linalg.norm(box.normalise(anchors) - unit[v], axis=1)
            row["nearest_network"], row["distance_unit_box"] = int(d.argmin()), float(d.min())
        out["peak_rows"].append(row)
    for j, v in enumerate(eg.saddles):
        a, b = (int(p) for p in eg.saddle_peaks[j])
        out["saddle_rows"].append({"x": x[v].round(4).tolist(), "loss": float(s["loss"][v]), "acc": float(s["acc"][v]),
                                   "peaks": [a, b], "between_real_peaks": bool(keep[a] and keep[b])})
    out["saddles"] = int(sum(r["between_real_peaks"] for r in out["saddle_rows"]))
    return out


def analyse() -> dict:
    res = {"settings": {"arch": ARCH, "train": asdict(CONFIG), "n_eval": 2000, "tau_neg_log_loss": TAU,
                        "n_grid": N_GRID, "n_plane": N_PLANE, "n_m4": N_M4, "ks": list(KS), "ln10": float(np.log(10))},
           "networks": {}, "views": []}
    for kind in RUNS:
        run = load_run(kind)
        a = run.anchors()
        pr = predictions(run, run.subspace, a["x"])
        res["networks"][kind] = [{"loss": float(a["loss"][i]), "acc": float(a["acc"][i]),
                                  "test_acc": run.meta["models"][i]["test"]["acc"],
                                  **{key: float(pr[key][i]) for key in pr}} for i in range(len(a["x"]))]
        res["networks"][kind + "_distances"] = np.linalg.norm(
            a["x"][:, None] - a["x"][None], axis=-1).round(3).tolist()
    for view, kind in VIEWS:
        run, sub = view_subspace(view, kind)
        anchors = (run.subspace.anchors if view == "m4" else np.array([[0.0, 0.0], [1.0, 0.0]]) if view == "path"
                   else np.zeros((1, 2)))
        s = sample_view(view, kind, "sobol")
        k0 = K_M4 if view == "m4" else K_PLANE
        main_row = describe_graph(view, kind, s, "sobol", k0, anchors)
        main_row["loss_range"] = [float(s["loss"].min()), float(np.median(s["loss"])), float(s["loss"].max())]
        main_row["acc_range"] = [float(s["acc"].min()), float(s["acc"].max())]
        top = np.array([r["x"] for r in main_row["peak_rows"] if not r["noise"]])
        pr = predictions(run, sub, top)
        for r, i in zip([r for r in main_row["peak_rows"] if not r["noise"]], range(len(top))):
            r.update({key: float(pr[key][i]) for key in pr})
        main_row["robustness"] = [{"sampling": "sobol", "k": k, **{key: v for key, v in describe_graph(
            view, kind, s, "sobol", k).items() if key in ("peaks_all", "saddles_all", "peaks", "saddles")}}
            for k in KS if k != k0]
        if view != "m4":
            g = describe_graph(view, kind, sample_view(view, kind, "grid"), "grid", 0, anchors)
            main_row["robustness"].append({"sampling": f"grid {N_GRID}x{N_GRID} (PL)", "k": None,
                                           **{key: g[key] for key in ("peaks_all", "saddles_all", "peaks", "saddles")}})
        if view == "path":
            main_row["trajectory"] = trajectory_coords().round(4).tolist()
        res["views"].append(main_row)
        print(f"{main_row['view']:26s} loss {main_row['loss_range'][0]:.3f}..{main_row['loss_range'][2]:.3f} "
              f"peaks {main_row['peaks']} (all {main_row['peaks_all']}) saddles {main_row['saddles']} "
              f"robust {[(r['k'], r['peaks'], r['saddles']) for r in main_row['robustness']]}")
    (RESULTS / "loss_landscape_mnist.json").write_text(json.dumps(res, indent=1))
    report(res)
    return res


def report(res: dict) -> Path:
    """Markdown write-up from the analysis numbers."""
    V = {v["view"]: v for v in res["views"]}
    rp, tp, pa = V["loss_mnist_random_plane"], V["loss_mnist_trained_plane"], V["loss_mnist_path"]
    rm, tm = V["loss_mnist_random_m4"], V["loss_mnist_trained_m4"]
    nets_r, nets_t = res["networks"]["random"], res["networks"]["trained"]
    real = lambda v: [r for r in v["peak_rows"] if not r["noise"]]
    rpk, tpk = real(rm)[0], real(tm)
    sad_t = [r for r in tm["saddle_rows"] if r["between_real_peaks"]]
    idx = {i: r["nearest_network"] for i, r in enumerate(tm["peak_rows"])}
    ln10 = res["settings"]["ln10"]
    traj = np.array(pa["trajectory"])
    noise_r = ", ".join(f"{r['persistence'] or 0:.4f}" for r in rm["peak_rows"] if r["noise"])
    pers_t = ", ".join(f"{r['persistence']:.2f}" for r in tpk if r["persistence"])
    L = []
    w = L.append
    w("# Loss landscape of a random network vs the trained network (MNIST)\n")
    w("`python3 -m landscape.mnist_study train|sample|analyse|plot|export` (`landscape/mnist_study.py`). "
      "Figure: `loss_landscape_mnist.png`; numbers: `loss_landscape_mnist.json`; viewer entries `loss_mnist_*`.\n")
    w("## Setting\n")
    w(f"- Network: MLP 784-64-64-10 (55,050 weights, ReLU, no normalisation layers). Seeds 0-3 give four random "
      f"initial weight vectors (PyTorch default init); each is trained 20 epochs (SGD, momentum 0.9, lr 0.05 cosine, "
      f"batch 128, weight decay 5e-4) to {min(n['test_acc'] for n in nets_t):.1%}-{max(n['test_acc'] for n in nets_t):.1%} "
      f"test accuracy. The random weights are the same networks before training "
      f"({min(n['test_acc'] for n in nets_r):.1%}-{max(n['test_acc'] for n in nets_r):.1%}, chance is 10%).")
    w("- Landscape: L(theta) = cross-entropy on 2,000 fixed training images + (5e-4 / 2) ||theta||^2 (so every trained "
      "network is a stationary point); f = -log L, so minima of the loss are the peaks of the extremum graph.")
    w(f"- Graph: our extremum graph on the kNN graph (k = 15) of Sobol samples ({res['settings']['n_plane']:,} for the "
      f"planes, {res['settings']['n_m4']:,} for the 3-D subspaces); checked with k = 8, 30 and, for the planes, the "
      f"exact PL graph of a {N_GRID}x{N_GRID} Freudenthal grid. Noise: a peak with persistence below "
      f"{TAU} in -log L (a 1% change of the loss, the same for every view).")
    w("- Views, each applied to both the random and the trained weights:")
    w("  - **plane**: Li et al.'s picture, theta_0 + a d1 + b d2, (a, b) in [-1, 1]^2, filter-normalised random "
      "directions (same seed for both);")
    w("  - **m4**: the 3-D affine subspace through the four networks (box: their bounding box + 30%);")
    w("  - **path**: the plane through network 0's random init (0, 0) and its trained weights (1, 0), second axis a "
      "filter-normalised random direction of the same length.\n")
    w("## Results\n")
    w("| view | weights | loss range (min / median / max) | peaks | saddles | noise peaks | k = 8 | k = 30 | PL grid |")
    w("|---|---|---|---|---|---|---|---|---|")
    for v, label in [(rp, "random"), (tp, "trained"), (pa, "init -> trained"), (rm, "random"), (tm, "trained")]:
        rob = {r["k"] if r["k"] else "grid": f"{r['peaks']} / {r['saddles']}" for r in v["robustness"]}
        lr = v["loss_range"]
        w(f"| {v['view'].replace('loss_mnist_', '')} | {label} | {lr[0]:.3f} / {lr[1]:.3f} / {lr[2]:.3f} | {v['peaks']} | "
          f"{v['saddles']} | {v['peaks_all'] - v['peaks']} | {rob.get(8, '')} | {rob.get(30, '')} | {rob.get('grid', '-')} |")
    w("\n(peaks / saddles between real peaks; noise peaks are left out of the counts.)\n")
    w("### What the extremum graph says\n")
    w(f"1. **Random network: no structure of its own.** In Li et al.'s plane the loss only spans "
      f"{rp['loss_range'][0]:.3f}-{rp['loss_range'][2]:.3f} (the trained network's plane: "
      f"{tp['loss_range'][0]:.3f}-{tp['loss_range'][2]:.2f}). The graph has one peak, and it is not the network: it sits at "
      f"(a, b) = ({real(rp)[0]['x'][0]:.2f}, {real(rp)[0]['x'][1]:.2f}) with loss {real(rp)[0]['loss']:.3f}, against "
      f"{nets_r[0]['loss']:.3f} at the network. A random network is just a point on a gentle slope.")
    w(f"2. **Random networks, 3-D subspace: one peak, at the uniform guess.** Through the four random networks the "
      f"loss spans {rm['loss_range'][0]:.3f}-{rm['loss_range'][2]:.3f}. The only real peak has loss "
      f"{rpk['loss']:.4f}, i.e. ln 10 = {ln10:.4f} (chance), and sits near the centre of the four networks, where "
      f"averaging has shrunk the weights (norm {rpk['weight_norm']:.2f} vs {np.mean([n['weight_norm'] for n in nets_r]):.2f} "
      f"at the networks): the outputs' entropy there is {rpk['entropy']:.4f} nats (ln 10 means every class gets "
      f"probability 1/10). The four random networks ({min(n['loss'] for n in nets_r):.3f}-"
      f"{max(n['loss'] for n in nets_r):.3f}) lie on the slopes of this one basin; none is a minimum. The two other "
      f"peaks have persistence {noise_r} "
      f"in -log L (noise). The best a random landscape offers is to know nothing.")
    w(f"3. **Trained networks, 3-D subspace: one peak per network, every pair linked.** {tm['peaks']} peaks, each "
      f"within {min(r['distance_unit_box'] for r in tpk):.3f}-{max(r['distance_unit_box'] for r in tpk):.3f} (box scaled "
      f"to the unit cube) of a different trained network, loss {min(r['loss'] for r in tpk):.3f}-"
      f"{max(r['loss'] for r in tpk):.3f}; {tm['saddles']} saddles, one for every pair, so the spine is a "
      f"tetrahedron. The saddles sit at loss {min(r['loss'] for r in sad_t):.2f}-{max(r['loss'] for r in sad_t):.2f} "
      f"(accuracy {min(r['acc'] for r in sad_t):.0%}-{max(r['acc'] for r in sad_t):.0%} on the evaluation images): "
      f"well below chance (ln 10 = 2.30), unlike the CIFAR-10 CNNs, whose barriers reached chance level. Persistence of "
      f"the three non-global minima: "
      f"{pers_t} in -log L. k = 8 splits "
      f"basins (6 peaks), k = 15 and 30 agree.")
    w(f"4. **Around one trained network: one bowl.** Li et al.'s plane shows one peak at the network (distance "
      f"{real(tp)[0]['distance_unit_box']:.3f}); the other three trained networks' minima are not in that plane. "
      f"This is the same as for the CIFAR-10 CNNs (step 4 of the loss-landscape study).")
    w(f"5. **From random to trained.** In the plane through network 0's init and its trained weights there is one real "
      f"peak, the trained network (loss {real(pa)[0]['loss']:.3f}); the init (loss {nets_r[0]['loss']:.3f}) is not a "
      f"critical point. The projected training trajectory covers {traj[1, 0]:.0%} of the way in the first epoch, "
      f"overshoots to u1 = {traj[:, 0].max():.2f} and comes back; but the plane holds only part of the motion "
      f"(after epoch 1 the out-of-plane part of the displacement from the init is {traj[1, 2]:.0%} as long as the "
      f"displacement). The {pa['peaks_all'] - pa['peaks']} noise peaks (persistence <= "
      f"{max(r['persistence'] or 0 for r in pa['peak_rows'] if r['noise']):.4f} in -log L, loss "
      f"{min(r['loss'] for r in pa['peak_rows'] if r['noise']):.3f}) lie on the box edge behind the init, where the "
      f"box cuts off a slope.\n")
    w("## Reading it in the viewer\n")
    w("- `loss_mnist_random_plane` / `loss_mnist_trained_plane` / `loss_mnist_path`: 2-D, so PCA 3D with X, Y = the "
      "two plane axes draws the loss surface (height f = -log L, scaled 0..1 per entry, so read the loss range in "
      "the entry's text; the figure uses one colour scale for both).")
    w("- `loss_mnist_random_m4` / `loss_mnist_trained_m4`: Explore shows the spine (one peak vs a tetrahedron); "
      "Clustering -> Known labels colours samples by the nearest network, to compare with the peak regions.")
    w("- Viewer limitation: the persistence slider stops at the largest finite persistence, so when only one noise "
      "peak is left besides the global one (random_m4, path) it cannot be hidden; the entries' texts say so.\n")
    w("## Pitfalls\n")
    w("- f is scaled to 0..1 per dataset: in the viewer the random landscape looks as tall as the trained one. "
      "Compare the loss ranges, not the heights.")
    w("- \"The random network's peak\" is not the random network: the minimum of a random landscape is where the "
      "network predicts uniformly (or a point that is slightly better by chance), never the network itself.")
    w("- Peaks on the box boundary are where the sampled box stops, not minima of the loss; all of them here are below "
      "the noise threshold.")
    out = RESULTS / "loss_landscape_mnist.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")
    return out


# ---------------------------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------------------------
def plot(out: Path | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors

    res = json.loads((RESULTS / "loss_landscape_mnist.json").read_text())
    views = {v["view"]: v for v in res["views"]}
    import textwrap
    fig = plt.figure(figsize=(16, 15.5))
    gs = fig.add_gridspec(3, 3, left=0.04, right=0.97, top=0.92, bottom=0.07, wspace=0.28, hspace=0.38)

    def wrap(t: str, width: int = 52) -> str:
        return "\n".join(textwrap.fill(line, width) for line in t.split("\n"))
    star = dict(marker="*", s=230, c="#ffd200", edgecolors="black", linewidths=0.9, zorder=8)
    norm = colors.LogNorm(0.04, 32)          # one loss colour scale for every panel: random and trained comparable
    cmap = "viridis_r"

    def heat(ax, view, kind, title, own_scale=False):
        s = sample_view(view, kind, "grid")
        U, V = (s["x"][:, i].reshape(N_GRID, N_GRID) for i in (0, 1))
        Z = s["loss"].reshape(N_GRID, N_GRID)
        nrm = colors.LogNorm(Z.min(), Z.max()) if own_scale else norm
        im = ax.pcolormesh(U, V, Z, norm=nrm, cmap=cmap, shading="auto", rasterized=True)
        ax.contour(U, V, np.log(Z), levels=14, colors="white", linewidths=0.4, alpha=0.6)
        for r in views[view_name(view, kind)]["peak_rows"]:
            if r["noise"]:
                ax.scatter(*r["x"], marker="o", s=26, facecolors="none", edgecolors="#d62728", linewidths=1.0, zorder=6)
            else:
                ax.scatter(*r["x"], marker="o", s=90, facecolors="white", edgecolors="black", linewidths=1.3, zorder=7)
        ax.set_title(wrap(title, 100 if view == "path" else 52), fontsize=10, loc="left")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("training loss" + (" (own scale)" if own_scale else ""), fontsize=8)
        cb.ax.tick_params(labelsize=7)
        return s

    def surface(ax, kind, title):
        s = sample_view("plane", kind, "grid")
        U, V = (s["x"][:, i].reshape(N_GRID, N_GRID) for i in (0, 1))
        Z = np.log10(s["loss"].reshape(N_GRID, N_GRID))
        ax.plot_surface(U, V, Z, facecolors=plt.get_cmap(cmap)(norm(10 ** Z)), rstride=1, cstride=1,
                        linewidth=0, antialiased=False, shade=False)
        ax.set_zlim(np.log10(0.04), np.log10(8))
        ax.set_zticks(np.log10([0.05, 0.1, 0.3, 1, 2.3, 6]))
        ax.set_zticklabels(["0.05", "0.1", "0.3", "1", "2.3", "6"], fontsize=7)
        ax.set_xlabel("a", fontsize=8); ax.set_ylabel("b", fontsize=8); ax.set_zlabel("loss (log)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.view_init(28, -55)
        ax.set_title(wrap(title), fontsize=10, loc="left")

    def graph3d(ax, kind, title):
        v = views[view_name("m4", kind)]
        run = load_run(kind)
        nets = run.subspace.anchors
        peaks = [r for r in v["peak_rows"]]
        real = [i for i, r in enumerate(peaks) if not r["noise"]]
        for r in v["saddle_rows"]:
            if not r["between_real_peaks"]:
                continue
            for p in r["peaks"]:
                seg = np.array([peaks[p]["x"], r["x"]])
                ax.plot(*seg.T, c="#555", lw=1.6, zorder=2)
            ax.scatter(*r["x"], marker="D", s=40, c=[norm(r["loss"])], cmap=cmap, vmin=0, vmax=1,
                       edgecolors="black", linewidths=0.6, zorder=5)
            ax.text(*r["x"], f" {r['loss']:.2f}", fontsize=7)
        sizes = np.array([peaks[i]["region"] for i in real], float)
        for i, sz in zip(real, sizes):
            r = peaks[i]
            ax.scatter(*r["x"], marker="o", s=40 + 260 * sz / v["n"], c="white", edgecolors="black", linewidths=1.3,
                       zorder=6)
            ax.text(*r["x"], f"  {r['loss']:.3f}", fontsize=7, zorder=9)
        for i, r in enumerate(peaks):
            if r["noise"]:
                ax.scatter(*r["x"], marker="o", s=22, facecolors="none", edgecolors="#d62728", linewidths=1.0)
        ax.scatter(*nets.T, **{**star, "s": 150})
        box = run.box
        ax.set_xlim(box.lo[0], box.hi[0]); ax.set_ylim(box.lo[1], box.hi[1]); ax.set_zlim(box.lo[2], box.hi[2])
        ax.set_xlabel("u1", fontsize=8); ax.set_ylabel("u2", fontsize=8); ax.set_zlabel("u3", fontsize=8)
        ax.tick_params(labelsize=6)
        ax.view_init(22, -60)
        ax.set_title(wrap(title), fontsize=10, loc="left")

    rp, tp = views["loss_mnist_random_plane"], views["loss_mnist_trained_plane"]
    rm, tm = views["loss_mnist_random_m4"], views["loss_mnist_trained_m4"]
    surface(fig.add_subplot(gs[0, 0], projection="3d"), "random",
            f"(a) random network, Li plane: loss {rp['loss_range'][0]:.2f}-{rp['loss_range'][2]:.2f}")
    ax = fig.add_subplot(gs[0, 1])
    heat(ax, "plane", "random", "(b) same plane, own colour scale: 1 basin, not at the network", own_scale=True)
    ax.scatter(0, 0, **star)
    graph3d(fig.add_subplot(gs[0, 2], projection="3d"), "random",
            f"(c) 3-D subspace through 4 random networks: {rm['peaks']} peak, {rm['saddles']} saddles "
            f"(loss {rm['loss_range'][0]:.3f} = ln 10: uniform guess)")
    surface(fig.add_subplot(gs[1, 0], projection="3d"), "trained",
            f"(d) trained network, Li plane: loss {tp['loss_range'][0]:.3f}-{tp['loss_range'][2]:.1f}")
    ax = fig.add_subplot(gs[1, 1])
    heat(ax, "plane", "trained", "(e) same plane: 1 basin, at the network")
    ax.scatter(0, 0, **star)
    graph3d(fig.add_subplot(gs[1, 2], projection="3d"), "trained",
            f"(f) 3-D subspace through the 4 trained networks: {tm['peaks']} peaks (one per network), "
            f"{tm['saddles']} saddles (every pair)")

    ax = fig.add_subplot(gs[2, :2])
    pv = views["loss_mnist_path"]
    heat(ax, "path", None, "(g) plane through network 0's random init (0, 0) and its trained weights (1, 0): "
         "one peak, the trained network; the init is on its slope")
    tr = np.array(pv["trajectory"])
    ax.plot(tr[:, 0], tr[:, 1], "-o", c="#e8590c", ms=3.5, lw=1.4, zorder=6, label="training, every epoch (projected)")
    ax.scatter([0, 1], [0, 0], **star)
    ax.annotate("random init", (0, 0), xytext=(6, -14), textcoords="offset points", fontsize=8, color="white")
    ax.annotate("trained", (1, 0), xytext=(6, 8), textcoords="offset points", fontsize=8, color="white")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.8)
    ax.set_xlabel("u1 (init -> trained)", fontsize=8); ax.set_ylabel("u2 (random direction, same length)", fontsize=8)

    ax = fig.add_subplot(gs[2, 2])
    for col, (kind, v) in enumerate([("random", rm), ("trained", tm)]):
        nets = [n["loss"] for n in res["networks"][kind]]
        pk = [r["loss"] for r in v["peak_rows"] if not r["noise"]]
        sd = [r["loss"] for r in v["saddle_rows"] if r["between_real_peaks"]]
        ax.scatter(np.full(len(nets), col - 0.12), nets, **{**star, "s": 110})
        ax.scatter(np.full(len(pk), col + 0.05), pk, marker="o", s=60, c="white", edgecolors="black", zorder=6)
        if sd:
            ax.scatter(np.full(len(sd), col + 0.18), sd, marker="D", s=30, c="#555", zorder=6)
        ax.hlines(v["loss_range"][2], col - 0.3, col + 0.3, colors="#999", linestyles=":", lw=1)
    ax.axhline(np.log(10), c="#d62728", lw=0.9, ls="--")
    ax.text(1.42, np.log(10) * 1.06, "ln 10 (chance)", color="#d62728", fontsize=8, ha="right")
    ax.set_yscale("log"); ax.set_xlim(-0.5, 1.5); ax.set_xticks([0, 1], ["4 random\nnetworks", "4 trained\nnetworks"])
    ax.set_ylabel("training loss", fontsize=9)
    ax.set_title(wrap("(h) loss levels in the 3-D subspaces: networks (star), peaks (circle), saddles (diamond), "
                      "highest loss in the box (dotted)"), fontsize=10, loc="left")
    handles = [plt.Line2D([], [], marker="*", ls="", ms=13, mfc="#ffd200", mec="black", label="network (random or trained weights)"),
               plt.Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec="black", label="peak of f = -log loss (a minimum of the loss)"),
               plt.Line2D([], [], marker="D", ls="", ms=7, mfc="#555", mec="black", label="saddle (lowest pass between two minima)"),
               plt.Line2D([], [], marker="o", ls="", ms=6, mfc="none", mec="#d62728", label=f"noise peak (persistence < {TAU} in -log loss)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("MNIST MLP 784-64-64-10: loss landscape and extremum graph, random network (top) vs trained network "
                 "(middle)\nloss = cross-entropy on 2,000 training images + weight decay;  f = -log loss, so minima "
                 "of the loss are peaks;  panels a, d, e, g share one colour scale", fontsize=12, x=0.02, ha="left")
    out = out or RESULTS / "loss_landscape_mnist.png"
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")
    return out


# ---------------------------------------------------------------------------------------------
# viewer datasets
# ---------------------------------------------------------------------------------------------
def export() -> None:
    from .make_dataset import write, write_dataset
    common = "MNIST MLP 784-64-64-10; loss = CE on 2,000 fixed training images + weight decay 5e-4; f = -log loss."
    for view, kind in VIEWS:
        s = sample_view(view, kind, "sobol")
        name = view_name(view, kind)
        run = load_run("trained" if view == "path" else kind)
        nets = run.meta["models"]
        args = dict(run_name=run.name, n_eval=run.n_eval, l2=run.l2, k=K_M4 if view == "m4" else K_PLANE)
        if view == "m4" and kind == "trained":
            write(run, s, name, f"The 3-D affine subspace through the weights of 4 trained networks (seeds 0-3), "
                                f"{N_M4:,} Sobol samples. {common}", k=K_M4)
        elif view == "m4":
            write_dataset(name, s, s["box"], f"The 3-D affine subspace through the RANDOM initial weights of the same 4 "
                          f"networks, before training, {N_M4:,} Sobol samples. The random networks are not minima: "
                          f"no ground-truth extrema. {common}", markers=run.subspace.anchors,
                          marker_names=[f"random network {i}" for i in range(len(nets))],
                          classes_title="Nearest random network", **args)
        elif view == "plane":
            maxima = [] if kind == "random" else [{"center": [0.0, 0.0], "model": nets[0]["file"],
                                                   "loss": float(s["loss"].min()), "test_acc": nets[0]["test"]["acc"]}]
            write_dataset(name, s, s["box"], f"Li et al.'s plane around network 0's {kind} weights: theta + a d1 + b d2, "
                          f"(a, b) in [-1, 1]^2, filter-normalised random directions (seed {DIR_SEED}, the same for "
                          f"the random and the trained network); {N_PLANE:,} Sobol samples. {common}",
                          maxima=maxima, dimension_names=["a", "b"], **args)
        else:
            write_dataset(name, s, s["box"], f"Plane through network 0's random init (0, 0) and its trained weights "
                          f"(1, 0); second axis a filter-normalised random direction of the same length; "
                          f"{N_PLANE:,} Sobol samples. {common}",
                          maxima=[{"center": [1.0, 0.0], "model": nets[0]["file"], "loss": float(s["loss"].min()),
                                   "test_acc": nets[0]["test"]["acc"]}],
                          markers=np.array([[0.0, 0.0], [1.0, 0.0]]), marker_names=["random init", "trained"],
                          classes_title="Nearer network", dimension_names=["init_to_trained", "random_dir"], **args)


# ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["train", "sample", "analyse", "plot", "export", "all"])
    args = ap.parse_args()
    steps = ["train", "sample", "analyse", "plot", "export"] if args.step == "all" else [args.step]
    for s in steps:
        if s == "train":
            # "all" keeps existing models: the sample cache is keyed by name, not by the weights
            if args.step == "all" and (WORK / TRAINED_RUN / "models.json").exists():
                print(f"models exist in {WORK / TRAINED_RUN}; skipping training (run 'train' to redo it)")
                continue
            train()
        elif s == "sample":
            sample_all()
        elif s == "analyse":
            analyse()
        elif s == "plot":
            plot()
        elif s == "export":
            export()


if __name__ == "__main__":
    main()
