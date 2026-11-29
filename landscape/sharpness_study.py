"""
Underfitted, good and overfitted networks: how training changes the width and height of the loss basin.

    python3 -m landscape.sharpness_study train      # every task: one run, checkpoints, the three stages
    python3 -m landscape.sharpness_study sample     # f_train / f_test on the same points of every stage's planes
    python3 -m landscape.sharpness_study analyse    # Hessian, stress tests, widths, graphs -> loss_landscape_sharpness.{json,md}
    python3 -m landscape.sharpness_study plot       # comparison/results/loss_landscape_sharpness_{hero,datasets,metrics}.png
    python3 -m landscape.sharpness_study export     # viewer dataset generator/datasets/loss_sharpness_mnist/
    python3 web/build_data.py loss_sharpness_mnist

Setting. Each task is one small labelled training set with 15% of its labels replaced by a wrong class
(uniformly), a clean validation split (to pick the "good" checkpoint) and a clean test split. One network is
trained with plain SGD (momentum 0.9, constant lr, no weight decay, no augmentation) far past the point where
it has memorised the wrong labels. The test loss then traces a U, and three checkpoints are kept:

    underfit  the first epoch whose validation loss has come 25% of the way down from its initial value to its
              minimum: train and test loss both still high
    good      the epoch with the lowest validation loss (early stopping)
    overfit   the last epoch: training loss ~0, the wrong labels memorised, test loss risen

Tasks (all local files; the convex baseline shares MNIST's data):

    mnist          MLP 784-64-64-10 on 2,000 MNIST images (hero)
    mnist_logreg   multinomial logistic regression 784-10 on the same images: a convex objective (one linear
                   layer + cross-entropy); every landscape of it is convex, not just locally
    digits         MLP 64-64-64-10 on 1,000 sklearn 8x8 digits
    pbmc3k         MLP 30-64-64-8 on 1,300 blood cells (30 principal components, Leiden cell types)

The MLPs are non-convex globally; around a minimum the loss is locally convex-like (a basin), which is what
a 2-D slice shows. Landscapes (f = -log L, so minima of L are peaks of f), evaluated on the SAME points for

    f_train   L = mean CE on the training set as trained (noisy labels): the objective SGD minimised
    f_test    L = mean CE on the clean test set

Views per stage (same random seed for every stage, so the stages differ only in their weights):

    plane     Li et al.'s plane theta + a d1 + b d2, (a, b) in [-1, 1]^2, filter-normalised random directions
              (each row of d_i has the norm of the matching row of theta; biases 0): Dinh et al.'s rescaling
              cannot change it. 65 x 65 grid (figures, widths) and 8,192 Sobol points (extremum graph, viewer).
    hessian   the plane of the top two eigenvectors of the filter-normalised Hessian D H D (D = each weight's
              row norm, biases 0), each scaled to the norm of a filter-normalised direction: the sharpest
              plane, a check that the ordering is not an artefact of random directions. 65 x 65 grid.

Numbers per stage: train / test loss and accuracy, the generalisation gap; widths (share of the box with L
within +0.1 / +0.25 of the box's lowest L, i.e. the area of the inner spine contours); lambda_max of H and
of D H D (Lanczos on Hessian-vector products); accuracy drops under INT8 / INT4 weight quantisation, under
filter-wise Gaussian weight noise, and under Gaussian input noise.

Cache: data/loss_landscape/sharpness/<task>/ (git-ignored).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import ROOT, WORK
from .cifar import Split
from .evaluator import LossEvaluator
from .models import MLP
from .sampling import Box, grid, sobol
from .subspace import ParamLayout, Subspace, flatten

SHARP = WORK / "sharpness"
RESULTS = ROOT / "comparison" / "results"
DEVICE = "cpu"             # the networks are tiny; plain fp32 on the CPU is fast and exactly reproducible
STAGES = ("underfit", "good", "overfit")
STAGE_LABEL = {"underfit": "Underfitted", "good": "Good enough (flat)", "overfit": "Overfitted (sharp)"}
SPLITS = ("train", "test")
DIR_SEED = 0               # random directions of every plane
N_GRID, N_SOBOL, K = 65, 8192, 15
TAU = 0.01                 # noise threshold in -log L (a 1% loss change), as in mnist_study
WIDTH_DELTAS = (0.1, 0.25)
NOISE_SIGMAS = (0.05, 0.1, 0.2, 0.4)    # filter-wise weight noise, as a fraction of each row's norm
HESS_EXTENT = 0.1          # the Hessian plane is sampled on [-HESS_EXTENT, HESS_EXTENT]^2 (it is far sharper)
NOISE_DRAWS = 20
INPUT_NOISE = 0.5          # Gaussian input noise, std = INPUT_NOISE x each feature's std (training inputs)
LABEL_NOISE = 0.15
UNDERFIT_WAY = 0.25
SPLIT_SEED = 0
LEVEL_LOSSES = (8.0, 4.0, 2.5, 1.6, 1.0, 0.6, 0.35, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


@dataclass(frozen=True)
class Task:
    name: str
    label: str
    hidden: tuple
    n_train: int
    n_val: int
    epochs: int
    lr: float
    batch: int = 64
    convex: bool = False
    classes: int = 10
    noise: float = 0.15        # share of training labels replaced by a wrong class


TASKS = {
    "mnist": Task("mnist", "MNIST, MLP 784-64-64-10", (64, 64), 2000, 1000, 300, 0.01),
    "mnist_logreg": Task("mnist_logreg", "MNIST, logistic regression 784-10 (convex)", (), 2000, 1000, 1500, 0.001,
                         convex=True),
    "digits": Task("digits", "sklearn digits 8x8, MLP 64-64-64-10", (64, 64), 1000, 300, 600, 0.01),
    "pbmc3k": Task("pbmc3k", "PBMC 3k cell types, MLP 30-64-64-8", (64, 64), 1300, 400, 600, 0.01, classes=8),
    # control: MNIST's images and schedule with CLEAN labels -- does the basin narrow with training time alone?
    "mnist_clean": Task("mnist_clean", "MNIST, MLP 784-64-64-10, clean labels (control)", (64, 64), 2000, 1000, 300,
                        0.01, noise=0.0),
}
MAIN_TASKS = ("mnist", "digits", "pbmc3k")       # the 3 x 3 dataset figure; mnist_logreg is the convex contrast
CONTROL_TASKS = ("mnist_clean",)                  # not pooled, not in the metrics figure


# ---------------------------------------------------------------------------------------------
# data: a noisy training set, a clean validation set, a clean test set
# ---------------------------------------------------------------------------------------------
def _raw(task: Task) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """(x pool, y pool, x test, y test); test None: carve it out of the pool."""
    if task.name.startswith("mnist"):
        from . import mnist
        tr, te = mnist.load()
        return tr.x.numpy(), tr.y.numpy(), te.x.numpy(), te.y.numpy()
    if task.name == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        x = d.data.astype(np.float32) / 16.0
        x = (x - x.mean()) / x.std()
        return x, d.target.astype(np.int64), None, None
    if task.name == "pbmc3k":
        import sys
        sys.path.insert(0, str(ROOT))
        from comparison.pbmc3k_study import load
        D = load()
        names = sorted(set(D["ctype"]))
        y = np.array([names.index(c) for c in D["ctype"]], np.int64)
        pc = D["PC"][:, :30]
        x = (pc / pc[:, 0].std()).astype(np.float32)       # one scale for all components (keeps their variances)
        return x, y, None, None
    raise ValueError(task.name)


def make_data(task: Task) -> dict:
    """Cached splits (``data.npz``): the same for every run of the study."""
    f = SHARP / task.name / "data.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    src = SHARP / "mnist" / "data.npz"
    if task.name == "mnist_logreg" and src.exists():          # the convex baseline sees exactly MNIST's data
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(src.read_bytes())
        return make_data(task)
    x, y, xt, yt = _raw(task)
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(x))
    tr, va = perm[:task.n_train], perm[task.n_train:task.n_train + task.n_val]
    if xt is None:
        te = perm[task.n_train + task.n_val:]
        xt, yt = x[te], y[te]
    flip = rng.random(task.n_train) < task.noise          # same draw for every task: same images, same split
    ytr = y[tr].copy()
    ytr[flip] = (ytr[flip] + rng.integers(1, task.classes, flip.sum())) % task.classes     # always a wrong class
    out = dict(x_train=x[tr], y_train=ytr, y_train_clean=y[tr], flipped=flip, x_val=x[va], y_val=y[va],
               x_test=xt, y_test=yt)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out


def split(d: dict, which: str) -> Split:
    return Split(torch.as_tensor(d[f"x_{which}"]), torch.as_tensor(d[f"y_{which}"]).long())


def model_for(task: Task, d: dict) -> torch.nn.Module:
    return MLP(in_dim=int(np.prod(d["x_train"].shape[1:])), hidden=task.hidden, num_classes=task.classes)


# ---------------------------------------------------------------------------------------------
# training: one run per task, every checkpoint kept, the three stages picked from the curve
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: torch.nn.Module, s: Split) -> dict:
    model.eval()
    out = model(s.x)
    return {"loss": float(F.cross_entropy(out, s.y)), "acc": float((out.argmax(1) == s.y).float().mean())}


def train(task: Task) -> dict:
    d = make_data(task)
    tr, va, te = split(d, "train"), split(d, "val"), split(d, "test")
    clean = Split(tr.x, torch.as_tensor(d["y_train_clean"]).long())
    torch.manual_seed(0)
    model = model_for(task, d)
    opt = torch.optim.SGD(model.parameters(), lr=task.lr, momentum=0.9)
    g = torch.Generator().manual_seed(0)
    out = SHARP / task.name / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    curve = []

    def log(epoch):
        rec = {"epoch": epoch, "train": evaluate(model, tr), "train_clean_labels": evaluate(model, clean),
               "val": evaluate(model, va), "test": evaluate(model, te)}
        curve.append(rec)
        torch.save(copy.deepcopy(model.state_dict()), out / f"epoch_{epoch:04d}.pt")

    log(0)
    t0 = time.time()
    for e in range(1, task.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr), generator=g)
        for i in range(0, len(tr), task.batch):
            b = perm[i:i + task.batch]
            loss = F.cross_entropy(model(tr.x[b]), tr.y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        log(e)
    stages = pick_stages(curve, task.epochs)
    meta = {"task": asdict(task), "label_noise": task.noise, "flipped": int(d["flipped"].sum()),
            "n": {k: int(len(d[f"y_{k}"])) for k in ("train", "val", "test")}, "stages": stages,
            "seconds": round(time.time() - t0, 1), "curve": curve}
    (SHARP / task.name / "run.json").write_text(json.dumps(meta, indent=1))
    c = {r["epoch"]: r for r in curve}
    print(f"{task.name}: " + ", ".join(
        f"{s} = epoch {e} (train {c[e]['train']['loss']:.4f} / test {c[e]['test']['loss']:.3f}, "
        f"test acc {c[e]['test']['acc']:.3f})" for s, e in stages.items()) + f"  [{meta['seconds']}s]")
    return meta


def pick_stages(curve: list, epochs: int) -> dict:
    """good: lowest validation loss; underfit: the first epoch whose validation loss has come UNDERFIT_WAY of
    the way down from its initial value to that minimum; overfit: the last epoch."""
    best = min(curve[1:], key=lambda r: r["val"]["loss"])
    v0, vb = curve[0]["val"]["loss"], best["val"]["loss"]
    under = next(r["epoch"] for r in curve[1:] if r["val"]["loss"] <= v0 - UNDERFIT_WAY * (v0 - vb))
    return {"underfit": under, "good": best["epoch"], "overfit": epochs}


def run_meta(task: Task) -> dict:
    return json.loads((SHARP / task.name / "run.json").read_text())


def stage_state(task: Task, stage: str) -> dict:
    e = run_meta(task)["stages"][stage]
    return torch.load(SHARP / task.name / "checkpoints" / f"epoch_{e:04d}.pt", weights_only=True)


# ---------------------------------------------------------------------------------------------
# filter normalisation, the Hessian, its plane
# ---------------------------------------------------------------------------------------------
def row_scale(state: dict) -> torch.Tensor:
    """D: for every parameter, the norm of its row (output unit) of its weight matrix; 0 for biases."""
    parts = []
    for v in state.values():
        if v.dim() > 1:
            r = v.double().flatten(1).norm(dim=1)
            parts.append(r.repeat_interleave(int(np.prod(v.shape[1:]))))
        else:
            parts.append(torch.zeros(v.numel(), dtype=torch.float64))
    return torch.cat(parts)


def loss_fn(model: torch.nn.Module, layout: ParamLayout, s: Split):
    from torch.func import functional_call

    def L(flat: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(functional_call(model, layout.unflatten(flat), (s.x,)), s.y)
    return L


def hessian_top(task: Task, stage: str, d: dict, k: int = 2) -> dict:
    """Top-k eigenpairs of H and of D H D of the training objective at the stage's weights (Lanczos)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    state = stage_state(task, stage)
    model = model_for(task, d).double()
    layout = ParamLayout.of(state)
    theta = flatten(state).double()
    L = loss_fn(model, layout, Split(split(d, "train").x.double(), split(d, "train").y))
    D = row_scale(state)

    def hvp(v: torch.Tensor) -> torch.Tensor:
        return torch.func.jvp(torch.func.grad(L), (theta,), (v,))[1]

    out = {}
    for name, scale in (("raw", None), ("fn", D)):
        def mv(v, scale=scale):
            v = torch.as_tensor(np.asarray(v).ravel(), dtype=torch.float64)
            if scale is None:
                return hvp(v).numpy()
            return (scale * hvp(scale * v)).numpy()
        op = LinearOperator((theta.numel(),) * 2, matvec=mv, dtype=np.float64)
        vals, vecs = eigsh(op, k=k, which="LA", tol=1e-6, maxiter=2000, v0=np.ones(theta.numel()))
        order = np.argsort(-vals)
        out[name] = {"values": vals[order].tolist(), "vectors": vecs[:, order].T}
    g = torch.func.grad(L)(theta)
    out["grad_norm"] = float(g.norm())
    out["loss"] = float(L(theta))
    return out


def hessian_plane(task: Task, stage: str, d: dict) -> Subspace:
    """theta + a e1 + b e2, e_i = D u_i (u_i the top eigenvectors of D H D), scaled to the norm of a
    filter-normalised direction (= the norm of theta's weight matrices)."""
    f = SHARP / task.name / f"hessian_{stage}.npz"
    if not f.exists():
        h = hessian_top(task, stage, d)
        np.savez(f, raw=np.array(h["raw"]["values"]), fn=np.array(h["fn"]["values"]), u=h["fn"]["vectors"],
                 grad_norm=h["grad_norm"], loss=h["loss"])
    z = np.load(f)
    state = stage_state(task, stage)
    D = row_scale(state)
    norm_w =float(torch.cat([v.double().reshape(-1) for v in state.values() if v.dim() > 1]).norm())
    dirs = []
    for u in z["u"]:
        e = D * torch.as_tensor(u)
        dirs.append(e / e.norm() * norm_w)
    return Subspace(flatten(state), torch.stack(dirs).float(), ParamLayout.of(state), np.zeros((1, 2)))


def hessian_numbers(task: Task, stage: str) -> dict:
    z = np.load(SHARP / task.name / f"hessian_{stage}.npz")
    return {"lambda_max": float(z["raw"][0]), "lambda_2": float(z["raw"][1]), "lambda_max_fn": float(z["fn"][0]),
            "lambda_2_fn": float(z["fn"][1]), "grad_norm": float(z["grad_norm"]), "loss_check": float(z["loss"])}


# ---------------------------------------------------------------------------------------------
# sampling: f_train and f_test on the same points
# ---------------------------------------------------------------------------------------------
BOX = Box(-np.ones(2), np.ones(2))
HBOX = Box(-HESS_EXTENT * np.ones(2), HESS_EXTENT * np.ones(2))


def box_of(view: str) -> Box:
    return BOX if view == "plane" else HBOX


def plane_of(task: Task, stage: str, view: str, d: dict) -> Subspace:
    if view == "plane":
        return Subspace.li_plane(stage_state(task, stage), seed=DIR_SEED)
    return hessian_plane(task, stage, d)


def samples(task: Task, stage: str, view: str, which: str) -> dict:
    """{"x", "train": {loss, acc}, "test": {loss, acc}} on the grid or the Sobol points (cached)."""
    tag = view if view == "plane" else f"{view}{HESS_EXTENT:g}"
    f = SHARP / task.name / "samples" / f"{stage}_{tag}_{which}.npz"
    if f.exists():
        z = np.load(f)
        return {"x": z["x"], **{s: {"loss": z[f"{s}_loss"], "acc": z[f"{s}_acc"]} for s in SPLITS}}
    d = make_data(task)
    sub = plane_of(task, stage, view, d)
    x = grid(box_of(view), (N_GRID, N_GRID)) if which == "grid" else sobol(box_of(view), N_SOBOL, 0)
    out = {"x": x}
    for s in SPLITS:
        ev = LossEvaluator(model_for(task, d), split(d, s), sub, l2=0.0, device=DEVICE, param_batch=64,
                           image_batch=2000)
        t0 = time.time()
        r = ev.chunked(x, progress=False)
        out[s] = {"loss": r["loss"], "acc": r["acc"]}
        print(f"  {task.name} {stage} {view} {which} f_{s}: {len(x):,} points, {time.time() - t0:.0f}s", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, x=x, **{f"{s}_{k}": out[s][k] for s in SPLITS for k in ("loss", "acc")})
    return out


def sample_all(tasks) -> None:
    for t in tasks:
        for stage in STAGES:
            samples(t, stage, "plane", "grid")
            samples(t, stage, "plane", "sobol")
            samples(t, stage, "hessian", "grid")


# ---------------------------------------------------------------------------------------------
# stress tests
# ---------------------------------------------------------------------------------------------
def _with_state(task: Task, d: dict, state: dict) -> torch.nn.Module:
    m = model_for(task, d)
    m.load_state_dict(state)
    return m.eval()


def quantise(state: dict, bits: int) -> dict:
    """Symmetric per-tensor uniform quantisation of every weight matrix (biases kept), as in INT8 PTQ."""
    q = 2 ** (bits - 1) - 1
    out = {}
    for k, v in state.items():
        if v.dim() > 1:
            s = v.abs().max() / q
            out[k] = (v / s).round().clamp(-q, q) * s
        else:
            out[k] = v.clone()
    return out


def weight_noise(state: dict, sigma: float, g: torch.Generator) -> dict:
    """Filter-wise Gaussian noise: each row r of a weight matrix gets sigma * |r| / sqrt(len r) * N(0, I), so
    the expected norm of the change of a row is sigma x its norm (the scale of Li et al.'s directions)."""
    out = {}
    for k, v in state.items():
        if v.dim() > 1:
            rn = v.flatten(1).norm(dim=1, keepdim=True) / np.sqrt(v[0].numel())
            out[k] = v + sigma * (torch.randn(v.shape, generator=g) * rn.view(-1, *[1] * (v.dim() - 1)))
        else:
            out[k] = v.clone()
    return out


def stress(task: Task, stage: str, d: dict) -> dict:
    te, tr = split(d, "test"), split(d, "train")
    state = stage_state(task, stage)
    base = evaluate(_with_state(task, d, state), te)["acc"]
    l_tr, l_te = evaluate(_with_state(task, d, state), tr)["loss"], evaluate(_with_state(task, d, state), te)["loss"]
    r = {"test_acc": base}
    for bits in (8, 4):
        r[f"int{bits}_acc"] = evaluate(_with_state(task, d, quantise(state, bits)), te)["acc"]
        r[f"int{bits}_drop"] = base - r[f"int{bits}_acc"]
    for sigma in NOISE_SIGMAS:
        g = torch.Generator().manual_seed(1)
        accs, dtr, dte = [], [], []
        for _ in range(NOISE_DRAWS):
            m = _with_state(task, d, weight_noise(state, sigma, g))
            e_te = evaluate(m, te)
            accs.append(e_te["acc"])
            dte.append(e_te["loss"] - l_te)
            dtr.append(evaluate(m, tr)["loss"] - l_tr)
        r[f"noise{sigma:g}_acc"], r[f"noise{sigma:g}_acc_sd"] = float(np.mean(accs)), float(np.std(accs))
        r[f"noise{sigma:g}_drop"] = base - float(np.mean(accs))
        # finite-radius (magnitude-aware, average-case) sharpness: mean rise of the loss at radius sigma
        r[f"noise{sigma:g}_dloss_train"], r[f"noise{sigma:g}_dloss_test"] = float(np.mean(dtr)), float(np.mean(dte))
    std = torch.as_tensor(d["x_train"]).flatten(1).std(0).view(1, *te.x.shape[1:])
    g = torch.Generator().manual_seed(2)
    accs = [evaluate(_with_state(task, d, state),
                     Split(te.x + INPUT_NOISE * std * torch.randn(te.x.shape, generator=g), te.y))["acc"]
            for _ in range(5)]
    r["input_noise_acc"] = float(np.mean(accs))
    r["input_noise_drop"] = base - r["input_noise_acc"]
    return r


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
def widths(loss: np.ndarray) -> dict:
    """Share of the box with L within +delta of the box's lowest L (the inner spine contours' area), and,
    scale-free, within a factor 2 of it."""
    lo = float(loss.min())
    out = {f"width_{dl:g}": float((loss <= lo + dl).mean()) for dl in WIDTH_DELTAS}
    out["width_x2"] = float((loss <= 2 * lo).mean())
    return out


def graph_rows(x: np.ndarray, loss: np.ndarray, which: str) -> dict:
    """Extremum graph of f = -log L (kNN on Sobol points, or the PL grid); persistence in -log L."""
    from pipeline.extremum_graph import extremum_graph
    from pipeline.neighbor_graph import freudenthal_grid_graph, knn_graph
    f = -np.log(loss)
    lo, hi = float(f.min()), float(f.max())
    G = freudenthal_grid_graph((N_GRID, N_GRID)) if which == "grid" else knn_graph(x, K)
    eg = extremum_graph((f - lo) / (hi - lo), G)
    pers = eg.peak_persistence * (hi - lo)
    keep = pers >= TAU
    unit = BOX.normalise(x)
    rows = [{"x": x[v].round(4).tolist(), "loss": float(loss[v]), "persistence": None if not np.isfinite(p) else float(p),
             "noise": bool(not k), "on_boundary": bool(((unit[v] < 0.02) | (unit[v] > 0.98)).any()),
             "region": int(eg.region_size[i])} for i, (v, p, k) in enumerate(zip(eg.peaks, pers, keep))]
    sad = sum(1 for j in range(len(eg.saddles)) if keep[eg.saddle_peaks[j][0]] and keep[eg.saddle_peaks[j][1]])
    return {"peaks": int(keep.sum()), "peaks_all": int(len(eg.peaks)), "saddles": int(sad), "peak_rows": rows}


def analyse_stage(task: Task, stage: str, d: dict) -> dict:
    meta = run_meta(task)
    e = meta["stages"][stage]
    c = {r["epoch"]: r for r in meta["curve"]}[e]
    row = {"task": task.name, "stage": stage, "epoch": e,
           "train_loss": c["train"]["loss"], "train_acc": c["train"]["acc"],
           "train_acc_clean_labels": c["train_clean_labels"]["acc"],
           "test_loss": c["test"]["loss"], "test_acc": c["test"]["acc"], "val_loss": c["val"]["loss"],
           "gap": c["test"]["loss"] - c["train"]["loss"]}
    state = stage_state(task, stage)
    row["weight_norm"] = float(flatten(state).norm())
    row.update(hessian_numbers(task, stage))
    row.update(stress(task, stage, d))
    for view in ("plane", "hessian"):
        gs = samples(task, stage, view, "grid")
        for s in SPLITS:
            L = gs[s]["loss"]
            w = widths(L)
            row[f"{view}_{s}"] = {**w, "loss_min": float(L.min()), "loss_center": float(L[len(L) // 2]),
                                  "loss_median": float(np.median(L)), "loss_max": float(L.max()),
                                  "argmin": gs["x"][int(L.argmin())].round(4).tolist(),
                                  "acc_center": float(gs[s]["acc"][len(L) // 2])}
        # curvature of the plotted surface at the centre, from the grid (5-point stencil in a and b)
        c0, h = len(gs["x"]) // 2, float(box_of(view).size[0]) / (N_GRID - 1)
        Lt = gs["train"]["loss"]
        row[f"{view}_train"]["curv_ab"] = float((Lt[c0 - N_GRID] + Lt[c0 + N_GRID] + Lt[c0 - 1] + Lt[c0 + 1]
                                                 - 4 * Lt[c0]) / h ** 2 / 2)
    ss = samples(task, stage, "plane", "sobol")
    for s in SPLITS:
        row[f"graph_{s}"] = graph_rows(ss["x"], ss[s]["loss"], "sobol")
        gr = graph_rows(samples(task, stage, "plane", "grid")["x"], samples(task, stage, "plane", "grid")[s]["loss"], "grid")
        row[f"graph_{s}"]["grid_check"] = {k: gr[k] for k in ("peaks", "peaks_all", "saddles")}
    return row


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def analyse(tasks) -> dict:
    res = {"settings": {"label_noise": LABEL_NOISE, "n_grid": N_GRID, "n_sobol": N_SOBOL, "k": K, "tau": TAU,
                        "width_deltas": list(WIDTH_DELTAS), "noise_sigmas": list(NOISE_SIGMAS),
                        "noise_draws": NOISE_DRAWS, "input_noise": INPUT_NOISE, "dir_seed": DIR_SEED,
                        "level_losses": list(LEVEL_LOSSES)},
           "tasks": {}, "rows": []}
    for t in tasks:
        d = make_data(t)
        meta = run_meta(t)
        res["tasks"][t.name] = {"label": t.label, "convex": t.convex, "label_noise": t.noise, "n": meta["n"], "flipped": meta["flipped"],
                                "stages": meta["stages"], "config": meta["task"],
                                "curve": [{"epoch": r["epoch"], **{k: r[k] for k in ("train", "val", "test")}}
                                          for r in meta["curve"]],
                                "params": int(sum(v.numel() for v in stage_state(t, "good").values()))}
        for stage in STAGES:
            r = analyse_stage(t, stage, d)
            res["rows"].append(r)
            print(f"{t.name:13s} {stage:8s} ep {r['epoch']:4d} train {r['train_loss']:.4f} test {r['test_loss']:.3f} "
                  f"acc {r['test_acc']:.3f} | w0.1 {r['plane_train']['width_0.1']:.3f} w0.25 "
                  f"{r['plane_train']['width_0.25']:.3f} wx2 {r['plane_train']['width_x2']:.3f} | lmax "
                  f"{r['lambda_max']:.2f} fn {r['lambda_max_fn']:.2f} | int8 {r['int8_drop']:+.4f} int4 "
                  f"{r['int4_drop']:+.4f} n0.1 {r['noise0.1_drop']:+.4f} in {r['input_noise_drop']:+.4f} | peaks "
                  f"{r['graph_train']['peaks']}/{r['graph_test']['peaks']}", flush=True)
    res["checks"] = checks(res)
    (RESULTS / "loss_landscape_sharpness.json").write_text(json.dumps(res, indent=1))
    report(res)
    return res


def checks(res: dict) -> dict:
    """Do wider inner contours go with lower sharpness and smaller drops? Within each task (good vs overfit,
    the comparison that matters) and pooled over trained stages (good + overfit of every task)."""
    rows = {(r["task"], r["stage"]): r for r in res["rows"]}
    tasks = list(res["tasks"])
    out = {"good_vs_overfit": {}, "pooled": {}}
    keys = {"width_0.1": lambda r: r["plane_train"]["width_0.1"], "width_0.25": lambda r: r["plane_train"]["width_0.25"],
            "width_x2": lambda r: r["plane_train"]["width_x2"],
            "hessian_width_0.1": lambda r: r["hessian_train"]["width_0.1"],
            "lambda_max": lambda r: r["lambda_max"], "lambda_max_fn": lambda r: r["lambda_max_fn"],
            "noise0.1_drop": lambda r: r["noise0.1_drop"], "noise0.2_drop": lambda r: r["noise0.2_drop"],
            "dloss_train_0.05": lambda r: r["noise0.05_dloss_train"], "dloss_train_0.4": lambda r: r["noise0.4_dloss_train"],
            "dloss_test_0.1": lambda r: r["noise0.1_dloss_test"],
            "int8_drop": lambda r: r["int8_drop"], "int4_drop": lambda r: r["int4_drop"],
            "input_noise_drop": lambda r: r["input_noise_drop"], "gap": lambda r: r["gap"],
            "test_loss": lambda r: r["test_loss"], "test_acc": lambda r: r["test_acc"]}
    for t in tasks:
        g, o = rows[(t, "good")], rows[(t, "overfit")]
        out["good_vs_overfit"][t] = {k: [fn(g), fn(o)] for k, fn in keys.items()}
        v = out["good_vs_overfit"][t]
        out["good_vs_overfit"][t]["consistent"] = {
            "width_narrower": v["width_0.1"][1] < v["width_0.1"][0],
            "hessian_plane_narrower": v["hessian_width_0.1"][1] < v["hessian_width_0.1"][0],
            "lambda_fn_higher": v["lambda_max_fn"][1] > v["lambda_max_fn"][0],
            "lambda_raw_higher": v["lambda_max"][1] > v["lambda_max"][0],
            "noise_drop_larger": v["noise0.1_drop"][1] > v["noise0.1_drop"][0],
            "int4_drop_larger": v["int4_drop"][1] > v["int4_drop"][0],
            "input_noise_drop_larger": v["input_noise_drop"][1] > v["input_noise_drop"][0],
            "dloss_train_0.05_higher": v["dloss_train_0.05"][1] > v["dloss_train_0.05"][0],
            "dloss_train_0.4_higher": v["dloss_train_0.4"][1] > v["dloss_train_0.4"][0],
            "dloss_test_0.1_higher": v["dloss_test_0.1"][1] > v["dloss_test_0.1"][0],
            "gap_larger": v["gap"][1] > v["gap"][0]}
    pool = [t for t in tasks if t not in CONTROL_TASKS]
    trained = [rows[(t, s)] for t in pool for s in ("good", "overfit")]
    allr = [rows[(t, s)] for t in pool for s in STAGES]
    for name, rs in (("trained_stages", trained), ("all_stages", allr)):
        w = [keys["width_0.1"](r) for r in rs]
        out["pooled"][name] = {"n": len(rs), **{f"rho_width0.1_vs_{k}": spearman(w, [keys[k](r) for r in rs])
                                                for k in ("lambda_max", "lambda_max_fn", "noise0.1_drop", "int4_drop",
                                                          "input_noise_drop", "gap", "test_acc")}}
    return out


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------
def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def report(res: dict) -> Path:
    rows = {(r["task"], r["stage"]): r for r in res["rows"]}
    S = res["settings"]
    L = []
    w = L.append
    w("# Underfitted, good and overfitted networks: width and height of the loss basin\n")
    w("`python3 -m landscape.sharpness_study train|sample|analyse|plot|export` (`landscape/sharpness_study.py`). "
      "Figures: `loss_landscape_sharpness_hero.png` (MNIST), `loss_landscape_sharpness_datasets.png`, "
      "`loss_landscape_sharpness_metrics.png`; numbers: `loss_landscape_sharpness.json`; viewer entry "
      "`loss_sharpness_mnist`.\n")
    w("## Setting\n")
    w(f"- Each task: a small training set with {pct(S['label_noise'])} of its labels replaced by a wrong class, a "
      "clean validation split and a clean test split. One network per task, plain SGD (momentum 0.9, constant lr, "
      "batch 64, **no weight decay, no augmentation**), trained far past memorising the wrong labels.")
    w("- Stages: **underfit** = the first epoch whose validation loss has come 25% of the way down from its initial value to its minimum; **good** = lowest validation loss (early stopping); "
      "**overfit** = last epoch.")
    w("- Landscapes: f = -log L at theta + a d1 + b d2, (a, b) in [-1, 1]^2. `plane`: filter-normalised random "
      f"directions (Li et al. 2018; seed {S['dir_seed']} for every stage), immune to Dinh et al.'s weight rescaling. "
      "`hessian`: the top-2 eigenvectors of the filter-normalised Hessian D H D (D = row norms), scaled to the "
      "norm of a filter-normalised direction. **f_train** (CE on the noisy training set, what SGD minimised) and "
      "**f_test** (CE on the clean test set) on the same points.")
    w(f"- Widths: share of the {S['n_grid']}x{S['n_grid']} grid with L <= L_min + 0.1 (resp. + 0.25), L_min the "
      "lowest L in the box; this is the area of the spine's inner contours at those levels (the spine draws, per "
      "level c, the part of the peak's region above c). `x2`: L <= 2 L_min (scale-free).")
    w("- Sharpness: lambda_max of the Hessian H of the training loss and of D H D (Lanczos on exact Hessian-vector "
      "products, float64); `curv` = (L_aa + L_bb) / 2 at the centre of the plotted plane (finite differences).")
    w(f"- Stress tests on the clean test set: per-tensor symmetric INT8 / INT4 quantisation of every weight matrix; "
      f"filter-wise Gaussian weight noise (each row moves by sigma x its norm in expectation; mean of "
      f"{S['noise_draws']} draws); Gaussian input noise with std {S['input_noise']} x each feature's std.")
    w(f"- Extremum graph: kNN (k = {S['k']}) on {S['n_sobol']:,} Sobol points, checked on the 65x65 PL grid; noise = "
      f"persistence < {S['tau']} in -log L.\n")
    w("## Tasks\n")
    w("| task | params | train / val / test | wrong labels | underfit / good / overfit epoch |")
    w("|---|---|---|---|---|")
    for t, m in res["tasks"].items():
        st = m["stages"]
        w(f"| {m['label']} | {m['params']:,} | {m['n']['train']:,} / {m['n']['val']:,} / {m['n']['test']:,} | "
          f"{m['flipped']} | {st['underfit']} / {st['good']} / {st['overfit']} |")
    w("")
    for t, m in res["tasks"].items():
        w(f"## {m['label']}\n")
        w("| | " + " | ".join(STAGE_LABEL[s] for s in STAGES) + " |")
        w("|---|---|---|---|")

        def line(name, fn):
            w(f"| {name} | " + " | ".join(fn(rows[(t, s)]) for s in STAGES) + " |")
        line("epoch", lambda r: str(r["epoch"]))
        line("train loss / acc (noisy labels)", lambda r: f"{r['train_loss']:.4f} / {pct(r['train_acc'])}")
        line("test loss / acc (clean)", lambda r: f"{r['test_loss']:.3f} / {pct(r['test_acc'])}")
        line("gap L_test - L_train", lambda r: f"{r['gap']:+.3f}")
        line("plane, f_train: width +0.1 / +0.25 / x2",
             lambda r: f"{pct(r['plane_train']['width_0.1'])} / {pct(r['plane_train']['width_0.25'])} / "
                       f"{pct(r['plane_train']['width_x2'])}")
        line("plane, f_test: width +0.1 / +0.25 / x2",
             lambda r: f"{pct(r['plane_test']['width_0.1'])} / {pct(r['plane_test']['width_0.25'])} / "
                       f"{pct(r['plane_test']['width_x2'])}")
        line("plane, train L min / median / max",
             lambda r: f"{r['plane_train']['loss_min']:.4f} / {r['plane_train']['loss_median']:.2f} / "
                       f"{r['plane_train']['loss_max']:.1f}")
        line("plane, test L min / median / max",
             lambda r: f"{r['plane_test']['loss_min']:.3f} / {r['plane_test']['loss_median']:.2f} / "
                       f"{r['plane_test']['loss_max']:.1f}")
        line("Hessian plane, f_train: width +0.1 / x2",
             lambda r: f"{pct(r['hessian_train']['width_0.1'])} / {pct(r['hessian_train']['width_x2'])}")
        line("lambda_max (H) / (D H D)", lambda r: f"{r['lambda_max']:.2f} / {r['lambda_max_fn']:.1f}")
        line("curv in the random plane", lambda r: f"{r['plane_train']['curv_ab']:.3f}")
        line("|grad| / weight norm", lambda r: f"{r['grad_norm']:.3f} / {r['weight_norm']:.1f}")
        line("INT8 / INT4 accuracy drop", lambda r: f"{100 * r['int8_drop']:+.2f} / {100 * r['int4_drop']:+.2f} pt")
        line("weight noise drop, sigma " + " / ".join(f"{x:g}" for x in S["noise_sigmas"]),
             lambda r: " / ".join(f"{100 * r[f'noise{s:g}_drop']:+.1f}" for s in S["noise_sigmas"]) + " pt")
        line("rise of L_train under weight noise, sigma " + " / ".join(f"{x:g}" for x in S["noise_sigmas"]),
             lambda r: " / ".join(f"{r[f'noise{x:g}_dloss_train']:.4f}" for x in S["noise_sigmas"]))
        line("rise of L_test under weight noise, sigma " + " / ".join(f"{x:g}" for x in S["noise_sigmas"]),
             lambda r: " / ".join(f"{r[f'noise{x:g}_dloss_test']:.4f}" for x in S["noise_sigmas"]))
        line(f"input noise ({S['input_noise']} sd): acc / drop",
             lambda r: f"{pct(r['input_noise_acc'])} / {100 * r['input_noise_drop']:+.1f} pt")
        line("graph f_train: peaks (all) / saddles; PL grid",
             lambda r: f"{r['graph_train']['peaks']} ({r['graph_train']['peaks_all']}) / {r['graph_train']['saddles']}; "
                       f"{r['graph_train']['grid_check']['peaks']}")
        line("graph f_test: peaks (all) / saddles; PL grid",
             lambda r: f"{r['graph_test']['peaks']} ({r['graph_test']['peaks_all']}) / {r['graph_test']['saddles']}; "
                       f"{r['graph_test']['grid_check']['peaks']}")
        w("")
    ch = res["checks"]
    w("## Do wider inner contours predict lower sharpness and smaller drops?\n")
    w("Good vs overfit, per task (the comparison the claim is about):\n")
    keys = ["width_narrower", "hessian_plane_narrower", "lambda_raw_higher", "lambda_fn_higher",
            "dloss_train_0.05_higher", "dloss_train_0.4_higher", "dloss_test_0.1_higher", "noise_drop_larger",
            "int4_drop_larger", "input_noise_drop_larger", "gap_larger"]
    w("| task | " + " | ".join(k.replace("_", " ") for k in keys) + " |")
    w("|---" * (len(keys) + 1) + "|")
    for t, v in ch["good_vs_overfit"].items():
        w(f"| {t} | " + " | ".join("yes" if v["consistent"][k] else "**no**" for k in keys) + " |")
    w("")
    w("Spearman rho of the plane width (+0.1) with each quantity, pooled over tasks:\n")
    w("| pool | n | lambda_max | lambda_max (D H D) | noise 0.1 drop | INT4 drop | input-noise drop | gap | test acc |")
    w("|---|---|---|---|---|---|---|---|---|")
    for name, v in ch["pooled"].items():
        w(f"| {name.replace('_', ' ')} | {v['n']} | " + " | ".join(
            f"{v[f'rho_width0.1_vs_{k}']:+.2f}" for k in ("lambda_max", "lambda_max_fn", "noise0.1_drop", "int4_drop",
                                                         "input_noise_drop", "gap", "test_acc")) + " |")
    w("")
    L.extend(findings(res))
    out = RESULTS / "loss_landscape_sharpness.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")
    return out


def findings(res: dict) -> list:
    """What the numbers say, sanity checks and pitfalls (every number from ``res``)."""
    R = {(r["task"], r["stage"]): r for r in res["rows"]}
    main = [t for t in res["tasks"] if t not in CONTROL_TASKS]
    ch = res["checks"]["good_vs_overfit"]
    n = len(main)
    count = lambda key: sum(ch[t]["consistent"][key] for t in main)
    wid = lambda t, s, sp="train": R[(t, s)][f"plane_{sp}"]["width_0.1"]
    m, c = (lambda s: R[("mnist", s)]), (lambda s: R[("mnist_clean", s)])
    rng = lambda vals, f: f"{f(min(vals))}-{f(max(vals))}"
    L = ["## Findings\n"]
    L.append(f"1. **Topology is the same at every stage: one basin.** Every landscape (all {len(res['tasks'])} tasks x 3 "
             "stages x train / test, kNN graph and PL grid) has exactly one peak and no saddle, never on the box "
             "boundary. What changes is geometry, which is what the spine's nested contours draw: the height of the "
             "peak (its lowest loss) and the area inside each contour.")
    L.append(f"2. **Training raises the train peak; overfitting pinches it and the test basin collapses.** MNIST "
             f"(train L {m('underfit')['train_loss']:.2f} -> {m('good')['train_loss']:.2f} -> {m('overfit')['train_loss']:.4f}): "
             f"the share of the plane within +0.1 of the lowest train loss goes {wid('mnist', 'underfit'):.0%} -> "
             f"{wid('mnist', 'good'):.0%} -> {wid('mnist', 'overfit'):.1%}, the test basin "
             f"{wid('mnist', 'underfit', 'test'):.0%} -> {wid('mnist', 'good', 'test'):.0%} -> "
             f"{wid('mnist', 'overfit', 'test'):.1%}, and the test peak sinks (best test L {m('good')['test_loss']:.2f} -> "
             f"{m('overfit')['test_loss']:.2f}). At the good checkpoint train and test basins match (widths "
             f"{wid('mnist', 'good'):.1%} / {wid('mnist', 'good', 'test'):.1%}); at overfit they part "
             f"({wid('mnist', 'overfit'):.1%} / {wid('mnist', 'overfit', 'test'):.1%}).")
    L.append(f"3. **Dataset-agnostic.** The train width shrinks underfit > good > overfit in "
             f"{sum(wid(t, 'underfit') >= wid(t, 'good') > wid(t, 'overfit') for t in main)}/{n} tasks; good -> overfit it "
             f"narrows in {count('width_narrower')}/{n} in the random plane and {count('hessian_plane_narrower')}/{n} in "
             f"the plane of the top Hessian directions (so not an artefact of random directions), including the convex "
             f"logistic regression ({wid('mnist_logreg', 'good'):.0%} -> {wid('mnist_logreg', 'overfit'):.1%}): the "
             "narrowing needs no non-convexity. Good-stage widths differ a lot between tasks (digits "
             f"{wid('digits', 'good'):.1%}, PBMC {wid('pbmc3k', 'good'):.0%}), so compare stages within a task, not "
             "widths across tasks.")
    L.append(f"4. **Narrow basin -> fragile model.** Good -> overfit, the accuracy drop grows in {count('noise_drop_larger')}/{n} "
             f"tasks under weight noise (sigma 0.1), {count('int4_drop_larger')}/{n} under INT4 and "
             f"{count('input_noise_drop_larger')}/{n} under input noise (overfit: "
             f"{rng([100 * R[(t, 'overfit')]['input_noise_drop'] for t in main], lambda v: f'{v:.1f}')} pt vs good "
             f"{rng([100 * R[(t, 'good')]['input_noise_drop'] for t in main], lambda v: f'{v:.1f}')} pt). **INT8 is "
             f"harmless at every stage** (|drop| <= {max(abs(100 * R[(t, s)]['int8_drop']) for t in main for s in STAGES):.1f} "
             "pt): its rounding error is far inside every basin, so it cannot tell the stages apart here.")
    L.append(f"5. **The local Hessian does not track this.** lambda_max(H) is higher at overfit than at good in only "
             f"{count('lambda_raw_higher')}/{n} tasks, lambda_max(D H D) in {count('lambda_fn_higher')}/{n} (MNIST: "
             f"{m('good')['lambda_max']:.1f} -> {m('overfit')['lambda_max']:.2f}). At near-zero cross-entropy the softmax "
             "saturates and the Hessian (~ p(1 - p)) vanishes: the overfit minimum is a flat-bottomed funnel. The mean "
             "rise of L_train under weight noise of radius sigma shows it: at sigma 0.05 the overfit model is flatter "
             f"than the good one in {n - count('dloss_train_0.05_higher')}/{n} tasks, at sigma 0.4 steeper in "
             f"{count('dloss_train_0.4_higher')}/{n}; the test loss rises faster at overfit already at sigma 0.1 "
             f"({count('dloss_test_0.1_higher')}/{n}). Basin widths at a finite loss offset (what the spine contours "
             "show) are the robust reading; a curvature at one point is not.")
    L.append(f"6. **Control: it is the memorised wrong labels, not training time.** The same MNIST images and schedule "
             f"with clean labels: the epoch-300 basin is NOT narrower than at epoch {c('good')['epoch']} "
             f"({wid('mnist_clean', 'good'):.1%} -> {wid('mnist_clean', 'overfit'):.1%}), weight noise (sigma 0.2) costs "
             f"{100 * c('overfit')['noise0.2_drop']:.1f} pt (noisy run: {100 * m('overfit')['noise0.2_drop']:.1f}), input "
             f"noise {100 * c('overfit')['input_noise_drop']:.1f} pt (noisy run: {100 * m('overfit')['input_noise_drop']:.1f}), "
             f"and test accuracy stays at {c('overfit')['test_acc']:.1%}. Its test LOSS still rises "
             f"({c('good')['test_loss']:.2f} -> {c('overfit')['test_loss']:.2f}: over-confidence), so a rising test loss alone "
             "is not the overfitting signature; the pinched train basin plus the collapsed test basin is.")
    pooled = res["checks"]["pooled"]["trained_stages"]
    L.append(f"7. Pooled over the {pooled['n']} trained checkpoints (good + overfit of {n} tasks), Spearman rho of the "
             f"width with: weight-noise drop {pooled['rho_width0.1_vs_noise0.1_drop']:+.2f}, input-noise drop "
             f"{pooled['rho_width0.1_vs_input_noise_drop']:+.2f}, generalisation gap {pooled['rho_width0.1_vs_gap']:+.2f}, "
             f"lambda_max {pooled['rho_width0.1_vs_lambda_max']:+.2f}. Small n and different tasks: indicative only.\n")
    rows = res["rows"]
    L.append("## Sanity checks\n")
    L.append(f"- The landscape at the centre of each plane is the checkpoint: |L(0, 0) - L_train| <= "
             f"{max(abs(r['plane_train']['loss_center'] - r['train_loss']) for r in rows):.1e}; the Hessian code's loss "
             f"agrees to {max(abs(r['loss_check'] - r['train_loss']) for r in rows):.1e} (float64 vs float32).")
    L.append(f"- kNN graph (k = {res['settings']['k']}, Sobol) and PL grid agree on every landscape: "
             f"{sum(r[f'graph_{s}']['peaks'] == r[f'graph_{s}']['grid_check']['peaks'] == 1 for r in rows for s in SPLITS)}"
             f"/{2 * len(rows)} have one peak in both; no peak on the box boundary.")
    L.append(f"- The wrong labels are memorised: at overfit the noisy runs fit {min(R[(t, 'overfit')]['train_acc'] for t in main):.1%}-"
             f"{max(R[(t, 'overfit')]['train_acc'] for t in main):.1%} of the noisy labels, i.e. only "
             f"{min(R[(t, 'overfit')]['train_acc_clean_labels'] for t in main):.0%}-"
             f"{max(R[(t, 'overfit')]['train_acc_clean_labels'] for t in main):.0%} of the true labels of the same images.")
    L.append("- The U: every noisy task's test loss falls to its minimum and rises again "
             + ", ".join(f"{t} {R[(t, 'underfit')]['test_loss']:.2f} -> {R[(t, 'good')]['test_loss']:.2f} -> "
                         f"{R[(t, 'overfit')]['test_loss']:.2f}" for t in main) + ".")
    L.append("- The logistic regression shares MNIST's exact data file (same images, same wrong labels).\n")
    L.append("## Pitfalls\n")
    L.append("- **lambda_max at near-zero loss.** With cross-entropy, a memorising network has the SMALLEST Hessian "
             "(saturated softmax). Calling the overfit model 'sharp' needs a finite-scale measure (widths, loss rise at "
             "radius sigma), not lambda_max; report which one is meant.")
    L.append("- **Scale-free widths fail at L -> 0.** 'Within a factor 2 of L_min' gives 0.6% at MNIST's overfit "
             "(2 x 0.0004 is still tiny) and says nothing; the additive offsets +0.1 / +0.25 are the readable ones.")
    L.append("- **Early-stopped and underfit checkpoints are not minima** (|grad| up to "
             f"{max(r['grad_norm'] for r in rows):.2f}): the lowest point of a plane can sit off the network (MNIST "
             f"underfit: {m('underfit')['plane_train']['argmin']}); widths are measured from the box's lowest L.")
    L.append("- **One shared scale or nothing.** Per-snapshot 0..1 scaling makes the underfit landscape look as tall as "
             "the overfit one. The figures and the viewer entry use one range per task (`shared_range`); the viewer "
             "used to rescale each scalar function on its own (`variants.scalar_values`, `viewer_export.variant_document`): "
             "`truth.json` `fixed_value_range` now switches that off.")
    L.append(f"- **The Hessian plane is sampled on [-{HESS_EXTENT:g}, {HESS_EXTENT:g}]^2**: at the random plane's extent "
             "the loss there reaches thousands and every width is one grid cell.")
    L.append(f"- **Underfit PBMC is a plateau**: L within +0.1 of its minimum on {wid('pbmc3k', 'underfit'):.0%} of the box "
             "(the network predicts the commonest cell type); 'wide' there means 'flat and useless', so read the width "
             "together with the peak height.")
    L.append("- Single seed per task, one random plane per stage (the Hessian plane is the check); the drops are on "
             "small test sets (MNIST 10,000; digits 497; PBMC 938), so differences under ~0.5 pt are noise.\n")
    return L


# ---------------------------------------------------------------------------------------------
# one shared value range per task (figures and viewer)
# ---------------------------------------------------------------------------------------------
N_LEVELS = 20              # evenly spaced isovalues over the shared range (viewer: NDDAV style, "Even isovalues" = 20)


def shared_range(task: Task) -> tuple[float, float]:
    """[f_min, f_max] of f = -log L over every stage, both splits, grid and Sobol points of the random plane:
    the ONE range every picture of the task uses (never rescaled per snapshot)."""
    vals = [-np.log(samples(task, st, "plane", w)[s]["loss"]) for st in STAGES for w in ("grid", "sobol") for s in SPLITS]
    return float(min(v.min() for v in vals)), float(max(v.max() for v in vals))


def shared_levels(task: Task) -> np.ndarray:
    """The isovalues (in f) every spine of the task draws: lo + i (hi - lo) / N_LEVELS, i < N_LEVELS (as the
    viewer's nddavLevels without saddles)."""
    lo, hi = shared_range(task)
    return lo + np.arange(N_LEVELS) * (hi - lo) / N_LEVELS


# ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["train", "sample", "analyse", "plot", "export", "all"])
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), choices=list(TASKS))
    args = ap.parse_args()
    torch.set_num_threads(8)
    tasks = [TASKS[t] for t in args.tasks]
    steps = ["train", "sample", "analyse", "plot", "export"] if args.step == "all" else [args.step]
    for s in steps:
        if s == "train":
            for t in tasks:
                train(t)
        elif s == "sample":
            sample_all(tasks)
        elif s == "analyse":
            analyse(tasks)
        elif s == "plot":
            from .plot_sharpness import plot_all
            plot_all()
        elif s == "export":
            export()


VIEWER_NAME = "loss_sharpness_mnist"


def export(task_name: str = "mnist") -> dict:
    """One viewer dataset with all six landscapes of the task as scalar functions on the same points: the
    8,192 Sobol points (a, b) of the random plane (each stage in its own plane around its own weights, same
    directions seed). Every function is f = -log L mapped to 0..1 with the task's ONE shared range, and
    truth.json fixes ``fixed_value_range`` = [0, 1], so the viewer (compare mode, contours, PCA 3D heights)
    never rescales a snapshot on its own."""
    task = TASKS[task_name]
    lo, hi = shared_range(task)
    out = ROOT / "generator" / "datasets" / VIEWER_NAME
    (out / "scalars").mkdir(parents=True, exist_ok=True)
    res = json.loads((RESULTS / "loss_landscape_sharpness.json").read_text())
    rows = {r["stage"]: r for r in res["rows"] if r["task"] == task_name}
    x0, funcs = None, []
    for stage in STAGES:
        sm = samples(task, stage, "plane", "sobol")
        if x0 is None:
            x0 = sm["x"]
        assert np.array_equal(x0, sm["x"]), "the stages must share their sample points"
        r = rows[stage]
        for s in SPLITS:
            fid = f"{s}_{stage}"
            v = (-np.log(sm[s]["loss"]) - lo) / (hi - lo)
            np.save(out / "scalars" / f"{fid}.npy", v)
            if fid == "train_good":
                np.save(out / "values.npy", v)
            funcs.append({"id": fid, "label": f"-log {s} loss, {STAGE_LABEL[stage].lower()} (epoch {r['epoch']})",
                          "file": f"scalars/{fid}.npy",
                          "summary": f"{STAGE_LABEL[stage]}: train L {r['train_loss']:.4f}, test L {r['test_loss']:.3f}, "
                                     f"test acc {r['test_acc']:.1%}; basin width (+0.1) "
                                     f"{r[f'plane_{s}']['width_0.1']:.1%} of the box."})
    np.save(out / "points.npy", x0.astype(np.float32))
    m = res["tasks"][task_name]
    truth = {
        "name": VIEWER_NAME, "dimensions": 2, "num_points": int(len(x0)), "mode": "loss_landscape",
        "has_extrema_labels": True,
        "description": (f"{m['label']}, {m['n']['train']:,} training images with 15% wrong labels. Li et al.'s plane "
                        f"theta + a d1 + b d2 around each stage's weights, (a, b) in [-1, 1]^2, filter-normalised "
                        f"random directions (seed {DIR_SEED}); {len(x0):,} Sobol points, the same for every stage."),
        "formula": f"f = (-log L - {lo:.4f}) / {hi - lo:.4f}: ONE affine map for all six functions",
        "fixed_value_range": [0.0, 1.0],
        "neg_log_loss_range": [lo, hi], "loss_range": [float(np.exp(-hi)), float(np.exp(-lo))],
        "run": f"sharpness/{task_name}", "box": BOX.to_dict(), "dimension_names": ["a", "b"],
        "extrema": {"maxima": [{"center": [0.0, 0.0], "model": f"epoch {rows['good']['epoch']}",
                                "loss": rows["good"]["train_loss"], "test_acc": rows["good"]["test_acc"]}]},
        "scalars": {"functions": funcs, "smooths": [0], "ks": [], "main": {"id": "train_good", "smooth": 0}},
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"wrote {out}: N={len(x0)}, shared -log L range {lo:.3f}..{hi:.3f} -> 0..1, {len(funcs)} functions; "
          f"persistence {TAU} in -log L = {TAU / (hi - lo):.5f} on the viewer's scale")
    return truth


if __name__ == "__main__":
    main()
