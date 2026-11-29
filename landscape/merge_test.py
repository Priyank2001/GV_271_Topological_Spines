"""
Do the extremum graph's saddle barriers predict whether two models can be merged (weights averaged)?

    python3 -m landscape.merge_test exp1                  # saddle vs straight-line barrier vs merged accuracy
    python3 -m landscape.merge_test scattered5d           # 20,000 uniform samples, k = 15, vs the 5-D reference
    python3 -m landscape.merge_test tend                  # 11 models (6 independent + 5 spawned), 10-D subspace
    python3 -m landscape.merge_test grids [--double]      # 3-D grid at half (25^3) and double (97^3) resolution
    python3 -m landscape.merge_test paths                 # loss along the graph's path for the 3 lowest barriers
    python3 -m landscape.merge_test report                # write the .md files from the saved .json

Everything reuses the landscape package: ``LandscapeRun`` (subspace through the models, box, cached loss
samples), ``LossEvaluator`` (L = CE on 2,000 fixed training images + weight decay), ``Trainer.evaluate`` (test
set), ``accuracy.minimax_barriers`` and the pipeline's graph builders and ``extremum_graph``.

Barriers are in units of the training objective L. For two models A, B, in the UNSIMPLIFIED extremum graph of
f = -log L (default loop filter):
  * saddle barrier   = L at the saddle of the graph's arc linking the basins of A and B directly (the highest one if
                       several) - max(L(A), L(B)); None if the graph has no such arc;
  * join barrier     = the same with the level at which the two basins join over all saddles (minimax, i.e. the
                       merge tree); never above the saddle barrier;
  * straight barrier = max of L at 50 evenly spaced points of the segment A..B - max(L(A), L(B)).
The basin holding a model is the region of the sample nearest to it (box scaled to the unit cube).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from torch.func import functional_call

from pipeline.backends import get_backend
from pipeline.extremum_graph import ExtremumGraph, extremum_graph
from pipeline.neighbor_graph import NeighborGraph, freudenthal_grid_graph, knn_graph

from . import ROOT, WORK
from .accuracy import minimax_barriers
from .models import build
from .run import EVAL_SEED, LandscapeRun, load_data
from .train import TrainConfig, Trainer

RESULTS = ROOT / "comparison" / "results"
JSON = RESULTS / "loss_landscape_merge_test.json"
JSON_10D = RESULTS / "loss_landscape_10d.json"
EXP1_RUNS = ["cnn_m4_e30", "cnn_m4_e30_spawn2", "cnn_m6_e30", "cnn_m6_e30_spawn2"]
GRID_N, LINE_STEPS = 49, 50
MIXED_RUN = "cnn_m11_mixed"


# ---------------------------------------------------------------------------------------------
# one extremum graph and where the models sit in it
# ---------------------------------------------------------------------------------------------
@dataclass
class View:
    name: str
    x: np.ndarray                 # (N, d) subspace coordinates
    loss: np.ndarray              # (N,)
    graph: NeighborGraph
    eg: ExtremumGraph             # unsimplified, f = -log L
    basins: np.ndarray            # (m,) peak id whose region holds the sample nearest each model
    minimax: np.ndarray           # (P, P) minimax join level, f units
    seconds: dict = field(default_factory=dict)

    @classmethod
    def build(cls, name: str, run: LandscapeRun, samples: dict, graph: NeighborGraph, graph_s: float) -> "View":
        f = -np.log(samples["loss"])
        t0 = time.time()
        eg = extremum_graph(f, graph)
        eg_s = time.time() - t0
        near = cKDTree(run.box.normalise(samples["x"])).query(run.box.normalise(run.anchors()["x"]))[1]
        return cls(name, samples["x"], samples["loss"], graph, eg, eg.region[near], minimax_barriers(eg),
                   {"neighbour_graph": round(graph_s, 2), "extremum_graph": round(eg_s, 2)})

    def join_loss(self, i: int, j: int) -> Optional[float]:
        """L at the saddle where the basins of models i and j join; None if both sit in one basin."""
        a, b = self.basins[i], self.basins[j]
        return None if a == b else float(np.exp(-self.minimax[a, b]))

    def direct_loss(self, i: int, j: int) -> Optional[float]:
        """L at the highest saddle that links the basins of models i and j directly; None if there is none."""
        rows = self.direct_rows(i, j)
        return float(self.loss[self.eg.saddles[rows[0]]]) if len(rows) else None

    def direct_rows(self, i: int, j: int) -> np.ndarray:
        """Saddle rows of the graph that link the basins of models i and j directly (highest first)."""
        a, b = sorted((int(self.basins[i]), int(self.basins[j])))
        sp = np.sort(self.eg.saddle_peaks, axis=1)
        return np.flatnonzero((sp[:, 0] == a) & (sp[:, 1] == b))

    def summary(self) -> dict:
        return {"name": self.name, "points": int(len(self.x)), "peaks": int(self.eg.num_peaks),
                "saddles": int(self.eg.num_saddles), "merge_saddles": int(self.eg.saddle_is_merge.sum()),
                "model_basins": self.basins.tolist(), "distinct_model_basins": int(len(set(self.basins.tolist()))),
                "seconds": self.seconds}


def grid_view(run: LandscapeRun, n: int) -> View:
    g, shape = run.grid(n, finer=GRID_N)
    t0 = time.time()
    graph = freudenthal_grid_graph(shape)
    return View.build(f"{run.name} grid {n}^{run.box.dim}", run, g, graph, time.time() - t0)


def knn_view(run: LandscapeRun, samples: dict, k: int, label: str) -> View:
    t0 = time.time()
    graph = knn_graph(samples["x"], k)
    return View.build(f"{run.name} {label} k={k}", run, samples, graph, time.time() - t0)


def exp1_view(run: LandscapeRun) -> View:
    """The view each Exp. 1 run is read from: the 49^3 Freudenthal grid in 3-D; in 5-D (no grid exists) the
    viewer dataset's samples (65,536 Sobol points, kNN k = 30)."""
    if run.box.dim == 3:
        return grid_view(run, GRID_N)
    return knn_view(run, run.scattered("sobol", 65536, 0), 30, "sobol 65,536")


# ---------------------------------------------------------------------------------------------
# merged models on the test set
# ---------------------------------------------------------------------------------------------
class TestSet:
    def __init__(self, run: LandscapeRun):
        train, test = load_data(run.meta)
        self.trainer = Trainer(TrainConfig(), train, test, run.device)    # only .evaluate is used
        self.arch = run.meta["arch"]

    def evaluate(self, state: Dict[str, torch.Tensor]) -> dict:
        model = build(self.arch)
        bn = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        assert not bn, "the network has batch norm: its statistics would have to be recomputed"
        model.load_state_dict(state)
        return self.trainer.evaluate(model.to(self.trainer.device), self.trainer.test)


def average(a: dict, b: dict) -> dict:
    return {k: 0.5 * (a[k] + b[k]) for k in a}


def group_of(run: LandscapeRun, i: int, j: int) -> str:
    """'spawned' if both models are children of one parent, else 'independent'."""
    origin = [m.get("origin", "spawned" if run.meta["spawn_epoch"] else "independent") for m in run.meta["models"]]
    return "spawned" if origin[i] == origin[j] == "spawned" else "independent"


def pair_rows(run: LandscapeRun, view: View, merge: bool = True) -> List[dict]:
    anchors = run.anchors()
    lin = run.linear_paths(steps=LINE_STEPS)
    states = run.states()
    test = TestSet(run) if merge else None
    alone = [test.evaluate(s) for s in states] if merge else None
    rows = []
    for p, (i, j) in enumerate(lin["pairs"]):
        i, j = int(i), int(j)
        top = max(anchors["loss"][i], anchors["loss"][j])
        seg = lin["loss"][p * LINE_STEPS:(p + 1) * LINE_STEPS]
        join, direct = view.join_loss(i, j), view.direct_loss(i, j)
        row = {"run": run.name, "pair": [i, j], "group": group_of(run, i, j),
               "loss_a": float(anchors["loss"][i]), "loss_b": float(anchors["loss"][j]),
               "saddle_loss": direct, "saddle_barrier": None if direct is None else direct - top,
               "join_loss": join, "join_barrier": None if join is None else join - top,
               "straight_max_loss": float(seg.max()), "straight_barrier": float(seg.max() - top)}
        if merge:
            m = test.evaluate(average(states[i], states[j]))
            row.update({"acc_a": alone[i]["acc"], "acc_b": alone[j]["acc"], "acc_merged": m["acc"],
                        "test_loss_a": alone[i]["loss"], "test_loss_b": alone[j]["loss"], "test_loss_merged": m["loss"]})
        rows.append(row)
    return rows


def correlations(rows: List[dict]) -> dict:
    out = {}
    for label, sub in [("all", rows), ("independent", [r for r in rows if r["group"] == "independent"]),
                       ("spawned", [r for r in rows if r["group"] == "spawned"])]:
        sub = [r for r in sub if r["saddle_barrier"] is not None and r["join_barrier"] is not None]
        acc = [r["acc_merged"] for r in sub]
        rec = {"n": len(sub)}
        for key in ("saddle", "join", "straight"):
            rho, p = spearmanr([r[f"{key}_barrier"] for r in sub], acc)
            rec[f"{key}_rho"], rec[f"{key}_p"] = float(rho), float(p)
        rho, p = spearmanr([r["saddle_barrier"] for r in sub], [r["straight_barrier"] for r in sub])
        rec["saddle_vs_straight_rho"], rec["saddle_vs_straight_p"] = float(rho), float(p)
        out[label] = rec
    return out


# ---------------------------------------------------------------------------------------------
# the loss along the graph's own path, at float64
# ---------------------------------------------------------------------------------------------
def loss_fp64(run: LandscapeRun, x: np.ndarray, batch: int = 64) -> np.ndarray:
    """The same objective as ``LossEvaluator`` (same subspace, same 2,000 images), in float64 throughout."""
    train, _ = load_data(run.meta)
    data = train.subset(run.n_eval, EVAL_SEED).to(run.device)
    xs, ys = data.x.double(), data.y
    model = build(run.meta["arch"]).double().to(run.device).eval()
    origin, basis = run.subspace.origin.double().to(run.device), run.subspace.basis.double().to(run.device)
    out = []
    with torch.no_grad():
        for p in torch.as_tensor(x, dtype=torch.float64, device=run.device):
            theta = origin + p @ basis
            params = run.subspace.layout.unflatten(theta)
            ce = sum(F.cross_entropy(functional_call(model, params, (xs[s:s + 500],)), ys[s:s + 500], reduction="sum")
                     for s in range(0, len(ys), 500)) / len(ys)
            out.append(float(ce + 0.5 * run.l2 * (theta ** 2).sum()))
    return np.array(out)


def ascent_arc(view: View, start: int, peak: int, rank: np.ndarray) -> List[int]:
    """The extremum graph's arc: from the saddle vertex into ``peak``'s region by its highest neighbour there,
    then steepest ascent (always to the highest neighbour) up to the peak."""
    g, region = view.graph, view.eg.region
    nb = g.neighbors(start)
    nb = nb[(region[nb] == peak) & (rank[nb] > rank[start])]
    path = [start, int(nb[np.argmax(rank[nb])])]
    while True:
        nb = g.neighbors(path[-1])
        u = int(nb[np.argmax(rank[nb])])
        if rank[u] <= rank[path[-1]]:
            break
        path.append(u)
    assert path[-1] == view.eg.peaks[peak], "steepest ascent did not reach the peak"
    return path


def resample(poly: np.ndarray, n: int) -> np.ndarray:
    """``n`` points evenly spaced by arc length along a polyline (both ends included)."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, c]) for c in range(poly.shape[1])], 1)


def path_check(run: LandscapeRun, view: View, i: int, j: int, n: int = 100) -> dict:
    """Loss at ``n`` points from the saddle to each of the two models along the graph's arcs, at float64."""
    a, b = int(view.basins[i]), int(view.basins[j])
    rows = view.direct_rows(i, j)
    assert len(rows), "no arc links the two basins directly"
    s = int(view.eg.saddles[rows[0]])
    rank = get_backend("numpy").total_order(-np.log(view.loss))
    anchors = run.anchors()["x"]
    halves, out = {}, {}
    for model, peak in ((i, a), (j, b)):
        arc = ascent_arc(view, s, peak, rank)
        poly = np.concatenate([view.x[arc], anchors[model][None]])         # saddle .. peak vertex .. model
        pts = resample(poly, n)
        halves[model] = {"arc_vertices": len(arc), "loss": loss_fp64(run, pts)}
    graph_saddle = float(view.loss[s])
    saddle64 = float(loss_fp64(run, view.x[s][None])[0])
    top = max(run.anchors()["loss"][i], run.anchors()["loss"][j])
    true_max = max(float(h["loss"].max()) for h in halves.values())
    return {"run": run.name, "view": view.name, "pair": [i, j], "saddle_vertex": s,
            "graph_saddle_loss": graph_saddle, "saddle_loss_fp64": saddle64,
            "graph_barrier": graph_saddle - top, "path_max_loss": true_max, "path_barrier": true_max - top,
            "per_model": {str(m): {"arc_vertices": h["arc_vertices"], "max_loss": float(h["loss"].max()),
                                   "argmax_fraction_from_saddle": float(np.argmax(h["loss"]) / (n - 1))}
                          for m, h in halves.items()}}


# ---------------------------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------------------------
def hardware() -> dict:
    cpu = platform.machine()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu": cpu, "cpus": os.cpu_count(),
            "torch": torch.__version__, "python": platform.python_version()}


def load_json(path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_json(path, key: str, value) -> None:
    d = load_json(path)
    d[key] = value
    d["hardware"] = hardware()
    path.write_text(json.dumps(d, indent=1, default=float))


def exp1() -> None:
    rows, views = [], {}
    for name in EXP1_RUNS:
        run = LandscapeRun.load(name)
        view = exp1_view(run)
        views[name] = view.summary()
        rows += pair_rows(run, view)
        print(f"{name}: {view.summary()}", flush=True)
    save_json(JSON, "exp1", {"views": views, "rows": rows, "spearman": correlations(rows)})


def timed_scattered(run: LandscapeRun, n: int, seed: int) -> tuple:
    cached = (run.path / "samples" / f"uniform{n}_s{seed}_eval{run.n_eval}.npz").exists()
    t0 = time.time()
    s = run.scattered("uniform", n, seed)
    return s, (None if cached else round(time.time() - t0, 1))


def compare_views(run: LandscapeRun, ref: View, new: View) -> dict:
    anchors = run.anchors()
    pairs = []
    for i, j in itertools.combinations(range(len(anchors["x"])), 2):
        top = max(anchors["loss"][i], anchors["loss"][j])
        rec = {"pair": [i, j]}
        for key, fn in (("", View.direct_loss), ("join_", View.join_loss)):
            jr, jn = fn(ref, i, j), fn(new, i, j)
            br = None if jr is None else jr - top
            bn = None if jn is None else jn - top
            rec.update({f"ref_{key}barrier": br, f"new_{key}barrier": bn,
                        f"{key}difference": None if br is None or bn is None else bn - br,
                        f"{key}relative": None if br is None or bn is None else (bn - br) / br})
        pairs.append(rec)
    out = {"pairs": pairs}
    for key in ("", "join_"):
        worst = max((abs(p[f"{key}relative"]) for p in pairs if p[f"{key}relative"] is not None), default=None)
        missing = sum(p[f"{key}relative"] is None for p in pairs)
        out.update({f"{key}max_abs_relative": worst, f"{key}pairs_without_barrier": missing,
                    f"{key}passes_10pct": bool(missing == 0 and worst is not None and worst <= 0.10)})
    return out


def scattered5d(n: int = 20000, k: int = 15, seed: int = 0) -> None:
    run = LandscapeRun.load("cnn_m6_e30")
    ref = exp1_view(run)
    s, sample_s = timed_scattered(run, n, seed)
    new = knn_view(run, s, k, f"uniform {n:,}")
    cmp = compare_views(run, ref, new)
    save_json(JSON, "scattered5d", {"ref": ref.summary(), "new": new.summary(), "sampling_s": sample_s, **cmp})
    print(json.dumps({"ref": ref.summary(), "new": new.summary(), "sampling_s": sample_s, **cmp}, indent=1, default=float))


def make_mixed_run(n_indep: int = 6, n_spawn: int = 5) -> None:
    """``data/loss_landscape/cnn_m11_mixed``: links to the trained models of cnn_m6_e30 (independent) and
    cnn_m6_e30_spawn2 (children of one parent trained 2 epochs); same recipe, nothing retrained."""
    out = WORK / MIXED_RUN
    out.mkdir(exist_ok=True)
    ind = json.loads((WORK / "cnn_m6_e30" / "models.json").read_text())
    spa = json.loads((WORK / "cnn_m6_e30_spawn2" / "models.json").read_text())
    models = []
    for src, meta, n, origin in (("cnn_m6_e30", ind, n_indep, "independent"),
                                 ("cnn_m6_e30_spawn2", spa, n_spawn, "spawned")):
        for m in meta["models"][:n]:
            link = out / f"{origin}_{m['file']}"
            if not link.exists():
                link.symlink_to(WORK / src / m["file"])
            models.append({**m, "file": link.name, "origin": origin, "source": f"{src}/{m['file']}"})
    meta = {**ind, "run": MIXED_RUN, "spawn_epoch": None, "models": models,
            "note": "6 independent runs + 5 children of one parent trained 2 epochs; symlinks, nothing retrained"}
    (out / "models.json").write_text(json.dumps(meta, indent=1))


def tend(n: int = 20000, k: int = 15, seed: int = 0, merge: bool = True) -> None:
    make_mixed_run()
    run = LandscapeRun.load(MIXED_RUN)
    s, sample_s = timed_scattered(run, n, seed)
    view = knn_view(run, s, k, f"uniform {n:,}")
    rows = pair_rows(run, view, merge=merge)
    anchors = run.anchors()
    links = []
    for r in range(view.eg.num_saddles):
        a, b = map(int, view.eg.saddle_peaks[r])
        ma = [i for i, x in enumerate(view.basins) if x == a]
        mb = [i for i, x in enumerate(view.basins) if x == b]
        links.append({"row": r, "peaks": [a, b], "models_a": ma, "models_b": mb,
                      "saddle_loss": float(view.loss[view.eg.saddles[r]]), "is_merge": bool(view.eg.saddle_is_merge[r]),
                      "barrier": (float(view.loss[view.eg.saddles[r]]) - max(anchors["loss"][ma + mb]))
                      if ma and mb else None})
    peak_has_model = [p in set(view.basins.tolist()) for p in range(view.eg.num_peaks)]
    res = {"run": MIXED_RUN, "dim": run.box.dim, "box": run.box.to_dict(), "models": run.meta["models"],
           "view": view.summary(), "sampling_s": sample_s, "peaks_with_a_model": int(sum(peak_has_model)),
           "peak_loss": np.exp(-view.eg.peak_values).tolist(), "peak_persistence": view.eg.peak_persistence.tolist(),
           "links": links, "rows": rows, "spearman": correlations(rows) if merge else None,
           "model_loss": anchors["loss"].tolist(),
           "nearest_sample_distance_unit": cKDTree(run.box.normalise(s["x"])).query(
               run.box.normalise(anchors["x"]))[0].tolist()}
    save_json(JSON_10D, "tend", res)
    print(json.dumps(res["view"], indent=1), sample_s)


def grids(double: bool) -> None:
    out = load_json(JSON).get("grids", {})
    for name in ["cnn_m4_e30", "cnn_m4_e30_spawn2"]:
        run = LandscapeRun.load(name)
        base = grid_view(run, GRID_N)
        res = out.get(name, {})
        for n in ([25] + ([97] if double else [])):
            v = grid_view(run, n)
            res[str(n)] = {"view": v.summary(), **compare_views(run, base, v)}
        res[str(GRID_N)] = {"view": base.summary()}
        out[name] = res
    save_json(JSON, "grids", out)


def paths() -> None:
    rows = load_json(JSON)["exp1"]["rows"]
    rows = sorted([r for r in rows if r["saddle_barrier"] is not None], key=lambda r: r["saddle_barrier"])[:3]
    out, views = [], {}
    for r in rows:
        if r["run"] not in views:
            run = LandscapeRun.load(r["run"])
            views[r["run"]] = (run, exp1_view(run))
        run, view = views[r["run"]]
        res = path_check(run, view, *r["pair"])
        assert np.isclose(res["graph_barrier"], r["saddle_barrier"]), "path saddle is not the Exp. 1 saddle"
        out.append(res)
        print(json.dumps(res, indent=1, default=float), flush=True)
    save_json(JSON, "paths", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["exp1", "scattered5d", "tend", "grids", "paths", "report"])
    ap.add_argument("--double", action="store_true", help="grids: also the 97^3 grid (912,673 evaluations)")
    ap.add_argument("--no-merge", action="store_true", help="tend: skip the merged-model test")
    args = ap.parse_args()
    if args.what == "exp1":
        exp1()
    elif args.what == "scattered5d":
        scattered5d()
    elif args.what == "tend":
        tend(merge=not args.no_merge)
    elif args.what == "grids":
        grids(args.double)
    elif args.what == "paths":
        paths()
    else:
        from .merge_report import write_reports
        write_reports()


if __name__ == "__main__":
    main()
