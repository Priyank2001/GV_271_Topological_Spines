"""
Write a loss landscape as a pipeline dataset (generator/datasets/<name>/).

    python3 -m landscape.make_dataset --run cnn_m4_e30 --sampler sobol --n 16384
    python3 web/build_data.py <name>          # after adding the entry to web/build_data.py

Points: subspace coordinates x (d = models - 1). f = -log L(x), scaled to 0..1, so the minima of
the training objective L are the maxima of f (a monotone change: the same critical points and
basins as L, persistence measured in log-loss). Ground truth (``extrema.maxima``): the trained
models' coordinates, with their loss. ``scalars`` adds test-free extras for the viewer: the
accuracy on the evaluation images. Raw ``loss.npy`` / ``ce.npy`` / ``acc.npy`` are saved too.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import ROOT
from .run import LandscapeRun


def f_from_loss(loss: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """-log loss scaled with the given range of -log loss to 0..1."""
    return (-np.log(loss) - lo) / (hi - lo)


def write(run: LandscapeRun, samples: dict, name: str, description: str, k: int = 15) -> dict:
    """A sample set of ``run``'s own subspace; ground-truth minima = the run's models."""
    anchors = run.anchors()
    maxima = [{"center": a.tolist(), "model": m["file"], "loss": float(l), "test_acc": m["test"]["acc"]}
              for a, l, m in zip(anchors["x"], anchors["loss"], run.meta["models"])]
    return write_dataset(name, samples, run.box, description, run.name, run.n_eval, run.l2, k=k, maxima=maxima,
                         markers=anchors["x"], marker_names=[f"model {i}" for i in range(len(maxima))])


def write_dataset(name: str, samples: dict, box, description: str, run_name: str, n_eval: int, l2: float,
                  k: int = 15, maxima: list | None = None, markers: np.ndarray | None = None,
                  marker_names: list | None = None, dimension_names: list | None = None,
                  classes_title: str = "Nearest trained model") -> dict:
    """Any landscape sample set (``samples``: x, loss, ce, acc). ``maxima``: known minima of the loss (truth);
    ``markers`` (+ ``marker_names``): points whose nearest one labels each sample (Known labels; >= 2 needed)."""
    out = ROOT / "generator" / "datasets" / name
    (out / "scalars").mkdir(parents=True, exist_ok=True)
    x, loss = samples["x"].astype(np.float32), samples["loss"]
    g = -np.log(loss)
    lo, hi = float(g.min()), float(g.max())
    np.save(out / "points.npy", x)
    np.save(out / "values.npy", f_from_loss(loss, lo, hi))
    for key in ("loss", "ce", "acc"):
        np.save(out / f"{key}.npy", samples[key])
    np.save(out / "scalars" / "acc.npy", samples["acc"])
    np.save(out / "scalars" / "neg_log_loss.npy", g)
    d = x.shape[1]
    maxima = maxima or []
    truth = {
        "name": name, "dimensions": d, "num_points": int(len(x)), "mode": "loss_landscape",
        "has_extrema_labels": bool(maxima),
        "description": description,
        "formula": "f = -log L(x), scaled to 0..1; L = CE on the evaluation images + (wd/2)||theta||^2",
        "neg_log_loss_range": [lo, hi], "loss_range": [float(loss.min()), float(loss.max())],
        "run": run_name, "box": box.to_dict(), "n_eval": n_eval, "weight_decay": l2,
        "dimension_names": dimension_names or [f"u{i + 1}" for i in range(d)],
        "extrema": {"maxima": maxima},
        "scalars": {
            "functions": [
                {"id": "neg_log_loss", "label": "-log training loss", "file": "scalars/neg_log_loss.npy",
                 "summary": "The main function, unscaled."},
                {"id": "acc", "label": "accuracy on the evaluation images", "file": "scalars/acc.npy",
                 "summary": f"Fraction of the {n_eval} evaluation images classified right."},
            ],
            "smooths": [0], "ks": [8, 30] if k == 15 else [15, 50],      # compare-mode k around the entry's k
            "main": {"id": "neg_log_loss", "smooth": 0},
        },
    }
    if markers is not None and len(markers) >= 2:
        # known labels for the viewer: the marker (e.g. trained model) each sample is closest to (box scaled to the
        # unit cube). Purely geometric, no topology, so it can be compared with the peak regions.
        unit, unit_m = box.normalise(x), box.normalise(np.asarray(markers))
        nearest = np.argmin(((unit[:, None, :] - unit_m[None]) ** 2).sum(-1), axis=1)
        truth["point_classes"] = [{"name": classes_title, "names": list(marker_names),
                                   "values": nearest.astype(int).tolist()}]
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"wrote {out}: N={len(x)}, d={d}, loss {loss.min():.3f}..{loss.max():.3f}")
    return truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="cnn_m4_e30")
    ap.add_argument("--sampler", default="sobol", choices=["sobol", "uniform"])
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--k", type=int, default=None, help="kNN k the viewer entry uses (default 15 for d = 3, 30 above)")
    args = ap.parse_args()
    run = LandscapeRun.load(args.run)
    s = run.scattered(args.sampler, args.n, args.seed)
    name = args.name or f"loss_{args.run}"
    desc = (f"Training loss of {len(run.meta['models'])} CIFAR-10 CNNs ({args.run}) in the {run.box.dim}-D affine "
            f"subspace through their weights; {args.n:,} {args.sampler} samples (seed {args.seed}); "
            f"loss on {run.n_eval} fixed training images + weight decay.")
    write(run, s, name, desc, k=args.k or (15 if run.box.dim <= 3 else 30))


if __name__ == "__main__":
    main()
