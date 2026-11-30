#!/usr/bin/env python3
"""Label the viewer's case-study spine screenshots (fig/cs_*.png + .json).

    python3 report/talk/annotate_case_spines.py

Each peak is named by the majority known label of its region at the viewer's initial threshold
(Ramachandran region; nearest trained model). Labels are read only to name peaks.
Writes fig/cs_*_lab.png.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "fig"
ROOT = Path(__file__).resolve().parents[2]
SCALE = 2.0
PRETTY = {"alpha-R": "αR (helix)", "PPII": "PPII", "beta": "β (extended)"}


def names(ds):
    doc = json.loads((ROOT / f"web/data/{ds}.json").read_text())
    truth = json.loads((ROOT / f"generator/datasets/{ds}/truth.json").read_text())
    cls = truth["point_classes"][0]; lab = np.array(cls["values"])
    th = doc["meta"]["initial_threshold"]
    pk = {p["id"]: p for p in doc["peaks"]}
    def owner(r):
        while pk[r]["persistence"] is not None and pk[r]["persistence"] < th:
            r = pk[r]["parent"]
        return r
    own = np.array([owner(r) for r in doc["region"]])
    out = {}
    for pid in set(own.tolist()):
        c = Counter(lab[own == pid].tolist()).most_common(1)[0]
        n = cls["names"][c[0]]
        share = c[1] / (own == pid).sum()
        out[pid] = (PRETTY.get(n, n), share, int((own == pid).sum()))
    return out


def label(ds, style, fs=18, title=None):
    stem = f"cs_{ds}_{style}"
    im = plt.imread(FIG / f"{stem}.png")[..., :3]
    pos = json.loads((FIG / f"{stem}.json").read_text())
    ink = np.where((im < 0.93).any(-1))
    pad = 120
    y0, x0 = max(0, ink[0].min() - pad), max(0, ink[1].min() - pad)
    y1, x1 = min(im.shape[0], ink[0].max() + pad), min(im.shape[1], ink[1].max() + pad)
    crop = im[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    fig = plt.figure(figsize=(w / 200, h / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(crop); ax.axis("off")
    nm = names(ds)
    for p in pos["peaks"]:
        if p["id"] not in nm:
            continue
        x, y = p["xy"][0] * SCALE - x0, p["xy"][1] * SCALE - y0
        n, share, cnt = nm[p["id"]]
        text = f"{n}\n{cnt} pts, {share:.0%}"
        if ds == "loss_mnist_random_m4":     # one real basin; the other peak is noise (persistence 0.0015)
            big = max(nm, key=lambda k: nm[k][2])
            text = "one basin: uniform guess\n(loss 2.305 ≈ ln 10)" if p["id"] == big else "noise peak"
        ax.annotate(text, (x, y), xytext=(0, -34), textcoords="offset points",
                    ha="center", va="top", fontsize=fs * 0.8, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#555", lw=0.8, alpha=0.92))
    if title:
        ax.text(20, 30, title, fontsize=fs, weight="bold", va="top")
    fig.savefig(FIG / f"{stem}_lab.png", dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print("wrote", f"{stem}_lab.png")


for ds in ["alanine_dipeptide", "loss_mnist_trained_m4", "loss_mnist_random_m4"]:
    for st in ["nddav", "fig1"]:
        label(ds, st)
