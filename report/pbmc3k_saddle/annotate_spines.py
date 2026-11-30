#!/usr/bin/env python3
"""Label the viewer's spine screenshots (fig/spine_*.png + .json from screenshots.mjs).

    python3 report/pbmc3k_saddle/annotate_spines.py

Each JSON holds the screen position (CSS px, relative to the #spine panel) of every visible peak
and saddle, from SpineView.nodeScreenPosition. The screenshots are taken at device scale 2.
Peaks are named by the cell type of their region at threshold 0.04; writes fig/spine_*_lab.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "fig"
ROOT = Path(__file__).resolve().parents[2]
doc = json.loads((ROOT / "web/data/pbmc3k_types.json").read_text())
pk = {p["id"]: p for p in doc["peaks"]}

def owner(r, th=0.04):
    while pk[r]["persistence"] is not None and pk[r]["persistence"] < th:
        r = pk[r]["parent"]
    return r

NAME = {0: "T cells", 12: "CD14 mono", 11: "B", 32: "DC", 30: "NK", 15: "FCGR3A mono"}
SCALE = 2.0
SAD_SHOW = {33, 55, 57, 66, 69}            # merge saddles worth naming


def label(stem, saddles=True, small_peaks=False, title=None, highlight=None, fs=13, out=None, show=SAD_SHOW):
    im = plt.imread(FIG / f"{stem}.png")[..., :3]
    pos = json.loads((FIG / f"{stem}.json").read_text())
    ink = np.where((im < 0.93).any(-1))
    y0, y1, x0, x1 = ink[0].min(), ink[0].max(), ink[1].min(), ink[1].max()
    pad = 110
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(im.shape[0], y1 + pad), min(im.shape[1], x1 + pad)
    crop = im[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    fig = plt.figure(figsize=(w / 200, h / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(crop); ax.axis("off")
    to = lambda xy: (xy[0] * SCALE - x0, xy[1] * SCALE - y0)
    for p in pos["peaks"]:
        x, y = to(p["xy"]); pid = p["id"]
        if pid in NAME:
            ax.annotate(NAME[pid], (x, y), xytext=(0, -28), textcoords="offset points", ha="center",
                        fontsize=fs, weight="bold", color="#111",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#555", lw=0.8, alpha=0.92))
        elif small_peaks:
            ax.annotate(f"({NAME[owner(pid)]})", (x, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8, color="#333")
    if saddles:
        for s in pos["saddles"]:
            if s["id"] not in show and s["id"] != highlight:
                continue
            x, y = to(s["xy"])
            hl = s["id"] == highlight
            ax.annotate(f"saddle {s['id']}", (x, y), xytext=(12, 10), textcoords="offset points",
                        fontsize=fs if hl else fs * 0.78, color="#b06a00", weight="bold" if hl else "normal",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#e08a00" if hl else "none", alpha=0.85),
                        arrowprops=dict(arrowstyle="-", color="#b06a00", lw=0.8))
    if title:
        ax.text(20, 40, title, fontsize=fs * 1.15, weight="bold", va="top", color="#222")
    out = out or f"{stem}_lab"
    fig.savefig(FIG / f"{out}.png", dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print("wrote", out, crop.shape[:2])


label("spine_nddav", fs=19)
label("spine_fig1", fs=19, show={33})
label("spine_nddav_saddle33", saddles=True, highlight=33, fs=19)
label("spine_nddav_t002", saddles=False, title="threshold 0.02: 14 peaks", fs=19)
label("spine_nddav_t006", saddles=False, title="threshold 0.06: 5 peaks", fs=16)
label("spine_nddav", saddles=False, title="threshold 0.04: 6 peaks", fs=19, out="spine_nddav_t004_lab")
