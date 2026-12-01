#!/usr/bin/env python3
"""Label the viewer's communities_crime spine screenshots (fig/cc_spine_*.png + .json) with the
city at each peak and the two analysed saddles. Writes fig/cc_spine_*_lab.png."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).parent / "fig"; ROOT = Path(__file__).resolve().parents[2]
doc = json.loads((ROOT / "web/data/communities_crime.json").read_text())
ids = json.loads((ROOT / "generator/datasets/communities_crime/truth.json").read_text())["sample_ids"]
NAME = {p["id"]: ids[p["vertex"]].split(",")[0].replace("city", "").replace("town", "") for p in doc["peaks"]}
NAME[0] = "main body\n(Little Rock, 1,526)"
for style in ["nddav", "fig1"]:
    im = plt.imread(FIG / f"cc_spine_{style}.png")[..., :3]
    pos = json.loads((FIG / f"cc_spine_{style}.json").read_text())
    ink = np.where((im < 0.93).any(-1)); pad = 120
    y0, x0 = max(0, ink[0].min() - pad), max(0, ink[1].min() - pad)
    y1, x1 = min(im.shape[0], ink[0].max() + pad), min(im.shape[1], ink[1].max() + pad)
    crop = im[y0:y1, x0:x1]; h, w = crop.shape[:2]
    fig = plt.figure(figsize=(w / 200, h / 200), dpi=200); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(crop); ax.axis("off")
    to = lambda xy: (xy[0] * 2 - x0, xy[1] * 2 - y0)
    for p in pos["peaks"]:
        ax.annotate(NAME[p["id"]], to(p["xy"]), xytext=(0, -16), textcoords="offset points", ha="center", va="top",
                    fontsize=11 if p["id"] == 0 else 9, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#666", lw=0.6, alpha=0.9))
    for s in pos["saddles"]:
        if s["id"] in (24, 60):
            ax.annotate(f"saddle {s['id']}", to(s["xy"]), xytext=(14, 12) if s["id"] == 24 else (-95, 40), textcoords="offset points", fontsize=11,
                        color="#b06a00", weight="bold", arrowprops=dict(arrowstyle="-", color="#b06a00"),
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#e08a00", alpha=0.9))
    fig.savefig(FIG / f"cc_spine_{style}_lab.png", dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig); print("wrote", f"cc_spine_{style}_lab.png")
