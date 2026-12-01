#!/usr/bin/env python3
"""Case study 2 figure (talk): the malaria spine as bands (a) and as a height view (b), peaks labelled.

    node report/talk/screenshots_malaria.mjs report/talk/fig     # viewer screenshots + peak positions
    python3 report/talk/make_malaria_case_figure.py

Each peak is named by the stages of the cells in its region at the viewer's threshold (0.19), using the
authors' life-stage labels (labels are read only to name peaks, never to build anything), in the talk's
plain words: Merozoite/Ring -> young blood forms, Schizont with Trophozoites -> growing blood forms,
Schizont alone -> copy makers, Ookinete -> gut crossers, Oocyst -> gut-wall cysts, ...
Prints each peak's name, cells, stage mix, height and persistence (for the slide text) and writes
fig/cs_malaria_case.png at the aspect of the slide's picture frame (1.914 : 1).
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
SCALE = 2.0                                   # screenshots are at device scale 2
W, H = 13.0, 13.0 / 1.9145                    # inches; the slide frame is 5458968 x 2851495 EMU

doc = json.loads((ROOT / "web/data/malaria.json").read_text())
truth = json.loads((ROOT / "generator/datasets/malaria/truth.json").read_text())
cls = truth["point_classes"][0]
stage = np.array([cls["names"][v] for v in cls["values"]])
th = doc["meta"]["initial_threshold"]
pk = {p["id"]: p for p in doc["peaks"]}


def owner(r):
    while pk[r]["persistence"] is not None and pk[r]["persistence"] < th:
        r = pk[r]["parent"]
    return r


own = np.array([owner(r) for r in doc["region"]])


def plain(mix: Counter, n: int) -> str:
    top = mix.most_common(1)[0][0]
    share = lambda s: mix.get(s, 0) / n                                      # noqa: E731
    if top in ("Merozoite", "Ring"):
        return "Young blood forms"
    if top == "Schizont":
        return "Growing blood forms" if share("Trophozoite") >= 0.1 else "Copy makers"
    if top == "Trophozoite":
        return "Growing blood forms"
    if top.startswith("Sporozoite"):
        return "Sporozoites"
    return {"Liver stage": "Liver forms", "Female gametocyte": "Female sex cells",
            "Male gametocyte": "Male sex cells", "Ookinete": "Gut crossers", "Oocyst": "Gut-wall cysts"}[top]


names = {}
for pid in sorted(set(own.tolist()), key=lambda p: -(own == p).sum()):
    m = own == pid
    mix = Counter(stage[m].tolist())
    names[pid] = plain(mix, int(m.sum()))
    pers = pk[pid]["persistence"]
    print(f"{names[pid]:20s} {int(m.sum()):4d} cells  f={pk[pid]['value']:.2f}  "
          f"pers={'top' if pers is None else f'{pers:.2f}'}  "
          + ", ".join(f"{s} {c / m.sum():.0%}" for s, c in mix.most_common(3)))


def panel(fig, stem, box, title, nudge):
    im = plt.imread(FIG / f"{stem}.png")[..., :3]
    pos = json.loads((FIG / f"{stem}.json").read_text())
    ink = np.where((im < 0.97).any(-1))
    pad = 40
    y0, x0 = max(0, ink[0].min() - pad), max(0, ink[1].min() - pad)
    y1, x1 = min(im.shape[0], ink[0].max() + pad), min(im.shape[1], ink[1].max() + pad)
    crop = im[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    bx, by, bw, bh = box                                                    # figure fraction
    s = min(bw * W / w, bh * H / h)                                         # inches per pixel
    aw, ah = w * s / W, h * s / H
    ax = fig.add_axes([bx + (bw - aw) / 2, by + (bh - ah) / 2, aw, ah])
    ax.imshow(crop); ax.axis("off")
    fig.text(bx + 0.01, 0.975, title, fontsize=15, va="top", color="#222")
    for p in pos["peaks"]:
        if p["id"] not in names:
            continue
        n = names[p["id"]]
        dx, dy = nudge.get(n, (0, 16))
        x, y = p["xy"][0] * SCALE - x0, p["xy"][1] * SCALE - y0
        ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", ha="center",
                    va="bottom" if dy >= 0 else "top",
                    fontsize=12.5, color="#111",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))


fig = plt.figure(figsize=(W, H), dpi=200)
# label offsets in points (default: centred above the peak)
panel(fig, "cs_malaria_bands", (0.015, 0.0, 0.47, 0.9), "a. Spine: bands (contours of f)",
      {"Young blood forms": (0, 30), "Growing blood forms": (35, 22), "Female sex cells": (-25, 20),
       "Male sex cells": (0, 16)})
panel(fig, "cs_malaria_height", (0.52, 0.0, 0.465, 0.9), "b. Height view: f as height",
      {"Young blood forms": (0, -28), "Sporozoites": (25, 8), "Growing blood forms": (0, 8),
       "Liver forms": (-38, 6), "Copy makers": (0, 8), "Gut crossers": (0, 8), "Gut-wall cysts": (-10, 10),
       "Female sex cells": (-30, 8), "Male sex cells": (0, 8)})
out = FIG / "cs_malaria_case.png"
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", out)
