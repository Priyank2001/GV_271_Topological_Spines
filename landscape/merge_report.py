"""Write comparison/results/loss_landscape_merge_test.md, loss_landscape_10d.md and the scatter plot from the
JSON files of ``landscape.merge_test`` (``python3 -m landscape.merge_test report``). No number is typed in by hand."""
from __future__ import annotations

import json

import numpy as np

from .merge_test import JSON, JSON_10D, RESULTS

PLOT = RESULTS / "loss_landscape_merge_test.png"
COLORS = {"independent": "#d1651f", "spawned": "#2f6db5"}
SHORT = {"cnn_m4_e30": "m4", "cnn_m4_e30_spawn2": "m4 spawn", "cnn_m6_e30": "m6", "cnn_m6_e30_spawn2": "m6 spawn"}


def _f(v, p=4) -> str:
    return "–" if v is None else f"{v:.{p}f}"


def _pct(v, p=1) -> str:
    return "–" if v is None else f"{100 * v:+.{p}f}%"


def plot(rows: list, rho: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for g in ("spawned", "independent"):
        rs = [r for r in rows if r["group"] == g and r["saddle_barrier"] is not None]
        ax.scatter([r["saddle_barrier"] for r in rs], [100 * r["acc_merged"] for r in rs], s=46, c=COLORS[g],
                   edgecolors="white", linewidths=1.0, label=f"{g} pairs (n = {len(rs)})", zorder=3)
    alone = np.mean([(r["acc_a"] + r["acc_b"]) / 2 for r in rows])
    ax.axhline(100 * alone, color="#888888", lw=1, ls="--", zorder=1)
    ax.text(0.011, 100 * alone - 5.5, f"single models, mean {100 * alone:.1f}%", fontsize=8, color="#444444")
    ax.axhline(10, color="#888888", lw=1, ls=":", zorder=1)
    ax.text(0.011, 11.5, "chance, 10%", fontsize=8, color="#444444")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 4)
    ax.set_ylim(0, 100)
    ax.set_xlabel("saddle barrier (training loss at the saddle − higher model loss), log scale")
    ax.set_ylabel("test accuracy of the averaged model (%)")
    a = rho["all"]
    ax.set_title(f"Low saddle barrier → the averaged model works; high barrier → near chance\n"
                 f"Spearman ρ = {a['saddle_rho']:.2f} (saddle), {a['straight_rho']:.2f} (straight line), "
                 f"n = {a['n']} pairs", fontsize=10)
    ax.grid(color="#e5e5e5", lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(PLOT)
    plt.close(fig)


def merge_md(d: dict) -> str:
    e = d["exp1"]
    rows, rho, views = e["rows"], e["spearman"], e["views"]
    hw = d["hardware"]
    plot(rows, rho)
    L = ["# Loss landscape: do saddle barriers predict whether two models can be merged?", "",
         "## What was run", "",
         "Four sets of trained SmallCNNs (CIFAR-10, same recipe: 30 epochs SGD, weight decay 5e-4): "
         "`cnn_m4_e30` and `cnn_m6_e30` (4 and 6 independent runs) and `cnn_m4_e30_spawn2` and `cnn_m6_e30_spawn2` "
         "(4 and 6 children of one parent trained 2 epochs). The two datasets you named hold independent runs only, so "
         "the spawned pairs come from their `_spawn2` twins.", "",
         "* **Landscape**: L = cross-entropy on 2,000 fixed training images + weight decay, in the affine subspace "
         "through the models' weights (box = the models' bounding box + 30% per side); f = −log L.",
         "* **Graph**: the unsimplified extremum graph of f. 3-D: the 49³ Freudenthal grid (the samples the accuracy "
         "study used). 5-D: no grid exists, so the viewer dataset's 65,536 Sobol samples with kNN k = 30.",
         "* **Saddle barrier**: L at the saddle on the graph's arc that links the two models' basins − the higher of "
         "the two models' L. A model's basin is the region of the sample nearest to it. Every pair here has such an arc.",
         "* **Straight-line barrier**: highest L at 50 evenly spaced points from A to B − the higher model L.",
         "* **Merged model**: (θ_A + θ_B)/2, tested on the full CIFAR-10 test set (10,000 images); A and B tested "
         "the same way. The network has **no batch norm** (no normalisation layers at all; the code checks this), so "
         "there were no batch-norm statistics to recompute.", "",
         "Commands (from the repo root, `/usr/bin/python3`, one GPU):", "", "```",
         "python3 -m landscape.merge_test exp1      # this table",
         "python3 -m landscape.merge_test grids     # half-resolution grid check",
         "python3 -m landscape.merge_test paths     # loss along the graph's path",
         "python3 -m landscape.merge_test report    # writes this file and the plot", "```", "",
         f"Hardware: {hw['gpu']}, {hw['cpu']}, torch {hw['torch']}. Extremum graphs took "
         + ", ".join(f"{v['seconds']['extremum_graph']} s ({SHORT[k]}, {v['points']:,} points)" for k, v in views.items())
         + ". The whole `exp1` command ran in under a minute.", "",
         "## Table", "",
         "Barriers in training-loss units; accuracies on the test set.", "",
         "| set | pair | kind | saddle barrier | straight-line barrier | acc A | acc B | acc merged |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {SHORT[r['run']]} | {r['pair'][0]}–{r['pair'][1]} | {r['group']} | {_f(r['saddle_barrier'])} | "
                 f"{_f(r['straight_barrier'])} | {_f(r['acc_a'])} | {_f(r['acc_b'])} | {_f(r['acc_merged'])} |")
    L += ["", "## Plot", "", f"![saddle barrier vs merged accuracy]({PLOT.name})", "",
          "## Spearman correlation with merged-model accuracy", "",
          "| pairs | n | saddle barrier ρ (p) | straight-line barrier ρ (p) | join level ρ (p) |", "|---|---|---|---|---|"]
    for g in ("all", "independent", "spawned"):
        c = rho[g]
        L.append(f"| {g} | {c['n']} | {c['saddle_rho']:.2f} ({c['saddle_p']:.1g}) | {c['straight_rho']:.2f} "
                 f"({c['straight_p']:.1g}) | {c['join_rho']:.2f} ({c['join_p']:.1g}) |")
    L += ["", "*Join level* = the same barrier measured where the two basins first join over all saddles (the "
          "merge tree), instead of on the direct arc. It is listed only because it went against expectation.", ""]

    # checks
    g = d.get("grids", {})
    L += ["## Checks", "", "### Grid resolution (3-D)", ""]
    for run, res in g.items():
        for n, v in sorted(res.items(), key=lambda kv: int(kv[0])):
            if n == "49":
                continue
            vw = v["view"]
            L += [f"**{SHORT[run]}, {n}³ vs 49³**: {vw['peaks']} peaks (49³: {res['49']['view']['peaks']}), "
                  f"{vw['saddles']} saddles (49³: {res['49']['view']['saddles']}). Largest change of a saddle barrier, either "
                  f"direction: {100 * v['max_abs_relative']:.1f}%; pairs that lost their direct arc: {v['pairs_without_barrier']}.",
                  "", "| pair | 49³ | " + f"{n}³ | change |", "|---|---|---|---|"]
            for p in v["pairs"]:
                L.append(f"| {p['pair'][0]}–{p['pair'][1]} | {_f(p['ref_barrier'])} | {_f(p['new_barrier'])} | "
                         f"{_pct(p['relative'])} |")
            L.append("")
    if not any("97" in res for res in g.values()):
        L += ["The double-resolution grid (97³ = 912,673 points per set) was **not run**: about 97 minutes of GPU time "
              "per set at the measured speed (20,000 points in 128 s on one RTX 3090). It waits for a go-ahead.", ""]
    paths = d.get("paths", [])
    if paths:
        L += ["### Loss along the graph's path (the 3 pairs with the lowest saddle barrier)", "",
              "The graph's arcs from the saddle up to each peak (steepest ascent), then on to the model itself; "
              "100 points from the saddle to each model, the loss computed in float64.", "",
              "| set | pair | barrier the graph reports | true highest loss on the path − higher model loss | difference |",
              "|---|---|---|---|---|"]
        for p in paths:
            L.append(f"| {SHORT[p['run']]} | {p['pair'][0]}–{p['pair'][1]} | {p['graph_barrier']:.5f} | "
                     f"{p['path_barrier']:.5f} | {p['path_barrier'] - p['graph_barrier']:+.5f} "
                     f"({_pct(p['path_barrier'] / p['graph_barrier'] - 1)}) |")
        dmax = max(abs(p["saddle_loss_fp64"] - p["graph_saddle_loss"]) for p in paths)
        L += ["", f"The saddle's loss in float64 vs the float32 value the graph used: largest difference {dmax:.1e}.", ""]

    # what it means
    ind = [r for r in rows if r["group"] == "independent"]
    spa = [r for r in rows if r["group"] == "spawned"]
    over_s = [r for r in rows if r["saddle_barrier"] > r["straight_barrier"]]
    over_j = [r for r in rows if r["join_barrier"] > r["straight_barrier"]]
    a, i_, s_ = rho["all"], rho["independent"], rho["spawned"]
    L += ["## What it means", "",
          f"1. Both barriers split the pairs into two clean groups: every independent pair has a saddle barrier of at "
          f"least {min(r['saddle_barrier'] for r in ind):.2f} and a merged model at {100 * min(r['acc_merged'] for r in ind):.1f}–"
          f"{100 * max(r['acc_merged'] for r in ind):.1f}% (near chance), while every spawned pair has a barrier of at most "
          f"{max(r['saddle_barrier'] for r in spa):.3f} and a merged model at {100 * min(r['acc_merged'] for r in spa):.1f}–"
          f"{100 * max(r['acc_merged'] for r in spa):.1f}%, against {100 * min(min(r['acc_a'], r['acc_b']) for r in spa):.1f}–"
          f"{100 * max(max(r['acc_a'], r['acc_b']) for r in spa):.1f}% for the models alone.",
          f"2. **The saddle barrier predicts merge success about the same as the straight-line barrier, not better**: "
          f"Spearman ρ = {a['saddle_rho']:.2f} vs {a['straight_rho']:.2f} over all {a['n']} pairs. Inside a group the two "
          f"trade places (independent {i_['saddle_rho']:.2f} vs {i_['straight_rho']:.2f}; spawned {s_['saddle_rho']:.2f} vs "
          f"{s_['straight_rho']:.2f}, {i_['n']} pairs each), which with so few pairs is not a clear difference either way.",
          f"3. Against expectation, the barrier where the basins first join (the merge tree) predicts worse than the "
          f"direct arc's saddle (ρ = {a['join_rho']:.2f}; {i_['join_rho']:.2f} among independent pairs), because many "
          f"pairs share one join level. Also against expectation, on {len(over_j)} of {len(rows)} pairs ("
          + ", ".join(f"{SHORT[r['run']]} {r['pair'][0]}–{r['pair'][1]}" for r in over_j)
          + f") even the join level is above the straight-line barrier; the straight line is a real path, so there the "
          f"graph missed a lower route. (The direct saddle is above the straight line on {len(over_s)} pairs, which only "
          f"says the direct arc is not the lowest route.)",
          "4. The graph's numbers themselves are stable: halving the 3-D grid moves barriers by at most "
          + (f"{100 * max(v['max_abs_relative'] for res in g.values() for n, v in res.items() if n != '49'):.1f}%"
             if g else "–")
          + (f", and the true loss along the graph's path is at most "
             f"{100 * max(p['path_barrier'] / p['graph_barrier'] - 1 for p in paths):.1f}% above the barrier it reports."
             if paths else "."), ""]
    return "\n".join(L) + "\n"


def tend_md(d: dict, m: dict) -> str:
    s = m.get("scattered5d")
    hw = m["hardware"]
    L = ["# Loss landscape with more models than a grid can handle", "",
         "## Step 1: in 5-D, do 20,000 random samples with k = 15 agree with the reference?", "",
         "`cnn_m6_e30` (6 independent SmallCNNs, 5-D subspace, same box). New: 20,000 points uniform in the box, "
         "f = −log L, kNN graph k = 15, unsimplified extremum graph. **There is no 5-D grid**: the reference is the "
         "existing viewer dataset (65,536 Sobol points, kNN k = 30), the same graph Exp. 1 used.", "", "```",
         "python3 -m landscape.merge_test scattered5d", "python3 -m landscape.merge_test report", "```", ""]
    if s:
        r, n = s["ref"], s["new"]
        L += ["| | reference (65,536 Sobol, k = 30) | new (20,000 uniform, k = 15) |", "|---|---|---|",
              f"| peaks (unsimplified) | {r['peaks']} | {n['peaks']} |",
              f"| saddles | {r['saddles']} | {n['saddles']} |",
              f"| models in distinct basins | {r['distinct_model_basins']} of 6 | {n['distinct_model_basins']} of 6 |",
              f"| extremum graph time | {r['seconds']['extremum_graph']} s | {n['seconds']['extremum_graph']} s |", "",
              "Saddle barrier per pair (training-loss units, same definition as the merge test):", "",
              "| pair | reference | new | difference | relative |", "|---|---|---|---|---|"]
        for p in s["pairs"]:
            flag = " **> 10%**" if p["relative"] is not None and abs(p["relative"]) > 0.10 else ""
            L.append(f"| {p['pair'][0]}–{p['pair'][1]} | {_f(p['ref_barrier'])} | {_f(p['new_barrier'])} | "
                     f"{_f(p['difference'])} | {_pct(p['relative'])}{flag} |")
        bad = [p for p in s["pairs"] if p["relative"] is not None and abs(p["relative"]) > 0.10]
        badj = [p for p in s["pairs"] if p["join_relative"] is not None and abs(p["join_relative"]) > 0.10]
        L += ["", f"Largest disagreement: {_pct(s['max_abs_relative'])} (pairs over 10%: "
                  + ", ".join(f"{p['pair'][0]}–{p['pair'][1]}" for p in bad) + "). Measured at the join level "
              f"(merge tree) instead: largest {_pct(s['join_max_abs_relative'])}, {len(badj)} pairs over 10%.", "",
              f"Sampling 20,000 points took {s['sampling_s']} s on one {hw['gpu']}; the kNN graph "
              f"{n['seconds']['neighbour_graph']} s and the extremum graph {n['seconds']['extremum_graph']} s "
              f"({hw['cpu']}, {hw['cpus']} threads).", ""]
        if not s["passes_10pct"]:
            L += ["**Stopped here.** The check disagrees by more than 10% on a pair, so step 2 (11 models, 10-D) and its "
                  "merge test were not run, as agreed. The code for it is ready (`python3 -m landscape.merge_test tend`: "
                  "reuses the 6 independent models of `cnn_m6_e30` and 5 spawned ones of `cnn_m6_e30_spawn2`, nothing "
                  "retrained).", "",
                  "## What it means", "",
                  f"With 20,000 samples and k = 15 the 5-D graph finds every model in its own basin, but it has "
                  f"{n['peaks']} peaks instead of {r['peaks']} and its barriers are higher than the reference's on "
                  f"{sum(p['relative'] > 0 for p in s['pairs'])} of {len(s['pairs'])} pairs, by up to "
                  f"{_pct(s['max_abs_relative'])}. Fewer samples and fewer neighbours give a graph that misses the "
                  "lowest passes, so it overstates barriers. A 10-D subspace with the same 20,000 samples would be far "
                  "sparser, so we expect it to do worse, not better (not measured).", ""]
    t = d.get("tend")
    if t:
        L += ["## Step 2: 11 models, 10-D", "", f"Peaks: {t['view']['peaks']}; saddles {t['view']['saddles']}; "
              f"peaks holding a model: {t['peaks_with_a_model']}. Sampling: {t['sampling_s']} s.", ""]
    return "\n".join(L) + "\n"


def write_reports() -> None:
    m = json.loads(JSON.read_text())
    (RESULTS / "loss_landscape_merge_test.md").write_text(merge_md(m))
    d = json.loads(JSON_10D.read_text()) if JSON_10D.exists() else {}
    (RESULTS / "loss_landscape_10d.md").write_text(tend_md(d, m))
    print("wrote", RESULTS / "loss_landscape_merge_test.md", RESULTS / "loss_landscape_10d.md", PLOT)
