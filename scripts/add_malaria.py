#!/usr/bin/env python3
"""
add_malaria.py

Builds "malaria": 1,787 single cells of the mouse malaria parasite Plasmodium berghei from every
stage of its life cycle (blood, mosquito, liver), Smart-seq2 data of the Malaria Cell Atlas
(Howick et al., Science 365, eaaw2619, 2019; github.com/vhowick/MalariaCellAtlas). Run from the
repo root:

    python3 scripts/add_malaria.py [folder with SS2_counts.csv, SS2_pheno.csv]
    python3 web/build_data.py malaria

Without an argument it uses data/malaria/ and downloads there what is missing: the two Smart-seq2
tables (cells already quality-controlled by the authors) and UniProt's gene and protein names
for P. berghei ANKA (taxon 5823), since the counts only carry PBANKA_ gene IDs.

How the point cloud is made (the single-cell recipe of scripts/add_pbmc3k.py)
  * counts scaled to 10,000 per cell, log(1 + x); all 5,156 genes are kept (no filter needed);
  * the 2,000 most variable genes (normalised dispersion), standardised, clipped at 10;
  * points: the first 20 principal components (named by their strongest genes); the kNN graph
    (k = 15) is built there; what each component means (peak profile): its 30 strongest genes on
    each side, named by the life stage whose marker genes are among them; plus, as features (not
    coordinates), each cell's expression of the stage marker genes;
  * f: density, -log of the mean distance to the 15 nearest cells in the first 10 principal
    components, scaled to 0..1, not smoothed. Peaks: life stages; saddles: how two stages grade
    into each other; persistence: how distinct a stage is.
  * known labels (Clustering -> Known labels; never used to build f or the graph): the authors'
    life stage (ShortenedLifeStage3: what was collected, with the late blood culture and the
    48 h midgut sample split by the authors' clustering), the sample as collected
    (ShortenedLifeStage), host, and sort date (a lab batch).

This rebuilds the dataset of the earlier malaria report (temp/malaria_report_final.pdf) from the
public data: at the report's threshold 0.19 it gives the same 9 peaks with the same persistences
(0.60, 0.60, 0.40, 0.39, 0.38, 0.32, 0.27, 0.24) and adjusted Rand index 0.66 with the life stages.
The result table goes to comparison/results/malaria_stages.md.
"""
from __future__ import annotations

import collections
import csv
import json
import re
import sys
import urllib.request
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
if not (ROOT / "web" / "build_data.py").exists():
    sys.exit("run this from the repo root (the folder that has web/build_data.py)")
sys.path.insert(0, str(ROOT))
from pipeline.neighbor_graph import knn_graph  # noqa: E402
from pipeline.extremum_graph import extremum_graph  # noqa: E402
from pipeline.dimension_meaning import loading_meanings, marker_feature_meanings  # noqa: E402

ATLAS = "https://raw.githubusercontent.com/vhowick/MalariaCellAtlas/master/Expression_Matrices/Smartseq2/"
UNIPROT = ("https://rest.uniprot.org/uniprotkb/stream?query=organism_id:5823"
           "&fields=accession,gene_primary,gene_oln,gene_orf,protein_name&format=tsv")
SRC = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else ROOT / "data" / "malaria"
N_HVG, N_PC, DENSITY_PC, K, TAU = 2000, 20, 10, 15, 0.19

# Stage marker genes (P. berghei IDs, names as in UniProt). Used only to name principal components
# and as per-cell features for the peak profile, never to build f or the graph.
MALARIA_MARKERS = {
    "sporozoite": {"PBANKA_0403200": "CSP", "PBANKA_1349800": "TRAP", "PBANKA_0501200": "UIS4",
                   "PBANKA_1400800": "UIS3", "PBANKA_1006300": "SPECT1", "PBANKA_1002100": "P36"},
    "liver stage": {"PBANKA_1024600": "LISP1", "PBANKA_1003000": "LISP2", "PBANKA_0316200": "LSA3",
                    "PBANKA_0101100": "PALM"},
    "merozoite (invasion)": {"PBANKA_0831000": "MSP1", "PBANKA_0915000": "AMA1", "PBANKA_1102200": "MSP8",
                             "PBANKA_0830200": "RhopH2", "PBANKA_1107100": "SUB1"},
    "blood stage (protein export)": {"PBANKA_0931200": "HSP101", "PBANKA_1334300": "EXP2",
                                     "PBANKA_0926700": "EXP1", "PBANKA_0919100": "PV1",
                                     "PBANKA_0201600": "ETRAMP"},
    "female gametocyte": {"PBANKA_0515000": "P25", "PBANKA_0514900": "P28", "PBANKA_1359700": "P47",
                          "PBANKA_1463000": "G377", "PBANKA_0714000": "DMC1"},
    "male gametocyte": {"PBANKA_1212600": "HAP2", "PBANKA_0805900": "kinesin-8B", "PBANKA_0600600": "NEK3",
                        "PBANKA_1449000": "MiGS", "PBANKA_1206900": "beta-tubulin"},
    "ookinete": {"PBANKA_0800500": "chitinase", "PBANKA_1228900": "WARP", "PBANKA_1037800": "SOAP",
                 "PBANKA_0412900": "CTRP", "PBANKA_1106900": "PIMMS2"},
    "oocyst": {"PBANKA_1218100": "Cap380", "PBANKA_0905200": "Cap93", "PBANKA_1006600": "oocyst capsule"},
}
MARKER_SOURCE = ("PCA loadings; stage marker genes: standard P. berghei stage genes (CSP, LISP1/2, MSP1, "
                 "P25/P28, HAP2, chitinase, Cap380, ...), names from UniProt")

# Life stages (ShortenedLifeStage3) in life-cycle order, with readable names
STAGES = {"sgSpz": "Sporozoite (salivary gland)", "bbSpz": "Sporozoite (injected)", "EEF": "Liver stage",
          "Merozoite": "Merozoite", "Ring": "Ring", "Trophozoite": "Trophozoite", "Schizont": "Schizont",
          "Male": "Male gametocyte", "Female": "Female gametocyte", "Ookinete": "Ookinete", "Oocyst": "Oocyst"}
COLLECTED = {"sgSpz": "salivary-gland sporozoites", "bbSpz": "injected sporozoites", "EEF": "liver stage",
             "Merozoite": "merozoites", "Ring": "ring culture", "Shz": "late blood culture",
             "ook": "ookinetes (18-24 h)", "ookoo": "midgut (48 h)", "oocyst": "oocysts (day 4)"}
# Steps of the life cycle: a saddle between peaks of these stages is a "life-cycle link"
CYCLE = [("sgSpz", "bbSpz"), ("bbSpz", "EEF"), ("sgSpz", "EEF"), ("EEF", "Merozoite"), ("Merozoite", "Ring"),
         ("Ring", "Trophozoite"), ("Trophozoite", "Schizont"), ("Schizont", "Merozoite"),
         ("Ring", "Male"), ("Ring", "Female"), ("Trophozoite", "Male"), ("Trophozoite", "Female"),
         ("Male", "Ookinete"), ("Female", "Ookinete"), ("Ookinete", "Oocyst"), ("Oocyst", "sgSpz")]


# ---- 1. data (download what is missing) ---------------------------------------------------------
def fetch(url: str, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as r:
            path.write_bytes(r.read())


for name in ("SS2_counts.csv", "SS2_pheno.csv"):
    fetch(ATLAS + name, SRC / name)
fetch(UNIPROT, SRC / "uniprot_pberghei.tsv")

ph = list(csv.reader(open(SRC / "SS2_pheno.csv", encoding="latin-1")))
head, pheno = ph[0], ph[1:]
col = lambda c: np.array([r[head.index(c)] for r in pheno])  # noqa: E731
with open(SRC / "SS2_counts.csv") as fh:
    rd = csv.reader(fh)
    cells = next(rd)[1:]
    ids, counts = [], []
    for r in rd:
        ids.append(r[0])
        counts.append(np.array(r[1:], dtype=np.float64))
counts = np.stack(counts, axis=1)                                       # cells x genes
ids = np.array(ids)
if list(col("sample_id")) != cells:
    sys.exit("SS2_pheno.csv and SS2_counts.csv list different cells")
stage, collected = col("ShortenedLifeStage3"), col("ShortenedLifeStage")
host, sortdate = col("host"), col("Sortdate")
print(f"{counts.shape[0]} cells, {counts.shape[1]} genes")

# readable gene names: UniProt's gene name, else its protein name, else the PBANKA ID
protein = {}
for r in csv.DictReader(open(SRC / "uniprot_pberghei.tsv"), delimiter="\t"):
    for g in re.findall(r"PBANKA_\d+", r["Gene Names (ORF)"] + " " + r["Gene Names (ordered locus)"]):
        name = r["Gene Names (primary)"].split()[0] if r["Gene Names (primary)"] else ""
        if not name:
            name = re.split(r" \(|, putative| \[", r["Protein names"])[0].strip()
            if re.search(r"unknown function|^Uncharacterized|^Conserved|^Putative uncharacterized", name, re.I):
                name = ""
        if len(name) > 36:                                          # cut at a word: "Membrane associated…"
            name = name[:36].rsplit(" ", 1)[0] + "…"
        if name:
            protein[g] = name
marker_name = {g: n for ms in MALARIA_MARKERS.values() for g, n in ms.items()}
labels = [marker_name.get(g) or protein.get(g) or g for g in ids]
dup = collections.Counter(labels)
genes = np.array([f"{lab} ({g[7:]})" if dup[lab] > 1 and lab != g else lab for lab, g in zip(labels, ids)])
print(f"{sum(g in protein or g in marker_name for g in ids)} of {len(ids)} genes named from UniProt")
markers = {t: [marker_name[g] for g in ms if g in set(ids)] for t, ms in MALARIA_MARKERS.items()}

X = np.log1p(counts * (1e4 / counts.sum(1, keepdims=True)))

# ---- 2. variable genes, principal components -------------------------------------------------
mu, var = X.mean(0), X.var(0)
log_disp = np.log(np.maximum(np.where(mu > 0, var / np.maximum(mu, 1e-12), 0), 1e-12))
lm = np.log1p(mu)
bins = np.digitize(lm, np.linspace(lm.min(), lm.max(), 20))
norm_disp = np.zeros_like(log_disp)
for b in np.unique(bins):
    m = bins == b
    sd = log_disp[m].std()
    norm_disp[m] = (log_disp[m] - log_disp[m].mean()) / (sd if sd > 0 else 1)
hvg = np.argsort(-norm_disp, kind="stable")[:N_HVG]
Zs = np.clip((X[:, hvg] - mu[hvg]) / np.sqrt(var[hvg]), -10, 10)
U, S, Vt = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
PC = U * S
P = PC[:, :N_PC].astype(np.float32)
pc_names = [f"PC{i + 1} ({genes[hvg][np.argmax(Vt[i])]}+ / {genes[hvg][np.argmin(Vt[i])]}-)"
            for i in range(N_PC)]
pc_meanings = loading_meanings(Vt[:N_PC], genes[hvg], pc_names, markers, MARKER_SOURCE)
gene_index = {str(g): j for j, g in enumerate(genes)}
marker_genes = [g for gs in markers.values() for g in gs if g in gene_index]
features = X[:, [gene_index[g] for g in marker_genes]].astype(np.float32)
feature_meanings = marker_feature_meanings(marker_genes, markers, MARKER_SOURCE)
print(f"{len(marker_genes)} marker genes as features")

# ---- 3. f: density ------------------------------------------------------------------------------
Q = PC[:, :DENSITY_PC]
sq = (Q ** 2).sum(1)
d = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * Q @ Q.T, 0))
np.fill_diagonal(d, np.inf)
f = -np.log(np.sort(d, axis=1)[:, :K].mean(1))
f = (f - f.min()) / (f.max() - f.min())


# ---- 4. dataset folder -----------------------------------------------------------------------------
def classes(name: str, values: np.ndarray, order: list[str], show: dict[str, str] | None = None) -> dict:
    order = [v for v in order if v in set(values)]
    return {"name": name, "names": [(show or {}).get(v, v) for v in order],
            "values": [order.index(v) for v in values]}


dates = sorted(set(sortdate), key=lambda s: list(sortdate).index(s))
out = ROOT / "generator" / "datasets" / "malaria"
out.mkdir(parents=True, exist_ok=True)
np.save(out / "points.npy", P)
np.save(out / "values.npy", f.astype(np.float64))
np.save(out / "features.npy", features)
truth = {
    "name": "malaria", "dimensions": N_PC, "num_points": int(P.shape[0]),
    "description": ("Malaria Cell Atlas: 1,787 P. berghei cells (Smart-seq2) from every life stage; points: the first 20 "
                    "principal components of the 2,000 most variable genes; f: density (-log mean distance to the 15 "
                    "nearest cells in the first 10 components), scaled to 0..1."),
    "source": "github.com/vhowick/MalariaCellAtlas (Howick et al., Science 2019), Expression_Matrices/Smartseq2",
    "dimension_names": pc_names, "dimension_meanings": {**pc_meanings, **feature_meanings},
    "feature_names": marker_genes, "sample_ids": cells,
    "extrema": {"maxima": []},
    "point_classes": [
        classes("Life stage (authors)", stage, list(STAGES), STAGES),
        classes("Collected as", collected, list(COLLECTED), COLLECTED),
        classes("Host", host, ["mouse", "mosquito"]),
        classes("Sort date (batch)", sortdate, dates),
    ],
}
(out / "truth.json").write_text(json.dumps(truth))
print(f"wrote {out}: {P.shape[0]} cells, {N_PC} dimensions")


# ---- 5. what the spine says, with a stability check -------------------------------------------------
def ari(a, b) -> float:
    """Adjusted Rand index of two labelings."""
    n = len(a)
    pairs = sum(comb(v, 2) for v in collections.Counter(zip(a, b)).values())
    sa = sum(comb(v, 2) for v in collections.Counter(a).values())
    sb = sum(comb(v, 2) for v in collections.Counter(b).values())
    expected = sa * sb / comb(n, 2)
    return (pairs - expected) / ((sa + sb) / 2 - expected)


def name_of(mask) -> tuple[str, float, list[str]]:
    c = collections.Counter(stage[mask])
    (t, k), *rest = c.most_common()
    names = [t] + [s for s, n in rest if n >= 0.1 * mask.sum()]     # further stages with at least 10 %
    return " + ".join(STAGES[s] for s in names), k / mask.sum(), names


def regions(k: int, tau: float) -> list[set]:
    eg = extremum_graph(f, knn_graph(P, k)).simplify(tau)
    return [set(np.flatnonzero(eg.region == p)) for p in range(eg.num_peaks)]


spine = extremum_graph(f, knn_graph(P, K)).simplify(TAU)
grid = [(k, tau) for k in (10, 15, 20, 30) for tau in (0.12, 0.19, 0.25)]
others = [regions(k, tau) for k, tau in grid]
rows = []
for p in np.argsort(-spine.region_size):
    m = spine.region == p
    t, purity, _ = name_of(m)
    mem = set(np.flatnonzero(m))
    found = np.mean([max(len(mem & r) / len(mem | r) for r in regs) >= 0.5 for regs in others])
    diff = X[m].mean(0) - X[~m].mean(0)
    up = ", ".join(genes[np.argsort(-diff)[:5]])
    pers = spine.peak_persistence[p]
    rows.append((t, int(m.sum()), purity, "highest" if not np.isfinite(pers) else f"{pers:.2f}", up, found))

steps = {frozenset(s) for s in CYCLE}
links, n_cycle = [], 0
for s in np.argsort(-spine.saddle_values):
    a, b = spine.saddle_peaks[s]
    (na, _, sa), (nb, _, sb) = name_of(spine.region == a), name_of(spine.region == b)
    step = any(frozenset((x, y)) in steps for x in sa for y in sb)
    n_cycle += step
    kind = "merge" if spine.saddle_is_merge[s] else "loop"
    links.append(f"* {na} -- {nb}: saddle at {spine.saddle_values[s]:.2f} ({kind})"
                 f"{'' if step else '  (not a life-cycle step)'}")
peak_stages = [name_of(spine.region == p)[2] for p in range(spine.num_peaks)]
all_pairs = [(i, j) for i in range(spine.num_peaks) for j in range(i + 1, spine.num_peaks)]
chance = np.mean([any(frozenset((x, y)) in steps for x in peak_stages[i] for y in peak_stages[j])
                  for i, j in all_pairs])

L = ["# malaria: what the spine shows", "",
     f"{P.shape[0]} P. berghei cells (Malaria Cell Atlas, Smart-seq2); kNN graph (k = {K}) on {N_PC} principal "
     f"components; f = density; persistence threshold {TAU}. Life stages are the authors' labels "
     "(ShortenedLifeStage3; not used to build anything).", "",
     f"{spine.num_peaks} peaks, {spine.num_saddles} saddles. Adjusted Rand index of the peak regions with the life "
     f"stages: {ari(list(spine.region), list(stage)):.2f}; with the samples as collected: "
     f"{ari(list(spine.region), list(collected)):.2f}.", "",
     "| Peak = mostly | Cells | Largest stage | Persistence | Top genes (higher than the rest) | Found in 12 settings |",
     "|---|---|---|---|---|---|"]
for t, n, pur, pers, up, found in rows:
    L.append(f"| {t} | {n} | {pur:.0%} | {pers} | {up} | {found:.0%} |")
L += ["", f"Saddles (highest first: the stages that grade into each other most easily). {n_cycle} of "
      f"{spine.num_saddles} join stages that follow each other in the life cycle (a random pair of peaks: "
      f"{chance:.0%}).", ""] + links
L += ["", "Life-cycle steps counted: " + ", ".join(f"{a}-{b}" for a, b in CYCLE) + ".",
      "", f"Stability: settings k in (10, 15, 20, 30) x threshold in (0.12, 0.19, 0.25); a peak is found when some "
      "peak there shares at least half of its cells (Jaccard >= 0.5)."]
res = ROOT / "comparison" / "results"
res.mkdir(parents=True, exist_ok=True)
(res / "malaria_stages.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nwrote {res / 'malaria_stages.md'}\nnext:  python3 web/build_data.py malaria")
