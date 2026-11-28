"""
What a dimension of a point cloud means, for the viewer's peak profile.

The peak profile ranks the dimensions that set a peak's region apart (effect size d). A raw
dimension such as the distance ``ALA:N-NME:N`` says little to a reader; its meaning ("tracks the
backbone angle psi: short when psi is helical, long when extended") turns the profile into an
explanation. The meanings are computed here, from the data, and stored per axis in the coords
file (``coords_document(meanings=...)``); the viewer only shows them.

A meaning is a dict of strings:

  * ``text``: what the dimension measures or follows;
  * ``low`` / ``high``: what its small / large values stand for (omitted when they mean nothing,
    e.g. a distance fixed by a covalent bond);
  * ``low_tag`` / ``high_tag``: a short name for the same, used in the peak's one-line summary;
  * ``source``: where the meaning comes from.

``backbone_meanings`` does this for peptide shapes described by heavy-atom distances: it fits
every distance to the backbone angles phi and psi of the same frames and names the ends of each
distance by the Ramachandran region its frames fall in.
"""
from __future__ import annotations

import collections

import numpy as np

FIXED_SD = 0.1        # angstrom: a distance that varies less than this is set by the covalent structure
TRACK_R2 = 0.7        # an angle (or both) explains at least this share of a distance's variance
MIXED = 0.6           # a second marker type with at least this share of the winner's score: "mixed"
END = 0.1             # the shortest / longest 10 % of frames define what a distance's ends mean


def _r2(y: np.ndarray, X: np.ndarray) -> float:
    """Share of the variance of y explained by a least-squares fit on the columns of X."""
    A = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - A @ b) ** 2).sum() / ss) if ss > 0 else 0.0


def _circ(X: np.ndarray) -> np.ndarray:
    """cos and sin of angles in degrees: a periodic angle as two linear features."""
    r = np.radians(X)
    return np.column_stack([np.cos(r), np.sin(r)])


def circular_mean(deg: np.ndarray) -> float:
    """Mean of angles in degrees, respecting the wrap at +-180 (in (-180, 180])."""
    r = np.radians(deg)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def ramachandran_region(phi: float, psi: float) -> str:
    """The region names of scripts/add_alanine_dipeptide.py (same thresholds)."""
    if phi < 0:
        if psi > 100 or psi < -150:
            return "beta" if phi < -110 else "PPII"
        if -120 < psi < 50:
            return "alpha-R"
        return "other"
    return "alpha-L" if -50 < psi < 100 else "other"


def psi_name(psi: float) -> str:
    """What a psi value means on its own (the psi ranges of ``ramachandran_region``)."""
    if psi > 100 or psi < -150:
        return "extended psi (PPII, beta)"
    if -120 < psi < 50:
        return "helical psi (alpha-R)"
    return "psi between the states"


def phi_name(phi: float) -> str:
    """What a phi value means on its own (the phi ranges of ``ramachandran_region``)."""
    if phi >= 0:
        return "positive phi (alpha-L)"
    return "extended phi (beta)" if phi < -110 else "phi of alpha-R / PPII"


def _compact(text: str) -> str:
    """A description shortened for a summary tag: no parentheses or underscores, "percentage of" -> "%"."""
    import re
    t = re.sub(r"\s*\([^)]*\)", "", text).replace("_", "").strip()   # UCI writes _immigrants_
    t = re.sub(r"^(percentage|percent) of (the )?", "% ", t, flags=re.I)
    return re.sub(r"\s+", " ", t)


def described_meanings(descriptions: dict[str, str], names: list[str], source: str,
                       scale: str = "") -> dict[str, dict]:
    """Meanings from a dataset's own description of each column (e.g. a UCI .names file).

    ``text`` is the description (plus ``scale``, a note on the units); ``low`` / ``high`` say the
    region sits well below / above the average of all points on it (the row already shows the
    description); the tags name both, shortened for the summary ("high % kids born to never
    married", ``_compact``). Columns without a description are left out.
    """
    out = {}
    for name in names:
        d = (descriptions.get(name) or "").strip()
        if not d:
            continue
        short = _compact(d)
        out[name] = {"text": d + (f" ({scale})" if scale else ""),
                     "low": "well below the average", "high": "well above the average",
                     "low_tag": f"low {short}", "high_tag": f"high {short}", "source": source}
    return out


# Marker genes of blood cell types. The core is the marker table of the Seurat PBMC 3k tutorial
# (IL7R, CCR7, CD14, LYZ, MS4A1, CD8A, FCGR3A, MS4A7, GNLY, NKG7, FCER1A, CST3, PPBP); the rest are
# standard lineage genes: the T-cell receptor complex (CD3D, CD3E), the B-cell receptor (CD79A,
# CD79B), cytotoxic granule proteins (GZMA, GZMB, GZMH, PRF1, CST7), calprotectin of classical
# monocytes (S100A8, S100A9), myeloid genes (LST1, AIF1), dendritic-cell genes (CLEC10A, CD1C) and
# platelet genes (PF4, GNG11). Genes shared by two lineages are named as shared: FCGR3A (CD16) is
# on non-classical monocytes and NK cells; the signalling adaptors TYROBP and FCER1G are in myeloid
# cells and NK cells.
PBMC_MARKERS = {
    "T cell": ["CD3D", "CD3E", "IL7R", "CCR7"],
    "CD8 T": ["CD8A", "CD8B"],
    "cytotoxic (NK, CD8 T)": ["NKG7", "GNLY", "GZMA", "GZMB", "GZMH", "PRF1", "CST7"],
    "B cell": ["MS4A1", "CD79A", "CD79B", "CD19"],
    "classical monocyte": ["CD14", "LYZ", "S100A8", "S100A9"],
    "CD16 (non-classical monocyte, NK)": ["FCGR3A"],
    "non-classical monocyte": ["MS4A7"],
    "myeloid": ["CST3", "LST1", "AIF1"],
    "myeloid and NK": ["TYROBP", "FCER1G"],
    "dendritic cell": ["FCER1A", "CLEC10A", "CD1C"],
    "platelet": ["PPBP", "PF4", "GNG11"],
}
PBMC_MARKER_SOURCE = ("PCA loadings; marker genes: Seurat PBMC 3k tutorial, plus standard lineage genes "
                      "(CD3D/E, CD79A/B, GZMA/B/H, PRF1, S100A8/9)")


def loading_meanings(loadings: np.ndarray, genes: list[str], names: list[str],
                     markers: dict[str, list[str]], source: str, top: int = 30,
                     show: int = 3, tags: bool = False) -> dict[str, dict]:
    """Meanings of principal components from their gene loadings.

    ``loadings``: (components, genes), row i the loadings of component ``names[i]`` (a cell's
    coordinate on it is high when the positive-loading genes are high). For each side of each
    component the ``top`` genes with the largest loadings are taken; the side is named after the
    marker type with the most marker genes among them (at least 2, or 1 within the first 10;
    ties go to the type whose marker loads most strongly). Otherwise it is named by its first
    ``show`` genes only, with no cell-type claim. Types are scored by the summed loadings of their
    marker genes on that side, so one strongly loading marker outweighs two weak ones. When both
    sides get the same type (a contrast inside one cell type), each tag adds its leading marker.
    When the runner-up type scores at least MIXED of the winner, the side is called mixed and
    names both (higher components often carry two programmes on one side).

    A cell high on a component expresses the + genes more *than the - genes*; it need not express
    them at all (B cells sit high on a "cytotoxic vs T cell" component because they lack the T-cell
    genes). So the ends read "leans to the + / - side", and ``high_tag`` / ``low_tag`` (which feed
    the peak's one-line summary) are written only with ``tags=True``.
    """
    loadings = np.asarray(loadings, dtype=np.float64)
    genes = [str(g) for g in genes]
    if loadings.shape != (len(names), len(genes)):
        raise ValueError(f"loadings of shape {loadings.shape} for {len(names)} names and {len(genes)} genes")
    type_of = {g: t for t, gs in markers.items() for g in gs}
    out = {}
    for i, name in enumerate(names):
        w = loadings[i]
        sides = {}
        for side, order in (("high", np.argsort(-w, kind="stable")), ("low", np.argsort(w, kind="stable"))):
            idx = order[:top]
            ranked = [genes[j] for j in idx]
            hits = collections.defaultdict(list)                    # type -> [(rank, gene, |loading|)]
            for r, j in enumerate(idx):
                if genes[j] in type_of:
                    hits[type_of[genes[j]]].append((r, genes[j], abs(w[j])))
            ok = {t: h for t, h in hits.items() if len(h) >= 2 or h[0][0] < 10}
            lead = ", ".join(ranked[:show])
            score = {t: sum(x[2] for x in h) for t, h in ok.items()}
            best = sorted(score, key=lambda t: -score[t])
            if len(best) >= 2 and score[best[1]] >= MIXED * score[best[0]]:
                t1, t2 = best[:2]                                   # two programmes on one side
                mk = lambda t: ", ".join(x[1] for x in ok[t][:2])
                sides[side] = {"text": f"{lead} \u2026: mixed, {t1} ({mk(t1)}) and {t2} ({mk(t2)}) genes",
                               "tag": f"mixed {t1} + {t2} genes", "type": None, "lead": lead}
            elif best:
                t = best[0]
                mk = ", ".join(x[1] for x in ok[t][:3])
                sides[side] = {"text": f"{lead} \u2026: {t} genes ({mk})", "tag": f"{t} genes",
                               "type": t, "marker": ok[t][0][1], "lead": lead}
            else:
                sides[side] = {"text": f"{lead} \u2026 (no known marker among the top {top})",
                               "tag": f"genes {lead}", "type": None, "lead": lead}
        if sides["high"]["type"] is not None and sides["high"]["type"] == sides["low"]["type"]:
            for s in sides.values():
                s["tag"] = f"{s['type']} genes ({s['marker']})"
        sides = {k: (v["text"], v["tag"], v["lead"]) for k, v in sides.items()}
        # a position on a component is a contrast: high means more of the + genes *relative to* the
        # - genes, which can also mean "fewer - genes". So the ends say "leans to", and there are no
        # summary tags (the peak summary should come from direct evidence, e.g. marker genes).
        out[name] = {"text": f"gene programme: + {sides['high'][2]} / \u2212 {sides['low'][2]}",
                     "high": f"leans to the + side, {sides['high'][0]}",
                     "low": f"leans to the \u2212 side, {sides['low'][0]}", "source": source}
        if tags:
            out[name].update(high_tag=sides["high"][1], low_tag=sides["low"][1])
    return out


def marker_feature_meanings(genes: list[str], markers: dict[str, list[str]], source: str,
                            unit: str = "log-normalised expression") -> dict[str, dict]:
    """Meanings of marker-gene features (per-cell expression stored next to the coordinates).

    High expression of a marker is direct evidence for its cell type, so ``high_tag`` names the
    type ("B cell markers") for the peak summary. Low expression is not evidence of anything in
    particular, so it has a reading but no tag. Genes that are no marker are left out.
    """
    type_of = {g: t for t, gs in markers.items() for g in gs}
    return {g: {"text": f"marker gene of {type_of[g]} ({unit})",
                "high": f"{g} expressed above most cells: {type_of[g]} marker",
                "low": f"{g} expressed below most cells", "high_tag": f"{type_of[g]} markers",
                "source": source}
            for g in genes if g in type_of}


def backbone_meanings(points: np.ndarray, names: list[str], phi: np.ndarray, psi: np.ndarray,
                      ends: dict[str, str] | None = None) -> dict[str, dict]:
    """Meaning of every distance column of ``points`` (frames x distances, angstrom).

    Each distance is fitted to phi, to psi and to both (as cos/sin pairs, since the angles wrap):

      * spread below FIXED_SD and no fit: "set by the covalent structure", no low/high;
      * one angle explains >= TRACK_R2: "tracks phi" or "tracks psi"; the ends are named by that
        angle alone (``phi_name`` / ``psi_name``) at the circular mean of the shortest / longest
        END of frames;
      * only both together explain >= TRACK_R2: "tracks phi and psi together"; the ends are named
        by the Ramachandran region of that mean (phi, psi);
      * otherwise: "follows phi and psi only in part", no low/high.

    ``ends``: optional extra note per column name (e.g. "end atoms of psi").
    """
    points = np.asarray(points, dtype=np.float64)
    phi, psi = np.asarray(phi, dtype=np.float64), np.asarray(psi, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != len(names):
        raise ValueError(f"{len(names)} names for points of shape {points.shape}")
    if not (len(phi) == len(psi) == points.shape[0]):
        raise ValueError("phi, psi and points must have one entry per frame")
    Fphi, Fpsi = _circ(phi), _circ(psi)
    source = f"fitted to the backbone angles phi, psi of the {points.shape[0]:,} frames"
    out = {}
    for j, name in enumerate(names):
        y = points[:, j]
        sd = float(y.std())
        a, b = _r2(y, Fphi), _r2(y, Fpsi)
        ab = _r2(y, np.column_stack([Fphi, Fpsi]))
        note = f"; {ends[name]}" if ends and name in ends else ""
        lo = y <= np.quantile(y, END)
        hi = y >= np.quantile(y, 1 - END)
        m = {"source": source}
        if sd < FIXED_SD and ab < 0.3:
            m["text"] = f"set by the covalent structure, nearly constant (spread {sd:.2f} Å){note}"
        elif max(a, b) >= TRACK_R2:
            which, name_of, ang = ("psi", psi_name, psi) if b >= a else ("phi", phi_name, phi)
            m["text"] = f"tracks {which} (R² {max(a, b):.2f}){note}"
            for side, mask in (("low", lo), ("high", hi)):
                v = circular_mean(ang[mask])
                tag = name_of(v)
                m[side] = f"{which} ≈ {v:.0f}°: {tag}"
                m[f"{side}_tag"] = tag
        elif ab >= TRACK_R2:
            m["text"] = f"tracks phi and psi together (R² {ab:.2f}){note}"
            for side, mask in (("low", lo), ("high", hi)):
                p, s = circular_mean(phi[mask]), circular_mean(psi[mask])
                tag = ramachandran_region(p, s)
                m[side] = f"phi ≈ {p:.0f}°, psi ≈ {s:.0f}°: {tag}"
                m[f"{side}_tag"] = tag
        else:
            m["text"] = f"follows phi and psi only in part (R² {ab:.2f}){note}"
        out[name] = m
    return out
