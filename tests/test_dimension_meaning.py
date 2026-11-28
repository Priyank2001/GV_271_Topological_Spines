"""Tests for pipeline/dimension_meaning.py. Run from the repo root: python3 -m pytest tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.dimension_meaning import (backbone_meanings, circular_mean, phi_name, psi_name,
                                        ramachandran_region)


def frames(n=4000, seed=0):
    """Frames from three states (alpha-R, PPII, beta) and distances with known dependence."""
    rng = np.random.default_rng(seed)
    centre = np.array([[-70, -20], [-70, 150], [-145, 150]], float)
    s = rng.integers(0, 3, n)
    phi = centre[s, 0] + rng.normal(0, 10, n)
    psi = (centre[s, 1] + rng.normal(0, 10, n) + 180) % 360 - 180
    r = np.radians
    d_psi = 3.3 - 0.45 * np.cos(r(psi)) + rng.normal(0, 0.02, n)       # short at psi 0, long at 180
    d_phi = 3.3 - 0.45 * np.cos(r(phi)) + rng.normal(0, 0.02, n)       # same for phi
    bond = 1.53 + rng.normal(0, 0.02, n)                                # a covalent bond
    noise = rng.normal(3.0, 0.5, n)                                     # unrelated to either angle
    return np.column_stack([d_psi, d_phi, bond, noise]), phi, psi


def test_each_distance_gets_the_angle_it_follows_and_what_its_ends_mean():
    P, phi, psi = frames()
    m = backbone_meanings(P, ["dpsi", "dphi", "bond", "noise"], phi, psi, ends={"dpsi": "end atoms of psi"})
    assert m["dpsi"]["text"].startswith("tracks psi") and "end atoms of psi" in m["dpsi"]["text"]
    assert m["dpsi"]["low_tag"] == "helical psi (alpha-R)"
    assert m["dpsi"]["high_tag"] == "extended psi (PPII, beta)"
    assert m["dphi"]["text"].startswith("tracks phi")
    assert m["dphi"]["low_tag"] == "phi of alpha-R / PPII" and m["dphi"]["high_tag"] == "extended phi (beta)"
    assert m["bond"]["text"].startswith("set by the covalent structure") and "low" not in m["bond"]
    assert m["noise"]["text"].startswith("follows phi and psi only in part") and "high" not in m["noise"]
    assert all(set(v) <= {"text", "low", "high", "low_tag", "high_tag", "source"} for v in m.values())


def test_angle_helpers_respect_the_wrap_and_the_region_thresholds():
    assert abs(abs(circular_mean(np.array([170.0, -170.0]))) - 180) < 1e-9
    assert ramachandran_region(-70, -20) == "alpha-R"
    assert ramachandran_region(-70, 150) == "PPII" and ramachandran_region(-145, 150) == "beta"
    assert ramachandran_region(60, 30) == "alpha-L"
    assert psi_name(-170) == "extended psi (PPII, beta)" and psi_name(80) == "psi between the states"
    assert phi_name(-150) == "extended phi (beta)" and phi_name(40) == "positive phi (alpha-L)"


def test_described_meanings_use_the_dataset_descriptions():
    from pipeline.dimension_meaning import described_meanings
    d = {"PctHousNoPhone": "percent of occupied housing units without phone (in 1990, this was rare!)",
         "pctUrban": "percentage of people living in areas classified as urban"}
    m = described_meanings(d, ["pctUrban", "PctHousNoPhone", "other"], source="UCI", scale="0-1")
    assert set(m) == {"pctUrban", "PctHousNoPhone"}                        # no description: left out
    assert m["pctUrban"]["text"] == "percentage of people living in areas classified as urban (0-1)"
    assert m["pctUrban"]["low"] == "well below the average"
    assert m["pctUrban"]["low_tag"] == "low % people living in areas classified as urban"
    assert m["PctHousNoPhone"]["high_tag"] == "high % occupied housing units without phone"
    assert m["PctHousNoPhone"]["source"] == "UCI"


def test_loading_meanings_name_each_side_by_its_marker_genes():
    from pipeline.dimension_meaning import loading_meanings
    genes = ["CD79A", "MS4A1", "G1", "G2", "NKG7", "GZMB", "G3", "G4", "LYZ", "G5"]
    markers = {"B cell": ["CD79A", "MS4A1"], "cytotoxic": ["NKG7", "GZMB"], "monocyte": ["LYZ", "CD14"]}
    L = np.array([
        [-0.9, -0.8, 0.0, 0.0, 0.7, 0.6, 0.1, 0.0, 0.0, 0.0],     # + cytotoxic / - B cell
        # + no marker / - LYZ loads strongly (one hit), two B-cell genes barely load: LYZ's type wins
        [-0.01, -0.01, 0.9, 0.8, -0.01, -0.01, 0.3, -0.5, -0.4, 0.2],
    ])
    m = loading_meanings(L, genes, ["PC1", "PC2"], markers, source="test", top=4, show=2, tags=True)
    assert m["PC1"]["high_tag"] == "cytotoxic genes" and m["PC1"]["low_tag"] == "B cell genes"
    assert m["PC1"]["high"].startswith("leans to the + side, NKG7, GZMB") and "(NKG7, GZMB)" in m["PC1"]["high"]
    assert m["PC1"]["text"] == "gene programme: + NKG7, GZMB / − CD79A, MS4A1"
    assert m["PC2"]["high_tag"] == "genes G1, G2" and "no known marker" in m["PC2"]["high"]
    assert m["PC2"]["low_tag"] == "monocyte genes"


def test_loading_meanings_tell_apart_two_sides_of_the_same_type():
    from pipeline.dimension_meaning import loading_meanings
    genes = ["GZMH", "GZMB", "GZMK", "PRF1", "G1"]
    L = np.array([[0.9, 0.5, -0.8, -0.4, 0.0]])                        # a contrast inside one type
    m = loading_meanings(L, genes, ["PC1"], {"cytotoxic": ["GZMH", "GZMB", "GZMK", "PRF1"]}, source="t", top=2, tags=True)
    assert m["PC1"]["high_tag"] == "cytotoxic genes (GZMH)" and m["PC1"]["low_tag"] == "cytotoxic genes (GZMK)"


def test_loading_meanings_call_a_side_with_two_comparable_programmes_mixed():
    from pipeline.dimension_meaning import loading_meanings
    genes = ["CCR7", "FCER1G", "AIF1", "G1"]
    L = np.array([[0.9, 0.5, 0.45, -0.3]])                             # T 0.9 vs myeloid 0.95
    m = loading_meanings(L, genes, ["PC1"], {"T cell": ["CCR7"], "myeloid": ["FCER1G", "AIF1"]}, source="t", top=3, tags=True)
    assert m["PC1"]["high_tag"] == "mixed myeloid + T cell genes"
    assert "mixed, myeloid (FCER1G, AIF1) and T cell (CCR7) genes" in m["PC1"]["high"]


def test_pc_meanings_have_no_summary_tags_by_default_and_markers_tag_only_their_high_end():
    from pipeline.dimension_meaning import loading_meanings, marker_feature_meanings
    m = loading_meanings(np.array([[0.9, -0.9]]), ["CD79A", "NKG7"], ["PC1"],
                         {"B": ["CD79A"], "NK": ["NKG7"]}, source="t", top=1)
    assert "high_tag" not in m["PC1"] and "low_tag" not in m["PC1"]
    assert m["PC1"]["low"].startswith("leans to the \u2212 side, NKG7")
    f = marker_feature_meanings(["CD79A", "XYZ"], {"B cell": ["CD79A"]}, source="t")
    assert set(f) == {"CD79A"}
    assert f["CD79A"]["high_tag"] == "B cell markers" and "low_tag" not in f["CD79A"]
    assert f["CD79A"]["text"] == "marker gene of B cell (log-normalised expression)"
