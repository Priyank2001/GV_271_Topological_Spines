# Dataset scripts (case studies)

Each script builds one dataset in `generator/datasets/` (ignored by git); then
`python3 web/build_data.py <name>` writes the viewer files. Run from the repo root.

| Viewer entry | Build | Input data |
|---|---|---|
| `bc_tcga` | `python3 scripts/add_bc_tcga.py [folder]` | BC-TCGA (Mendeley Data, `BC-TCGA-Tumor.txt`, `BC-TCGA-Normal.txt`), default `~/Downloads/v3cc2p38hb-1/BC-TCGA/BC-TCGA` |
| `nki` | `python3 scripts/add_nki.py` | Bioconductor `breastCancerNKI` (nki.rda) |
| `bc_dsga` | `python3 scripts/add_bc_dsga.py [folder]` | BC-TCGA |
| `bc_tumours` | `python3 scripts/make_bc_tumours.py [folder]` | BC-TCGA, plus `comparison/bc_data/` (PAM50, ER, survival; Hallmark gene sets) |
| `pbmc3k_types` | `python3 scripts/add_pbmc3k.py` | `data/pbmc3k_types/pbmc3k_counts.npz` (10x PBMC 3k counts + reference clusters) |
| `alanine_dipeptide` | `python3 scripts/add_alanine_dipeptide.py` | `data/alanine_dipeptide/alanine_dipeptide_md.npz`, made by `scripts/alanine_dipeptide_md.py` (OpenMM) |
| `communities_crime` | `python3 scripts/add_communities_crime.py [communities.data or .zip]` | UCI Communities and Crime (id 183); downloads to `data/communities_crime/` if absent. 100 census attributes (22 mostly-missing police attributes dropped), f = `ViolentCrimesPerPop`; labels: Census region, state |
| `malaria` | `python3 scripts/add_malaria.py [folder]` | Malaria Cell Atlas Smart-seq2 (`SS2_counts.csv`, `SS2_pheno.csv`, github.com/vhowick/MalariaCellAtlas; Howick et al. 2019) and UniProt gene names for P. berghei; downloads to `data/malaria/` if absent. 1,787 cells, 20 PCs of 2,000 variable genes, f = density; labels: life stage, sample as collected, host, sort date. Result: `comparison/results/malaria_stages.md` |

The `add_*` scripts were written to patch an older tree; on this branch their code changes are already
in place, so they only build the dataset (and print "already has ..."). Results:
`comparison/results/scalar_case_study.md`, `pbmc3k_types.md`, `alanine_dipeptide.md`, `mapper_vs_spine.md`
(Mapper: `python3 scripts/mapper_compare.py`, needs `kmapper`).

Studies (does the graph tell the known science?): `comparison/results/alanine_dipeptide_study.md`, numbers by
`python3 -m comparison.alanine_dipeptide_study` (saddle heights and persistence tested against the transitions
in the trajectory); `comparison/results/pbmc3k_study.md`, numbers by `python3 -m comparison.pbmc3k_study`
(marker genes, the blood family tree, and what each link is made of, tested by removing low-RNA, doublet-like
and platelet cells).
