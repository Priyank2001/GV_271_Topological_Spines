# Does the extremum graph tell the biology of blood cells?

A study of `pbmc3k_types` in the style of the malaria life-cycle study. Blood cells are not a cycle and
have no clock, so the question changes: **what is each link of the graph made of?** Some links should be
real biology: cells caught between two types, or types that share a job. Others could be artefacts of
droplet sequencing. Unlike the malaria study, which could only suspect a "quality artefact", this one
**tests** it: it removes each kind of suspect cell and watches which links survive.

All numbers come from `python3 -m comparison.pbmc3k_study` (tables in `pbmc3k_study_numbers.md`,
everything in `pbmc3k_study.json`, about 50 s). I've marked which parts match established biology, which are
only partly supported, and which rest on literature I have not checked line by line (🟡).

## 1. The dataset

**10x Genomics PBMC 3k**: white blood cells (peripheral blood mononuclear cells: lymphocytes and monocytes,
without the granulocytes) from one healthy donor. It is the standard single-cell example dataset.
- **What was measured:** for each of about 2,700 cells, how active each of about 33,000 genes is.
  **2,638 cells** remain after the usual quality filters.
- **What we did with it** (the viewer's entry, `scripts/add_pbmc3k.py`): the standard single-cell recipe.
  We kept the 2,000 most variable genes, reduced them to 20 principal components and built a
  nearest-neighbour graph (k = 15). The height of a cell is how crowded its neighbourhood is (density). The
  extremum graph finds the peaks and the passes between them.
- **Reference cell types:** clusters of this same data, named by marker genes (CD4 T 1,143, CD14 monocyte
  466, B 340, CD8 T 309, FCGR3A monocyte 177, NK 153, dendritic 38, megakaryocyte/platelet 12).

**Never used to build the graph:** the reference types, the textbook marker genes, the lineage tree and the
doublet scores. All of them are used only to read the graph afterwards.

## 2. The known biology (textbook)

**The family tree of blood cells.** Blood stem cells split early into two branches:
- **lymphoid:** T cells, B cells, NK cells;
- **myeloid:** monocytes, dendritic cells (DC), and megakaryocytes, whose fragments are the platelets.

**Marker genes** (the Seurat PBMC 3k tutorial, plus standard lineage genes):

| Type | Markers | What the type does |
|---|---|---|
| T | CD3D, CD3E (CD8A for CD8 T) | recognise infected cells; CD8 T kill them |
| NK | GNLY, NKG7, GZMB, PRF1 | kill infected cells without training |
| B | MS4A1, CD79A, CD79B | make antibodies; present antigen |
| CD14 (classical) monocyte | CD14, LYZ, S100A8, S100A9 | eat microbes, present antigen |
| FCGR3A (CD16, non-classical) monocyte | FCGR3A, MS4A7 | patrol blood vessels |
| Dendritic cell | FCER1A, CLEC10A, CD1C | present antigen to T cells |
| Platelet | PPBP, PF4 | clotting |

**What turns into what in blood.** Mature T, B and NK cells and monocytes do not turn into one another. The
known exception: **classical CD14 monocytes become non-classical FCGR3A monocytes** over a few days, through
"intermediate" monocytes that carry both markers (Patel et al., *J Exp Med* 2017). 🟡

**Shared jobs.** Two pairs of types use the same toolkit although they are not one another's parents:
- **CD8 T cells and NK cells** both kill infected cells with the same proteins (GNLY, NKG7, granzymes,
  perforin). Mature effector CD8 T cells look increasingly NK-like. 🟡
- **B cells, monocytes and DCs** all present antigen with HLA class II genes.

**Known artefacts of droplet sequencing:**
- **Doublets:** two cells in one droplet that look like a mixture. Around 2% of cells at this size. 🟡
- **Low-RNA cells:** cells with little RNA captured lose their markers and look alike.
- **Platelets:** tiny, little RNA, and they stick to monocytes in blood. 🟡

## 3. Why analyse it

For malaria, the links could be read against the life cycle; for alanine, against the clock. Here no link
is a step in time except the monocyte one. So each link has to be classed as one of:
**a continuum** (real in-between cells), **a shared job**, or **an artefact** (low-RNA cells, doublets,
platelets).

The questions:
1. Does the data, with no labels, break into the known types, marked by their textbook genes? → **peaks**
2. Do the links follow the family tree? → **merge order**
3. What sits on each link? → **saddle cells**
4. Which links survive removing each kind of suspect cell? → **removal test**
5. Does the graph see the known continua? → **the highest links**
6. Does persistence measure how distinct a type is? → **persistence**
7. Are there hidden subtypes? → **small peaks**
8. Does peak height mean anything? → **peak height**

## 4. What the extremum graph shows

### Peaks: 6 types, each marked by its textbook genes

| Peak | Cells | Purity | Persistence | Top genes (vs all other cells) | Textbook markers, rank among all genes |
|---|---|---|---|---|---|
| **T** (CD4 + CD8) | 1,473 | 77% CD4 T, 21% CD8 T | highest | CD3D, IL32, CD3E, LDHB | CD3D #1, CD3E #3, IL7R #9 |
| **CD14 mono** | 487 | 94% | 0.388 | S100A8, S100A9, LGALS2, LYZ | S100A8 #1, S100A9 #2, LYZ #4, CD14 #7 |
| **B** | 342 | 98% | 0.246 | CD79A, MS4A1, CD79B, HLA-DQA1 | CD79A #1, MS4A1 #2, CD79B #3 |
| **FCGR3A mono** | 171 | 96% | 0.056 | FCGR3A, CDKN1C, MS4A7, HES4 | FCGR3A #1, MS4A7 #4 |
| **NK** | 140 | 98% | 0.069 | GZMB, GNLY, PRF1, FGFBP2 | GZMB #1, GNLY #2, PRF1 #3, NKG7 #6 |
| **DC** | 25 | 96% | 0.115 | FCER1A, CLEC10A, ENHO, CD1C | FCER1A #1, CLEC10A #2, CD1C #4 |

- **Every peak's top genes are its textbook markers**, mostly at ranks 1 to 4, although the graph never saw a
  marker list.
- **Agreement with the reference types: 0.95** (adjusted Rand index) with CD4 and CD8 T counted as one,
  0.72 with them apart. **CD4 and CD8 T cells share one peak.** They are known to be hard to separate in
  this dataset.
- **No platelet peak.** There are only 12 platelets, **fewer than k = 15**. A group smaller than k cannot
  have a crowded neighbourhood of its own, so it cannot be a peak. Data gap and method limit.

### Links: the family tree

| Link | Saddle | Kind | Relation |
|---|---|---|---|
| CD14 mono – FCGR3A mono | **0.81** | merge | within myeloid |
| T – NK | **0.65** | merge | within lymphoid |
| T – B | 0.64 | merge | within lymphoid |
| CD14 mono – DC | 0.60 | merge | within myeloid |
| FCGR3A mono – DC | 0.51 | loop | within myeloid |
| T – CD14 mono | 0.50 | merge | **across** |
| B – DC | 0.49 | loop | **across** |
| T – DC | 0.48 | loop | **across** |
| T – FCGR3A mono | 0.16 | loop | **across** |

- **Every link inside a branch (0.51–0.81) is higher than every link across branches (0.16–0.50)**: 0 of 20
  pairs inverted. The margin is thin (0.51 vs 0.50).
- **The merge order rebuilds the family tree.** The two monocyte types join first (0.81), then T with NK
  (0.65), then B (0.64), then DC with the monocytes (0.60). The last merge, the root, is
  **lymphoid | myeloid (0.50)**: the graph's deepest split is the tree's first split. This holds in
  **15 of 15** settings (below).

## 5. What is each link made of?

For each link, I looked at the saddle cell and its graph neighbours (16 to 36 cells). I asked three things.
How much RNA do they carry, compared with their own type? How doublet-like are they? Which lineage
programs do they express? Then I removed each kind of suspect cell and rebuilt the graph.

| Link | Saddle | Who sits on it | Removal test | Reading |
|---|---|---|---|---|
| CD14 – FCGR3A mono | 0.81 | 19 CD14 + 17 FCGR3A monocytes, normal RNA | **0.81 in every test** | ✅ continuum |
| T – NK | 0.65 | NK + CD8 T, cytotoxic program, normal RNA | **0.64–0.65 in every test** | ✅ continuum / shared job |
| CD14 mono – DC | 0.60 | 9 monocytes + 7 DCs, normal RNA | **0.60 in every test** | ✅ myeloid relatives |
| T – B | 0.64 | B cells with **very little RNA** (saddle cell: 336 genes, bottom 1% of its basin) | 0.55 without low-RNA cells; **gone** without all suspects | ⚠️ partly low-RNA cells |
| T – CD14 mono | 0.50 | monocytes with **very little RNA** (bottom 5%) | **0.12 loop** without low-RNA cells | ⚠️ low-RNA cells |
| FCGR3A – DC, B – DC, T – DC (loops) | 0.48–0.51 | DCs with the **most RNA in their basin** (98th–100th percentile) and the highest doublet scores | **all three gone** without doublet-like cells | 🟡 doublets, or large DCs |
| T – FCGR3A mono (loop) | 0.16 | **12 platelets** around a platelet saddle cell (212 genes) | 0.12 without platelets; gone without all suspects | ⚠️ platelets |

### (a) The two highest links are real in-between cells

![Expression along the two highest links](pbmc3k_study.png)

**Classical → non-classical monocytes (0.81).**
- 317 graph edges cross this border, more than for any other link.
- Along it, CD14 and S100A8 fall gradually (1.87 → 0.18 and 4.77 → 0.76) while FCGR3A, MS4A7 and CDKN1C
  rise (0.15 → 3.03, 0.22 → 1.86, 0.03 → 0.83). That is a smooth change, not a jump (left panel).
- Cells carrying both CD14 and FCGR3A are twice as common on the border (15%) as in the rest of the two
  basins (8%).
- They are not doublets. Their RNA content (median 3,223 counts) lies *between* the two types (2,276 and
  3,876); a doublet would carry about the sum (about 6,000). And the link keeps its height, 0.81, after
  doublet-like cells are removed.
- **This is the known classical → intermediate → non-classical monocyte maturation.** 🟡 for the
  literature; the gradient itself is measured.

**T → NK (0.65).**
- **Every T cell on the border is a CD8 T cell: 27 of 27**, although CD8 cells are only 21% of the T peak.
  The CD4 T cells, the large majority, never touch NK.
- Along the link (right panel), IL7R (carried by resting T cells) falls, then GZMK peaks, then GZMH, then
  GNLY, NKG7 and FCGR3A rise to NK levels.
- CD8A peaks in the **middle** (1.37, against 0.17 at the T end and 0.20 at the NK end). So the cells in
  between are CD8 T cells (53 of 58 in that stretch), not mixtures of the two ends. They carry a normal
  amount of RNA.
- **This is the known shared killing toolkit of CD8 T and NK cells,** and it matches the known maturation of
  CD8 T cells from GZMK+ to GZMH+/GNLY+ effectors. 🟡

### (b) The lymphoid–myeloid junction runs through low-RNA cells

- The T – CD14 merge (0.50), the root of the tree, sits on a monocyte with 388 genes. The median cell
  around it is at the 5th percentile of its type for RNA.
- Removing the 5% lowest-RNA cells of each basin turns this link into a weak loop (0.12).
- The T – B link also leans on such cells: the saddle cell is a B cell with 336 genes. The link drops to 0.55
  without low-RNA cells and disappears when all suspect cells are removed.
- This is the malaria study's caveat (merozoite ↔ sporozoite, "the fewest genes detected"), **here tested
  and confirmed**: cells that lost most of their RNA look alike and bridge types that are not related.

**With every suspect cell removed (266 cells), B attaches to the myeloid side instead of to T**, through DCs,
at 0.47, level with T – CD14 (0.47). The cells at that saddle (12 B cells, 5 DCs) carry as much HLA class II
as B cells do. B cells, monocytes and DCs share the job of presenting antigen. Once the suspect cells are
gone, the graph places B by its job rather than its lineage, like malaria's "invasive" and "replicating"
links. (Removing only the low-RNA cells keeps B with T, at 0.55, and moves the lymphoid–myeloid junction to
B – DC at 0.49.) So the "B with T" branch of the tree is real in the full data, but partly carried by
low-RNA and doublet-like cells.

### (c) The loops are carried by a handful of unusual cells

- **DC loops (0.48–0.51).** Their saddle cells are DCs with more RNA than nearly every other cell in their
  basin, and the highest doublet scores. The T – DC saddle neighbourhood expresses both T (44%) and B (33%)
  programs. All three loops vanish when the 5% most doublet-like cells of each basin are removed, and no
  other link changes. These may be doublets (a DC plus another cell), or simply large DCs. DCs carry a lot of
  RNA and both HLA-II and myeloid genes, which a doublet score can mistake for a mixture; 8 of the 130
  removed cells were labelled DC. 🟡
- **Platelet loop (0.16).** T – FCGR3A runs through the platelets: 12 of them sit around the saddle, at
  almost zero density. Too few for a peak of their own, they bridge whatever they touch.
- Platelets sit in the monocyte basin (11 of 12). The platelet gene PPBP is found in 8% of CD14 monocytes
  and 6% of FCGR3A monocytes, but in only 1% of T cells. That fits platelets sticking to monocytes in blood.
  🟡

### (d) A caveat on the doublet score

The doublet score is raised at *every* border, the real ones included (0.58–0.66 at the two high links).
A simulated mixture of two neighbouring types lands exactly between them. So the score alone cannot tell
real in-between cells from doublets. RNA content and the removal test can.

## 6. Do the heights mean anything?

**(a) Peak height: mostly how common the type is.** Heights follow the number of cells (Spearman 0.94: T
1.00, CD14 0.89, B 0.89, FCGR3A 0.87, NK 0.72, DC 0.72). The blood was not sorted, so this is the donor's
blood composition rather than a choice the researchers made. That makes height more meaningful than in
malaria. It is less clean than in alanine, because density also depends on how tight a type is.

**(b) Persistence: how cleanly a type is separated in the data, not how different it is.**

| Peak | Persistence | Merges into | Genes that differ (\|d\| ≥ 1) |
|---|---|---|---|
| CD14 mono | 0.388 | T | 189 |
| B | 0.246 | T | 68 |
| DC | 0.115 | CD14 mono | 132 |
| NK | 0.069 | T | 147 |
| FCGR3A mono | 0.056 | CD14 mono | 30 |

- The ends fit: CD14 monocytes are the most distinct, and FCGR3A monocytes, on a continuum with CD14, the
  least. Spearman 0.60 overall.
- **NK is the instructive exception.** 147 genes differ between NK and T, yet its persistence is low,
  because CD8 effector cells fill the gap. Persistence measures **the dip between two types in the data**,
  not the distance between their centres.
- DC is limited by its size: a small group has a low peak, so its persistence cannot be large.

**(c) Saddle height: the top two are biology; below 0.65 you have to look.** The two highest links are
continua. In the middle band (0.48–0.64) biology (CD14 – DC) sits next to low-RNA bridges (T – B, T – CD14)
and doublet-like loops. The lowest link (0.16) is platelets. In this data a saddle's height does not say
what it is made of; the cells on it do.

## 7. Hidden subtypes (small peaks, persistence 0.02–0.04)

These are below the threshold, so they are leads, not findings. Shares are of cells expressing the gene: in
the small peak / in the rest of its basin.

| Inside | Cells | What marks it | Known subtype |
|---|---|---|---|
| T | 41 (all CD8-labelled) | SLC4A10 34% / 1%, KLRB1 49% / 6%, ZBTB16 20% / 1%, GZMK 95% / 15%, IL18RAP, NCR3 | **MAIT cells** 🟡 |
| T | 22 (all CD4) | CCR7 64% / 29% | **naive CD4 T** |
| T | 119 | S100A4 up | memory T |
| T | 62 | JUN 100% / 80%, ZFP36 92% / 66% | immediate-early "stress" genes; often from sample handling 🟡 |
| B | 227 | TCL1A 69% / 50% | **naive B** |
| CD14 mono | 127 | HLA class II up (d +1.2), FCGR3A 27% / 8% | the HLA-DR-high monocytes nearest the intermediates 🟡 |
| NK | 9 | XCL1 67% / 34%, FCGR3A 33% / 88%, GZMK 33% / 7% | **CD56-bright-like NK** 🟡 |

The MAIT group is the most striking: SLC4A10, KLRB1 and ZBTB16 are hallmark MAIT genes, and the reference
clusters do not have this type at all. The gene that defines MAIT cells (the TCR gene TRAV1-2) is not in
the measured genes, so this stays a lead.

## 8. Checked against known biology

| What the graph says | Known biology | Verdict |
|---|---|---|
| 6 peaks = T, B, NK, CD14 mono, FCGR3A mono, DC (94–98% pure) | the main PBMC types | ✅ matches |
| Each peak's top genes are its textbook markers | marker genes from the literature | ✅ matches |
| CD4 and CD8 T in one peak | known to be hard to separate in this data | ✅ expected |
| No platelet peak | only 12 platelets, fewer than k | ⚠️ data gap and method limit |
| Last merge = lymphoid \| myeloid; within-branch links all higher | the first split of the blood family tree | ✅ matches (15/15 settings) |
| CD14 → FCGR3A mono is the highest link, a smooth gradient | classical → intermediate → non-classical | ✅ matches, **strongest result** |
| T – NK runs only through CD8 T, via GZMK+ then GZMH+ cells | CD8 T and NK share the killing toolkit | ✅ matches |
| T – B and T – CD14 run through low-RNA cells | cells that lost RNA look alike | ⚠️ artefact, confirmed by removal |
| Without any suspect cells, B joins the myeloid side via HLA class II | B, monocytes, DCs all present antigen | 🟡 same job, not lineage |
| DC loops carried by a few high-RNA, doublet-like DCs | doublets, or large DCs | 🟡 unresolved |
| T – FCGR3A loop runs through platelets | platelets: tiny, stick to monocytes | ⚠️ artefact |
| Persistence: CD14 highest, FCGR3A lowest; NK low despite 147 genes | distinctness, but CD8 effectors fill the T – NK gap | 🟡 partly |
| Small peaks: MAIT, naive CD4, naive B, CD56-bright-like NK | known blood subtypes | 🟡 leads |

**Stability** (15 settings: k = 10, 15, 20, 30 × graph on 10, 20, 30 components, plus three 80%
subsamples; full table in the numbers file):
- CD14 – FCGR3A is the highest link in **15/15**; the root split is lymphoid | myeloid in **15/15**; every
  within-branch link beats every cross-branch link in **14/14** (one setting has no cross-branch link among
  its named peaks);
- all six peaks are found in **11/15**. With 30 components, NK merges into T (at k ≥ 15). At k = 30 with
  20 or 30 components, DC is lost. These are the two smallest groups.

## 9. What to keep in mind

- **The reference types come from clustering this same data,** so agreeing with them proves less. The
  textbook marker genes, the family tree and the removal test do not depend on them.
- **One donor, 2,638 cells,** one standard recipe (2,000 genes, 20 components, density on 10 components).
- **The doublet score is our own implementation of Scrublet's idea.** The 5% cut-offs for "low RNA" and
  "doublet-like" are a choice. Whether the DC loops are doublets cannot be settled from this data.
- **Literature points marked 🟡** (monocyte maturation, CD8 T maturation, MAIT and CD56-bright markers,
  platelets on monocytes) come from what I know of the field, not from sources I checked for this study.

## Bottom line

From gene activity alone, the graph:
- finds the six main blood types, each marked by its **textbook genes**;
- **rebuilds the family tree**: the deepest split is lymphoid | myeloid, and every link inside a branch is
  higher than every link across, in all settings;
- puts its **two highest links on the two known continua**: classical → non-classical monocytes, and
  CD8 T ↔ NK through the killing program. Both carry a smooth gradient of genes and survive every cleaning;
- shows a few **known subtypes** as small peaks (MAIT, naive CD4, naive B).

Where it goes wrong, the cause can now be named rather than guessed. The links between unrelated types run
through **low-RNA cells** (T – B, T – CD14), **doublet-like cells** (the DC loops) or **platelets**
(T – FCGR3A). Removing those cells removes the links.

**What carries over:**
- For single-cell data, saddle height alone does not say whether a link is biology. Who sits on the saddle
  does.
- A viewer panel showing the RNA content and doublet score of the cells at a selected saddle would make this
  check one click.
- Persistence reads as "the gap between types in the data", which is why a type bridged by real in-between
  cells (NK) looks shallow.
