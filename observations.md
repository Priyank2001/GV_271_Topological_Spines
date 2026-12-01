# Observations

Things we noticed while building the pipeline that may affect results later.
Newest entries at the top. Each entry says what we saw, why it matters,
and what is still open.

---

## 2026-11-29 — Underfit / good / overfit: overfitting pinches the basin; the local Hessian says the opposite

**What we did.** `python3 -m landscape.sharpness_study train|sample|analyse|plot|export`
(`landscape/sharpness_study.py`, figures `landscape/plot_sharpness.py`; report
`comparison/results/loss_landscape_sharpness.md`; viewer entry `loss_sharpness_mnist`). One network per task on a
small training set with 15% wrong labels, plain SGD (momentum 0.9, constant lr, no weight decay) far past
memorising them; checkpoints underfit (val loss 25% of the way down), good (lowest val loss), overfit (last epoch).
Tasks: MNIST MLP 784-64-64-10 (2,000 images; hero), MNIST logistic regression (convex), sklearn digits MLP, PBMC 3k
cell-type MLP (30 PCs), and a control: MNIST with clean labels. f_train (noisy training CE) and f_test (clean test
CE) on the same points of Li et al.'s filter-normalised plane (same seed per stage) and of the plane of the top-2
eigenvectors of D H D. One shared value range and 20 shared isovalues per task, everywhere. Lanczos λ_max;
INT8 / INT4 per-tensor quantisation, filter-wise weight noise, Gaussian input noise. All of it runs in ~5 min on the CPU.

**What we saw.**
- One peak, no saddle in every landscape (kNN and PL grid agree, 30/30): topology cannot tell the stages apart;
  the spine's nested contours (peak height + area inside each contour) can.
- MNIST, share of the plane within +0.1 of the lowest loss: train 30% → 16% → 9.6%, test 26% → 16% → 2.5%
  (train peak L 1.74 → 0.63 → 0.0004; best test L 1.62 → 0.50 → 1.15). Train ≈ test at the good checkpoint only.
- Good → overfit the train basin narrows in 4/4 tasks, in the random plane AND the Hessian plane, including the
  convex logistic regression (55% → 2.8%): no non-convexity needed. Accuracy drops grow under weight noise, INT4 and
  input noise in 4/4 (input noise: 8.3–18.2 pt at overfit vs 2.3–7.5 pt at good). INT8: |drop| ≤ 0.6 pt at every stage.
- **λ_max falls at overfit** in 3/4 tasks (MNIST 17.1 → 0.68; filter-normalised D H D: 2/4). Saturated softmax:
  the Hessian ∝ p(1−p) vanishes at near-zero CE. The mean rise of L_train under weight noise of radius σ crosses
  over: flatter at σ = 0.05 (MNIST, digits), steeper at σ = 0.4 (4/4). The overfit minimum is a flat-bottomed funnel.
- Clean-label control (same images, same 300 epochs): the basin does NOT narrow (16.8% → 20.7%), noise drops stay
  small (σ 0.2: 0.5 vs 2.4 pt; input 1.5 vs 8.3 pt), test acc stays 90.8% — but its test loss still rises
  0.35 → 0.62 (over-confidence). The pinching comes from memorised wrong labels, not training time (this answers the
  step-4 worry that sharpening just tracks epochs).

**Pitfalls.** (1) Don't call an overfit cross-entropy model "sharp" by λ_max: it is the flattest by that measure;
say which sharpness is meant (finite loss offset / finite radius). (2) Relative widths (L ≤ 2 L_min) are meaningless as
L_min → 0; use additive offsets. (3) The viewer rescaled every scalar function to its own 0..1 in two places
(`comparison/variants.py::scalar_values`, `comparison/viewer_export.py::variant_document`) on top of the per-dataset
0..1 of `make_dataset`; `truth.json` `fixed_value_range` now keeps one range for all functions of a field (used by
`loss_sharpness_mnist` only; other entries unchanged). (4) `web/build_data.py` re-sorts `index.json` by `ENTRIES`;
the curated demo order was restored by hand and the new entry appended. (5) Early-stopped checkpoints are not minima
(|grad| up to 1.2): widths are measured from the box's lowest loss, which can sit off the network. (6) The Hessian plane
needs a 10x smaller box (±0.1), else the loss reaches thousands. (7) Underfit PBMC is a plateau (width 100%): read width
together with peak height.

**Open.** Several seeds and random planes per stage; SAM / weight decay as a "flat" alternative to early stopping;
the 3-D Sobol view of the stages.

---

## 2026-11-29 — MNIST: a random network's landscape has one basin, at the uniform guess; trained ones have one per network

**What we did.** `python3 -m landscape.mnist_study train|sample|analyse|plot|export` (`landscape/mnist_study.py`,
report `comparison/results/loss_landscape_mnist.md`, figure `loss_landscape_mnist.png`). An MLP 784-64-64-10
(55k weights, no normalisation); seeds 0–3 give four random initial weight vectors, each trained 20 epochs to
~98% test accuracy (seconds on the M3's CPU). L = CE on 2,000 training images + weight decay, f = −log L.
The same views for the random and the trained weights: Li et al.'s plane (2-D, filter-normalised directions,
same seed), the 3-D subspace through the four networks, and a plane through init (0, 0) and trained (1, 0).
kNN k = 15 on Sobol samples; k = 8 / 30 and a 65² PL grid as checks; noise = persistence < 0.01 in −log L.
Five viewer entries `loss_mnist_*`; the 2-D ones show the surface in PCA 3D with the plane axes as X, Y.

**What we saw.**
- Random weights: loss 2.32–2.58 over the whole Li plane (trained: 0.047–5.7). One peak, not at the network
  but at (−0.56, −0.41), 0.5% lower loss. A random network is a point on a gentle slope.
- Subspace through the four random networks: one real peak, loss 2.3048 ≈ ln 10, near the networks' centre,
  where averaging halves the weights (norm 3.6 vs 6.8) and the outputs are uniform (entropy 2.302 nats).
  None of the random networks is a minimum. The landscape's best point is to know nothing.
- Subspace through the four trained networks: 4 peaks, each 0.009–0.034 (unit box) from a different
  network, every pair linked (6 saddles: a tetrahedron), saddles at loss 0.85–1.01 / 67–72% accuracy, i.e.
  below chance, unlike CIFAR-10 (barriers ≈ chance). Persistence ≈ 2.9 in −log L. k = 8 splits basins (6 peaks).
- Init → trained plane: one peak, the trained network; the init is on its slope, not a critical point.
  The projected trajectory covers 54% of the way in epoch 1 and overshoots to 1.04, but the plane misses
  much of the motion (out-of-plane part 69% of the displacement after epoch 1).

**Pitfalls.** (1) f is scaled 0..1 per entry, so in the viewer the random landscape looks as tall as the
trained one; compare loss ranges. (2) The viewer's persistence slider stops at the largest finite
persistence, so a single remaining noise peak (random_m4: 0.0015; path: 0.007, both on the box edge) cannot
be hidden; the entry texts say so. (3) f = accuracy on a random landscape is a plateau of ties (667 peaks at
k = 8 in compare mode): not a useful function there.

---

## 2026-11-29 — pbmc3k: the top links are biology, the low ones are low-RNA cells, doublets and platelets

**What we did.** `python3 -m comparison.pbmc3k_study` (written up in `comparison/results/pbmc3k_study.md`).
The viewer's graph (k = 15, 20 components, density on 10) read against textbook marker genes and the blood
family tree; each link's saddle cell and its neighbours profiled (RNA content and a Scrublet-style doublet
score, both as percentiles within the basin); then the graph rebuilt without low-RNA (bottom 5 % of genes
per basin), doublet-like (top 5 % per basin) or platelet-like cells, f kept on the full data's scale.

**What we saw.**
- 6 peaks, each topped by its textbook markers (ranks 1–4); CD4 and CD8 T share one peak; ARI 0.95 with
  CD4/CD8 merged.
- Merge tree = family tree: root split lymphoid | myeloid (15/15 settings); every within-branch link
  (0.51–0.81) above every cross-branch one (0.16–0.50).
- The two highest links are known continua and survive every removal: CD14 → FCGR3A monocytes (smooth
  CD14 / FCGR3A gradient, border RNA between the two types, not their sum); T – NK only through CD8 T
  (27/27 T cells on the border), via GZMK+ then GZMH+ cells, CD8A highest in the middle.
- T – B and T – CD14 run through low-RNA cells (T – CD14 → 0.12 loop without them); the three DC loops vanish
  without doublet-like cells; T – FCGR3A runs through the 12 platelets.
- Small peaks: MAIT-like (SLC4A10, KLRB1, ZBTB16), naive CD4 (CCR7), naive B (TCL1A), CD56-bright-like NK.

**Pitfalls.** (1) A group smaller than k (12 platelets, k = 15) cannot be a peak and becomes a bridge.
(2) The doublet score is raised at every border, real ones included: a simulated mix of two neighbouring
types lands between them. Use RNA content and removal, not the score alone. (3) Persistence is the dip
between types in the data: NK differs from T in 147 genes but has persistence 0.069, since CD8 effector cells
fill the gap.

**Open.** A viewer panel with the RNA content and doublet score of the cells at a selected saddle; whether
the DC loops are doublets or large DCs.

---

## 2026-11-29 — Alanine dipeptide: saddle heights predict how often the molecule changes shape

**What we did.** `python3 -m comparison.alanine_dipeptide_study` (written up in
`comparison/results/alanine_dipeptide_study.md`). The viewer's graph (5,000 shapes, 45 heavy-atom distances,
k = 15) tested against the time order of the 30 ns run, which the graph never sees: each of the 15,000 frames
takes its nearest shape's basin, a move is counted when the molecule reaches another basin's core (the part
above every saddle out of it), a frame belongs to the last core it visited.

**What we saw.**
- Peaks: αR, PPII, β, 97–98% pure (ARI 0.94); 3 peaks for any threshold 0.057–0.193.
- Moves per ns follow the saddle order: PPII–β 44.5 > αR–PPII 13.9 > αR–β 3.5 (loop). Rates fall
  e^1.17 per kT of the graph's barrier (95%: 1.11–1.24; Arrhenius: 1). Same order with graph-free cores.
- Persistence predicts stays: αR 51, PPII 15, β 5 ps. Detailed balance holds exactly (668/668, 209/209, 53/53).
- C7eq (vacuum's favourite shape) has no peak; its frames sit at the αR–PPII saddle level.

**Pitfalls.** (1) The loop filter (relief ≥ 0.5) drops the real αR–β pass in 6 of the 13 settings where it
exists: the pass is low (0.13–0.34), near the floor of the data, where relief is unreliable. (2) β is under
1 kT deep on the φ/ψ free energy, so the 1 kT threshold usually loses it (3 peaks at 1 kT in 2/14 settings);
density keeps it in 14/14. (3) The fixed density threshold 0.08 gives a 4th peak (a PPII fragment) in 5/14.

**Open.** Whether the relief rule should be relative to the saddle's height; the same calibration on a longer
run that visits αL.

---

## 2026-11-24 — Loss landscapes, step 5: viewer entries

Four entries (`web/build_data.py`): `loss_cnn_m4_e30`, `loss_cnn_m4_e30_spawn2` (3-D, 32,768 Sobol samples,
k = 15) and `loss_cnn_m6_e30`, `loss_cnn_m6_e30_spawn2` (5-D, 65,536, k = 30), written by
`python3 -m landscape.make_dataset`. Initial persistence thresholds sit below the weakest model minimum
(0.27 / 0.024 / 0.20 / 0.011) and above everything else, which hides the 5-D artefact of step 3 (0.007).
Checked in headless Chromium (software WebGL): spines show 4 minima + 6 saddles (3-D) and 6 + 15 (5-D),
no console errors; compare mode: ours 6 vs AnyEG 7 peaks (AnyEG has no persistence, so it keeps the
artefact), 100% of points agree. The default PCA data view of a uniformly filled box is uninformative;
the Scatter mode on the subspace axes shows the peak regions tiling the box. The viewer cannot mark
ground-truth extrema (the trained models) yet.

---

## 2026-11-24 — Loss landscapes, step 4: is a better model's landscape simpler? Not topologically

**What we did.** `python3 -m landscape.family train|sample|sample-subspaces|analyse`
(`landscape/family.py`, figure `landscape/plot_family.py`). 23 SmallCNNs (+ seeds 2–3 for B),
one factor changed at a time: training stage (epochs 1–30), width (8–64), learning rate
(0.005–0.15; lr 0.15 diverged for one seed). Report: `comparison/results/loss_landscape_family.md`.
- **A, the papers' setting** (Geniesse et al. 2024, Landscaper): the box a ∈ [−1, 1]⁴ of four
  filter-normalised random directions around one model; 16,384 Sobol samples, kNN k = 30; plus the
  2-D slice on a 65² PL grid.
- **B, several solutions**: the 3-D subspace through four seeds of each configuration (11 configs),
  as in steps 1–3, with dense-path barrier bounds and gradient-descent checks of the minima.

**What we saw.**
- A: every one of the 23 landscapes is a single basin (1 minimum, 0 saddles, 4-D and 2-D, any τ ≥ 0.01;
  k = 30/50 agree, k = 15 adds an artefact now and then). Topology cannot rank these models. The only
  varying quantity is the mean loss over the box, and it goes opposite ways: it rises with training
  (2.9 → 17.4) and falls with width (37.9 → 11.1); overall ρ = +0.54 with test accuracy.
- B: every configuration has exactly four real minima (one per seed, each in its own basin). The graph
  showed 5–6 minima and 5–9 loops at epochs 1–4 (ρ = −0.78 with accuracy), but gradient descent from
  every graph minimum and every model ends at four points: the extras are kNN fragments of one shallow
  basin. Barriers rise with accuracy (ρ = +0.95), but only because the minima sink (model loss
  ρ = −0.97); the top of the lowest path stays at 1.9–2.4 ≈ chance-level loss (ρ = +0.25). The curved
  lowest path saves 48% of the straight-line barrier at epoch 1 and 14% at epoch 30.

**Pitfalls.** Early checkpoints are not minima, so "the model's basin" is no ground truth there; count
minima by descent end points. Without permutation alignment, independent seeds never share a basin.

**Open.** Permutation alignment (barriers after matching neurons, Entezari et al.); Hessian
directions; settings where the papers saw non-trivial landscapes (PINNs, UNets).

---

## 2026-11-24 — Loss landscapes, step 3: 2-D slices vs the full subspace

**What we did.** `python3 -m landscape.slices --run <run>` (`landscape/slices.py`, figures by
`landscape/plot_slices.py`). Slices: every plane through three trained models (the usual
mode-connectivity picture) and Li et al.'s plane of two filter-normalised random directions
around each model, 65×65 Freudenthal grids. Full view: the 49³ PL grid (d = 3, step 2) or
the kNN graph (k = 30) of 65,536 Sobol samples (d = 5, two new 6-model sets `cnn_m6_e30`,
`cnn_m6_e30_spawn2`). Reports: `comparison/results/loss_landscape_slices_<run>.md`.

**What we saw.**
- Minima: no plane shows a false, displaced or split minimum (48 planes). The cost of slicing is
  what is missing: a plane through three models shows exactly those three minima (3 of 4 in 3-D,
  3 of 6 in 5-D), and Li et al.'s random plane shows one bowl around its model (16 planes),
  although the other models' minima are about as far away as the plane reaches (‖θ‖ ≈ 26,
  models 20–36 apart).
- Barriers, high-barrier landscape (independent runs): every plane overstates the true barrier by
  at least 1.2–4.8% in 3-D (6 of 6 pairs, against a dense-evaluated path of the full graph, a
  method-free upper bound); in 5-D by at least 1.4–8.7% for 8 of 15 pairs, while for the other 7
  the best plane is as low as our path (so no claim either way). Low-barrier landscape (spawned
  runs): slices and the full view agree within ±0.7%.
- Connections: the full 5-D graphs have 15 loops (6 minima) / 10 loops (spawned, all 15 pairs
  linked); a plane shows at most a triangle of three links.

**Pitfalls found (full view in 5-D at N = 65k).** (1) k = 15 gives 12 minima for 6 models; k = 30
and 50 give 7. (2) The 7th (persistence 0.007, k-robust) is still an artefact: gradient descent
from it ends 0.015 from model 2. (3) The kNN barrier is optimistic: the loss along its own path
is 5.6% (median) higher, because samples are ~9 per axis. (4) The sampled minimum sits
0.06–0.14 (unit box) from the model, so slice minima must be compared with the model's
position, not the best sample (first version wrongly called 18 slice minima "displaced").

---

## 2026-11-24 — Loss landscapes (CIFAR-10): the kNN extremum graph matches a dense PL grid

**What we did.** New package `landscape/` (Option A, steps 1–2). Two sets of four small
CNNs (0.19 M parameters, no BatchNorm, ~86% test accuracy) were trained on CIFAR-10
(`python3 -m landscape.train`): independent runs (`cnn_m4_e30`) and four children of one
parent trained 2 epochs (`cnn_m4_e30_spawn2`). The landscape is the training objective
(CE on 2,000 fixed training images + the weight-decay term, so each model is a stationary
point) in the 3-D affine subspace through the four models' weights; f = −log L.
`python3 -m landscape.accuracy` compares our kNN extremum graph on scattered samples
(Sobol / uniform, N = 1k–32k, k = 8/15/30, 3 seeds) with our sweep on a 49³ grid
triangulated by Freudenthal (new `pipeline.neighbor_graph.freudenthal_grid_graph`, any d),
where the PL field's maxima and merge saddles are exact. Reports:
`comparison/results/loss_landscape_accuracy_<run>.md`, figure `…_tau0.005.png`.

**What we saw.**
- The reference is converged (13³ and 25³ give the same 4 minima, barriers within 1%) and
  passes two checks that use no topology method: every trained model lies in its own
  reference basin (distance 0.000–0.060 of the box), and no reference barrier exceeds the
  straight-line barrier (an upper bound) for any of the 12 pairs.
- Every reference minimum was found in all 432 scattered runs. False minima come from
  k = 8 (up to 26 extra on uniform samples of the independent runs' plateau at τ = 0.005);
  k = 15 is exact on the spawned landscape and adds at most 2 (5 of 36 runs, uniform only)
  on the plateau. Barrier errors from N = 8k: ≤ 1.5% (k = 8), ≤ 2.5% (k = 15), ≤ 5.2%
  (k = 30, which over-reaches across ridges at small N: 9% median at N = 1k).
- Independent runs: barriers 2.22–2.36 ≈ chance loss (2.30), 7–13% below the straight
  lines. Spawned runs: barriers 0.440–0.443 vs minima 0.404–0.421, straight lines up to 0.467.

**Open.** Step 3 (2-D slices vs the full subspace), more dimensions (d = 4–8: grid
reference only up to d = 4), Hessian directions as in Landscaper, viewer entries.
Evaluation runs at ~150 loss evaluations/s per RTX 3090 (vmap over 2,000 images), which
sets the sampling budget.

---

## 2026-11-23 — A fair comparison of AnyEG and our pipeline

**What we did.** `python3 -m comparison.fair` (`comparison/fair.py`,
`comparison/reference.py`) replaces the 2026-11-11 study as the headline.
Report: `comparison/results/fair_comparison.md`. Before, five things favoured
one side or blurred the comparison:

1. **AnyEG's arc filter got ranks.** AnyEG keeps an arc only if
   |f(saddle) − f(maximum)| < 20,000. That keeps everything on the real values,
   but we fed it ranks (up to 2.1 million), so it silently dropped long arcs:
   `hydrogen_atom` 2,270 linked pairs instead of 6,811, `neghip` 1,688 arcs
   instead of 4,048. The 2026-11-11 table below and the viewer's AnyEG files
   under-count AnyEG. Fixed: ranks for order, real values (`heights`) for the
   height test.
2. **PointEG also got ranks** in the rank variant, which changes its height-based
   loop filter (fuel, 6-nbr: 435 saddles on ranks, 319 on the real values).
   Now ours gets the real values; its tie-break gives the same order.
3. **Different grids in the headline pair** (AnyEG on 14 neighbours, ours on
   6). Now both run on both grids, built once and shared.
4. **Timing.** AnyEG's "core" was kernels only, ours included CPU persistence
   work; the original's clock included creating the CUDA context; methods
   could land on different GPUs; one run each. Now: one GPU, warm-up + median
   of 5, matched *detect* stage (maxima, basins, saddles, host to host).
5. **No yardstick but each other.** Now two checks that need neither method:
   the superlevel **merge tree** (native to ours: our saddles are its passes)
   and **PL validity** of each saddle on the triangulation (native to AnyEG:
   its module 4 is that test). The PL check selects exactly AnyEG's module-4
   saddle set on random fields (`tests/test_fair_comparison.py`), and the
   merge tree matches a brute-force sweep.

**Results (14-neighbour grid, AnyEG's own setting).**

* *Maxima and basins:* identical on every input and both grids.
* *Merge tree:* ours exact everywhere. AnyEG is exact on its samples and
  `silicium`, but kills maxima too early elsewhere: `fuel` 2/64, `neghip`
  5/174, `nucleon` 11/64, `hydrogen_atom` 136/937, `marschner_lobb` 120/426
  (there 120 of the 216 pairs with persistence ≥ 1 % of the range). All
  errors are false links, none are missing merges. **Cause, confirmed:** its
  CPU arc step also joins a saddle to the basins of its *lower* neighbours.
  Keeping only uphill arcs (the "diagnostic" row) gives 100 % on every input.
  AnyEG's GPU kernels are right; its arc assembly is not.
* *PL validity:* AnyEG 100 %. PointEG: every merge saddle is valid, but only
  41–65 % of all our saddles are, because most loop-closing saddles are not
  critical points of the PL field (36–57 % without the loop filter). Our loop
  saddles are the weak point on our side.
* *Speed (RTX 3090, median of 5, detect stage):* ours is 0.5–0.95× the
  time of AnyEG's own CUDA `compute()` (which allocates and copies everything
  on each call), but 0.85–1.8× the time of our PyTorch port of AnyEG (slowest
  relative: `fuel` 1.8×, `hydrogen_atom` 1.6×; 0.15 s vs 0.10 s on 2.1 M
  voxels). Detect + post: ours 0.23 s, AnyEG original 0.25 s, port 0.18 s on
  `hydrogen_atom`, although ours does more after detection (persistence, p*).
  All times are 7–160 ms, so the speed difference is small next to the
  correctness differences above. On the CPU (one thread, 14-nbr) ours is 8–20× faster,
  but AnyEG has no CPU version; that row is our port, written for a GPU.

On the 6-neighbour grid AnyEG is outside its design (no two axis neighbours
are adjacent, so its upper-link test passes almost every candidate): 20k–385k
saddles and up to 16 s of arc tracing. Shown only to separate the grid from the
algorithm.

**Open.** (a) The viewer's AnyEG files predate fix 1; `python3 web/build_data.py`
regenerates them. (b) Whether to make our loop saddles PL-valid (e.g. apply the
upper-link test to loop saddles only). (c) The 6- vs 14-neighbour question
from 2026-11-11 is unchanged.

---

## 2026-11-11 — AnyEG vs our pipeline, and our pipeline on the GPU

> **Correction (2026-11-23):** AnyEG's numbers with rank values below are too
> low, because its arc filter was applied to ranks. See the entry above.

**What we did.** `anyeg/` is a separate pipeline that computes extremum
graphs the way AnyEG does (https://github.com/BuptCIAGroup/AnyEG, commit
08068c2). AnyEG is a TTK filter, and its CMake file does not build on its own,
so `anyeg/native/build.sh` compiles its CUDA source (`cudaHelper.cu`,
unchanged except one include path) with a small driver instead of TTK.
`anyeg.TorchKernels` is a PyTorch port of its four GPU modules, and
`anyeg/assembly.py` ports its CPU post-processing (arcs, `.vtp` output).
`python3 -m comparison` runs both pipelines on AnyEG's three sample files and
six Open SciVis volumes, each with three value variants (raw; AnyEG's own
`preprocess_vti.py` recipe; values replaced by their rank). Full tables:
`comparison/results/anyeg_vs_ours.md`.

**1. The PyTorch port is exact.** It gives exactly the original's output
(maxima, saddles, both link arrays) in all 27 cases, on the GPU and on the
CPU. So does our new torch backend against NumPy (27/27).

**2. AnyEG does not break ties, so 8-bit volumes give absurd counts.** A
vertex is a maximum when no neighbour is *strictly* higher, so every voxel of
a flat region is a maximum: 243,266 maxima on `fuel` (93 % of the voxels),
124,320 on `neghip`, 1,562,047 on `hydrogen_atom`. Its own preprocessing
(`v + 1e-8·rank`, then stored as float32) does not fix this, because the
offsets fall below float32 resolution above about 0.1. Leftover maxima:
`neghip` 3,904 (vs 175 with distinct values), `hydrogen_atom` 7,975 (vs 938).
AnyEG's own samples are fine because their generator uses 1e-5 on values up
to 100.

**3. Same neighbourhood and same order: same maxima and basins.** With values
made distinct (rank) and our algorithm run on AnyEG's 14-neighbour grid,
maxima and basins agree exactly in all 9 inputs (Jaccard 1.000, 100 % of
voxels in the same basin). Steepest ascent is the same method in both. The
differences are only in the saddles:

| (rank values, 14 neighbours) | linked pairs AnyEG | ours | both | only ours | only AnyEG |
|---|---|---|---|---|---|
| scalar_field_v1 | 3 | 5 | 3 | 2 | 0 |
| fuel | 156 | 331 | 147 | 184 | 9 |
| neghip | 595 | 903 | 430 | 473 | 165 |
| silicium | 263 | 703 | 263 | 440 | 0 |
| hydrogen_atom | 2,270 | 6,019 | 1,828 | 4,191 | 442 |

* *Only ours:* we link every two basins that touch, through their highest
  pass. AnyEG keeps a vertex only if its upper link falls into two or more
  pieces, a real piecewise-linear saddle. Most of our extra pairs are passes
  that fail that test (fuel: 165 of 184), and almost all are loop-closing
  saddles kept by the relief filter (fuel: 183 of 184), not merge saddles.
  On AnyEG's designed sample both extra links have persistence 0 (they join
  the background ramp), so `simplify` removes them. On `silicium` they have
  persistence about 0.8 of the value range: basins that touch in the zero
  background. Those are the deep valley passes the paper's p_hi threshold
  cuts.
* *Only AnyEG:* its arcs also start at neighbours *below* the saddle, and a
  saddle gets an arc to every basin among its neighbours, so degenerate
  saddles link three or more maxima (`hydrogen_atom`: 1,610 saddles). Of
  AnyEG's 442 extra pairs on `hydrogen_atom`, 315 exist only through such a
  downhill arc, and 74 are pairs our relief filter dropped.
* AnyEG has no persistence or simplification. Its two thresholds are
  hard-coded to `[0, 20000)`, so it keeps everything. It has no saturated
  persistence, no p_lo/p_hi, and no point clouds (meshes only).

**4. Our 6-neighbour grid makes false maxima.** Our `grid_graph` joins only
axis neighbours, so a ridge that runs diagonally is cut into separate peaks.
AnyEG's v1 sample (3 designed maxima on diagonal ridges, plus the background
ramp's corner maximum): 7 maxima with 6 neighbours, 4 with 14. With
rank values: `neghip` 900 vs 175, `hydrogen_atom` 6,184 vs 938, `nucleon` 301
vs 65. Basins agree for only 29–77 % of the voxels between the two grids
(`nucleon` 29 %, `fuel` 77 %).
TTK, TACHYON and AnyEG all use the 14-neighbour Freudenthal triangulation.
**Open:** switch `grid_graph` (and so the web files) to 14 neighbours? It
changes every volume result.

**5. GPU speed.** Our pipeline now has a `ComputeBackend` (`pipeline/backends.py`).
Sorting, steepest ascent, the passes and the CSR build run in torch, and the
union-find sweeps stay on the CPU. Results are bit-identical. Graph build
plus extremum graph, NumPy vs torch on a shared RTX 3090
(`benchmarks/backend_benchmark.py`): 32³ 0.03 vs 0.10 s (GPU slower), 64³ 0.30
vs 0.13 s, `hydrogen_atom` 128³ 2.9 vs 0.70 s, smooth 256³ field 43 vs 5.7 s,
kNN 10⁶ points 4.9 vs 1.2 s. The default `AutoBackend` therefore uses the GPU
from 100,000 vertices. AnyEG's own GPU modules take 0.13 s on
`hydrogen_atom`, and our full `extremum_graph` 0.35–0.55 s on the GPU. That
is not like for like: ours also computes persistence, relief and p* on the
CPU.

**Side effect of the backend change.** Saddles at the same height (one
vertex being the pass for several pairs of peaks) used to be ordered by
NumPy's unstable quicksort, which is arbitrary and cannot be reproduced on a
GPU. They are now kept in pair order (stable sort). Peaks, persistence and
regions are unchanged on all nine test inputs. `peak_parent` changed for
peaks whose two candidate parents have the same persistence (`ext_50d` 43 of
1,061, `neghip` 1 of 900), and `neghip` has one saddle row different
(2,627 in all). The files in `web/data/` were rebuilt with it on 2026-11-11. In
`neghip` this moved one label: two saddles sit at the same vertex (103487),
between peaks 6–21 and 21–23. The merge is now the one to the higher peak (6),
and the other closes a loop (its prominence went from 0.102 to 0.059). Both
labellings are valid for a tie. A browser check that assumed such a ridge at
threshold 0.1 now searches for a threshold with one.

**Compare mode in the viewer (2026-11-11).** AnyEG is exported for every
dataset where its graph fits the spine layout (≤ 3,000 nodes). On the kNN
point clouds its maxima and basins equal ours exactly (same graph, same order),
but its saddle test is far more permissive there. A kNN graph is not a
triangulation, so the "upper link in two or more pieces" test passes for most
candidates. Results: `cyclic_3d` 212 AnyEG saddles against our 23; `ext_10d`
13,328 saddles, 12,752 of them reaching three or more maxima (83k nodes, not
exported); `cyclic_10d` 27k nodes (not exported). On the volcano fields the linked
pairs are identical to ours (Jaccard 1.0); AnyEG just draws 48–57 saddles for
the 6 links. Design: `docs/extremum_graph_variants.md`.

---

## 2026-11-10 — the paper's volcano (Fig. 5): a breached rim still gives a ring

**What we did.** `generator/make_volcano_dataset.py` makes the "cycle of
hills" of the paper's Fig. 5 as 2D point clouds (30k points): a crater floor,
a rim with 6 hills, and a notch of depth b cut into the rim saddle at 30°.
The paper's rule (section 3.4): a saddle closer in value to its hills than to
the crater floor is ridge-like and keeps the ring (Fig. 5b); otherwise the rim
is really breached, the saddle is valley-like and is cut, and the ring becomes
a chain (Fig. 5a). `tests/check_volcano.py` runs our pipeline (k = 15, noise
threshold 0.02); the three datasets are also in the viewer.

| dataset | b | breach saddle: below its hills / above the floor | paper | ours, p_hi off | p_hi 0.25 | p_hi 0.30 | p_hi 0.45 |
|---|---|---|---|---|---|---|---|
| volcano_intact | 0 | 0.196 / 0.420 | ring | ring | ring | ring | ring |
| volcano_notched | 0.2 | 0.281 / 0.331 | ring | ring | **chain** | ring | ring |
| volcano_breached | 0.8 | 0.513 / 0.090 | chain | **ring** | chain | chain | chain |

Prototype sweep over b (same field): our persistence of the breach saddle is
0.196, 0.237, 0.279, 0.361, 0.440, 0.509, 0.551 for b = 0, 0.1, 0.2, 0.4, 0.6,
0.8, 0.95; the paper's rule switches from ridge to valley between b = 0.2 and
0.4. The relief of the breach saddle is 1.00 for every b.

**Why it matters.**
- **With p_hi off, our spine shows a closed ring even when the rim is breached
  almost to the crater floor.** This is the failure the paper's Fig. 5 is
  about. The paper decides ridge or valley per saddle from the minimum on the
  other side; we never look at the minima. Our loop-saddle persistence
  (min(f(a), f(b)) − f(s)) only says how far the saddle is below its hills, and
  our relief filter cannot help either: below the breach saddle the crater and
  the plain outside join, so its relief is 1.
- **p_hi fixes it only when set by hand and per dataset.** The breach's
  persistence (0.513) stands out against the other rim saddles (0.185–0.197),
  so any p_hi between about 0.28 and 0.51 gives the paper's answer for all
  three. But a p_hi just above the ordinary rim saddles (0.25) opens the
  notched rim, which the paper keeps: persistence alone cannot tell a deep
  notch from a breach, because only the crater floor separates them.

**Still open**
- [ ] The paper's automatic classification: per saddle, the persistence towards
      the minima (f(s) minus the higher of the two minima it separates below
      it, here the crater floor) compared with the persistence towards the
      maxima; a valley-like saddle is dropped from the maximum graph. The
      sublevel-set union-find of `_relief` already visits the saddles in the
      right order and could return it.

---

## 2026-11-10 — Ackley on kNN graphs: right peaks from k ≈ 10, extra diagonal links

**What we did.** The Ackley check below (`tests/check_ackley.py`) used grids
only. `tests/check_ackley_knn.py` repeats it on `knn_graph(points, k)` of N
uniform random points in [-1.5, 1.5]^d. Sampling makes spurious peaks, so
each graph is simplified at the middle of the persistence gap between the
3^d-th and the next peak (this uses the known answer, see "Still open").
Three seeds each; ranges are over the seeds.

| d | N | k | raw peaks | the 3^d peaks on the lattice | true links | diagonal links | centre degree |
|---|---|---|-----------|------------------------------|------------|----------------|---------------|
| 2 | 20k | 4 | 620–680 | no (no persistence gap) | 4–6 / 12 | 2–3 | – |
| 2 | 20k | 6 | 126–161 | yes | 11–12 / 12 | 0 | 4 |
| 2 | 20k | 10 | 16–24 | yes | 11–12 / 12 | 0 | 4 |
| 2 | 20k | 15, 25 | 9–12 | yes | 12 / 12 | 0 | 4 |
| 3 | 100k | 4 | ~3560 | no | 29–45 / 54 | 36–42 | – |
| 3 | 100k | 6 | 861–887 | yes | 54 / 54 | 60–65 | 6 |
| 3 | 100k | 10 | 88–96 | yes | 54 / 54 | 66–70 | 6 |
| 3 | 100k | 15 | 30–36 | yes | 54 / 54 | 72–74 | 6 |
| 3 | 100k | 25 | 27–28 | yes | 54 / 54 | 78–81 | 6 |
| 4 | 400k | 4, 6 | 4200–15700 | no | 179–211 / 216 | 409–574 | – |
| 4 | 400k | 10 | 539–558 | 2 of 3 seeds | 211–216 / 216 | 610–659 | 8 |
| 4 | 400k | 15, 25 | 86–157 | yes | 216 / 216 | 686–750 | 8 |

(Grid, for comparison: 3D 54 true + 36 diagonal, 4D 216 + 328.)

**Why it matters.**
- **Peaks are right once k is large enough**: k ≥ 6 in 2D and 3D, k ≥ 15 in 4D.
  Larger k also means fewer spurious peaks and a wider persistence gap. With
  k = 4 the spurious peaks are as persistent as the real ones and no
  threshold helps.
- **No true link is lost in 3D and 4D.** In 2D, 1 of 12 is missing in 2 of 15
  runs (k = 6 and 10). It is a loop saddle that the relief filter
  (`min_loop_relief = 0.5`) drops. With `--min-loop-relief 0` all 12 are
  always found, at the cost of 4 diagonal links.
- **The kNN graphs have more diagonal links than the grid, and p_hi cannot
  remove them all.** Grids only make edge–edge and face–face diagonals, whose
  persistence (0.21–0.22) is well above the true links' (≤ 0.112). kNN edges
  point in every direction, so they also make centre–edge, face–corner and
  centre–corner links. Breakdown for 3D, k = 15:

  | link type | count | persistence |
  |---|---|---|
  | true: centre–face, face–edge, edge–corner | 6, 24, 24 | 0.052–0.066, 0.087–0.098, 0.101–0.116 |
  | diagonal: centre–edge | 12 | 0.100–0.112 |
  | diagonal: face–corner, centre–corner | 22, 8 | 0.123–0.137, 0.127–0.135 |
  | diagonal: edge–edge, face–face | 22, 8 | 0.215–0.341, 0.225–0.325 |

  The 12 centre–edge links overlap the edge–corner ones, so the best single
  p_hi gets 12 links wrong in 3D for every k ≥ 10 (12–19 at k = 10) and
  38–88 in 4D.
- **`saddle_support` separates them much better.** Support is the number of
  kNN edges between the two regions. True links share a face of dimension
  d − 1, while diagonal basins only touch along a thinner set, so true links
  have far more edges across. The best single minimum support gets 0 wrong in
  3D for k ≥ 15 (one run: 1 at N = 400k), 2–7 at k = 10, and 2–14 in 4D for
  k ≥ 15. The cut is not a fixed number, though: it grows with N and k
  (3D, k = 15: about 160–230 at N = 25k, 600–750 at 100k, 2200–2800 at 400k).
- More points (3D, k = 10: N = 25k → 400k) give more raw peaks at a fixed k
  but do not change the link results much. k matters more than N.

**Still open**
- [ ] p_lo was set using the known answer (3^d). The largest jump in the
      persistence curve is at 3^d in only about half of the runs, so p_lo
      would have to be found by hand.
- [ ] A support-based link filter (support normalised by N and k, or by the
      region sizes) would remove most kNN diagonal links. It is not in the
      paper and has not been built.

---

## 2026-11-10 — saturated persistence p*, and the paper's cancellation partner

**What we did.** p* (section 3.4) is now computed for every saddle
(`ExtremumGraph.saddle_saturation`, exported as `saddles[i].saturation`) and
the viewer draws the paper's equation (3): the arcs of saddle s are shown when
p(s) <= p_hi and p*(s) >= p_lo, going to the saddle's own two peaks even when
those peaks are hidden. Links then run along the ridge through the peaks they
absorbed (checkbox "Keep the arcs of merged peaks", on by default).

**Three differences from the paper's Algorithm 1, on purpose.**

1. *Loop-saddle persistence.* The paper gives a loop saddle (both peaks
   already joined) the persistence |f(terminal) − f(s)|, measured against the
   current top of the merged group. We keep ours, min(f(a), f(b)) − f(s),
   measured against its own two peaks. Peak persistence and merge-saddle
   persistence agree exactly on all six viewer datasets either way (fuel has
   one tie in its 8-bit values). On Ackley the paper's version mixes true and
   diagonal links (3D: true 0.06–0.59, diagonal 0.50–0.61), while ours keeps
   them apart (true 0.06–0.11, diagonal 0.21–0.22), which is what lets p_hi
   cut the diagonal links.

2. *p\* is computed exactly, not with Algorithm 1's marking.* Algorithm 1
   marks the saddles on a path once, when a saddle is cancelled, but later
   cancellations reverse paths. With it, some drawn links had no ridge to the
   peak they join: on raw neghip, 14 of 366 hidden endpoints at t = 0.03, 39
   of 240 at 0.08 and 20 of 203 at 0.1. We use the paper's definition of p*
   ("the persistence of the last extremum that needed the arc") directly. At
   threshold t, a cancelled saddle is needed if it lies on the path from a
   drawn saddle's peak to the surviving peak of its tree. Going down in t, a
   needed saddle stays needed, so one sweep from high to low persistence
   (undoing the cancellations) gives p* for all saddles at the cost of
   Algorithm 1. Afterwards: 0 hidden endpoints without a ridge on any dataset
   or threshold we tried. This is checked in Python on the raw and simplified
   graphs, and in the browser on the fixtures (504 endpoints reached through
   ridges, 0 not).

3. *The peak a removed peak merges into.* Before this change, `simplify` merged
   a removed peak into the top of the group it joins (`peak_parent` from the
   merge-tree sweep, the "elder rule"). The paper cancels it into the peak
   across its saddle: REVERSE redirects its flow to the other terminal, which
   is its neighbour. The persistence values are the same, but the parent is
   often different: 765 of 900 raw peaks on neghip, 46 of 88 on fuel, 44 of 73
   on ext_10d. With the elder rule a removed peak could join a peak it does not
   touch, so the ridge (through its real neighbour) and the link disagreed.
   `peak_parent` is now the paper's partner. This changes regions and links of
   simplified graphs:

   | dataset | t | points that change region | links (old → new) |
   |---|---|---|---|
   | fuel | 0.02 | 84 % | 94 → 86 |
   | fuel | 0.1 | 89 % | 6 → 5 |
   | neghip | 0.02 | 25 % | 193 → 173 |
   | neghip | 0.1 | 26 % | 35 → 28 |
   | silicium | 0.1 | 30 % | 590 → 590 |
   | ext_10d | 0.05 | 18 % | 271 → 272 |
   | cyclic_3d / cyclic_10d | base | 0 % | 6 → 6 |

   Fuel's large share is its one huge background region, which now goes to the
   neighbouring peak instead of the global maximum. The unsimplified graph,
   all persistence values, the Ackley check and the 6-cycles are unchanged.

**Still open**
- [x] In the contour style the lobes follow the straight link from the
      surviving peak to the saddle, not the ridge; the ridge is only a thin line.
      Done: with p* on, a lobe whose saddle's own peak was merged away follows
      the ridge polyline (`ridgeRoute` in simplify.js, `route` in contours.js),
      with f running linearly in arc length and round joins at the bends.
- [ ] Most ridge arcs still have no lobe. On neghip at t = 0.1 only 1 of the
      28 links runs through a merged peak; the 39 ridge arcs are 19 merged
      saddles, 9 duplicate links (a second saddle between two peaks that
      already have a link, 8 of them through merged peaks) and 11 saddles with
      p >= t whose two peaks merged into the same peak (loops onto one peak,
      like the volcano rim). `simplify` drops the last two kinds, so they are
      drawn as thin lines with no saddle marker and no lobe. Fuel at 0.1:
      2 of 5 links routed; 19 + 3 + 32. Giving them lobes means making them
      nodes of the simplified graph, as in the paper.
- [ ] Two saddles between the same pair of surviving peaks: `simplify` keeps
      the highest, but equation (3) draws the arcs of both. The viewer follows
      equation (3), so such a pair shows two paths.

---

## 2026-11-10 — is our extremum graph the paper's? Ackley says: same peaks, extra links

**What we did.** The paper (Correa et al. 2011, Fig. 13a) states a checkable
result for Ackley's function: the 2D–5D versions have 3^d minima (a 3x3x…
lattice, global minimum at the centre) and the centre links to 2d of them. We
sampled -Ackley on [-1.5, 1.5]^d grids (301², 81³, 41⁴, 25⁵ points), so the
minima become maxima, ran `extremum_graph` on the grid graph and compared with
the lattice. Script: `tests/check_ackley.py`.

| d | peaks (expect 3^d) | at the lattice points | true lattice links found | extra links | centre degree (expect 2d) |
|---|--------------------|-----------------------|--------------------------|-------------|---------------------------|
| 2 | 9                  | yes                   | 12 of 12                 | 0           | 4                         |
| 3 | 27                 | yes                   | 54 of 54                 | 36          | 6                         |
| 4 | 81                 | yes                   | 216 of 216               | 328         | 32                        |
| 5 | 243                | yes                   | 810 of 810               | 808         | 130                       |

**Why it matters.** The peaks, their count and their positions are exactly
right, with no simplification needed, and no true link is missing. What differs
from the paper is the extra links, which join lattice points that are 2 or more
steps apart (diagonals). They exist because the axis-aligned grid graph makes
two diagonal basins touch, so `_passes` reports a pass between them. The paper
removes them with its second threshold, **p_hi** ("variation"): saddles with
persistence above p_hi are dropped. We have only the noise threshold (p_lo).
The extra links have a larger saddle persistence than the true ones, so p_hi
would work, but the gap closes with dimension:

| d | true links, saddle persistence | diagonal links, saddle persistence |
|---|--------------------------------|------------------------------------|
| 3 | 0.060 – 0.112                  | 0.214 – 0.222 (clean gap)          |
| 4 | 0.041 – 0.098                  | 0.087 – 0.193 and 0.195 – 0.197 (overlap at 0.087–0.098) |

We did not compare the real volumes (neghip, fuel) link by link, because the
paper gives no list of their peaks or links. Qualitatively, neghip at
threshold 0.1 gives 23 peaks and 35 saddles (28 since the parent change
above) with two mirror-symmetric
clusters, which matches the shape of Fig. 9; this is a visual match, not a test.

**Done since:** p_hi is implemented (`ExtremumGraph.simplify(threshold, variation=...)`,
the JS port, a slider and the paper's red curve in the viewer). The 3D result
above is what it does on the lattice: a p_hi between 0.12 and 0.21 keeps exactly
the 54 true links.

**Still open**
- [x] The paper's saturated persistence p* — done, see the entry above.
- [ ] Ackley 4D overlaps: p_hi alone will not separate every diagonal link
      (true 0.041–0.098, diagonal 0.087–0.193).
- [x] The kNN graphs of point clouds were not checked against a known lattice;
      Ackley was only run on grids. Done, see "Ackley on kNN graphs" above.

---

## 2026-11-10 — spine layout: fine for rings, many crossings for loopy graphs

**What we saw.** `spine_layout` (PCA start, then stress majorisation on
distances in the original space) on simplified graphs:

| field        | peaks | saddles | stress (PCA → final) | crossings |
|--------------|-------|---------|----------------------|-----------|
| cyclic_3d    | 6     | 6       | 0.0075 → 0.0045      | 0         |
| cyclic_10d   | 6     | 6       | 0.196 → 0.116        | 0         |
| fuel         | 6     | 6       | 0.021 → 0.009        | 0         |
| neghip       | 23    | 35      | 0.294 → 0.222        | 28        |
| silicium     | 114   | 590     | 0.257 → 0.224        | 4,908     |
| ext_10d      | 24    | 271     | 0.523 → 0.335        | 12,080    |

**Why it matters.** Refinement always helps, but it only trades distance
error. When most saddles close loops (silicium: 477 of 590, ext_10d: 248 of
271) the graph is not planar in any layout that keeps distances, and the
crossing count reaches thousands. This is the problem feature 5 (fewer
crossings, level of detail) has to solve. The two lattice-like and the
high-d graphs are the test cases.

**Still open**
- [ ] A crossing-aware term or a post-pass (e.g. move saddles to reduce crossings).
- [ ] Layout is only as good as straight-line distance in d dimensions; try
      graph (shortest-path) distances for the high-d sets.
- [ ] The stress is computed on the simplified graph; the layout should stay
      stable when the threshold slider changes.

---

## 2026-11-09 — building the kNN graph after dimensionality reduction does not help

**What we tried.** `pipeline/dim_reduction.py` reduces the points (PCA, random
projection, Isomap, t-SNE, ...) and builds the kNN graph in the embedding
(`reduced_knn_graph`), keeping the original field values. k=20, simplify
threshold 0.01 for `cyclic_10d` and 0.02 for the others.

| dataset    | method           | max degree | peaks after simplify | saddles |
|------------|------------------|------------|----------------------|---------|
| cyclic_10d | none             | 73    | **6** (correct 6-cycle) | 6     |
| cyclic_10d | PCA → 2          | 34    | 6                    | 8       |
| cyclic_10d | PCA → 3          | 39    | 6                    | 9       |
| cyclic_10d | random proj. → 3 | 35    | 2,265                | 17,329  |
| cyclic_10d | Isomap → 3       | 43    | 1,246                | 7,730   |
| cyclic_10d | t-SNE → 2        | 37    | 2,159                | 6,911   |
| ext_10d    | none             | 56    | 40                   | 738     |
| ext_10d    | PCA → 2 / t-SNE → 2 | 33 / 40 | 1,578 / 1,518     | 5,540 / 5,084 |
| ext_50d    | none             | 1,149 | 163                  | 12,251  |
| ext_50d    | PCA → 2 / t-SNE → 2 | 34 / 33 | 1,133 / 1,058     | 2,097 / 1,985 |
| smooth_20d | none             | 145   | 1,434                | 187,667 |
| smooth_20d | PCA → 2 / t-SNE → 2 | 33 / 34 | 1,831 / 1,866     | 6,456 / 6,509 |

**Why it matters.** Reduction removes the hubs (max degree drops to about 35
everywhere), but the field values come from the full space. Points that land
next to each other in the embedding can have very different values, so the
field looks like noise on the new graph: thousands of small peaks that
persistence simplification cannot remove. PCA only comes close on
`cyclic_10d`, because there the field changes mainly in the (x0, x1)
plane, and even there it adds 2 to 3 false saddles. The `ext_*` and
`smooth_20d` fields depend on every coordinate, so no 2D or 3D embedding
can keep them a clean function.

**Conclusion.** Use the reducers for *drawing* (the 2D scatterplot of
high-d data, the PCA start of the spine layout), not for building the
graph that the extremum graph is computed on.

**Still open**
- [ ] Hub fixes that keep the original space: cap the degree, or use
      mutual-proximity / local-scaling distances.
- [ ] Try PCA with enough components to keep, say, 95% of the variance
      (`n_components=0.95`) instead of 2 or 3.

---

## 2026-11-09 — extremum graph: false saddles around minima, and sparse high-d data

**What we saw.** The first version of `extremum_graph` found the right peaks
on `cyclic_2d` (k=20) but 13 saddles instead of 6. Six were the ring's true
saddles (value 0.953, radius 2.5, matching `truth.json`). Seven were at the
centre of the ring, where all six regions meet at the bottom of the bowl:
regions whose peaks are not neighbours touch there, so the pass between them
looks like a saddle. In 3D this linked all 15 pairs of peaks.

**What we did.** A saddle that only closes a loop (so it is not needed to
keep the peaks connected) is kept only if its *relief* is at least 0.5. Relief
is how far the valley below the saddle goes: real ring saddles join valleys
that run down to the field minimum (relief 1.0 on every ring dataset), the
centre passes sit inside one bowl (relief at most 0.17 in 2D, 0.15 in 3D and
0.26 in 10D for k from 10 to 80). A plain merge-tree sweep cannot be used for
this: it gives only 5 saddles for 6 peaks and never finds the loop-closing one.

**Result.** With `simplify(0.04)`, `cyclic_2d` gives exactly the 6-cycle for
k from 10 to 40, `cyclic_3d` for k from 12 to 40, and `cyclic_10d` (threshold
0.01) for k from 20 to 80.

**Still open**
- [ ] At k=8 (and k=10 in 3D) a few extra saddles remain between peaks that
      are not neighbours, mostly in sparse regions far from the data. The relief
      filter does not catch them.
- [ ] Only the highest saddle between two peaks is reported. Two true saddles
      between the same two peaks appear as one link.
- [ ] `ext_10d`, `ext_50d` and `ext_100d` cannot be checked against their
      designed maxima: samples barely reach the bumps (0 or 1 samples within
      two bump widths of a maximum in 10D, none in 50D and 100D; nearest sample
      to a centre is 2.5 to 3.8 away in 10D, 17 to 20 in 50D, about 30 in
      100D). The `cyclic_*` datasets are the high-d test. We have not yet run
      the hub check from the entry below on the extremum graph.

---

## 2026-11-08 — kNN graphs get lopsided ("hubs") in high dimensions

**What we saw.** In the undirected kNN graph (`knn_graph(points, k)`, union
rule), most points have about k neighbours. In high dimensions, though, a
few points become neighbours of hundreds of others, and many points are
nobody's neighbour. Measured with k = 10 on the generator datasets:

| dataset    | d   | N       | mean degree | max degree | points in no one's kNN | pieces with `mode="mutual"` |
|------------|-----|---------|-------------|------------|------------------------|-----------------------------|
| ext_2d_small | 2   | 5,000   | 11.4 | 18  | 0.0%  | 1      |
| ext_3d     | 3   | 20,000  | 11.6 | 20  | 0.0%  | 1      |
| ext_10d    | 10  | 50,000  | 12.8 | 32  | 0.1%  | 51     |
| cyclic_10d | 10  | 100,000 | 14.5 | 36  | 1.8%  | 2,907  |
| smooth_20d | 20  | 50,000  | 14.2 | 81  | 1.1%  | 657    |
| ext_50d    | 50  | 100,000 | 15.7 | **592** | 5.7%  | 7,095  |
| ext_100d   | 100 | 100,000 | 16.4 | **470** | 10.1% | 12,838 |

"Points in no one's kNN" means the point appears in no other point's list of
k nearest neighbours. Under the union rule such a point is still connected
through its own k neighbours.

This is a known effect of high dimensions, called *hubness*: points near the
centre of the data end up close to almost everything.

**Why it matters for the extremum graph.**
- A hub joins points that are far apart in the field. If a hub sits between
  two peaks, the two peaks can look directly connected (a fake saddle or
  edge), or a small peak can be absorbed into a bigger one.
- Peak and saddle detection compares each point with its neighbours. A hub
  with 500 neighbours is almost never a local maximum, and a point nobody
  links to has fewer chances to be compared.
- **Don't use `mode="mutual"` in high dimensions.** It splits the graph into
  thousands of pieces, and each piece would produce its own fake maximum.
  The default (`"union"`) is connected on every dataset.

**Still to check**
- [ ] When we compute the extremum graph, check whether wrong or extra
      edges pass through high-degree points. The `cyclic_*` datasets have a
      known answer (a 6-cycle), so they are the test case.
- [ ] How results change with k (try 5, 10, 20, 40) on `cyclic_10d` and
      `ext_50d`.
- [ ] Possible fixes if hubs cause trouble (none tried yet): cap each
      point's degree, scale distances to reduce hubness (e.g. mutual
      proximity or local scaling), or build the graph after PCA reduces the
      dimension (tried 2026-11-09: removes hubs but breaks the field, see above).

**Reproduce**

```python
import numpy as np
from pipeline.data_loader import load_dataset
from pipeline.neighbor_graph import knn_graph, knn_indices

ds = load_dataset("ext_100d")
g = knn_graph(ds.points, k=10)
print(g)                                   # degree min/mean/max
indeg = np.bincount(knn_indices(ds.points, 10).ravel(), minlength=ds.num_points)
print((indeg == 0).mean())                 # share of points in no one's kNN
```
