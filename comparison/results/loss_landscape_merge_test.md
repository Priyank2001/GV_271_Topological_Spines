# Loss landscape: do saddle barriers predict whether two models can be merged?

## What was run

Four sets of trained SmallCNNs (CIFAR-10, same recipe: 30 epochs SGD, weight decay 5e-4): `cnn_m4_e30` and `cnn_m6_e30` (4 and 6 independent runs) and `cnn_m4_e30_spawn2` and `cnn_m6_e30_spawn2` (4 and 6 children of one parent trained 2 epochs). The two datasets you named hold independent runs only, so the spawned pairs come from their `_spawn2` twins.

* **Landscape**: L = cross-entropy on 2,000 fixed training images + weight decay, in the affine subspace through the models' weights (box = the models' bounding box + 30% per side); f = −log L.
* **Graph**: the unsimplified extremum graph of f. 3-D: the 49³ Freudenthal grid (the samples the accuracy study used). 5-D: no grid exists, so the viewer dataset's 65,536 Sobol samples with kNN k = 30.
* **Saddle barrier**: L at the saddle on the graph's arc that links the two models' basins − the higher of the two models' L. A model's basin is the region of the sample nearest to it. Every pair here has such an arc.
* **Straight-line barrier**: highest L at 50 evenly spaced points from A to B − the higher model L.
* **Merged model**: (θ_A + θ_B)/2, tested on the full CIFAR-10 test set (10,000 images); A and B tested the same way. The network has **no batch norm** (no normalisation layers at all; the code checks this), so there were no batch-norm statistics to recompute.

Commands (from the repo root, `/usr/bin/python3`, one GPU):

```
python3 -m landscape.merge_test exp1      # this table
python3 -m landscape.merge_test grids     # half-resolution grid check
python3 -m landscape.merge_test paths     # loss along the graph's path
python3 -m landscape.merge_test report    # writes this file and the plot
```

Hardware: NVIDIA GeForce RTX 3090, Intel(R) Xeon(R) Platinum 8260L CPU @ 2.30GHz, torch 2.4.0+cu121. Extremum graphs took 0.6 s (m4, 117,649 points), 0.05 s (m4 spawn, 117,649 points), 1.32 s (m6, 65,536 points), 1.29 s (m6 spawn, 65,536 points). The whole `exp1` command ran in under a minute.

## Table

Barriers in training-loss units; accuracies on the test set.

| set | pair | kind | saddle barrier | straight-line barrier | acc A | acc B | acc merged |
|---|---|---|---|---|---|---|---|
| m4 | 0–1 | independent | 1.7937 | 2.1181 | 0.8573 | 0.8523 | 0.1350 |
| m4 | 0–2 | independent | 1.9351 | 2.1457 | 0.8573 | 0.8578 | 0.1344 |
| m4 | 0–3 | independent | 2.1617 | 2.2294 | 0.8573 | 0.8547 | 0.1109 |
| m4 | 1–2 | independent | 2.0096 | 2.1741 | 0.8523 | 0.8578 | 0.1246 |
| m4 | 1–3 | independent | 2.0428 | 2.1064 | 0.8523 | 0.8547 | 0.1268 |
| m4 | 2–3 | independent | 1.9110 | 2.0731 | 0.8578 | 0.8547 | 0.1495 |
| m4 spawn | 0–1 | spawned | 0.0277 | 0.0290 | 0.8591 | 0.8557 | 0.8495 |
| m4 spawn | 0–2 | spawned | 0.0207 | 0.0258 | 0.8591 | 0.8600 | 0.8468 |
| m4 spawn | 0–3 | spawned | 0.0283 | 0.0298 | 0.8591 | 0.8560 | 0.8472 |
| m4 spawn | 1–2 | spawned | 0.0238 | 0.0268 | 0.8557 | 0.8600 | 0.8477 |
| m4 spawn | 1–3 | spawned | 0.0266 | 0.0285 | 0.8557 | 0.8560 | 0.8450 |
| m4 spawn | 2–3 | spawned | 0.0444 | 0.0446 | 0.8600 | 0.8560 | 0.8432 |
| m6 | 0–1 | independent | 1.6571 | 2.4117 | 0.8558 | 0.8509 | 0.1088 |
| m6 | 0–2 | independent | 1.8262 | 2.0324 | 0.8558 | 0.8551 | 0.1437 |
| m6 | 0–3 | independent | 1.8849 | 2.1671 | 0.8558 | 0.8563 | 0.1445 |
| m6 | 0–4 | independent | 1.9826 | 2.2291 | 0.8558 | 0.8565 | 0.1053 |
| m6 | 0–5 | independent | 1.7784 | 2.0118 | 0.8558 | 0.8540 | 0.1125 |
| m6 | 1–2 | independent | 1.9560 | 2.2228 | 0.8509 | 0.8551 | 0.1067 |
| m6 | 1–3 | independent | 1.8553 | 2.0658 | 0.8509 | 0.8563 | 0.1311 |
| m6 | 1–4 | independent | 1.5125 | 1.9491 | 0.8509 | 0.8565 | 0.1361 |
| m6 | 1–5 | independent | 1.6716 | 1.9223 | 0.8509 | 0.8540 | 0.1476 |
| m6 | 2–3 | independent | 1.7751 | 2.0787 | 0.8551 | 0.8563 | 0.1565 |
| m6 | 2–4 | independent | 1.7647 | 2.2440 | 0.8551 | 0.8565 | 0.1393 |
| m6 | 2–5 | independent | 1.6811 | 1.9929 | 0.8551 | 0.8540 | 0.1419 |
| m6 | 3–4 | independent | 1.8712 | 2.2178 | 0.8563 | 0.8565 | 0.1308 |
| m6 | 3–5 | independent | 1.7365 | 1.9735 | 0.8563 | 0.8540 | 0.1403 |
| m6 | 4–5 | independent | 1.7047 | 1.9700 | 0.8565 | 0.8540 | 0.1611 |
| m6 spawn | 0–1 | spawned | 0.0210 | 0.0217 | 0.8512 | 0.8544 | 0.8462 |
| m6 spawn | 0–2 | spawned | 0.0139 | 0.0168 | 0.8512 | 0.8534 | 0.8496 |
| m6 spawn | 0–3 | spawned | 0.0351 | 0.0341 | 0.8512 | 0.8561 | 0.8452 |
| m6 spawn | 0–4 | spawned | 0.0163 | 0.0162 | 0.8512 | 0.8574 | 0.8502 |
| m6 spawn | 0–5 | spawned | 0.0181 | 0.0194 | 0.8512 | 0.8555 | 0.8471 |
| m6 spawn | 1–2 | spawned | 0.0175 | 0.0174 | 0.8544 | 0.8534 | 0.8487 |
| m6 spawn | 1–3 | spawned | 0.0253 | 0.0251 | 0.8544 | 0.8561 | 0.8457 |
| m6 spawn | 1–4 | spawned | 0.0243 | 0.0236 | 0.8544 | 0.8574 | 0.8475 |
| m6 spawn | 1–5 | spawned | 0.0256 | 0.0269 | 0.8544 | 0.8555 | 0.8438 |
| m6 spawn | 2–3 | spawned | 0.0303 | 0.0296 | 0.8534 | 0.8561 | 0.8471 |
| m6 spawn | 2–4 | spawned | 0.0199 | 0.0206 | 0.8534 | 0.8574 | 0.8490 |
| m6 spawn | 2–5 | spawned | 0.0175 | 0.0177 | 0.8534 | 0.8555 | 0.8510 |
| m6 spawn | 3–4 | spawned | 0.0345 | 0.0351 | 0.8561 | 0.8574 | 0.8449 |
| m6 spawn | 3–5 | spawned | 0.0293 | 0.0228 | 0.8561 | 0.8555 | 0.8446 |
| m6 spawn | 4–5 | spawned | 0.0267 | 0.0283 | 0.8574 | 0.8555 | 0.8517 |

## Plot

![saddle barrier vs merged accuracy](loss_landscape_merge_test.png)

## Spearman correlation with merged-model accuracy

| pairs | n | saddle barrier ρ (p) | straight-line barrier ρ (p) | join level ρ (p) |
|---|---|---|---|---|
| all | 42 | -0.88 (9e-15) | -0.89 (2e-15) | -0.81 (6e-11) |
| independent | 21 | -0.46 (0.04) | -0.62 (0.003) | -0.00 (1) |
| spawned | 21 | -0.61 (0.003) | -0.52 (0.02) | -0.50 (0.02) |

*Join level* = the same barrier measured where the two basins first join over all saddles (the merge tree), instead of on the direct arc. It is listed only because it went against expectation.

## Checks

### Grid resolution (3-D)

**m4, 25³ vs 49³**: 5 peaks (49³: 4), 8 saddles (49³: 6). Largest change of a saddle barrier, either direction: 1.2%; pairs that lost their direct arc: 2.

| pair | 49³ | 25³ | change |
|---|---|---|---|
| 0–1 | 1.7937 | 1.8158 | +1.2% |
| 0–2 | 1.9351 | 1.9243 | -0.6% |
| 0–3 | 2.1617 | 2.1377 | -1.1% |
| 1–2 | 2.0096 | – | – |
| 1–3 | 2.0428 | 2.0441 | +0.1% |
| 2–3 | 1.9110 | – | – |

**m4 spawn, 25³ vs 49³**: 4 peaks (49³: 4), 6 saddles (49³: 6). Largest change of a saddle barrier, either direction: 1.5%; pairs that lost their direct arc: 0.

| pair | 49³ | 25³ | change |
|---|---|---|---|
| 0–1 | 0.0277 | 0.0273 | -1.4% |
| 0–2 | 0.0207 | 0.0204 | -1.5% |
| 0–3 | 0.0283 | 0.0287 | +1.2% |
| 1–2 | 0.0238 | 0.0239 | +0.5% |
| 1–3 | 0.0266 | 0.0267 | +0.2% |
| 2–3 | 0.0444 | 0.0443 | -0.2% |

The double-resolution grid (97³ = 912,673 points per set) was **not run**: about 97 minutes of GPU time per set at the measured speed (20,000 points in 128 s on one RTX 3090). It waits for a go-ahead.

### Loss along the graph's path (the 3 pairs with the lowest saddle barrier)

The graph's arcs from the saddle up to each peak (steepest ascent), then on to the model itself; 100 points from the saddle to each model, the loss computed in float64.

| set | pair | barrier the graph reports | true highest loss on the path − higher model loss | difference |
|---|---|---|---|---|
| m6 spawn | 0–2 | 0.01388 | 0.01399 | +0.00011 (+0.8%) |
| m6 spawn | 0–4 | 0.01628 | 0.01642 | +0.00014 (+0.8%) |
| m6 spawn | 2–5 | 0.01748 | 0.01755 | +0.00006 (+0.4%) |

The saddle's loss in float64 vs the float32 value the graph used: largest difference 1.8e-08.

## What it means

1. Both barriers split the pairs into two clean groups: every independent pair has a saddle barrier of at least 1.51 and a merged model at 10.5–16.1% (near chance), while every spawned pair has a barrier of at most 0.044 and a merged model at 84.3–85.2%, against 85.1–86.0% for the models alone.
2. **The saddle barrier predicts merge success about the same as the straight-line barrier, not better**: Spearman ρ = -0.88 vs -0.89 over all 42 pairs. Inside a group the two trade places (independent -0.46 vs -0.62; spawned -0.61 vs -0.52, 21 pairs each), which with so few pairs is not a clear difference either way.
3. Against expectation, the barrier where the basins first join (the merge tree) predicts worse than the direct arc's saddle (ρ = -0.81; -0.00 among independent pairs), because many pairs share one join level. Also against expectation, on 3 of 42 pairs (m6 spawn 0–4, m6 spawn 1–2, m6 spawn 3–5) even the join level is above the straight-line barrier; the straight line is a real path, so there the graph missed a lower route. (The direct saddle is above the straight line on 7 pairs, which only says the direct arc is not the lowest route.)
4. The graph's numbers themselves are stable: halving the 3-D grid moves barriers by at most 1.5%, and the true loss along the graph's path is at most 0.8% above the barrier it reports.

