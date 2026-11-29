# Loss landscape with more models than a grid can handle

## Step 1: in 5-D, do 20,000 random samples with k = 15 agree with the reference?

`cnn_m6_e30` (6 independent SmallCNNs, 5-D subspace, same box). New: 20,000 points uniform in the box, f = −log L, kNN graph k = 15, unsimplified extremum graph. **There is no 5-D grid**: the reference is the existing viewer dataset (65,536 Sobol points, kNN k = 30), the same graph Exp. 1 used.

```
python3 -m landscape.merge_test scattered5d
python3 -m landscape.merge_test report
```

| | reference (65,536 Sobol, k = 30) | new (20,000 uniform, k = 15) |
|---|---|---|
| peaks (unsimplified) | 7 | 19 |
| saddles | 20 | 79 |
| models in distinct basins | 6 of 6 | 6 of 6 |
| extremum graph time | 1.38 s | 0.18 s |

Saddle barrier per pair (training-loss units, same definition as the merge test):

| pair | reference | new | difference | relative |
|---|---|---|---|---|
| 0–1 | 1.6571 | 1.9103 | 0.2531 | +15.3% **> 10%** |
| 0–2 | 1.8262 | 1.8403 | 0.0141 | +0.8% |
| 0–3 | 1.8849 | 1.9440 | 0.0592 | +3.1% |
| 0–4 | 1.9826 | 2.0134 | 0.0308 | +1.6% |
| 0–5 | 1.7784 | 1.9043 | 0.1259 | +7.1% |
| 1–2 | 1.9560 | 2.0302 | 0.0742 | +3.8% |
| 1–3 | 1.8553 | 1.9387 | 0.0834 | +4.5% |
| 1–4 | 1.5125 | 1.5850 | 0.0725 | +4.8% |
| 1–5 | 1.6716 | 1.7508 | 0.0792 | +4.7% |
| 2–3 | 1.7751 | 1.8400 | 0.0650 | +3.7% |
| 2–4 | 1.7647 | 1.8770 | 0.1123 | +6.4% |
| 2–5 | 1.6811 | 1.8301 | 0.1490 | +8.9% |
| 3–4 | 1.8712 | 1.8225 | -0.0486 | -2.6% |
| 3–5 | 1.7365 | 1.7490 | 0.0125 | +0.7% |
| 4–5 | 1.7047 | 1.8289 | 0.1242 | +7.3% |

Largest disagreement: +15.3% (pairs over 10%: 0–1). Measured at the join level (merge tree) instead: largest +11.1%, 3 pairs over 10%.

Sampling 20,000 points took 128.0 s on one NVIDIA GeForce RTX 3090; the kNN graph 0.04 s and the extremum graph 0.18 s (Intel(R) Xeon(R) Platinum 8260L CPU @ 2.30GHz, 96 threads).

**Stopped here.** The check disagrees by more than 10% on a pair, so step 2 (11 models, 10-D) and its merge test were not run, as agreed. The code for it is ready (`python3 -m landscape.merge_test tend`: reuses the 6 independent models of `cnn_m6_e30` and 5 spawned ones of `cnn_m6_e30_spawn2`, nothing retrained).

## What it means

With 20,000 samples and k = 15 the 5-D graph finds every model in its own basin, but it has 19 peaks instead of 7 and its barriers are higher than the reference's on 14 of 15 pairs, by up to +15.3%. Fewer samples and fewer neighbours give a graph that misses the lowest passes, so it overstates barriers. A 10-D subspace with the same 20,000 samples would be far sparser, so we expect it to do worse, not better (not measured).

