# Underfitted, good and overfitted networks: width and height of the loss basin

`python3 -m landscape.sharpness_study train|sample|analyse|plot|export` (`landscape/sharpness_study.py`). Figures: `loss_landscape_sharpness_hero.png` (MNIST), `loss_landscape_sharpness_datasets.png`, `loss_landscape_sharpness_metrics.png`; numbers: `loss_landscape_sharpness.json`; viewer entry `loss_sharpness_mnist`.

## Setting

- Each task: a small training set with 15.0% of its labels replaced by a wrong class, a clean validation split and a clean test split. One network per task, plain SGD (momentum 0.9, constant lr, batch 64, **no weight decay, no augmentation**), trained far past memorising the wrong labels.
- Stages: **underfit** = the first epoch whose validation loss has come 25% of the way down from its initial value to its minimum; **good** = lowest validation loss (early stopping); **overfit** = last epoch.
- Landscapes: f = -log L at theta + a d1 + b d2, (a, b) in [-1, 1]^2. `plane`: filter-normalised random directions (Li et al. 2018; seed 0 for every stage), immune to Dinh et al.'s weight rescaling. `hessian`: the top-2 eigenvectors of the filter-normalised Hessian D H D (D = row norms), scaled to the norm of a filter-normalised direction. **f_train** (CE on the noisy training set, what SGD minimised) and **f_test** (CE on the clean test set) on the same points.
- Widths: share of the 65x65 grid with L <= L_min + 0.1 (resp. + 0.25), L_min the lowest L in the box; this is the area of the spine's inner contours at those levels (the spine draws, per level c, the part of the peak's region above c). `x2`: L <= 2 L_min (scale-free).
- Sharpness: lambda_max of the Hessian H of the training loss and of D H D (Lanczos on exact Hessian-vector products, float64); `curv` = (L_aa + L_bb) / 2 at the centre of the plotted plane (finite differences).
- Stress tests on the clean test set: per-tensor symmetric INT8 / INT4 quantisation of every weight matrix; filter-wise Gaussian weight noise (each row moves by sigma x its norm in expectation; mean of 20 draws); Gaussian input noise with std 0.5 x each feature's std.
- Extremum graph: kNN (k = 15) on 8,192 Sobol points, checked on the 65x65 PL grid; noise = persistence < 0.01 in -log L.

## Tasks

| task | params | train / val / test | wrong labels | underfit / good / overfit epoch |
|---|---|---|---|---|
| MNIST, MLP 784-64-64-10 | 55,050 | 2,000 / 1,000 / 10,000 | 293 | 1 / 11 / 300 |
| MNIST, logistic regression 784-10 (convex) | 7,850 | 2,000 / 1,000 / 10,000 | 293 | 1 / 37 / 1500 |
| sklearn digits 8x8, MLP 64-64-64-10 | 8,970 | 1,000 / 300 / 497 | 171 | 4 / 51 / 600 |
| PBMC 3k cell types, MLP 30-64-64-8 | 6,664 | 1,300 / 400 / 938 | 195 | 3 / 97 / 600 |
| MNIST, MLP 784-64-64-10, clean labels (control) | 55,050 | 2,000 / 1,000 / 10,000 | 0 | 1 / 11 / 300 |

## MNIST, MLP 784-64-64-10

| | Underfitted | Good enough (flat) | Overfitted (sharp) |
|---|---|---|---|
| epoch | 1 | 11 | 300 |
| train loss / acc (noisy labels) | 1.7400 / 50.6% | 0.6321 / 83.8% | 0.0004 / 100.0% |
| test loss / acc (clean) | 1.615 / 56.4% | 0.500 / 86.8% | 1.148 / 80.2% |
| gap L_test - L_train | -0.125 | -0.132 | +1.147 |
| plane, f_train: width +0.1 / +0.25 / x2 | 29.9% / 72.8% / 100.0% | 16.2% / 35.8% / 71.8% | 9.6% / 14.2% / 0.6% |
| plane, f_test: width +0.1 / +0.25 / x2 | 25.8% / 64.6% / 100.0% | 15.8% / 34.7% / 59.2% | 2.5% / 5.8% / 21.2% |
| plane, train L min / median / max | 1.7380 / 1.90 / 2.5 | 0.6321 / 1.02 / 3.0 | 0.0004 / 2.79 / 18.1 |
| plane, test L min / median / max | 1.613 / 1.80 / 2.4 | 0.500 / 0.90 / 3.0 | 1.147 / 4.56 / 19.5 |
| Hessian plane, f_train: width +0.1 / x2 | 3.8% / 75.7% | 2.0% / 11.6% | 0.9% / 0.0% |
| lambda_max (H) / (D H D) | 8.37 / 3.0 | 17.13 / 11.3 | 0.68 / 1.2 |
| curv in the random plane | 0.602 | 0.925 | 0.086 |
| |grad| / weight norm | 0.706 / 6.9 | 1.026 / 8.8 | 0.001 / 14.9 |
| INT8 / INT4 accuracy drop | +0.01 / +0.77 pt | -0.01 / -0.21 pt | -0.04 / +0.08 pt |
| weight noise drop, sigma 0.05 / 0.1 / 0.2 / 0.4 | +0.1 / +0.3 / +0.7 / +1.9 pt | +0.0 / +0.1 / +0.7 / +3.5 pt | +0.2 / +0.8 / +2.4 / +9.4 pt |
| rise of L_train under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | 0.0002 / 0.0015 / 0.0075 / 0.0330 | 0.0012 / 0.0052 / 0.0221 / 0.0968 | 0.0001 / 0.0006 / 0.0087 / 0.2526 |
| rise of L_test under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | 0.0001 / 0.0014 / 0.0079 / 0.0365 | 0.0010 / 0.0048 / 0.0217 / 0.0982 | 0.0110 / 0.0398 / 0.1554 / 0.6952 |
| input noise (0.5 sd): acc / drop | 55.5% / +0.9 pt | 84.5% / +2.3 pt | 71.9% / +8.3 pt |
| graph f_train: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |
| graph f_test: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |

## MNIST, logistic regression 784-10 (convex)

| | Underfitted | Good enough (flat) | Overfitted (sharp) |
|---|---|---|---|
| epoch | 1 | 37 | 1500 |
| train loss / acc (noisy labels) | 1.4172 / 64.2% | 0.8346 / 80.2% | 0.2075 / 96.6% |
| test loss / acc (clean) | 1.156 / 75.3% | 0.587 / 85.9% | 1.116 / 69.2% |
| gap L_test - L_train | -0.261 | -0.248 | +0.909 |
| plane, f_train: width +0.1 / +0.25 / x2 | 69.8% / 99.6% / 100.0% | 55.0% / 98.3% / 100.0% | 2.8% / 6.7% / 5.7% |
| plane, f_test: width +0.1 / +0.25 / x2 | 66.5% / 98.5% / 100.0% | 54.3% / 97.4% / 100.0% | 2.6% / 6.3% / 27.9% |
| plane, train L min / median / max | 1.4161 / 1.49 / 1.7 | 0.8346 / 0.93 / 1.2 | 0.2075 / 2.18 / 6.3 |
| plane, test L min / median / max | 1.150 / 1.22 / 1.5 | 0.585 / 0.68 / 1.0 | 1.115 / 3.08 / 7.6 |
| Hessian plane, f_train: width +0.1 / x2 | 18.4% / 100.0% | 12.6% / 88.9% | 0.5% / 1.3% |
| lambda_max (H) / (D H D) | 28.38 / 9.5 | 17.91 / 14.3 | 9.23 / 242.4 |
| curv in the random plane | 0.222 | 0.272 | 5.230 |
| |grad| / weight norm | 1.201 / 1.9 | 0.187 / 2.7 | 0.033 / 16.2 |
| INT8 / INT4 accuracy drop | -0.01 / +0.05 pt | +0.01 / +0.48 pt | -0.04 / +7.36 pt |
| weight noise drop, sigma 0.05 / 0.1 / 0.2 / 0.4 | -0.0 / +0.1 / +0.6 / +2.4 pt | +0.0 / +0.1 / +0.3 / +1.1 pt | +0.1 / +0.6 / +2.8 / +10.4 pt |
| rise of L_train under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | 0.0004 / 0.0014 / 0.0052 / 0.0199 | 0.0003 / 0.0012 / 0.0052 / 0.0218 | 0.0068 / 0.0275 / 0.1151 / 0.4974 |
| rise of L_test under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | 0.0007 / 0.0020 / 0.0065 / 0.0227 | 0.0007 / 0.0021 / 0.0072 / 0.0263 | 0.0109 / 0.0379 / 0.1412 / 0.5501 |
| input noise (0.5 sd): acc / drop | 72.2% / +3.1 pt | 83.3% / +2.6 pt | 51.0% / +18.2 pt |
| graph f_train: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |
| graph f_test: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |

## sklearn digits 8x8, MLP 64-64-64-10

| | Underfitted | Good enough (flat) | Overfitted (sharp) |
|---|---|---|---|
| epoch | 4 | 51 | 600 |
| train loss / acc (noisy labels) | 1.5693 / 67.5% | 0.6046 / 83.7% | 0.0019 / 100.0% |
| test loss / acc (clean) | 1.383 / 78.7% | 0.306 / 95.2% | 0.742 / 85.3% |
| gap L_test - L_train | -0.186 | -0.299 | +0.740 |
| plane, f_train: width +0.1 / +0.25 / x2 | 21.9% / 55.3% / 100.0% | 5.5% / 13.4% / 29.0% | 1.4% / 2.3% / 0.1% |
| plane, f_test: width +0.1 / +0.25 / x2 | 19.5% / 49.9% / 100.0% | 6.3% / 14.6% / 17.1% | 0.6% / 1.4% / 3.8% |
| plane, train L min / median / max | 1.5682 / 1.79 / 2.8 | 0.6046 / 1.77 / 7.1 | 0.0019 / 12.12 / 52.3 |
| plane, test L min / median / max | 1.381 / 1.63 / 2.7 | 0.303 / 1.42 / 7.1 | 0.739 / 11.51 / 53.5 |
| Hessian plane, f_train: width +0.1 / x2 | 6.2% / 87.2% | 2.1% / 12.1% | 0.4% / 0.0% |
| lambda_max (H) / (D H D) | 5.52 / 2.5 | 9.74 / 9.5 | 1.83 / 6.2 |
| curv in the random plane | 0.774 | 3.324 | 2.159 |
| |grad| / weight norm | 0.476 / 7.3 | 0.186 / 10.3 | 0.004 / 20.6 |
| INT8 / INT4 accuracy drop | -0.20 / +2.21 pt | +0.00 / +0.20 pt | +0.60 / +4.02 pt |
| weight noise drop, sigma 0.05 / 0.1 / 0.2 / 0.4 | -0.6 / -0.3 / +1.0 / +8.2 pt | +0.3 / +0.3 / +1.5 / +8.2 pt | +1.1 / +2.8 / +8.8 / +26.0 pt |
| rise of L_train under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | 0.0008 / 0.0032 / 0.0131 / 0.0512 | 0.0038 / 0.0141 / 0.0516 / 0.2046 | 0.0029 / 0.0291 / 0.3389 / 2.3782 |
| rise of L_test under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | 0.0011 / 0.0043 / 0.0168 / 0.0644 | 0.0032 / 0.0116 / 0.0450 / 0.1946 | 0.0261 / 0.1115 / 0.4903 / 2.3187 |
| input noise (0.5 sd): acc / drop | 73.7% / +5.0 pt | 88.2% / +6.9 pt | 67.5% / +17.8 pt |
| graph f_train: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |
| graph f_test: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |

## PBMC 3k cell types, MLP 30-64-64-8

| | Underfitted | Good enough (flat) | Overfitted (sharp) |
|---|---|---|---|
| epoch | 3 | 97 | 600 |
| train loss / acc (noisy labels) | 1.6714 / 37.4% | 0.6388 / 83.8% | 0.0093 / 100.0% |
| test loss / acc (clean) | 1.512 / 44.6% | 0.260 / 95.0% | 1.215 / 83.4% |
| gap L_test - L_train | -0.159 | -0.379 | +1.206 |
| plane, f_train: width +0.1 / +0.25 / x2 | 100.0% / 100.0% / 100.0% | 30.6% / 68.3% / 97.9% | 1.3% / 2.5% / 0.2% |
| plane, f_test: width +0.1 / +0.25 / x2 | 100.0% / 100.0% / 100.0% | 30.0% / 63.7% / 65.1% | 0.9% / 2.0% / 8.7% |
| plane, train L min / median / max | 1.6708 / 1.70 / 1.8 | 0.6379 / 0.81 / 1.7 | 0.0093 / 8.30 / 32.1 |
| plane, test L min / median / max | 1.511 / 1.54 / 1.6 | 0.258 / 0.44 / 1.5 | 1.176 / 8.25 / 31.7 |
| Hessian plane, f_train: width +0.1 / x2 | 84.8% / 100.0% | 12.2% / 77.6% | 0.6% / 0.1% |
| lambda_max (H) / (D H D) | 0.78 / 0.2 | 2.87 / 4.0 | 3.64 / 17.7 |
| curv in the random plane | 0.110 | 0.850 | 5.227 |
| |grad| / weight norm | 0.259 / 7.0 | 0.258 / 11.0 | 0.016 / 27.2 |
| INT8 / INT4 accuracy drop | +0.00 / +0.00 pt | +0.00 / +0.21 pt | -0.32 / +2.13 pt |
| weight noise drop, sigma 0.05 / 0.1 / 0.2 / 0.4 | +0.0 / +0.0 / -0.0 / -0.1 pt | -0.1 / -0.1 / +0.1 / +1.3 pt | +0.1 / +1.5 / +6.9 / +21.0 pt |
| rise of L_train under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | -0.0002 / -0.0002 / 0.0004 / 0.0040 | 0.0012 / 0.0044 / 0.0157 / 0.0578 | 0.0097 / 0.0709 / 0.5057 / 2.6574 |
| rise of L_test under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | -0.0003 / -0.0003 / 0.0004 / 0.0042 | -0.0001 / 0.0015 / 0.0097 / 0.0493 | 0.0197 / 0.1040 / 0.5011 / 2.2860 |
| input noise (0.5 sd): acc / drop | 45.0% / -0.5 pt | 87.5% / +7.5 pt | 65.1% / +18.2 pt |
| graph f_train: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |
| graph f_test: peaks (all) / saddles; PL grid | 1 (2) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |

## MNIST, MLP 784-64-64-10, clean labels (control)

| | Underfitted | Good enough (flat) | Overfitted (sharp) |
|---|---|---|---|
| epoch | 1 | 11 | 300 |
| train loss / acc (noisy labels) | 1.3730 / 60.5% | 0.0604 / 98.9% | 0.0002 / 100.0% |
| test loss / acc (clean) | 1.394 / 58.6% | 0.349 / 90.5% | 0.618 / 90.8% |
| gap L_test - L_train | +0.021 | +0.289 | +0.617 |
| plane, f_train: width +0.1 / +0.25 / x2 | 19.3% / 49.3% / 100.0% | 16.8% / 33.0% / 11.1% | 20.7% / 31.0% / 1.0% |
| plane, f_test: width +0.1 / +0.25 / x2 | 18.5% / 47.5% / 100.0% | 16.0% / 32.4% / 40.5% | 9.8% / 20.8% / 39.0% |
| plane, train L min / median / max | 1.3724 / 1.63 / 2.5 | 0.0600 / 0.53 / 4.7 | 0.0002 / 0.70 / 9.8 |
| plane, test L min / median / max | 1.393 / 1.66 / 2.5 | 0.347 / 0.83 / 4.9 | 0.611 / 1.52 / 10.5 |
| Hessian plane, f_train: width +0.1 / x2 | 3.0% / 51.1% | 1.8% / 1.1% | 2.2% / 0.1% |
| lambda_max (H) / (D H D) | 13.80 / 5.3 | 11.47 / 9.6 | 0.23 / 0.3 |
| curv in the random plane | 0.820 | 0.759 | 0.026 |
| |grad| / weight norm | 0.949 / 7.0 | 0.246 / 9.1 | 0.001 / 11.1 |
| INT8 / INT4 accuracy drop | +0.01 / +0.63 pt | -0.01 / +0.54 pt | +0.02 / -0.04 pt |
| weight noise drop, sigma 0.05 / 0.1 / 0.2 / 0.4 | +0.1 / +0.3 / +1.1 / +2.9 pt | +0.1 / +0.2 / +0.6 / +2.7 pt | +0.0 / +0.1 / +0.5 / +2.7 pt |
| rise of L_train under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | 0.0005 / 0.0028 / 0.0123 / 0.0515 | 0.0008 / 0.0036 / 0.0165 / 0.0857 | 0.0000 / 0.0002 / 0.0024 / 0.0640 |
| rise of L_test under weight noise, sigma 0.05 / 0.1 / 0.2 / 0.4 | 0.0005 / 0.0027 / 0.0121 / 0.0516 | 0.0006 / 0.0039 / 0.0190 / 0.0957 | 0.0017 / 0.0084 / 0.0385 / 0.1899 |
| input noise (0.5 sd): acc / drop | 58.0% / +0.6 pt | 89.2% / +1.3 pt | 89.3% / +1.5 pt |
| graph f_train: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |
| graph f_test: peaks (all) / saddles; PL grid | 1 (1) / 0; 1 | 1 (1) / 0; 1 | 1 (1) / 0; 1 |

## Do wider inner contours predict lower sharpness and smaller drops?

Good vs overfit, per task (the comparison the claim is about):

| task | width narrower | hessian plane narrower | lambda raw higher | lambda fn higher | dloss train 0.05 higher | dloss train 0.4 higher | dloss test 0.1 higher | noise drop larger | int4 drop larger | input noise drop larger | gap larger |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mnist | yes | yes | **no** | **no** | **no** | yes | yes | yes | yes | yes | yes |
| mnist_logreg | yes | yes | **no** | yes | yes | yes | yes | yes | yes | yes | yes |
| digits | yes | yes | **no** | **no** | **no** | yes | yes | yes | yes | yes | yes |
| pbmc3k | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| mnist_clean | **no** | **no** | **no** | **no** | **no** | **no** | yes | **no** | **no** | yes | yes |

Spearman rho of the plane width (+0.1) with each quantity, pooled over tasks:

| pool | n | lambda_max | lambda_max (D H D) | noise 0.1 drop | INT4 drop | input-noise drop | gap | test acc |
|---|---|---|---|---|---|---|---|---|
| trained stages | 8 | +0.40 | -0.29 | -0.88 | -0.52 | -0.81 | -0.67 | +0.45 |
| all stages | 12 | +0.20 | -0.41 | -0.80 | -0.55 | -0.80 | -0.62 | -0.29 |

## Findings

1. **Topology is the same at every stage: one basin.** Every landscape (all 5 tasks x 3 stages x train / test, kNN graph and PL grid) has exactly one peak and no saddle, never on the box boundary. What changes is geometry, which is what the spine's nested contours draw: the height of the peak (its lowest loss) and the area inside each contour.
2. **Training raises the train peak; overfitting pinches it and the test basin collapses.** MNIST (train L 1.74 -> 0.63 -> 0.0004): the share of the plane within +0.1 of the lowest train loss goes 30% -> 16% -> 9.6%, the test basin 26% -> 16% -> 2.5%, and the test peak sinks (best test L 0.50 -> 1.15). At the good checkpoint train and test basins match (widths 16.2% / 15.8%); at overfit they part (9.6% / 2.5%).
3. **Dataset-agnostic.** The train width shrinks underfit > good > overfit in 4/4 tasks; good -> overfit it narrows in 4/4 in the random plane and 4/4 in the plane of the top Hessian directions (so not an artefact of random directions), including the convex logistic regression (55% -> 2.8%): the narrowing needs no non-convexity. Good-stage widths differ a lot between tasks (digits 5.5%, PBMC 31%), so compare stages within a task, not widths across tasks.
4. **Narrow basin -> fragile model.** Good -> overfit, the accuracy drop grows in 4/4 tasks under weight noise (sigma 0.1), 4/4 under INT4 and 4/4 under input noise (overfit: 8.3-18.2 pt vs good 2.3-7.5 pt). **INT8 is harmless at every stage** (|drop| <= 0.6 pt): its rounding error is far inside every basin, so it cannot tell the stages apart here.
5. **The local Hessian does not track this.** lambda_max(H) is higher at overfit than at good in only 1/4 tasks, lambda_max(D H D) in 2/4 (MNIST: 17.1 -> 0.68). At near-zero cross-entropy the softmax saturates and the Hessian (~ p(1 - p)) vanishes: the overfit minimum is a flat-bottomed funnel. The mean rise of L_train under weight noise of radius sigma shows it: at sigma 0.05 the overfit model is flatter than the good one in 2/4 tasks, at sigma 0.4 steeper in 4/4; the test loss rises faster at overfit already at sigma 0.1 (4/4). Basin widths at a finite loss offset (what the spine contours show) are the robust reading; a curvature at one point is not.
6. **Control: it is the memorised wrong labels, not training time.** The same MNIST images and schedule with clean labels: the epoch-300 basin is NOT narrower than at epoch 11 (16.8% -> 20.7%), weight noise (sigma 0.2) costs 0.5 pt (noisy run: 2.4), input noise 1.5 pt (noisy run: 8.3), and test accuracy stays at 90.8%. Its test LOSS still rises (0.35 -> 0.62: over-confidence), so a rising test loss alone is not the overfitting signature; the pinched train basin plus the collapsed test basin is.
7. Pooled over the 8 trained checkpoints (good + overfit of 4 tasks), Spearman rho of the width with: weight-noise drop -0.88, input-noise drop -0.81, generalisation gap -0.67, lambda_max +0.40. Small n and different tasks: indicative only.

## Sanity checks

- The landscape at the centre of each plane is the checkpoint: |L(0, 0) - L_train| <= 1.5e-07; the Hessian code's loss agrees to 1.0e-07 (float64 vs float32).
- kNN graph (k = 15, Sobol) and PL grid agree on every landscape: 30/30 have one peak in both; no peak on the box boundary.
- The wrong labels are memorised: at overfit the noisy runs fit 96.6%-100.0% of the noisy labels, i.e. only 83%-87% of the true labels of the same images.
- The U: every noisy task's test loss falls to its minimum and rises again mnist 1.62 -> 0.50 -> 1.15, mnist_logreg 1.16 -> 0.59 -> 1.12, digits 1.38 -> 0.31 -> 0.74, pbmc3k 1.51 -> 0.26 -> 1.21.
- The logistic regression shares MNIST's exact data file (same images, same wrong labels).

## Pitfalls

- **lambda_max at near-zero loss.** With cross-entropy, a memorising network has the SMALLEST Hessian (saturated softmax). Calling the overfit model 'sharp' needs a finite-scale measure (widths, loss rise at radius sigma), not lambda_max; report which one is meant.
- **Scale-free widths fail at L -> 0.** 'Within a factor 2 of L_min' gives 0.6% at MNIST's overfit (2 x 0.0004 is still tiny) and says nothing; the additive offsets +0.1 / +0.25 are the readable ones.
- **Early-stopped and underfit checkpoints are not minima** (|grad| up to 1.20): the lowest point of a plane can sit off the network (MNIST underfit: [-0.0938, -0.0312]); widths are measured from the box's lowest L.
- **One shared scale or nothing.** Per-snapshot 0..1 scaling makes the underfit landscape look as tall as the overfit one. The figures and the viewer entry use one range per task (`shared_range`); the viewer used to rescale each scalar function on its own (`variants.scalar_values`, `viewer_export.variant_document`): `truth.json` `fixed_value_range` now switches that off.
- **The Hessian plane is sampled on [-0.1, 0.1]^2**: at the random plane's extent the loss there reaches thousands and every width is one grid cell.
- **Underfit PBMC is a plateau**: L within +0.1 of its minimum on 100% of the box (the network predicts the commonest cell type); 'wide' there means 'flat and useless', so read the width together with the peak height.
- Single seed per task, one random plane per stage (the Hessian plane is the check); the drops are on small test sets (MNIST 10,000; digits 497; PBMC 938), so differences under ~0.5 pt are noise.

