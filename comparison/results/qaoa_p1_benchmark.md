# QAOA p = 1: does the extremum graph find the best angles where the usual recipe fails?

Code: `qaoa/` (`sim.py` exact simulator, `study.py` benchmark, `plot.py` figures). Data:
`qaoa_p1_benchmark.json`. Figures: `qaoa_p1_success.png`, `qaoa_p1_landscape.png`.
Run: `python -m qaoa.study` (about 11 min on 3 GPUs, one class each), then `python -m qaoa.plot`.

## Setup

- **Problem.** QAOA at depth 1 for weighted MaxCut, n = 12 qubits. The objective is the approximation
  ratio r(γ, β) = ⟨cut⟩ / max cut, with γ ∈ [0, π] and β ∈ [0, π/2]. The simulator is exact (statevector,
  complex128). It matches the closed-form p = 1 formula (Wang et al. 2018) to 1e-14, and its autograd
  gradients match finite differences.
- **Literature.** The landscape oscillates faster as weights, density and size grow, so the usual recipe
  ("best point of a coarse grid → local search") returns wrong optima (arXiv 2501.16419). Local optimisers
  from random starts get trapped (arXiv 2402.10188).
- **Instances.** 20 random graphs in each of three classes:
  - unweighted 3-regular graphs (control);
  - dense Erdős–Rényi graphs (p = 0.5) with integer weights 1–3;
  - the same with integer weights 1–10.
- **Ground truth r\*.** A dense 1025 × 513 grid, the extremum graph of r on it, and every maximum refined by
  local search. The dense grids have 2 maxima per graph (unweighted), 4–8 (weights 1–3) and 17–29
  (weights 1–10).
- **Success** means the final r ≥ r\* − 1e-6.
- **Fair comparison.** Every strategy ends with the same local optimiser (L-BFGS-B in the box, exact
  gradients) and is charged for every grid sample and every optimiser evaluation. The strategies differ only
  in their starting points:
  - **random-S:** S uniform random starts.
  - **grid-best:** the best point of a coarse (2m−1) × m grid (the usual recipe).
  - **grid-top3:** its 3 best points.
  - **eg-raw-K:** on the same grid, the extremum graph's maxima (persistence ≥ 1e-3), the K highest by
    sample value.
  - **eg-K:** the same maxima, ranked and moved by a quadratic fit to their 18 nearest samples (no new
    evaluations).

## Results (success rate over 20 graphs; mean evaluations in brackets)

| class | grid | grid-best | grid-top3 | eg-1 (interp.) | eg-raw-3 | eg-3 (interp.) |
|---|---|---|---|---|---|---|
| unweighted 3-regular | every size, 13×7 to 41×21 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| weights 1–3 | every size, 13×7 to 41×21 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| weights 1–10 | 13×7 (~100) | 0.00 | 0.00 | 0.10 | 0.00 | 0.10 |
| weights 1–10 | 17×9 (~170–200) | 0.10 | 0.25 | 0.05 | 0.20 | 0.15 |
| weights 1–10 | 21×11 (~245–280) | 0.65 | 0.65 | 0.55 | **0.80** | 0.70 |
| weights 1–10 | 25×13 (~340–370) | 0.90 | 0.95 | 0.90 | **1.00** | **1.00** |
| weights 1–10 | 33×17 and 41×21 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Random starts on the weights 1–10 class: 1 start 0.05 (19 evaluations), 3 starts 0.20 (54), 10 starts 0.55
(168), 30 starts 0.75 (502). On the weights 1–3 class, 30 random starts (434 evaluations) were needed for 1.00.

Interpolation alone, with no local search, never reached r\* to within 1e-6. On the weights 1–10 class its
median gap is still 0.04–0.13.

## Paired comparisons, weights 1–10, grids 13×7 to 25×13 (number of graphs where only one method succeeds)

| comparison | only the first succeeds | only the second succeeds |
|---|---|---|
| eg-raw-3 vs grid-top3 | 4 | 1 |
| eg-1 (interp.) vs grid-best | 2 | 3 |
| eg-3 (interp.) vs eg-raw-3 | 3 | 4 |
| eg-1 (interp.) vs eg-raw-1 | 2 | 3 |

The 3 best grid points cover only 2.2, 1.65 and 1.15 distinct basins on average, on the 17×9, 21×11 and 25×13
grids. The extremum graph's 3 starts are always 3 distinct basins.

## Reading

1. **The usual recipe fails only on the rugged class, and only on coarse grids.** At n = 12, grid-best is
   always right for unweighted and weights 1–3 graphs, even on a 13×7 grid (~100 evaluations). With weights
   1–10 it fails on most graphs below 21×11 and is always right from 33×17 (~575 evaluations). Grids beat
   random multistart there: 25×13 gives 0.90–1.00 for ~340 evaluations, against 0.75 for 30 random starts
   and ~500 evaluations.
2. **The main failure is under-sampling, which no sample-based method fixes.** In this class the global peak
   sits at γ ≈ 0.05–0.09 on every graph and is narrow in γ. When no coarse sample lands on its slope, every grid method
   fails, the extremum graph included (13×7, 17×9).
3. **What the extremum graph adds is distinct basins as starting points.** When the global peak's slope is
   sampled but other grid points are higher (`qaoa_p1_landscape.png`, seed 6 on the 21×11 grid), the 3 best
   grid points cluster in 1–2 basins. The extremum graph's 3 highest maxima are 3 different basins, one of
   them the global one. This gives 4 wins to 1 against grid-top3, at the same cost. That is a consistent
   mechanism, but it is not statistically significant at 20 graphs (sign test p ≈ 0.38).
4. **Interpolation does not help here.** Ranking or moving maxima by a quadratic fit is no better than the
   raw sample values (2 vs 3 and 3 vs 4 in the pairs above). On a coarse grid of an oscillating landscape, an
   18-point quadratic fit is unreliable. It did help in the smooth CIFAR basins
   (`loss_landscape_minima_refine.md`), where it cut position error 5–20×.

## Limits and next steps

- n = 12 only. The literature's failures grow with n, density and weights, so the 21×11 to 25×13 window
  where the strategies differ should widen at n = 16–20. The simulator handles that, about 16× slower at
  n = 16.
- 20 graphs per class are too few to separate 4-to-1 effects. 100 graphs per class (about 1 hour on 3 GPUs)
  would.
- At p = 2 the landscape is 4-D, where grid search is expensive and the extremum graph on Sobol samples
  (k = 30) is the natural tool. Not run yet.
