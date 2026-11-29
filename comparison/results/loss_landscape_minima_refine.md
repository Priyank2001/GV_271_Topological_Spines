# Several minima: extremum graph → interpolation → true-loss refinement → weights

Run `cnn_m4_e30` (4 CIFAR-10 CNNs, different seeds). L = CE on 2,000 fixed training images + weight decay; f = −log L; minima = peaks of f with persistence ≥ 0.005 (f scaled to 0..1 per view). Script: `landscape/minima_refine.py` (cached samples only; refinement costs 45–126 loss evaluations per minimum).

Errors are distances to the refined minimum (Nelder–Mead on the true loss inside the view), in weight-space units and in sample spacings (median graph-edge length).


## plane through models 0, 1, 2 (65 x 65 grid)

3 minima, 3 saddles between them; sample spacing 0.90.

| min | sample: L / error | interpolated: L / error | refined L | nearest model: distance / L | test acc (model) | ‖∇L‖ all weights / in view |
|---|---|---|---|---|---|---|
| 0 | 0.4217 / 0.37 (0.41 sp) | 0.4208 / 0.02 (0.02 sp) | 0.4208 | 0: 0.41 / 0.4218 | 85.63% (85.73%) | 0.435 / 7.3e-06 |
| 1 | 0.4222 / 0.20 (0.22 sp) | 0.4220 / 0.11 (0.12 sp) | 0.4219 | 2: 0.44 / 0.4226 | 85.91% (85.77%) | 0.383 / 1.6e-05 |
| 2 | 0.4272 / 0.29 (0.32 sp) | 0.4267 / 0.07 (0.08 sp) | 0.4266 | 1: 0.29 / 0.4272 | 85.20% (85.24%) | 0.414 / 3.2e-05 |

## 3-D subspace through all 4 models (32,768 Sobol samples, k = 15)

4 minima, 6 saddles between them; sample spacing 2.13.

| min | sample: L / error | interpolated: L / error | refined L | nearest model: distance / L | test acc (model) | ‖∇L‖ all weights / in view |
|---|---|---|---|---|---|---|
| 0 | 0.4175 / 1.45 (0.68 sp) | 0.4085 / 0.08 (0.04 sp) | 0.4084 | 3: 0.28 / 0.4089 | 85.28% (85.47%) | 0.399 / 3.1e-05 |
| 1 | 0.4232 / 0.54 (0.25 sp) | 0.4209 / 0.08 (0.04 sp) | 0.4208 | 0: 0.41 / 0.4218 | 85.66% (85.73%) | 0.435 / 3.5e-05 |
| 2 | 0.4271 / 0.87 (0.41 sp) | 0.4219 / 0.08 (0.04 sp) | 0.4218 | 2: 0.46 / 0.4226 | 85.97% (85.77%) | 0.380 / 1.4e-05 |
| 3 | 0.4291 / 0.80 (0.38 sp) | 0.4268 / 0.16 (0.08 sp) | 0.4266 | 1: 0.29 / 0.4272 | 85.21% (85.24%) | 0.414 / 1.5e-05 |

Trained models, ‖∇L‖ over all weights: model 0 0.461, model 1 0.431, model 2 0.383, model 3 0.393.


## Reading

- The extremum graph finds every minimum (3 in the plane, 4 in the 3-D subspace, one per model), and its vertex is within 0.2–0.7 sample spacings of the true minimum of the view. A quadratic fit through the nearest samples (no new evaluations) brings that to 0.02–0.12 spacings.
- The loss barely changes (≤ 0.006): the floors are flat at this scale, which is why a vertex can be far off in position but close in loss.
- The refined minima are 0.28–0.46 weight units from the trained models, with slightly LOWER loss on this 2,000-image landscape: SGD trained on 50,000 augmented images, so its end points are not exact minima of this L. Test accuracy of the rebuilt networks is within ±0.3 pt of the trained models.
- A minimum of a view is a minimum only inside the view: the gradient in the view is ~1e-5, but over all weights it is 0.38–0.43, the same size as at the trained models (0.38–0.46). Moving off the view lowers L further; these are the lowest points of the picture, not of the network's full loss.
