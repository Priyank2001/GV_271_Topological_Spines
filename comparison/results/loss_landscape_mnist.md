# Loss landscape of a random network vs the trained network (MNIST)

`python3 -m landscape.mnist_study train|sample|analyse|plot|export` (`landscape/mnist_study.py`). Figure: `loss_landscape_mnist.png`; numbers: `loss_landscape_mnist.json`; viewer entries `loss_mnist_*`.

## Setting

- Network: MLP 784-64-64-10 (55,050 weights, ReLU, no normalisation layers). Seeds 0-3 give four random initial weight vectors (PyTorch default init); each is trained 20 epochs (SGD, momentum 0.9, lr 0.05 cosine, batch 128, weight decay 5e-4) to 97.9%-98.3% test accuracy. The random weights are the same networks before training (4.6%-10.1%, chance is 10%).
- Landscape: L(theta) = cross-entropy on 2,000 fixed training images + (5e-4 / 2) ||theta||^2 (so every trained network is a stationary point); f = -log L, so minima of the loss are the peaks of the extremum graph.
- Graph: our extremum graph on the kNN graph (k = 15) of Sobol samples (8,192 for the planes, 32,768 for the 3-D subspaces); checked with k = 8, 30 and, for the planes, the exact PL graph of a 65x65 Freudenthal grid. Noise: a peak with persistence below 0.01 in -log L (a 1% change of the loss, the same for every view).
- Views, each applied to both the random and the trained weights:
  - **plane**: Li et al.'s picture, theta_0 + a d1 + b d2, (a, b) in [-1, 1]^2, filter-normalised random directions (same seed for both);
  - **m4**: the 3-D affine subspace through the four networks (box: their bounding box + 30%);
  - **path**: the plane through network 0's random init (0, 0) and its trained weights (1, 0), second axis a filter-normalised random direction of the same length.

## Results

| view | weights | loss range (min / median / max) | peaks | saddles | noise peaks | k = 8 | k = 30 | PL grid |
|---|---|---|---|---|---|---|---|---|
| random_plane | random | 2.319 / 2.349 / 2.577 | 1 | 0 | 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| trained_plane | trained | 0.047 / 0.513 / 5.697 | 1 | 0 | 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| path | init -> trained | 0.047 / 0.724 / 2.771 | 1 | 0 | 2 | 1 / 0 | 1 / 0 | 1 / 0 |
| random_m4 | random | 2.305 / 2.326 / 2.724 | 1 | 0 | 2 | 1 / 0 | 1 / 0 | - |
| trained_m4 | trained | 0.046 / 1.295 / 31.359 | 4 | 6 | 0 | 6 / 10 | 4 / 6 | - |

(peaks / saddles between real peaks; noise peaks are left out of the counts.)

### What the extremum graph says

1. **Random network: no structure of its own.** In Li et al.'s plane the loss only spans 2.319-2.577 (the trained network's plane: 0.047-5.70). The graph has one peak, and it is not the network: it sits at (a, b) = (-0.56, -0.41) with loss 2.319, against 2.331 at the network. A random network is just a point on a gentle slope.
2. **Random networks, 3-D subspace: one peak, at the uniform guess.** Through the four random networks the loss spans 2.305-2.724. The only real peak has loss 2.3048, i.e. ln 10 = 2.3026 (chance), and sits near the centre of the four networks, where averaging has shrunk the weights (norm 3.57 vs 6.80 at the networks): the outputs' entropy there is 2.3019 nats (ln 10 means every class gets probability 1/10). The four random networks (2.318-2.331) lie on the slopes of this one basin; none is a minimum. The two other peaks have persistence 0.0000, 0.0015 in -log L (noise). The best a random landscape offers is to know nothing.
3. **Trained networks, 3-D subspace: one peak per network, every pair linked.** 4 peaks, each within 0.009-0.034 (box scaled to the unit cube) of a different trained network, loss 0.046-0.048; 6 saddles, one for every pair, so the spine is a tetrahedron. The saddles sit at loss 0.85-1.01 (accuracy 67%-72% on the evaluation images): well below chance (ln 10 = 2.30), unlike the CIFAR-10 CNNs, whose barriers reached chance level. Persistence of the three non-global minima: 2.99, 2.89, 2.91 in -log L. k = 8 splits basins (6 peaks), k = 15 and 30 agree.
4. **Around one trained network: one bowl.** Li et al.'s plane shows one peak at the network (distance 0.007); the other three trained networks' minima are not in that plane. This is the same as for the CIFAR-10 CNNs (step 4 of the loss-landscape study).
5. **From random to trained.** In the plane through network 0's init and its trained weights there is one real peak, the trained network (loss 0.047); the init (loss 2.331) is not a critical point. The projected training trajectory covers 54% of the way in the first epoch, overshoots to u1 = 1.04 and comes back; but the plane holds only part of the motion (after epoch 1 the out-of-plane part of the displacement from the init is 69% as long as the displacement). The 2 noise peaks (persistence <= 0.0071 in -log L, loss 2.375) lie on the box edge behind the init, where the box cuts off a slope.

## Reading it in the viewer

- `loss_mnist_random_plane` / `loss_mnist_trained_plane` / `loss_mnist_path`: 2-D, so PCA 3D with X, Y = the two plane axes draws the loss surface (height f = -log L, scaled 0..1 per entry, so read the loss range in the entry's text; the figure uses one colour scale for both).
- `loss_mnist_random_m4` / `loss_mnist_trained_m4`: Explore shows the spine (one peak vs a tetrahedron); Clustering -> Known labels colours samples by the nearest network, to compare with the peak regions.
- Viewer limitation: the persistence slider stops at the largest finite persistence, so when only one noise peak is left besides the global one (random_m4, path) it cannot be hidden; the entries' texts say so.

## Pitfalls

- f is scaled to 0..1 per dataset: in the viewer the random landscape looks as tall as the trained one. Compare the loss ranges, not the heights.
- "The random network's peak" is not the random network: the minimum of a random landscape is where the network predicts uniformly (or a point that is slightly better by chance), never the network itself.
- Peaks on the box boundary are where the sampled box stops, not minima of the loss; all of them here are below the noise threshold.
