# Neural Network Loss Landscapes — A Simple Guide to `talk.pdf`

This is a plain-English walkthrough of the neural network study shown in **`talk.pdf`** (Slides **1/21**, **2/21**, **15/21**, and **16/21**).

---

## 1. The Big Idea (in 30 Seconds)

When you train a neural network, you are adjusting thousands of numbers (**weights**) to make its **loss** (error) as small as possible.

Think of the loss as a landscape of hills and valleys:
- **Low loss** = a good model (bottom of a valley).
- **High loss** = a bad model (top of a hill).

Our tool—a **Topological Spine**—is designed to find **peaks (high points)**, so we simply flip the landscape upside down using:

$$f(\text{weights}) = -\log(\text{loss})$$

Now every good model is a **mountain peak**, and the map becomes easy to read:

| In Neural Networks | On the Topological Spine | Plain Meaning |
| :--- | :--- | :--- |
| **Trained model** (low loss) | **Peak** (bright dot at the center of rings) | A good solution the network found |
| **Points that roll down to that model** | **Basin** (nested colored rings around a peak) | How big that solution's "territory" is |
| **Lowest error barrier between two models** | **Saddle** (pinch point linking two hills) | The easiest mountain pass from one model to another |

---

## 2. How Do You Map a 55,000-Weight Network?

The MNIST neural network in the talk has **55,050 weights**. Nobody can draw a 55,050-dimensional picture directly.

Instead, we take **4 networks** and look at the space that connects all 4 of them:
- 2 points define a **1-D line**
- 3 points define a **2-D flat sheet**
- 4 points define a **3-D room**

So our 4 networks sit at 4 corners inside a **3-D room** (a 3-D subspace of the 55,050 weights). We then sample **32,768 points** inside that room, measure the network's loss at every point, and let the Topological Spine find the peaks and passes **without ever telling it where the 4 networks are**.

---

## 3. Why Standard 2-D Slices Miss Things (Slide 2/21)

Normally, researchers visualize loss landscapes by cutting a **2-D flat slice** through weight space (Li et al., 2018).

![2-D slices of CIFAR-10 CNN loss landscapes](fig/loss_landscape_slices_cnn_m4_e30_cnn_m4_e30_spawn2.png)

Imagine 4 mountains standing at the 4 corners of a 3-D pyramid:
1. **Slice through any 3 models** *(first 4 panels)*: A flat sheet can only touch 3 corners at once, so **every 2-D slice misses the 4th minimum**.
2. **Take a random 2-D slice through 1 model** *(rightmost panel)*: You only see **one lonely bowl** and miss all the other models completely.

**Why our spine is better:** It doesn't take a flat 2-D cut. It works directly in 3-D (or higher), so it sees **all 4 minima and all connecting passes at once**.

---

## 4. Experiment 1: Random vs. Trained Networks on MNIST (Slide 15/21)

We took **4 MNIST digit-classifier networks** (55k weights each) and built the 3-D spine twice: once **before training** (random weights) and once **after training**.

### A. 4 Random Networks → Just ONE Basin

![Spine of 4 random MNIST MLPs](fig/cs_loss_mnist_random_m4_nddav_lab.png)

- **None of the 4 random networks is a peak.** Before training, they don't know anything—they just sit on slopes.
- The whole 3-D room collapses into **one real basin** right in the middle: the **uniform guess** (guessing 10% for every digit 0–9), whose loss is **$2.305 \approx \ln 10$** (the math value for pure 1-in-10 guessing).
- **What is that little `"noise peak"` on the right?** That is a small viewer bug/limit (also noted on Slide 16/21): when only 1 real peak is left, the persistence slider cannot hide the very last tiny noise bump.

### B. 4 Trained Networks → 4 Peaks + 6 Saddles (A Pyramid)

![Spine of 4 trained MNIST MLPs](fig/cs_loss_mnist_trained_m4_nddav_lab.png)

- Training carves out **4 distinct peaks**—one sitting right on each trained model!
- Every single pair of models is connected by a saddle (**6 saddles total**), forming a complete 3-D **tetrahedron** (pyramid).
- **Barrier height:** Walking from one trained model to another forces the loss up to **0.85–1.01** at the pass—worse than a trained model (near 0), but much better than random guessing (2.30).
- **How to read the boxes** (e.g., `model 0: 13119 pts, 98%`):
  - **13,119 pts** = how many of the 32,768 sampled points belong to `model 0`'s basin (its territory size).
  - **98%** = purity: 98% of the points in that peak's basin really are geometrically closest to `model 0` (the other three basins are 98%, 91%, and 90% pure).

---

## 5. Experiment 2: Checking Accuracy on CIFAR-10 (Slide 15/21)

In 3-D, you can still afford to test a **dense 3-D grid** to get the exact, ground-truth peaks and barriers. In higher dimensions (like 5-D or 20-D), a dense grid is impossible—you have to use **scattered sample points connected by $k$-nearest neighbors (kNN)**.

So we checked whether kNN gives the right answer on **CIFAR-10 CNNs** across **432 test runs** (changing sample counts, sampling methods, $k$, and random seeds):
- **Minima found:** kNN found **100% of the exact grid minima** in all 432 runs.
- **Barrier accuracy:** Even with just 8,000 scattered samples, the saddle barrier error was **$\le 5.2\%$**.

This proves the kNN extremum graph is reliable without needing a dense grid.

---

## 6. Honest Limitations (Slide 16/21)

The talk is upfront about three things to watch out for:

1. **The neighbor count $k$ matters:** If $k$ is too small, the graph gets choppy and splits smooth valleys into fake peaks. For example, on MNIST with **$k = 8$**, the tool finds **6 peaks instead of 4**.
2. **Last noise peak stays visible:** When there is only 1 true basin (like the 4 random MLPs), the viewer's simplification slider cannot remove the last remaining noise peak.
3. **Read it like a subway map, not a ruler:** The positions of the dots on the spine are laid out for clarity, not to preserve exact distances in weight space. Pay attention to **which peaks exist, how big their rings are, and which saddles connect them**.

---

## 7. Quick Cheat Sheet (How to Explain It Out Loud)

If you need to summarize this whole study in 4 sentences:

1. *"We flip neural-network loss upside down ($f = -\log L$) so good trained models become mountain peaks and loss barriers become saddles."*
2. *"Normal 2-D slices through 4 trained models always miss at least one minimum—or show just a single bowl—whereas our spine maps the full 3-D subspace directly."*
3. *"On MNIST, 4 random networks collapse into a single uniform-guessing basin ($\text{loss} \approx \ln 10$), while 4 trained networks carve 4 distinct peaks linked by 6 saddles—a complete tetrahedron."*
4. *"On CIFAR-10, our scattered-point kNN method matched a dense reference grid on 100% of minima across 432 runs, with barrier error under 5.2%."*
