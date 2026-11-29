# Does the extremum graph tell the physics of a small peptide?

A study of `alanine_dipeptide` in the style of the malaria life-cycle study. The difference: there the
heights of the graph could only be argued from biology; here the simulation records every move the
molecule made, so the heights can be **measured** against what actually happened.

All numbers come from `python3 -m comparison.alanine_dipeptide_study` (tables in
`alanine_dipeptide_study_numbers.md`, everything in `alanine_dipeptide_study.json`, about 30 s).
I've marked which parts match established physics, which are only partly supported, and which rest on
literature I have not checked line by line (🟡).

## 1. The dataset

**Alanine dipeptide** (Ace-Ala-NMe): one alanine with a cap on each end, 22 atoms, 10 of them heavy.
It is the standard smallest model of a protein backbone: it has the same two rotatable backbone angles,
φ and ψ, that every amino acid in a protein has.

- **The simulation** (`scripts/alanine_dipeptide_md.py`, OpenMM): amber14 force field, implicit water
  (OBC2), 300 K, 30 ns, one frame every 2 ps: **15,000 frames**, in time order.
- **What we did with it:** every 3rd frame (5,000 shapes) becomes a point. Its coordinates are the 45
  distances between the 10 heavy atoms; there are no angles in it. Shapes that are alike sit close together.
  The height of a point is how crowded its neighbourhood is (density). The extremum graph then finds the
  hills (peaks) and the passes between them (saddles). This is exactly the viewer's entry.
- **A second height**, for units: −free energy from the φ/ψ histogram, in kT (thermal energy), on the
  same graph.

Two things were **never used to build the graph**:
- the Ramachandran labels (which region of φ/ψ a frame is in): only used to name the peaks afterwards;
- the **time order** of the frames: only used to test the graph.

## 2. The known physics (textbook)

**The shapes.** A backbone's shape is set by φ and ψ; the map of φ against ψ is the Ramachandran plot
(Ramachandran et al. 1963). For alanine in water the molecule spends its time in:

| Shape | φ, ψ (roughly) | What it is |
|---|---|---|
| **αR** | −70°, −30° | the right-handed helix shape (as in an α-helix) |
| **PPII** | −75°, +145° | polyproline II: extended, the commonest shape of unfolded chains |
| **β** | −150°, +150° | the fully extended shape (as in a β-sheet) |
| αL | +60°, +40° | left-handed helix: rare, and slow to reach |

**The moves.**
- β ↔ PPII: both are extended in ψ; only φ turns. A small change, a low barrier.
- αR ↔ PPII or β: ψ has to turn by about 170°. A bigger barrier.
- Anything → αL: φ has to cross 0°, which is slow (nanoseconds or more).
- **C7eq** (φ ≈ −83°, ψ ≈ +73°): in vacuum this is the molecule's favourite shape, held by an internal
  hydrogen bond between the two caps. In water, water competes for that bond and C7eq is no longer a
  shape the molecule stays in. 🟡

**The rules** (statistical physics; they hold for any simulation run at equilibrium, as this one is):
- **Boltzmann:** the time spent in a shape grows as e^(−F/kT): the deeper the well, the more time.
- **Arrhenius / Kramers:** the rate of a move falls as e^(−barrier/kT): each extra kT of barrier makes
  the move about e ≈ 2.7 times rarer.
- **Detailed balance:** at equilibrium every move happens as often forwards as backwards.

## 3. Why analyse it

This dataset is a **calibration**. The viewer describes its parts as "peaks: stable shapes; saddles:
transitions; persistence: how hard a shape is to leave". If that is true, the graph's heights must predict
what the molecule actually does over time, and the trajectory tells us what it did. For the malaria
data, the same claims could only be argued.

The questions, one per part of the graph:
1. Does the data, with no labels, break into the known shapes? → **peaks**
2. Where do the moves between shapes happen? → **saddle positions**
3. Is there more than one way between two shapes? → **loops**
4. Does a higher saddle mean the molecule makes that move more often? → **saddle heights**
5. Does a more persistent peak hold the molecule longer? → **persistence**
6. Are there hidden shapes, such as C7eq? → **small peaks**
7. Which atom distances define each shape? → **marker distances** (the "marker genes" of this data)

## 4. What the extremum graph shows

![Graph basins on the Ramachandran plane, and saddle height against transitions counted in the trajectory](alanine_dipeptide_study.png)

### Peaks: 3 shapes, exactly the known ones

| Peak | Shapes | Purity | Persistence (density) | Persistence (kT) | Peak at φ, ψ |
|---|---|---|---|---|---|
| **αR** | 2,185 | 97% | highest | 3.39 | −64°, −22° |
| **PPII** | 2,148 | 97% | 0.48 | highest | −70°, 156° |
| **β** | 667 | 98% | 0.19 | 1.04 | −150°, 151° |

- **Agreement with the Ramachandran regions: 0.94** on a 0-to-1 scale (adjusted Rand index; 0.97 without
  the 2% of frames that sit between regions). For comparison, malaria gave 0.66.
- **The answer does not depend on the threshold:** exactly 3 peaks for any threshold from 0.057 to 0.193.
  The strongest peak below them is 3.4 times weaker than β.
- **No αL peak.** One frame in 15,000 has φ > 0. The molecule never stayed there, so the graph cannot show it.

### Links: where the physics puts them

| Link | Saddle (density) | Saddle (kT) | Kind | At φ, ψ | Reading |
|---|---|---|---|---|---|
| **PPII – β** | 0.73 | −5.57 | merge | −114°, 157° | only φ changes: the boundary between the two |
| **αR – PPII** | 0.51 | −6.91 | merge | −88°, 78° | ψ turns, through the C7eq region |
| **αR – β** | 0.34 | −7.42 | **loop** | −149°, 115° | ψ turns at extended φ: a second route |

A loop means the three shapes are joined in a **triangle**: from αR the molecule can reach β either
through PPII or directly. The graph puts the direct pass at a different φ from the αR–PPII pass.

## 5. Do the heights mean what we say? Measured against the trajectory

**How the moves were counted.** Each of the 15,000 frames takes the basin of its nearest graph shape. The
**core** of a basin is the part of it above every saddle out of it (76% of frames are in some core).
A move is counted when the molecule reaches a different core. Quick back-and-forth across a border does not
count, because a frame belongs to the last core it visited. The uncertainty ranges are 95% intervals from
resampling 1 ns blocks of the run.

### (a) Saddle height → how often the move happens. **Yes, the main result.**

| Link | Saddle (density) | Saddle (kT) | Moves in 30 ns | Moves per ns (95%) |
|---|---|---|---|---|
| PPII – β | 0.73 | −5.57 | 1,336 | **44.5** (40.3–48.9) |
| αR – PPII | 0.51 | −6.91 | 418 | **13.9** (12.5–15.2) |
| αR – β | 0.34 | −7.42 | 106 | **3.5** (2.9–4.2) |

- **The order is exact.** The higher the saddle, the more often the molecule crosses it. Each step down
  costs a factor of 3 to 4.
- **The amount is close to Arrhenius.** Taking each move's barrier from the graph (peak minus saddle, in
  kT) and its rate from the trajectory, the rate falls by **e^1.17 per kT** (95%: e^1.11 to e^1.24) over the six
  one-way moves (right-hand panel). The physics says e^1 if all passes are alike otherwise. The graph's
  barriers are in the right units, and only slightly too shallow.
- **Not an artefact of our cores.** Drawing the cores as circles on the Ramachandran plane instead (radius
  20°, 30°, 40°, no graph at all) gives the same order every time. The αR–PPII and αR–β rates barely move
  (12.3–12.8 and 3.6–4.5 per ns). Only the PPII–β count grows with the circles (41 → 71 per ns), since that
  border is low and fuzzy.

### (b) Persistence → how long the molecule stays. **Yes.**

| Shape | Persistence (density) | Lowest barrier out (kT) | Mean stay (95%) | Stay vs β: measured | predicted from the graph |
|---|---|---|---|---|---|
| αR | highest | 3.39 | **51 ps** (45–57) | 9.5 | 7.5 |
| PPII | 0.48 | 2.21 | **15 ps** (14–16) | 2.7 | 2.9 |
| β | 0.19 | 1.04 | **5 ps** (5–6) | 1 | 1 |

The more persistent the peak, the longer the molecule stays. The stays predicted from the graph's barriers
alone (one shared constant) are close to the measured ones: 7.5 vs 9.5 for αR, 2.9 vs 2.7 for PPII.

### (c) Peak height → how much time. **Yes, and unlike malaria it means something here.**

Peak heights (density) αR 1.00, PPII 0.99, β 0.92 follow the time spent: 44%, 43%, 13%. In the malaria data,
a peak's height mostly reflected how many cells the researchers collected. A simulation at equilibrium is
sampled in proportion to e^(−F/kT), so here height is physics (Boltzmann). (For the free-energy height
this is true by construction; the density height is the independent check.)

### (d) The loop: a second route, **partly**

- The direct αR ↔ β moves exist: **106 of them**, never touching PPII's core.
- They cross elsewhere than αR ↔ PPII moves: the highest-energy frame of each move sits at median
  φ **−120°** vs **−85°**, and **49%** cross at φ < −120° vs **19%**. That is towards the extended φ where the
  graph puts the loop saddle (−149°).
- But the two routes overlap: about half of the direct αR → β moves cross near the αR–PPII pass and slide to
  β past PPII's edge.
- **The loop is fragile in the method.** The αR–β saddle is found in 13 of 14 settings (below), but the
  loop filter (keep a loop only if its relief ≥ 0.5) keeps it in only 7. This saddle sits low (0.13–0.34),
  near the floor of the data, where relief is unreliable. **The filter can remove a real, low pass.**

### (e) Detailed balance. **Yes.**

Each move happens exactly as often as its reverse: 668 / 668, 209 / 209, 53 / 53. There is no net flow
around the loop, as there must not be at equilibrium. (It also confirms the counting is sound.)

## 6. Hidden shapes, and what marks each shape

**Small peaks.** Below the threshold there are 20 weak peaks (persistence 0.02–0.08). All sit **inside**
αR, PPII or β, mostly as fragments of the broad PPII basin; none lies between shapes.

**C7eq.** The 1.7% of the graph's shapes outside the three regions centre on φ −91°, ψ 74°, which is C7eq. Their
density (median 0.47) is at the level of the **αR–PPII saddle (0.51)**, far below any peak (≥ 0.92).
No small peak lies within 20° of C7eq. In this simulation C7eq is **the pass the molecule goes through, not
a place it stays**. That is what water is expected to do to C7eq. 🟡

**Marker distances** (the distances that most set a basin apart, with what they follow):
- **αR:** N(Ala)–N(NMe) **2.85 Å** vs 3.65 Å elsewhere. These are the two end atoms of ψ; they come close
  when ψ is helical.
- **β:** the distances from the alanine side chain (Cβ) to the acetyl cap, e.g. O(Ace)–Cβ **3.57 Å** vs 4.24 Å.
  They follow φ, and φ is exactly what separates β from PPII.
- **PPII:** C(Ace)–O(Ala) **3.45 Å** vs 4.28 Å, which follows φ and ψ together.

Each shape is marked by the distances that follow the angle that defines it, although the graph never saw
an angle.

## 7. β: a shape or a shoulder? (where the lenses disagree)

| Lens | β |
|---|---|
| Density in the 45 distances | always one of the three strongest peaks, 2.4–4.1× above the next (14/14 settings) |
| −free energy on the φ/ψ map itself | only **0.6–0.9 kT** deep: less than thermal energy, so at 1 kT it joins PPII |
| −free energy on our graph | 1.04 kT in the viewer's setting, but under 1 kT in 12 of 14 settings (and not even among the three strongest peaks in 3 of them) |
| The trajectory | visited 721 times, but stays only **5 ps** (2.5 frames) on average |

β is real but **shallow and short-lived**. Kinetic models of this molecule often merge β and PPII into one
"extended" state for that reason. 🟡 The 45-D density separates β more clearly than the φ/ψ map does. A
possible reason, which I haven't tested: β and PPII also differ in where the side chain sits (the Cβ
distances above), which two angles do not show.

## 8. Checked against known physics

| What the graph says | Known physics / the trajectory | Verdict |
|---|---|---|
| 3 peaks = αR, PPII, β (97–98% pure, agreement 0.94) | the stable shapes of alanine in water | ✅ matches |
| No αL peak | φ must cross 0°: slow; 1 frame of 15,000 here | ⚠️ data gap, not a graph error |
| PPII–β pass at φ −114°, ψ 157° | β ↔ PPII is a turn of φ alone | ✅ matches |
| αR–PPII pass at φ −88°, ψ 78° | the moves cross at φ −90°, ψ 60° (trajectory) | ✅ matches |
| Saddle order PPII–β > αR–PPII > αR–β | moves per ns: 44.5 > 13.9 > 3.5 | ✅ matches, **strongest result** |
| Barriers read from the graph | rate falls e^1.17 per kT; Arrhenius says e^1 | ✅ close |
| Persistence order αR > PPII > β | stays 51 > 15 > 5 ps; predicted ratios 7.5 : 2.9 : 1 vs 9.5 : 2.7 : 1 | ✅ matches |
| Peak height order αR ≥ PPII > β | time 44% ≥ 43% > 13% (Boltzmann) | ✅ matches |
| Every move as often as its reverse | detailed balance at equilibrium | ✅ matches |
| αR–β loop: a second route | 106 direct moves, half cross at extended φ; filter drops it in 7/14 | 🟡 partly |
| No C7eq peak; C7eq at saddle level | water removes C7eq as a stable shape | ✅ here; 🟡 the general claim |
| Marker distances follow ψ (αR), φ (β) | the angle that defines each shape | ✅ matches |
| β clear in 45-D, < 1 kT on the φ/ψ map | β is shallow and short-lived (5 ps) | 🟡 depends on the lens |

**Stability** (14 settings: k = 10, 15, 20, 30 on three disjoint thirds of the frames, plus each half of
the run at k = 15; full table in the numbers file):
- density: the three strongest peaks are αR, PPII, β in **14/14**, the saddle order holds in **13/14**;
- at the fixed threshold 0.08 there are exactly 3 peaks in 9/14. In the other 5 a PPII fragment reaches 0.08;
  the viewer's slider handles this, but a fixed threshold does not;
- free-energy height: three strongest = αR, PPII, β in 11/14; exactly 3 peaks at 1 kT in only 2/14
  (β is under 1 kT, section 7). **Density is the more robust height for this data.**

## 9. What to keep in mind

- **The graph can only be as right as the simulation.** One force field, implicit water, 30 ns. Populations
  and absolute rates depend on them. Implicit water with a light thermostat has less friction than real
  water, so absolute rates are probably too fast. Everything here compares the graph with *the simulation*,
  not with experiment.
- **The free-energy height is built from φ/ψ**, the same angles the labels use, so its agreement with the
  labels is partly circular. The density height uses only the 45 distances, and it agrees.
- **Moves faster than a frame are undercounted.** The PPII–β move usually takes less than one frame (2 ps).
  This is why its count depends on how the cores are drawn, and why the trajectory can't pin down where it
  crosses.
- **The Arrhenius fit uses 6 moves from one run,** and two of them have barriers near 1 kT, where the
  formula is only rough. It is a good fit, not a proof.
- **The loop filter can drop a real but low pass** (section 5d). Worth remembering for other datasets.

## Bottom line

From shape alone (45 atom distances, no angles, no time), the graph:
- finds the **three stable shapes**, 97–98% pure, with the threshold choice not mattering;
- puts the **passes where the physics puts them** (a φ turn for β ↔ PPII, a ψ turn through C7eq for
  αR ↔ PPII);
- has **saddle heights that predict how often the molecule changes shape**: the order exactly, and the
  rate falls by e^1.17 per kT of barrier where e^1 is expected;
- has **persistence that predicts how long the molecule stays** (51 / 15 / 5 ps).

Where it is weak: the second route (the loop) is real but only partly separate and fragile under the loop
filter; β is shallow enough that the free-energy height loses it at 1 kT; αL is never sampled.

What carries over to the other datasets: when the data come from equilibrium sampling, all three heights
(peak, persistence, saddle) can be read. When the sampling was decided by people, as in malaria, only
persistence and saddle heights can.
