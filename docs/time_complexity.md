# Time complexity of the pipeline

This is the cost of each stage of `pipeline/`, in the order that
`pipeline.export_json.build_document` and `benchmarks/pipeline_stages.py` run
them. The bounds are taken from the code as it is now. Where a result depends
on the data, both the typical case and the worst case are given.

## Notation

| Symbol | Meaning |
|---|---|
| N | number of samples: points of a point cloud, or voxels of a volume |
| d | dimension of a point cloud |
| k | k of the kNN graph |
| E | number of undirected edges of the neighbour graph. For the kNN union graph, kN/2 ≤ E ≤ kN. For TTK's 14-neighbour grid, E ≈ 7N |
| m | **largest** vertex degree, which is the width of the padded neighbour table that AnyEG's kernels use. It is 14 on grids. On kNN graphs it is ≥ k and can be several times k at hub points |
| L | length of the longest steepest-ascent path, so L ≤ N |
| C | number of saddle candidates (AnyEG module 3), C ≤ N |
| P | number of peaks (maxima) |
| S | number of saddles kept in the graph |
| n_s | sample size that a reducer is fitted on (`_FIT_SAMPLE`: Isomap 3000, t-SNE 5000) |
| T | number of SMACOF iterations (≤ 300) |
| V | number of spine nodes, V = P + S (≤ `MAX_NODES` = 6000) |

In practice P, S ≪ N. For example, `hydrogen_atom` has 2.1 M voxels and only
a few hundred peaks.

## Summary

| Stage | Time | Where it runs |
|---|---|---|
| 1 load input | O(N·d) | CPU (disk) |
| 2 neighbour graph, kNN, d ≤ 10 | O(N log N + N·k log N) expected | CPU (KD-tree, all cores) |
| 2 neighbour graph, kNN, d > 10 | **O(N²·d)** | GPU or CPU (chunked brute force) |
| 2 neighbour graph, grid | O(E log E) | GPU / CPU |
| 3a total order | O(N log N) | GPU / CPU |
| 3b peaks and basins | O(N·m + N log L) | GPU / CPU |
| 3c saddles (AnyEG upper-link test) | O(N·m + C·m³ log m) | GPU / CPU |
| 3d persistence | O((S + P) log P), near-linear in practice | CPU, Python loop |
| 3e loop relief | O(E log E + N log L) | GPU / CPU, then a CPU loop |
| 3f cancellations and p* | O(S log S + P·h), where h ≤ P is the height of the merge forest | CPU, Python loop |
| 4 2-D embeddings (point clouds only) | O(N·d²) for PCA; O(N·n_s·d) plus a fit of fixed size for Isomap and t-SNE | CPU (scikit-learn) |
| 5 spine layout | **O(V³ + T·V² + V·d²)** | CPU |
| 6–7 export, write JSON | O(N + V) | CPU |

**Whole pipeline:**

* **Volumes** (14-neighbour grid, m = 14 is a constant):
  O(N log N + C + P·h + V³). For a given number of peaks and saddles this is
  **O(N log N)** in the number of voxels.
* **Point clouds, d ≤ 10:** O(N·k log N + N·m + C·m³ log m + V³), so about
  O(N log N) for fixed k.
* **Point clouds, d > 10:** **O(N²·d)**. Exact brute-force kNN dominates
  everything else.

## Stage by stage

### 1. Load input: O(N·d)

Reading `points.npy`/`values.npy`, or a `.raw` volume, is linear in the size
of the file.

### 2. Neighbour graph (`pipeline/neighbor_graph.py`)

* **kNN, d ≤ 10:** `scipy.spatial.cKDTree`. Building the tree costs
  O(N log N). The N queries of k+1 neighbours cost about O(k log N) each in
  low dimensions, which gives O(N·k log N). KD-trees get worse as d grows,
  which is why the code switches to brute force above d = 10.
* **kNN, d > 10:** exact brute force, in chunks of 4096 query rows. Each chunk
  computes a 4096 × N distance matrix with one matrix product (O(4096·N·d))
  and then a `topk`. In total that is **O(N²·d)** time with O(4096·N) memory.
  This term is quadratic, and it is the one that limits how large a
  high-dimensional dataset can be. The GPU makes it faster by a constant
  factor but does not change the order.
* **Relaxed Gabriel graph:** a kNN search with c = 30 candidates, then for
  each point a c × c Gram matrix: O(kNN + N·c²·d).
* **Grids** (`grid_graph`, `freudenthal_grid_graph`, `ttk_grid_graph`):
  edges are generated in O(N·2^D) for a D-dimensional grid, which is 7N edges
  in 3-D.
* **CSR build** (`ComputeBackend.build_csr`, used by every graph):
  `unique` + `argsort` over the edge keys, O(E log E).
* `mode="mutual"` adds one more `unique`: O(E log E).

### 3. Extremum graph (`pipeline/extremum_graph.extremum_graph`)

The stage names below match the keys of its `timings` dict.

**3a `order`: O(N log N).** A stable `argsort` of the values turns them into
a strict total order, with ties broken by index.

**3b `ascent`: O(N·m + N log L).**

* Each vertex's highest neighbour is a segmented max over the CSR rows,
  O(N + E) (`steepest_ascent`).
* *Pointer jumping* (`_pointer_jump`) then replaces `up` with `up[up]` until
  nothing changes. Each round is O(N) and halves the remaining distance to
  the root, so there are ⌈log₂ L⌉ + 1 rounds. The worst case is O(N log N), on
  a monotone path. A sequential walk would cost O(N·L), so this is the step
  that benefits most from the GPU.
* Numbering the peaks, sorting P of them, and labelling the regions add
  O(N + P log P).

**3c `passes` (saddles): O(N·m + C·m³ log m).** By default
(`saddles="anyeg"`) this calls AnyEG's four modules (`anyeg/kernels/torch_port.py`)
on a neighbour table of N × m:

| Module | Work |
|---|---|
| 1 steepest ascent | O(N·m) |
| 2 pointer doubling | O(N log L) |
| 3 candidates: vertices with a higher neighbour in another basin | O(N·m) |
| 4 upper-link test on C candidates | O(C·m³ log m) |

In module 4, each candidate builds an m × m adjacency matrix of its higher
neighbours. Comparing every neighbour list with every other is O(m³). It then
counts the connected pieces by squaring that boolean matrix ⌈log₂ m⌉ times,
which is O(m³ log m). On grids m = 14, so this is a constant per candidate and
the stage is linear in N. On kNN graphs, m is the **largest** degree and not
k, because the table is padded to the widest row
(`NeighborTable.from_csr`). A single hub point therefore makes every candidate
row more expensive. That is a constant factor, not a change of order, but it
can be a large one.

After the modules, `_join_uphill` costs O(C·m log(C·m)) (a `unique` over
(saddle, peak) pairs).

The other option, `saddles="passes"`, keeps the highest edge between each two
touching regions: a filter and a `lexsort` over the crossing edges,
O(E log E).

**3d `persistence`: O((S + P) log P).** This is a union-find over peak ids,
with the saddles already sorted from highest to lowest. `find` uses path
halving but no union by rank, so the worst case is O(log P) per operation
amortised; in practice it is close to constant. It is a plain Python loop, so
the constant factor is large, but S and P are small.

**3e `relief`: O(E log E + N log L′).** This runs the same machinery
upside down:

* steepest *descent*: O(N·m + N log L′);
* passes between the basins of the minima: O(E log E). This always uses
  `kernels.passes`, even in AnyEG mode;
* sorting the saddles: O(S log S);
* a merge that sweeps upwards, with one union-find step per pass between
  minima, interleaved with the saddles: O(M′ log M + S), where M is the number
  of minima and M′ ≤ E the number of passes between them.

**3f `simplification` (p\* and cancellations): O(S log S + P·h).**

* `_cancellations` sorts the saddles by persistence, O(S log S). For each
  merge saddle (at most P − 1 of them) it walks and reverses the path from
  each peak to the end of its gradient flow. Each walk is at most h, the
  height of the merge forest, so this part is O(P·h). The worst case is O(P²)
  on a chain of peaks.
* `_saturation` calls `_cancellations` again and then undoes the merges in
  reverse order. Undoing replays the same paths, which is O(P·h) again. The
  walks with `stop_at_marked=True` stop at the first link that is already
  marked, so they are amortised O(S) together. The one full walk per undone
  merge is O(P·h).
* So `extremum_graph` calls `_cancellations` twice: once for p\*, and once for
  `peak_parent`.

**Total for stage 3:** O(N log N + N·m + C·m³ log m + E log E + S log S + P·h).
When the graph is sparse (m = O(1) or m ≈ k) and P·h ≪ N log N, this is
**O(N log N)**.

### `ExtremumGraph.simplify(threshold)`: O(N + S log S + P·h)

This runs when a simplified graph is exported. Resolving each removed peak to
its surviving ancestor is O(P), because parents always have smaller ids.
Remapping the saddles and keeping one saddle per pair of peaks is O(S).
Relabelling the region of every vertex is O(N). Recomputing p\* runs
`_saturation` again, which is O(S log S + P·h). `arc_mask` is O(S).

### 4. 2-D embeddings (point clouds only, `export_json.embed_points`)

These are only used to draw the scatterplot. They are not part of the
extremum graph.

* **PCA:** O(N·d·min(N, d)), so O(N·d²) when d < N.
* **Random projection:** O(N·d).
* **Isomap** (fitted on n_s = 3000 points): kNN, shortest paths and an
  eigendecomposition on the sample. This cost is fixed because n_s is fixed,
  and is at most O(n_s³). The other N − n_s points are placed with a kNN query
  against the sample, about O(N·n_s·d).
* **t-SNE** (fitted on n_s = 5000 points): Barnes–Hut, O(n_s log n_s) per
  iteration. The other points are placed by `_knn_extend`, an
  inverse-distance average over their nearest fitted points,
  O(N·n_s·d) by brute force (less with a tree when d is small).

Because the fits are capped at n_s points, every embedding is **linear in N**.

### 5. Spine layout (`pipeline/spine_layout.py`): O(V³ + T·V² + V·d² + S²)

The layout uses only V = P + S nodes, not N.

| Step | Cost |
|---|---|
| distances between all nodes in data space | O(V²·d) |
| PCA start | O(V·d²) |
| weights, Laplacian L | O(V²) |
| pseudo-inverse `pinv(L)`, computed once | **O(V³)** |
| SMACOF, T ≤ 300 iterations, each forming B(X) and computing `L⁺(B X)` | O(T·V²) |
| stress, `_snap_shared`, fitting to the unit box | O(V²), O(V log V), O(V) |
| `count_crossings` over the 2S links | O(S²), done in chunks |

The cubic `pinv` is why `MAX_NODES = 6000`. At about 3500 nodes (the full,
unsimplified graph of `neghip`) the layout takes about two minutes, so large
graphs are simplified before they are laid out.

### 6–7. Export and write: O(N + V)

`extremum_graph_to_dict` and `check_export` touch every peak and saddle once,
plus the region array (O(N); the size check uses `bincount`). Writing the
JSON is linear in the size of the output. For volumes, `volume_data` adds
O(N) for the voxel values.

## Measured scaling

The bounds above can be checked against the NumPy-vs-torch numbers in
`observations.md` (§5, "GPU speed"; graph build plus extremum graph,
`benchmarks/backend_benchmark.py`):

| Field | N | NumPy | torch (RTX 3090) |
|---|---|---|---|
| 64³ | 0.26 M | 0.30 s | 0.13 s |
| `hydrogen_atom` 128³ | 2.1 M | 2.9 s | 0.70 s |
| smooth 256³ | 16.8 M | 43 s | 5.7 s |

Each step multiplies N by 8. The NumPy time grows by 9.7× and then 15×, a
little faster than linear. That fits O(N log N) sorting plus O(N log L)
pointer jumping, with cache effects on top at 16.8 M vertices. The GPU times
grow by 5.4× and 8.1× because the fixed cost of copying data to the device is
amortised over more work. These numbers were measured when the benchmark was
written; `python3 benchmarks/pipeline_stages.py` gives current per-stage
times.

## Where the time goes, and what would change the order

1. **High-dimensional kNN, O(N²·d).** This is the only term that is
   quadratic in N. An approximate search such as FAISS IVF/HNSW or
   `pynndescent` would bring it to about O(N log N) (≈ O(N·k·log N)), but the
   kNN graph would no longer be exact, so the extremum graph could change.
2. **Spine layout, O(V³).** This is cubic, but in V, not N, and V is capped.
   Stochastic stress majorisation, or a sparse SMACOF on a subset of the
   distances, would make it O(T·V²) or better.
3. **Module 4, O(C·m³ log m).** This only matters on kNN graphs with large
   hub degrees. Capping the degree, or packing the table by degree instead of
   padding every row to m, would remove the dependence on the largest
   degree.
4. **The Python loops in 3d and 3f.** They have the right order but a large
   constant factor. They only become noticeable when P and S reach the tens
   of thousands, for example on unsimplified 8-bit volumes.
