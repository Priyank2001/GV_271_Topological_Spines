"""
QAOA angle tuning as a landscape problem: where the usual "coarse grid, then local search" recipe fails.

Modules (one job each):

    sim.py      exact batched statevector simulation of QAOA for (weighted) MaxCut, with gradients
    study.py    instances, ground truth, the start-point strategies, the benchmark
                (``python -m qaoa.study``)
    plot.py     figures (``python -m qaoa.plot``)

Results go to comparison/results/qaoa_*; caches to data/qaoa/ (ignored by git).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "qaoa"
RESULTS = ROOT / "comparison" / "results"
