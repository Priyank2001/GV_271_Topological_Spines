"""
Time every stage of the pipeline on the datasets of the web viewer.

Runs the same steps as ``pipeline.export_json.build_document`` and
``web/build_data.py``, with the settings in ``web/build_data.ENTRIES``, but with
a clock around each stage, and writes a Markdown table (rows = stages,
columns = datasets).

    python3 benchmarks/pipeline_stages.py                       # datasets in web/data/index.json
    python3 benchmarks/pipeline_stages.py pbmc3k fuel --repeat 1
    python3 benchmarks/pipeline_stages.py --no-variants -o out.md

Stages (wall-clock seconds, median of ``--repeat`` runs after one warm-up;
the viewer extras are timed on the first run only):

  1  load input           generator dataset or Open SciVis volume, from disk
  2  neighbour graph      kNN (any k) for point clouds, TTK's 14-neighbour grid for volumes
  3  extremum graph       the six stages clocked inside ``extremum_graph``:
       total order, peaks & basins (steepest ascent), saddles (AnyEG upper-link test),
       persistence (union-find sweep), loop relief, cancellations (p* / saturation)
  4  2-D embeddings       point clouds: one row per reducer (drawing only)
  5  spine layout         PCA start + stress majorisation of peaks and saddles
  6  export               data section + JSON dict + consistency check
  7  write JSON           serialise to disk (file size in the header)

The extra files ``web/build_data.py`` writes for the viewer (compare-mode
variants such as AnyEG, and the parallel-coordinates file) are timed in a
separate block, since they are not part of computing the graph.

Backends are the pipeline defaults (``auto``: the GPU for large graphs and for
the kNN search in more than 10 dimensions). The GPUs on the lab server are
shared, so GPU timings vary with their load. Files go to a temporary folder;
``web/data`` is not touched.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "web"))

from pipeline.export_json import (check_export, coords_document, embed_points,  # noqa: E402
                                  extremum_graph_to_dict, points_data, volume_data, write_json)
from pipeline.extremum_graph import extremum_graph  # noqa: E402
from pipeline.neighbor_graph import knn_graph, ttk_grid_graph  # noqa: E402
from pipeline.spine_layout import spine_layout  # noqa: E402

# Names of the clocks inside extremum_graph (its ``timings`` dict) -> row labels.
EG_STAGES = [
    ("order", "3a  total order (rank)"),
    ("ascent", "3b  peaks & basins (steepest ascent)"),
    ("passes", "3c  saddles (upper-link test)"),
    ("persistence", "3d  persistence (union-find)"),
    ("relief", "3e  loop relief"),
    ("simplification", "3f  cancellations (p*, saturation)"),
]
EMBED_LABEL = {"pca": "PCA", "random_projection": "random projection",
               "isomap": "Isomap", "tsne": "t-SNE"}


class Clock:
    """Collects named wall-clock laps."""

    def __init__(self):
        self.t: Dict[str, float] = {}

    @contextlib.contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        yield
        self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0


def run_once(spec: dict, out_dir: Path, variants: bool) -> tuple:
    """One full build of an entry; returns (timings, info)."""
    from pipeline.data_loader import load_dataset
    from pipeline.volume_loader import download, load_volume

    c = Clock()
    info: dict = {}
    if "volume" in spec:
        with c.stage("1   load input"):
            download(spec["volume"])
            vol = load_volume(spec["volume"])
            values = vol.values.reshape(-1)
        with c.stage("2   neighbour graph"):
            graph = ttk_grid_graph(vol.shape)
        coords = vol.coords
        meta = {"name": spec["volume"], "kind": "grid", "dimensions": 3,
                "grid_shape": [int(s) for s in vol.shape],
                "spacing": [float(s) for s in vol.spacing]}
        info.update(input="x".join(map(str, vol.shape[::-1])) + " grid", d=3, k="14-nbr")
    else:
        with c.stage("1   load input"):
            ds = load_dataset(spec["dataset"])
            values = np.asarray(ds.values)
            coords = np.asarray(ds.points)
        with c.stage("2   neighbour graph"):
            graph = knn_graph(coords, spec["k"])
        meta = {"name": ds.name, "kind": "points", "dimensions": int(ds.dimensions), "k": spec["k"]}
        if ds.truth.get("fixed_value_range"):
            meta["value_range"] = [float(x) for x in ds.truth["fixed_value_range"]]
        info.update(input="points", d=int(ds.dimensions), k=spec["k"])
    info.update(N=int(graph.num_nodes), edges=int(graph.num_edges) if hasattr(graph, "num_edges") else None)

    eg_t: dict = {}
    t0 = time.perf_counter()
    eg = extremum_graph(values, graph, timings=eg_t)
    c.t["3   extremum graph (sum of 3a-3f)"] = time.perf_counter() - t0
    for key, label in EG_STAGES:
        c.t[label] = eg_t[key]
    info.update(peaks=eg.num_peaks, saddles=eg.num_saddles)

    embeddings = {}
    for name in spec.get("embed") or []:
        with c.stage(f"4   2-D embedding: {EMBED_LABEL.get(name, name)}"):
            embeddings[name] = embed_points(coords, name)

    meta["simplify_threshold"] = None
    meta["initial_threshold"] = spec.get("initial_threshold")
    with c.stage("5   spine layout (PCA + stress)"):
        layout = spine_layout(eg, coords, spacing=np.asarray(meta["spacing"]) if "spacing" in meta else None)
    with c.stage("6   export (data section, dict, check)"):
        section = volume_data(vol) if "volume" in spec else points_data(values, embeddings=embeddings)
        doc = extremum_graph_to_dict(eg, coords=coords, meta=meta, include_region=True,
                                     full_peak_persistence=eg.peak_persistence,
                                     data=section, spine=layout)
        check_export(doc)
    name = spec.get("dataset") or spec["volume"]
    with c.stage("7   write JSON"):
        path = write_json(doc, out_dir / f"{name}.json")
    info["mb"] = path.stat().st_size / 1e6

    if variants:
        from comparison.sources import FieldSource
        from comparison.viewer_export import export_variants

        source = (FieldSource.volume(spec["volume"]) if "volume" in spec
                  else FieldSource.dataset(spec["dataset"], spec["k"]))
        with c.stage("V1  compare-mode variants (AnyEG, k sweep, ...)"):
            entries, _ = export_variants(source, doc, f"{name}.json",
                                         write=lambda d, f: write_json(d, out_dir / f),
                                         log=lambda *a: None)
        info["variants"] = len(entries)
        if "dataset" in spec:
            with c.stage("V2  parallel-coordinates file"):
                write_json(coords_document(coords), out_dir / f"{name}.coords.json")
    return c.t, info


def warm_up() -> None:
    """Load CUDA, sklearn and friends once so the first dataset is not charged for it."""
    rng = np.random.default_rng(0)
    pts = rng.random((40_000, 3))
    extremum_graph(np.sin(6 * pts).sum(1), knn_graph(pts, 10))
    hi = rng.random((5_000, 20)).astype(np.float32)
    knn_graph(hi, 10)
    embed_points(hi[:500], "pca")


def benchmark(names: List[str], repeat: int, variants: bool) -> tuple:
    from build_data import ENTRIES

    results, infos, skipped = {}, {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            spec = {k: v for k, v in ENTRIES[name].items() if k not in ("label", "text")}
            runs = []
            try:
                _check_input(spec)
            except FileNotFoundError as err:
                print(f"  {name}: skipped ({err})", file=sys.stderr, flush=True)
                skipped.append(name)
                continue
            for r in range(repeat):
                t, info_r = run_once(spec, Path(tmp), variants and r == 0)
                info = {**info_r, **{k: v for k, v in infos.get(name, {}).items() if k == "variants"}}
                infos[name] = info
                runs.append(t)
                print(f"  {name} run {r + 1}/{repeat}: {sum(v for k, v in t.items() if _is_top(k)):.2f}s",
                      file=sys.stderr, flush=True)
            results[name] = {k: statistics.median(r[k] for r in runs if k in r) for k in runs[0]}
    return results, infos, skipped


def _check_input(spec: dict) -> None:
    """Raise FileNotFoundError if a generator dataset has not been generated on this machine."""
    if "dataset" in spec:
        from pipeline.data_loader import DEFAULT_ROOT

        folder = Path(DEFAULT_ROOT) / spec["dataset"]
        missing = [f for f in ("points.npy", "values.npy", "truth.json") if not (folder / f).exists()]
        if missing:
            raise FileNotFoundError(f"{folder} is missing {missing}")


def _is_top(label: str) -> bool:
    """True for the stages that add up to the total (not the 3a-3f breakdown)."""
    return not label[1].isalpha()


def fmt(t: Optional[float]) -> str:
    if t is None:
        return "–"
    if t < 0.001:
        return "<0.001"
    return f"{t:.3f}" if t < 10 else f"{t:.1f}"


def machine() -> str:
    cpu = platform.processor() or platform.machine()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    gpu = "none"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    import os
    return f"CPU {cpu} ({os.cpu_count()} threads), GPU {gpu}, Python {platform.python_version()}"


def table(results: dict, infos: dict, repeat: int, variants: bool, skipped=()) -> str:
    names = list(results)
    rows = []
    for n in names:
        for label in results[n]:
            if label not in rows:
                rows.append(label)
    core = sorted([r for r in rows if not r.startswith("V")], key=lambda s: s.split()[0])
    extra = [r for r in rows if r.startswith("V")]

    def line(cells):
        return "| " + " | ".join(cells) + " |"

    out = [f"Wall-clock seconds, median of {repeat} run(s) after a warm-up "
           f"(viewer extras: first run only). {machine()}.",
           f"Measured {time.strftime('%Y-%m-%d')} with `python3 benchmarks/pipeline_stages.py`.", ""]
    out.append(line(["stage"] + [f"**{n}**" for n in names]))
    out.append(line(["---"] + ["--:"] * len(names)))
    out.append(line(["input"] + [f"{infos[n]['input']}, d = {infos[n]['d']}" for n in names]))
    out.append(line(["N (vertices)"] + [f"{infos[n]['N']:,}" for n in names]))
    out.append(line(["neighbourhood"] + [f"k = {infos[n]['k']}" if isinstance(infos[n]['k'], int)
                                         else str(infos[n]['k']) for n in names]))
    out.append(line(["peaks / saddles"] + [f"{infos[n]['peaks']} / {infos[n]['saddles']}" for n in names]))
    out.append(line(["JSON size (MB)"] + [f"{infos[n]['mb']:.2f}" for n in names]))
    for r in core:
        label = r.split(maxsplit=1)[1]
        label = f"&nbsp;&nbsp;↳ {label}" if not _is_top(r) else f"{r.split()[0]}. {label}"
        out.append(line([label] + [fmt(results[n].get(r)) for n in names]))
    totals = [sum(v for k, v in results[n].items() if _is_top(k) and not k.startswith("V")) for n in names]
    out.append(line(["**total (1–7)**"] + [f"**{fmt(t)}**" for t in totals]))
    if variants and extra:
        out.append(line(["*viewer extras*"] + [""] * len(names)))
        for r in extra:
            out.append(line([r.split(maxsplit=1)[1]] + [fmt(results[n].get(r)) for n in names]))
        out.append(line(["variant files"] + [str(infos[n].get("variants", "–")) for n in names]))
    if skipped:
        out.append("")
        out.append("Not measured (input not generated on this machine): " + ", ".join(skipped) + ".")
    return "\n".join(out) + "\n"


def default_names() -> List[str]:
    index = ROOT / "web" / "data" / "index.json"
    return [d["id"] for d in json.loads(index.read_text())["datasets"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="entries of web/build_data.py (default: those in index.json)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--no-variants", action="store_true", help="skip the compare-mode files")
    ap.add_argument("-o", "--output", type=Path, help="also write the table to this file")
    args = ap.parse_args()

    names = args.names or default_names()
    warm_up()
    results, infos, skipped = benchmark(names, args.repeat, not args.no_variants)
    text = table(results, infos, args.repeat, not args.no_variants, skipped)
    print(text)
    if args.output:
        args.output.write_text(text)
        (args.output.with_suffix(".json")).write_text(json.dumps({"results": results, "info": infos}, indent=1))


if __name__ == "__main__":
    main()
