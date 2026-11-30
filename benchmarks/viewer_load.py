"""
Time the last stage of the pipeline: the Three.js viewer loading each dataset.

Serves ``web/`` on a free local port, opens the viewer in headless Chromium
(Playwright) and, for every dataset in ``web/data/index.json``, measures

  fetch + parse   download ``<name>.json`` from the local server and ``JSON.parse`` it
  load to frame   switching the viewer to the dataset (``#name``) until two
                  animation frames later: fetch, parse, spine scene, contours,
                  data view (scatterplot or volume), slider, first drawn frame

Median of ``--repeat`` runs; each run opens a fresh page on another dataset
first, so nothing is cached in the page. Needs Playwright with Chromium; on the
lab server run it with the user-local install (software WebGL, SwiftShader):

    ~/Priyank/Tools/webgl/run.sh benchmarks/viewer_load.py [names ...] [--repeat 3]

SwiftShader draws on the CPU, so the "load to frame" times are an upper bound;
a browser with a real GPU is faster. "fetch + parse" does not depend on the GPU.
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parent.parent / "web"
ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
        "--ignore-gpu-blocklist", "--enable-webgl", "--no-sandbox"]

FETCH_JS = """async (file) => {
  const t0 = performance.now();
  const res = await fetch('data/' + file, {cache: 'no-store'});
  const text = await res.text();
  const t1 = performance.now();
  JSON.parse(text);
  const t2 = performance.now();
  return [t1 - t0, t2 - t1, text.length];
}"""

SWITCH_JS = """async (id) => {
  const s = window.gv.state;
  const before = s.loads ?? 0;
  const frame = () => new Promise((r) => requestAnimationFrame(() => r()));
  const t0 = performance.now();
  location.hash = '#' + id;
  while (!((s.loads ?? 0) > before && s.entry?.id === id && s.doc)) {
    await new Promise((r) => setTimeout(r, 1));
  }
  await frame(); await frame();
  return performance.now() - t0;
}"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("-o", "--output", type=Path, help="also write the table to this file")
    args = ap.parse_args()

    index = json.loads((WEB / "data" / "index.json").read_text())["datasets"]
    entries = [d for d in index if not args.names or d["id"] in args.names]
    port = free_port()
    server = subprocess.Popen([sys.executable, str(WEB / "serve.py"), str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = []
    try:
        time.sleep(1.0)
        with sync_playwright() as p:
            browser = p.chromium.launch(args=ARGS)
            for entry in entries:
                other = next(d["id"] for d in index if d["id"] != entry["id"])
                fetch, parse, load = [], [], []
                for _ in range(args.repeat):
                    page = browser.new_page(viewport={"width": 1500, "height": 850})
                    page.set_default_timeout(300_000)
                    page.goto(f"http://127.0.0.1:{port}/index.html?debug#{other}")
                    page.wait_for_function("window.gv && window.gv.state.doc && window.gv.state.loads >= 1")
                    f, q, size = page.evaluate(FETCH_JS, entry["file"])
                    fetch.append(f), parse.append(q)
                    load.append(page.evaluate(SWITCH_JS, entry["id"]))
                    page.close()
                rows.append((entry["id"], size / 1e6, statistics.median(fetch),
                             statistics.median(parse), statistics.median(load)))
                print(f"  {entry['id']}: {rows[-1][-1]:.0f} ms", file=sys.stderr, flush=True)
            renderer = None
            page = browser.new_page()
            renderer = page.evaluate("""() => { const gl = document.createElement('canvas').getContext('webgl2');
                const e = gl && gl.getExtension('WEBGL_debug_renderer_info');
                return gl ? gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : 'none'; }""")
            version = browser.version
            browser.close()
    finally:
        server.terminate()

    out = [f"Milliseconds, median of {args.repeat} run(s). Headless Chromium {version}, "
           f"WebGL renderer: {renderer}.",
           f"Measured {time.strftime('%Y-%m-%d')} with `benchmarks/viewer_load.py`.", "",
           "| dataset | JSON (MB) | fetch (ms) | JSON.parse (ms) | load to first frame (ms) |",
           "| --- | --: | --: | --: | --: |"]
    for name, mb, f, q, load in rows:
        out.append(f"| {name} | {mb:.2f} | {f:.0f} | {q:.0f} | {load:.0f} |")
    text = "\n".join(out) + "\n"
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
