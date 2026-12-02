import argparse, glob
from .build import build

ap = argparse.ArgumentParser(
    prog="python -m runviz", description="Build a self-contained HTML dashboard from a runs/ folder."
)
ap.add_argument("runs_dir", nargs="?", default="runs", help="folder with one subfolder per run (default: runs)")
ap.add_argument("-o", "--out", default="runviz.html", help="output HTML file (default: runviz.html)")
ap.add_argument(
    "-c", "--config", default="runviz.json", help="optional project config (default: runviz.json if present)"
)
ap.add_argument(
    "--layers", nargs="*", default=[], help="layer-explorer JSON files (globs allowed), e.g. explore/layers_*.json"
)
ap.add_argument("--title", default=None)
a = ap.parse_args()
files = sorted({f for g in a.layers for f in glob.glob(g)})
path, n, mb = build(a.runs_dir, a.out, a.config, files, a.title)
print(f"runviz: wrote {path}: {n} runs, {len(files)} layer files, {mb:.1f} MB. Open it in a browser (works offline).")
