"""Check that figure edits changed only text (titles, labels, captions), not what is plotted (Dec 4, due diligence).

    python scripts/fig_data_check.py src/two_timescale_fig.py [src/... ...]     # torch scripts need the Mac

For each script: runs the version at git HEAD and the current version in two throw-away copies of the project (as in
scripts/check_figures.py), with matplotlib's savefig patched to record, for every saved figure, what is drawn on each
axes: line coordinates, scatter positions and values, bar/patch geometry, image arrays, and the axis scales (linear/log).
Text is NOT recorded. Prints SAME if every recorded array matches (to 1e-9), else what differs. Nothing in the project
is written.
"""
import json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "check_figures.py")).read().split("\ndef compare")[0]
ns = {"__file__": os.path.join(HERE, "check_figures.py")}
exec(src, ns)
ROOT = ns["ROOT"]

HOOK = r'''
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mf, matplotlib.collections as mc, matplotlib.patches as mp
OUT = os.environ["FIGDATA_OUT"]
_orig = mf.Figure.savefig
def r(a):
    a = np.asarray(a, dtype=float)
    return [list(a.shape), np.round(np.nan_to_num(a, nan=-9e9, posinf=9e9, neginf=-9e9), 9).ravel().tolist()]
def dump(fig, fname):
    rec = []
    for ax in fig.axes:
        d = {"xscale": ax.get_xscale(), "yscale": ax.get_yscale(), "lines": [], "colls": [], "patches": [], "images": []}
        for l in ax.get_lines():
            d["lines"].append(r(l.get_xydata()))
        for c in ax.collections:
            d["colls"].append([r(c.get_offsets()), r(c.get_array()) if c.get_array() is not None else None])
        for p in ax.patches:
            if isinstance(p, mp.Rectangle):
                d["patches"].append(r([p.get_x(), p.get_y(), p.get_width(), p.get_height()]))
        for im in ax.get_images():
            d["images"].append(r(im.get_array()))
        rec.append(d)
    db = json.load(open(OUT)) if os.path.exists(OUT) else {}
    db[os.path.basename(str(fname))] = rec
    json.dump(db, open(OUT, "w"))
def savefig(self, fname, *a, **k):
    dump(self, fname)
    return _orig(self, fname, *a, **k)
mf.Figure.savefig = savefig
import matplotlib.pyplot as plt
_ps = plt.savefig
plt.savefig = lambda fname, *a, **k: plt.gcf().savefig(fname, *a, **k)
'''


def run(script, version):
    tmp = ns["sandbox"](False)
    if version == "head":
        old = subprocess.run(["git", "show", f"HEAD:{script}"], cwd=ROOT, capture_output=True, text=True).stdout
        open(os.path.join(tmp, script), "w").write(old)
    open(os.path.join(tmp, "_fighook.py"), "w").write(HOOK)
    out = os.path.join(tmp, "_figdata.json")
    argv = next((j[0] for j in ns["JOBS"] if j[0][0] == script), [script])  # the script's check_figures job arguments, if any
    code = f"import _fighook, runpy, sys; sys.argv={argv!r}; runpy.run_path({script!r}, run_name='__main__')"
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp, capture_output=True, text=True,
                       env=dict(os.environ, FIGDATA_OUT=out, MPLBACKEND="Agg", PYTHONPATH=os.pathsep.join([tmp, os.path.join(tmp, "src")])))  # src/ on the path, as "python src/x.py" has it
    res = (json.load(open(out)) if os.path.exists(out) else {}, "") if not p.returncode else (None, (p.stderr.strip().splitlines() or [""])[-1][:200])
    shutil.rmtree(tmp, ignore_errors=True)  # Dec 6: the throw-away copies filled the disk
    return res


bad = 0
for s in sys.argv[1:]:
    a, ea = run(s, "head")
    b, eb = run(s, "current")
    if a is None or b is None:
        print(f"FAILED  {s}: {ea or eb}")
        bad += 1
        continue
    diffs = [f for f in sorted(set(a) | set(b)) if a.get(f) != b.get(f)]
    print(("SAME    " if not diffs else "CHANGED ") + s + (f"  ({len(a)} figure(s))" if not diffs else f"  differs: {diffs}"))
    bad += bool(diffs)
sys.exit(1 if bad else 0)
