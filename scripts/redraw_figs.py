"""Redraw figures after a label-only restyle (Dec 6). Runs the named scripts' check_figures JOBS in a throw-away copy of the
project (same sandbox as scripts/check_figures.py), then copies the PNGs they wrote into figures/: a dated snapshot
(check_figures.DATED) is never overwritten, its `_dec2` updated copy is replaced instead. notes/ in the sandbox are discarded.

    python scripts/redraw_figs.py src/wd_fig.py src/checkin_figs.py ...      # torch jobs need the Mac
    python scripts/redraw_figs.py --numpy                                     # every numpy job in check_figures.JOBS

Use only after scripts/fig_data_check.py printed SAME for the script (plotted data identical to git HEAD).
"""
import glob, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "check_figures.py")).read().split("\ndef compare")[0]
ns = {"__file__": os.path.join(HERE, "check_figures.py")}
exec(src, ns)
ROOT, JOBS, DATED = ns["ROOT"], ns["JOBS"], ns["DATED"]

want = sys.argv[1:]
jobs = [j for j in JOBS if not j[2]] if want == ["--numpy"] else [j for j in JOBS if j[0][0] in want]
extra = [w for w in want if w != "--numpy" and not any(j[0][0] == w for j in JOBS)]
jobs += [([w], {}, False, False) for w in extra]  # a script with no JOBS entry: plain run, no args
for args, env, _, _ in jobs:
    tmp = ns["sandbox"](False)
    p = subprocess.run([sys.executable] + args, cwd=tmp, capture_output=True, text=True,
                       env=dict(os.environ, **env, MPLBACKEND="Agg"))
    if p.returncode:
        print(f"FAILED {args} {env}: {(p.stderr.strip().splitlines() or [''])[-1][:200]}")
        shutil.rmtree(tmp, ignore_errors=True)
        continue
    for f in sorted(glob.glob(os.path.join(tmp, "figures", "*.png"))):
        b = os.path.basename(f)
        dst = b[:-4] + "_dec2.png" if b in DATED else b
        if not os.path.exists(os.path.join(ROOT, "figures", dst)):  # archived / superseded output: never re-created here
            print(f"{args[0]} {env or ''} -> figures/{dst} NOT written (no such current figure; see figures/archive_stale/README.md)")
            continue
        shutil.copy2(f, os.path.join(ROOT, "figures", dst))
        print(f"{args[0]} {env or ''} -> figures/{dst}" + ("  (dated snapshot kept; updated copy replaced)" if b in DATED else ""))
    shutil.rmtree(tmp, ignore_errors=True)
