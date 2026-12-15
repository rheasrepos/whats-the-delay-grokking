"""Check the Dec 3 'skip runs without laser.npz' guards (key_check, neuron_q3, fixed_points, sensitivity, open_search).

    python scripts/check_guards.py      # torch needed for key_check / neuron_q3 / open_search (run on the Mac)

Runs each script in a throw-away copy of the project (same copy as scripts/check_figures.py) and checks that it finishes
and that every notes file it rewrites is byte-identical to the one in notes/. open_search.py skips runs that already have
open_search.npz, so for it this only checks that it starts and skips cleanly. Nothing in the project is written.
"""
import filecmp, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "check_figures.py")).read().split("\ndef compare")[0]
ns = {"__file__": os.path.join(HERE, "check_figures.py")}
exec(src, ns)
tmp = ns["sandbox"](False)
print("copy of the project:", tmp, flush=True)
bad = 0
for s in ("key_check", "neuron_q3", "fixed_points", "sensitivity", "open_search"):
    r = subprocess.run([sys.executable, f"src/{s}.py"], cwd=tmp, capture_output=True, text=True,
                       env=dict(os.environ, MPLBACKEND="Agg"))
    ok = r.returncode == 0
    bad += not ok
    print(f"{s}: {'ok' if ok else 'FAILED: ' + (r.stderr.strip().splitlines() or [''])[-1][:200]}", flush=True)
diff = [f for f in sorted(os.listdir(os.path.join(tmp, "notes"))) if f.endswith(".md")
        and os.path.exists(os.path.join(ns["ROOT"], "notes", f))
        and not filecmp.cmp(os.path.join(tmp, "notes", f), os.path.join(ns["ROOT"], "notes", f), shallow=False)]
print("notes files that differ after the re-run:", ", ".join(diff) or "none")
sys.exit(1 if bad or diff else 0)
