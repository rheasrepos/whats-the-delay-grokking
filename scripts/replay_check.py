"""Check that the current src/train.py reproduces a saved continuation exactly (Dec 4, before rule 57E).

    python scripts/replay_check.py ct32_zp113_f03_wd3_s4_f0.5_we_four

Re-runs the saved run's own config (same init checkpoint, seed, cut, steps) under the name _replay_<run>, compares its
metrics.npz with the saved one, then removes nothing (delete runs/_replay_<run> yourself afterwards).
"""
import json, subprocess, sys
import numpy as np

run = sys.argv[1]
c = json.load(open(f"runs/{run}/config.json"))
skip = {"name", "last_step", "grok_step", "wall_s", "device"}
cmd = [sys.executable, "src/train.py"]
for k, v in c.items():
    if k in skip or v is None or v is False or v == "":
        continue
    cmd += [f"--{k}"] if v is True else [f"--{k}", str(v)]
cmd += ["--name", f"_replay_{run}"]
print(" ".join(cmd[1:]))
subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
a, b = np.load(f"runs/{run}/metrics.npz"), np.load(f"runs/_replay_{run}/metrics.npz")
same = all(np.array_equal(a[k], b[k]) for k in a.files)
print("IDENTICAL metrics" if same else "DIFFERENT metrics: " + ", ".join(k for k in a.files if not np.array_equal(a[k], b[k])))
