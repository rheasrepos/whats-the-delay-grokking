"""Check that the current src/train.py reproduces a saved continuation (Dec 4, before rule 57E; --tol added Dec 7).

    python scripts/replay_check.py ct32_zp113_f03_wd3_s4_f0.5_we_four             # exact: IDENTICAL / DIFFERENT
    python scripts/replay_check.py ct22_zp97_f03_tf_s0_four_rand0 --tol 1e-3      # gate used by run_prand.sh
    python scripts/replay_check.py <run> --compare-only [--tol 1e-3]              # compare an existing _replay_<run>, no training

Re-runs the saved run's own config (same init checkpoint, seed, cut, steps) under the name _replay_<run>, compares its
metrics.npz with the saved one, then removes nothing (delete runs/_replay_<run> yourself afterwards).
Exact mode prints IDENTICAL metrics or DIFFERENT metrics: <keys>. With --tol it also prints, on its own line,
"TOLERANCE PASS" if T (first evaluation with clean test acc >= 0.95, minus the start step) is equal in both runs and every
metric differs by at most tol at every evaluation, else "TOLERANCE FAIL: <reason>" (Dec 7, Rhea: "T equal + tolerance").
"""
import argparse, json, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--tol", type=float, default=None)
ap.add_argument("--compare-only", action="store_true")
A = ap.parse_args()
run = A.run
c = json.load(open(f"runs/{run}/config.json"))
skip = {"name", "last_step", "grok_step", "wall_s", "device"}
cmd = [sys.executable, "src/train.py"]
for k, v in c.items():
    if k in skip or v is None or v is False or v == "":
        continue
    cmd += [f"--{k}"] if v is True else [f"--{k}", str(v)]
cmd += ["--name", f"_replay_{run}"]
print(" ".join(cmd[1:]))
if not A.compare_only:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
a, b = np.load(f"runs/{run}/metrics.npz"), np.load(f"runs/_replay_{run}/metrics.npz")
same = all(a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in a.files)
print("IDENTICAL metrics" if same else "DIFFERENT metrics: " + ", ".join(k for k in a.files if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])))
if A.tol is not None:
    t0 = c["start_step"]

    def T(M):
        i = np.where(M["test_acc_clean"] >= 0.95)[0]
        return None if not len(i) else int(M["step"][i[0]] - t0)

    shape_bad = [k for k in a.files if a[k].shape != b[k].shape]
    worst = {k: float(np.max(np.abs(a[k] - b[k]))) for k in a.files if k not in shape_bad and a[k].size}
    over = {k: v for k, v in worst.items() if v > A.tol}
    print("max |difference| per metric: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    if shape_bad:
        print(f"TOLERANCE FAIL: different lengths for {shape_bad}")
    elif T(a) != T(b):
        print(f"TOLERANCE FAIL: T differs ({T(a)} vs {T(b)})")
    elif over:
        print(f"TOLERANCE FAIL: above {A.tol:g}: {over}")
    else:
        print(f"TOLERANCE PASS (T = {T(a)} in both; every metric within {A.tol:g})")
