"""Check of "lam_max tracks the loss level" (Dec 6, POST HOC, DESCRIPTIVE; notes/pipeline.md, Dec 6). numpy only.

    python src/lam_loss_check.py      # -> notes/lam_loss_check.md

Reads the lam_max and training-loss values src/sharpness.py (rule 42) cached per checkpoint in runs/<run>/sharpness.npz;
nothing is recomputed. Per run: Spearman rho between lam_max and training loss across its cached checkpoints (average
ranks for ties), the number of checkpoints, and the ranges of both. No bar (Rhea).
"""
import glob, os
import numpy as np


def ranks(v):
    v = np.asarray(v, float)
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[o] = np.arange(1, len(v) + 1)
    for u in np.unique(v):  # average ranks for ties
        m = v == u
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


rows = []
for f in sorted(glob.glob("runs/*/sharpness.npz")):
    run = os.path.basename(os.path.dirname(f))
    Z = np.load(f, allow_pickle=True)["rows"].item()
    st = sorted(Z)
    lam = [Z[s]["lam_max"] for s in st]
    loss = [Z[s]["loss"] for s in st]
    rho = spearman(lam, loss) if len(st) >= 3 else float("nan")
    rows.append(f"| {run} | {len(st)} | {rho:+.3f} | {min(lam):.3g} - {max(lam):.3g} | {min(loss):.2e} - {max(loss):.2e} |")
out = ["# lam_max vs training loss across checkpoints (POST HOC check; src/lam_loss_check.py)", "",
       "Values cached by src/sharpness.py (rule 42) at each measured checkpoint; nothing recomputed. rho = Spearman rank",
       "correlation between lam_max and training loss across a run's checkpoints (+1 = same order, 0 = unrelated). No bar.", "",
       "| run | checkpoints | Spearman rho | lam_max range | training loss range |", "|---|---|---|---|---|"] + rows
open("notes/lam_loss_check.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
