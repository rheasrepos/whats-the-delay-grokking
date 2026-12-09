"""Timing chart from notes/progress_alignment.md (EXPLORATORY, same definitions as src/progress_fig.py).
One row per measure, one dot per run: the point in training (step / clean t_gen) where that measure is halfway
between its plateau value and its end-of-training value. No y scale: only 'when'.
    python src/midpoint_fig.py     # -> figures/midpoints.png   (run src/progress_fig.py first)
"""

import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

names, rows = None, []
for line in open("notes/progress_alignment.md"):
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if line.startswith("| run | clean acc"):
        names = c[1:6]
    elif names and re.match(r"\| (zp\S+) \|", line) and len(c) >= 7 and "<" in c[6]:
        rows.append((c[0], [float(v) for v in c[1:6]]))
V = np.array([r[1] for r in rows])
wd = ["wd0.3" if "wd0.3" in r[0] else "wd3" if "wd3" in r[0] else "p97" if "zp97" in r[0] else "wd1" for r in rows]
COL = {"wd0.3": "tab:orange", "wd1": "tab:green", "wd3": "tab:pink", "p97": "tab:blue"}
LAB = {"wd0.3": "p=113, wd 0.3", "wd1": "p=113, wd 1", "wd3": "p=113, wd 3", "p97": "p=97, wd 1"}
order = np.argsort(np.median(V, 0))
nice = {
    "clean acc": "clean test accuracy",
    "rest share": "rest share (non-circuit signal)",
    "overlap(2K)": "overlap of top-2K directions with circuit",
    "circuit fraction": "circuit share of W_L norm",
    "erank(W_L)": "effective rank of W_L",
}
fig, ax = plt.subplots(figsize=(9, 3.6))
rng = np.random.default_rng(0)
seen = set()
for y, j in enumerate(order[::-1]):
    for i in range(len(rows)):
        ax.scatter(
            V[i, j],
            y + rng.uniform(-0.16, 0.16),
            c=COL[wd[i]],
            s=38,
            zorder=3,
            label=None if wd[i] in seen else LAB[wd[i]],
        )
        seen.add(wd[i])
    m = np.median(V[:, j])
    ax.plot([m, m], [y - 0.3, y + 0.3], c="black", lw=2, zorder=2)
    ax.text(1.005, y, f"median {m:.2f}", va="center", fontsize=8, transform=ax.get_yaxis_transform())
ax.axvline(1.0, c="gray", ls="--", lw=1)
ax.text(1.0, len(order) - 0.45, "grok", ha="center", fontsize=8, color="gray")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([nice[names[j]] for j in order[::-1]], fontsize=9)
ax.set_xlim(0.5, 1.05)
ax.set_xlabel(
    "training time as a fraction of the grok step (1.0 = the grok)\nwhen the measure is halfway between its plateau and final value",
    fontsize=9,
)
ax.grid(axis="x", alpha=0.3)
ax.legend(frameon=False, fontsize=8, loc="lower left")
header(fig, "Time at which each measure is halfway from its plateau value to its final value vs measure, 12 base runs",
       "One dot per run (colour = setting), x = training time as a fraction of the grok step. Descriptive (open search / transition windows).")
fig.savefig("figures/midpoints.png", dpi=200)
print("wrote figures/midpoints.png", V.shape)
