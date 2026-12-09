"""Rule 15 with training time on the x axis (presentation of saved runs/<r>/neuron_q3.npz; no new metric).
    python src/rule15_time_fig.py    # -> figures/rule15_over_time.png
Left: rest share of the uncut model and of the same checkpoint after the rank-2K W_L cut, at every checkpoint,
x = step / clean t_gen; thin lines = 12 runs, thick = median, band = middle half. Right: uncut minus cut.
Rule 15 itself is read at 0.8 t_gen (dotted line).
"""

import glob, os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

GRID = np.linspace(0.05, 1.3, 251)
U, C, R = [], [], []
for d in sorted(glob.glob("runs/zp113_f03_*")) + sorted(glob.glob("runs/zp97_f03_*")):
    if not os.path.exists(f"{d}/neuron_q3.npz"):
        continue
    Q = np.load(f"{d}/neuron_q3.npz")
    L = np.load(f"{d}/laser.npz")
    st = L["step"].astype(float)
    tg = float(st[np.argmax(L["base_acc/tc"] >= 0.95)])
    x = Q["step"].astype(float) / tg
    U.append(np.interp(GRID, x, Q["s"], right=np.nan))
    C.append(np.interp(GRID, x, Q["s_cut2K"], right=np.nan))
    R.append(float(Q["s_ref"]))
U, C = np.array(U), np.array(C)
G = U - C
fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.4))
for A, col, lab in ((U, "black", "uncut model"), (C, "tab:red", "after the rank-2K cut")):
    for row in A:
        a.plot(GRID, row, color=col, lw=0.5, alpha=0.3)
    a.fill_between(GRID, np.nanpercentile(A, 25, 0), np.nanpercentile(A, 75, 0), color=col, alpha=0.18, lw=0)
    a.plot(GRID, np.nanmedian(A, 0), color=col, lw=2.3, label=lab)
a.axhspan(
    min(R), max(R), color="tab:blue", alpha=0.15, lw=0, label=f"end of training, all runs ({min(R):.2f}-{max(R):.2f})"
)
for ax in (a, b):
    ax.axvline(1.0, color="gray", ls="--", lw=1)
    ax.axvline(0.8, color="gray", ls=":", lw=1)
    ax.grid(alpha=0.25)
    ax.set_xlim(0.05, 1.3)
    ax.set_xlabel(
        "training time as a fraction of the grok step (1.0 = the grok; dotted = 0.8, where rule 15 is read)",
        fontsize=8.5,
    )
a.set_ylabel("rest share of the MLP output signal (0-1)")
a.set_ylim(0, 1)
a.legend(frameon=False, fontsize=8.5, loc="lower left")
a.set_title("rest share vs training time: uncut model and after the rank-2K cut", fontsize=10)
for row in G:
    b.plot(GRID, row, color="tab:purple", lw=0.5, alpha=0.35)
b.fill_between(GRID, np.nanpercentile(G, 25, 0), np.nanpercentile(G, 75, 0), color="tab:purple", alpha=0.2, lw=0)
b.plot(GRID, np.nanmedian(G, 0), color="tab:purple", lw=2.3)
b.axhline(0, color="gray", lw=1)
b.set_ylabel("rest share, uncut minus cut (above 0 = the cut lowers it)")
b.set_title("drop in rest share from the cut vs training time", fontsize=10)
header(fig, "Rest share (non-circuit share of the MLP output signal) vs training time, uncut and after the rank-2K cut, 12 base runs",
       "Thin lines: one per run; thick: median; band: middle half of runs; blue band: end-of-training values. Dotted = 0.8 of the grok, where "
       "the pre-registered test (rule 15) is read; dashed = the grok.")
fig.savefig("figures/rule15_over_time.png", dpi=200)
i = lambda v: int(np.argmin(abs(GRID - v)))
print(
    "median gap at 0.3/0.5/0.7/0.8/0.9/0.95/1.0:",
    [round(float(np.nanmedian(G[:, i(v)])), 3) for v in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0)],
    "peak median gap",
    round(float(np.nanmax(np.nanmedian(G, 0))), 3),
    "at x =",
    round(float(GRID[int(np.nanargmax(np.nanmedian(G, 0)))]), 2),
)
