"""EXPLORATORY (Nov 17; see notes/pipeline.md): every measure rescaled to its own progress, so curves are comparable.
    python src/progress_fig.py     # -> figures/all_measures_progress.png, notes/progress_alignment.md
progress = (y - plateau) / (final - plateau); plateau = median of y over 0.1-0.3 t_gen, final = y at the reference
checkpoint; x = step / clean t_gen. Midpoint = first x >= 0.3 with progress >= 0.5. Lead over accuracy = integral
over x in [0.3, 1] of (progress - accuracy progress): positive = that measure is further through its own transition
than accuracy is, summed over the window (units: fraction of t_gen). Spread = area between the upper and lower
envelope of the rest-share, overlap and effective-rank progress curves over [0.3, 1]. Reads saved outputs only.
"""

import glob, os, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header
from versions import require_one_laser_version

dirs = sorted(glob.glob("runs/zp113_f03_*")) + sorted(glob.glob("runs/zp97_f03_*"))
require_one_laser_version(dirs)
COL = {
    "clean acc": "black",
    "rest share": "tab:orange",
    "overlap(2K)": "tab:green",
    "circuit fraction": "tab:blue",
    "erank(W_L)": "tab:purple",
}
NICE = {"clean acc": "clean test accuracy", "rest share": "rest share (non-circuit signal)", "overlap(2K)": "overlap of top-2K directions with circuit",
        "circuit fraction": "circuit share of W_L norm", "erank(W_L)": "effective rank of W_L"}
GRID = np.linspace(0.0, 1.5, 601)
WIN = (GRID >= 0.3) & (GRID <= 1.0)
dx = GRID[1] - GRID[0]
runs = []
for d in dirs:
    name = os.path.basename(d)
    need = ["laser.npz", "neuron_q3.npz", "recompute_k.npz", "spectra.npz"]
    if not all(os.path.exists(f"{d}/{f}") for f in need):
        print(name, "skipped (missing file)")
        continue
    L, Q, R, S = (np.load(f"{d}/{f}") for f in need)
    st = L["step"].astype(float)
    tc = L["base_acc/tc"]
    if not (tc >= 0.95).any():
        continue
    tg = float(st[np.argmax(tc >= 0.95)])
    ref = float(L["ref_step"])
    raw = {
        "clean acc": (st, tc),
        "rest share": (Q["step"].astype(float), Q["s"]),
        "overlap(2K)": (R["step"].astype(float), R["ov"]),
        "circuit fraction": (R["step"].astype(float), R["C"] / np.maximum(R["C"] + R["M"], 1e-12)),
        "erank(W_L)": (S["step"].astype(float), S["erank/w_l"]),
    }
    prog = {}
    for k, (x, y) in raw.items():
        w = (x >= 0.1 * tg) & (x <= 0.3 * tg)
        y0 = float(np.median(y[w]))
        y1 = float(y[int(np.argmin(abs(x - ref)))])
        prog[k] = np.interp(GRID, x / tg, (y - y0) / (y1 - y0), right=np.nan)
    runs.append((name, tg, prog))


def mid(p):
    i = np.where((GRID >= 0.3) & (p >= 0.5))[0]
    return float(GRID[i[0]]) if len(i) else np.nan


ncol = 4
nrow = int(np.ceil(len(runs) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow), sharex=True, sharey=True, squeeze=False)
for ax in axes.ravel()[len(runs) :]:
    ax.axis("off")
out = [
    "# Progress alignment (src/progress_fig.py) -- EXPLORATORY, outside rules 1-17",
    "",
    "Definitions in the script's docstring. x = step / clean t_gen. All values use t_gen and the reference checkpoint (hindsight).",
    "",
    "## Midpoint (x where each measure is halfway through its own transition; accuracy is ~1 by construction)",
    "",
    "| run | " + " | ".join(COL) + " | order, earliest first |",
    "|---|" + "---|" * (len(COL) + 1),
]
leads = [
    "",
    "## Lead over accuracy (integral of progress minus accuracy progress, x in 0.3-1.0) and spread",
    "",
    "| run | rest share | overlap(2K) | circuit fraction | erank(W_L) | spread of rest share / overlap / erank |",
    "|---|---|---|---|---|---|",
]
M = {k: [] for k in COL}
Ld = {k: [] for k in COL}
Sp = []
for ax, (name, tg, prog) in zip(axes.ravel(), runs):
    for k, p in prog.items():
        ax.plot(GRID, p, color=COL[k], lw=1.4)
    trio = np.vstack([prog["rest share"], prog["overlap(2K)"], prog["erank(W_L)"]])[:, WIN]
    ax.fill_between(GRID[WIN], trio.min(0), trio.max(0), color="gray", alpha=0.18, lw=0)
    ax.axvline(1, color="gray", ls="--", lw=0.8)
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_xlim(0, 1.5)
    ax.set_ylim(-0.25, 1.3)
    ax.set_title(f"{name}  (grok step t_gen = {tg:.0f})", fontsize=9)
    ax.grid(alpha=0.25)
    m = {k: mid(p) for k, p in prog.items()}
    order = " < ".join(sorted(m, key=lambda k: (np.isnan(m[k]), m[k])))
    out.append(f"| {name} | " + " | ".join(f"{m[k]:.3f}" for k in COL) + f" | {order} |")
    ld = {k: float(np.nansum((prog[k] - prog["clean acc"])[WIN]) * dx) for k in COL}
    sp = float(np.nansum(trio.max(0) - trio.min(0)) * dx)
    leads.append(f"| {name} | " + " | ".join(f"{ld[k]:+.3f}" for k in list(COL)[1:]) + f" | {sp:.3f} |")
    for k in COL:
        M[k].append(m[k])
        Ld[k].append(ld[k])
    Sp.append(sp)
out.append("| **median** | " + " | ".join(f"{np.nanmedian(M[k]):.3f}" for k in COL) + " | |")
out.append("| **range** | " + " | ".join(f"{np.nanmin(M[k]):.2f}-{np.nanmax(M[k]):.2f}" for k in COL) + " | |")
leads.append(
    "| **median** | " + " | ".join(f"{np.median(Ld[k]):+.3f}" for k in list(COL)[1:]) + f" | {np.median(Sp):.3f} |"
)
leads.append(
    "| **range** | "
    + " | ".join(f"{min(Ld[k]):+.2f} to {max(Ld[k]):+.2f}" for k in list(COL)[1:])
    + f" | {min(Sp):.2f}-{max(Sp):.2f} |"
)
for ax in axes[-1]:
    ax.set_xlabel("training step / grok step t_gen (1 = the clean grok)")
for ax in axes[:, 0]:
    ax.set_ylabel("progress of the measure\n(0 = plateau value, 1 = end of training)")
h = [plt.Line2D([], [], color=c, lw=1.6) for c in COL.values()] + [
    plt.Rectangle((0, 0), 1, 1, color="gray", alpha=0.18)
]
fig.legend(
    h,
    [NICE[k] for k in COL] + ["spread of rest share / overlap / effective rank, x in 0.3-1"],
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=9,
)
header(fig, "Progress of five measures from their plateau value to their final value vs training time, one panel per base run",
       "Each line is one measure rescaled so 0 = its plateau value and 1 = its end-of-training value; dotted = halfway; dashed = the grok. "
       "Descriptive (transition windows).", top=None)
fig.tight_layout(rect=(0, 0.7 / (3.3 * nrow), 1, 1 - (0.19 + 0.145 + 0.04) / fig.get_size_inches()[1]))
fig.savefig("figures/all_measures_progress.png", dpi=200)
open("notes/progress_alignment.md", "w").write("\n".join(out + leads) + "\n")
print("\n".join(out + leads))
