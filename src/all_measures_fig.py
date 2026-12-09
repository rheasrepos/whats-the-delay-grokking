"""All existing measures on one time axis per run (descriptive figure; no new metric, nothing is recomputed).

    python src/all_measures_fig.py            # the 12 runs of rules 1-16 -> figures/all_measures.png
    RUN_GLOBS="runs/nanda113_f03_*" OUT_PNG=figures/all_measures_nanda.png python src/all_measures_fig.py

Reads saved outputs only: laser.npz, spectra.npz, recompute_k.npz, neuron_q3.npz. One panel per run.
x = step / t_gen, with t_gen = first checkpoint with CLEAN test accuracy >= 0.95 (laser.npz base_acc/tc), so x = 1 is
the grok in every panel. Every curve already lives on a 0-1 scale, so all share one y axis:
    clean test accuracy            laser.npz   base_acc/tc
    W_U cut gain (validation rank) laser.npz   fine/sel_acc/w_u - base_acc/rp        (rules 1-2; unlock = 0.05)
    rest share s(t)                neuron_q3.npz  s                                   (rule 15)
    overlap(k* = 2K)               recompute_k.npz  ov                                (correction 14)
    circuit fraction ||C|| / (||C|| + ||M||)   recompute_k.npz  C, M                  (0.5 = the ||C|| > ||M|| crossing)
    effective rank of W_L / its value at t_mem   spectra.npz  erank/w_l               (rule 7; onset = 0.9)
A run that lacks a file simply has fewer curves; the script prints what was missing.
"""

import glob, os, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header
try:
    from versions import require_one_laser_version
except ImportError:  # versions.py not present: run without the guard
    require_one_laser_version = None

RUN_GLOBS = os.environ.get("RUN_GLOBS", "runs/zp113_f03_* runs/zp97_f03_*").split()
OUT_PNG = os.environ.get("OUT_PNG", "figures/all_measures.png")
XMAX = float(os.environ.get("XMAX", "1.5"))
dirs = [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]
if require_one_laser_version:
    require_one_laser_version(dirs)

COL = {
    "clean acc": "black",
    "W_U cut gain": "tab:red",
    "rest share": "tab:orange",
    "overlap(2K)": "tab:green",
    "circuit fraction": "tab:blue",
    "erank(W_L) / erank at t_mem": "tab:purple",
}
NICE = {"clean acc": "clean test accuracy", "W_U cut gain": "accuracy added by the best W_U cut (points / 100)", "rest share": "rest share (non-circuit signal)",
        "overlap(2K)": "overlap of top-2K directions with circuit", "circuit fraction": "circuit share of W_L norm",
        "erank(W_L) / erank at t_mem": "effective rank of W_L relative to its value at memorization"}


def load(d, f):
    p = os.path.join(d, f)
    return np.load(p) if os.path.exists(p) else None


runs = []
for d in dirs:
    name = os.path.basename(d)
    L = load(d, "laser.npz")
    if L is None:
        print(f"{name}: no laser.npz, skipped")
        continue
    st = L["step"].astype(float)
    tc = L["base_acc/tc"]
    if not (tc >= 0.95).any():
        print(f"{name}: never reaches 0.95 clean accuracy, skipped")
        continue
    tg = float(st[np.argmax(tc >= 0.95)])
    curves = {"clean acc": (st, tc)}
    missing = []
    if "fine/sel_acc/w_u" in L.files and "base_acc/rp" in L.files:
        curves["W_U cut gain"] = (st, L["fine/sel_acc/w_u"] - L["base_acc/rp"])
    else:
        missing.append("fine grid")
    Q = load(d, "neuron_q3.npz")
    if Q is not None:
        curves["rest share"] = (Q["step"].astype(float), Q["s"])
    else:
        missing.append("neuron_q3.npz")
    R = load(d, "recompute_k.npz")
    if R is not None:
        rs = R["step"].astype(float)
        curves["overlap(2K)"] = (rs, R["ov"])
        curves["circuit fraction"] = (rs, R["C"] / np.maximum(R["C"] + R["M"], 1e-12))
    else:
        missing.append("recompute_k.npz")
    S = load(d, "spectra.npz")
    if S is not None and "erank/w_l" in S.files and "base_acc/tr" in L.files and (L["base_acc/tr"] >= 0.99).any():
        ss = S["step"].astype(float)
        tm = float(st[np.argmax(L["base_acc/tr"] >= 0.99)])
        base = float(S["erank/w_l"][int(np.argmin(abs(ss - tm)))])
        curves["erank(W_L) / erank at t_mem"] = (ss[ss >= tm], S["erank/w_l"][ss >= tm] / base)
    else:
        missing.append("spectra.npz")
    runs.append((name, tg, curves))
    print(f"{name}: t_gen = {tg:.0f}, {len(curves)} curves" + (f"  (missing: {', '.join(missing)})" if missing else ""))

if not runs:
    sys.exit("no runs to plot")
ncol = min(4, len(runs))
nrow = int(np.ceil(len(runs) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow), sharex=True, sharey=True, squeeze=False)
for ax in axes.ravel()[len(runs) :]:
    ax.axis("off")
for ax, (name, tg, curves) in zip(axes.ravel(), runs):
    for lab, (x, y) in curves.items():
        m = x / tg <= XMAX
        ax.plot(x[m] / tg, y[m], color=COL[lab], lw=1.4, label=lab)
    ax.axvline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_title(f"{name}  (grok step t_gen = {tg:.0f})", fontsize=9)
    ax.set_xlim(0, XMAX)
    ax.set_ylim(-0.05, 1.1)
    ax.grid(alpha=0.25)
for ax in axes[-1]:
    ax.set_xlabel("training step / grok step t_gen (1 = the clean grok)")
for ax in axes[:, 0]:
    ax.set_ylabel("measure value (each on a 0-1 scale)")
h = [plt.Line2D([], [], color=c, lw=1.6) for c in COL.values()]
fig.legend(h, [NICE[k] for k in COL], loc="lower center", ncol=3, frameon=False, fontsize=9)
header(fig, "Six measures of the circuit and the cut vs training time, one panel per base run",
       "Each measure on its own 0-1 scale (see legend); dashed = the clean grok. Descriptive (Part 1 read-out).")
fig.tight_layout(rect=(0, 0.7 / (3.3 * nrow), 1, 1 - (0.19 + 0.145 + 0.04) / fig.get_size_inches()[1]))  # 0.7 inch at the bottom for the legend
os.makedirs(os.path.dirname(OUT_PNG) or ".", exist_ok=True)
fig.savefig(OUT_PNG, dpi=200)
print("wrote", OUT_PNG)
