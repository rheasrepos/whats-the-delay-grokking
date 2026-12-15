"""Two descriptive figures from saved outputs (no new metric; EXPLORATORY presentation, Nov 17).
    python src/aligned_fig.py
figures/aligned_average.png  Event-aligned average: every run aligned at its clean grok step (x = step / t_gen);
    one panel per measure IN ITS OWN UNITS; thin lines = the 12 runs, thick line = median, band = middle half of runs.
figures/cut_train_km.png     Kaplan-Meier style curves for rule 16: share of the 6 base runs that have NOT yet
    grokked (clean accuracy < 0.95), against time since the start checkpoint as a fraction of the time the original
    run still needed: x = (step - start) / (original clean grok step - start). One panel per start point.
"""

import glob, os, re, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header
from versions import require_one_laser_version

dirs = sorted(glob.glob("runs/zp113_f03_*")) + sorted(glob.glob("runs/zp97_f03_*"))
require_one_laser_version(dirs)
GRID = np.linspace(0.02, 1.5, 371)
PAN = [
    ("clean test accuracy", "#2bc416", "fraction of clean pairs correct"),
    ("accuracy added by the W_U cut", "#1fa89f", "points of accuracy (cut minus uncut)"),
    ("rest share", "#7d3c98", "non-circuit share of MLP output signal"),
    ("overlap of top-2K directions with circuit", "#1c8fb0", "fraction of top-2K subspace"),
    ("circuit share of W_L norm", "#d68910", "||C|| / (||C|| + ||M||)"),
    ("effective rank of W_L", "#2e8b2a", "relative to its value at t_mem"),
]
data = {p[0]: [] for p in PAN}
TG = {}
for d in dirs:
    need = ["laser.npz", "neuron_q3.npz", "recompute_k.npz", "spectra.npz"]
    if not all(os.path.exists(f"{d}/{f}") for f in need):
        continue
    L, Q, R, S = (np.load(f"{d}/{f}") for f in need)
    st = L["step"].astype(float)
    tc = L["base_acc/tc"]
    if not (tc >= 0.95).any():
        continue
    tg = float(st[np.argmax(tc >= 0.95)])
    TG[os.path.basename(d)] = tg
    tm = float(st[np.argmax(L["base_acc/tr"] >= 0.99)])
    ss = S["step"].astype(float)
    er = S["erank/w_l"] / float(S["erank/w_l"][int(np.argmin(abs(ss - tm)))])
    raw = [
        (st, tc),
        (st, 100 * (L["fine/sel_acc/w_u"] - L["base_acc/rp"])),
        (Q["step"].astype(float), Q["s"]),
        (R["step"].astype(float), R["ov"]),
        (R["step"].astype(float), R["C"] / np.maximum(R["C"] + R["M"], 1e-12)),
        (ss[ss >= tm], er[ss >= tm]),
    ]
    for (nm, _, _), (x, y) in zip(PAN, raw):
        data[nm].append(np.interp(GRID, x / tg, y, left=np.nan, right=np.nan))
fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), sharex=True)
for ax, (nm, c, unit) in zip(axes.ravel(), PAN):
    c = "#333333"  # Dec 15: one neutral color; the panel colors carried no meaning and clashed with the post's color key
    A = np.array(data[nm])
    ok = np.isfinite(A).sum(0) >= 0.75 * len(A)
    for row in A:
        ax.plot(GRID, row, color=c, lw=0.5, alpha=0.35)
    med = np.where(ok, np.nanmedian(A, 0), np.nan)
    lo = np.where(ok, np.nanpercentile(A, 25, 0), np.nan)
    hi = np.where(ok, np.nanpercentile(A, 75, 0), np.nan)
    ax.fill_between(GRID, lo, hi, color=c, alpha=0.25, lw=0)
    ax.plot(GRID, med, color=c, lw=2.2)
    ax.axvline(1, color="gray", ls="--", lw=1)
    ax.set_title(nm, fontsize=10)
    ax.set_ylabel(unit, fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 1.5)
for ax in axes[-1]:
    ax.set_xlabel("training time as a fraction of the grok step (1.0 = the grok)", fontsize=9)
header(fig, f"Six measures vs training time as a fraction of the grok step, all {len(TG)} base runs aligned at the grok",
       "Thin lines = runs, thick line = median, band = middle half of runs; dashed = the grok. Descriptive.")
fig.savefig("figures/aligned_average.png", dpi=200)
plt.close(fig)

cells = {}
for d in sorted(glob.glob("runs/ct_zp*")):
    m = re.match(r"ct_(\S+)_f([\d.]+)_(\w+)$", os.path.basename(d))
    if not m or not os.path.exists(f"{d}/metrics.npz") or m.group(1) not in TG:
        continue
    M = np.load(f"{d}/metrics.npz")
    ok = M["test_acc_clean"] >= 0.95
    s0 = float(M["step"][0])
    tg = TG[m.group(1)]
    t = (float(M["step"][np.argmax(ok)]) - s0) / (tg - s0) if ok.any() else np.inf
    cells.setdefault((m.group(2), m.group(3)), []).append(t)
ST = {
    "restart": ("#333333", "restart, no cut (control)", "-"),
    "wu_val": ("#1fa89f", "W_U cut, validation rank", "-"),
    "wout_val": ("#137a73", "W_out cut, validation rank", "-."),
    "wu_2K": ("#1fa89f", "W_U cut, rank 2K", "--"),
}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, f in zip(axes, ("0.5", "0.8")):
    for c, (col, lab, ls) in ST.items():
        t = np.sort(np.array(cells.get((f, c), [])))
        n = len(t)
        if n == 0:
            continue
        xs = np.r_[0, np.repeat(t[np.isfinite(t)], 2), 1.3]
        k = int(np.isfinite(t).sum())
        ys = np.r_[np.repeat(1 - np.arange(k + 1) / n, 2)][: len(xs)]
        ax.plot(xs, ys, color=col, ls=ls, lw=2, label=f"{lab} (n = {n})")
    ax.axvline(1, color="gray", ls=":", lw=1)
    ax.text(1.0, 1.03, "original run groks", ha="center", fontsize=8, color="gray")
    ax.set_xlim(0, 1.15)
    ax.set_ylim(-0.03, 1.1)
    ax.grid(alpha=0.25)
    ax.set_title(f"start at {f} of the grok step", fontsize=10)
    ax.set_xlabel(
        "time since the start checkpoint, as a fraction of the time\nthe original run still needed to grok", fontsize=9
    )
axes[0].set_ylabel("share of base runs not yet grokked (0-1)")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
header(fig, "Share of runs not yet grokked vs time since the start checkpoint, cut-then-train conditions and the uncut restart",
       "One step down per base run that groks; a curve further left groks sooner. Time is relative to how long the original run still needed. "
       "Pre-registered (rule 16).")
fig.savefig("figures/cut_train_km.png", dpi=200)
print(
    "wrote figures/aligned_average.png and figures/cut_train_km.png;",
    {k: [round(x, 2) for x in sorted(v)] for k, v in sorted(cells.items())},
)
