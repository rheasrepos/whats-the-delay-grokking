"""EXPLORATORY (Nov 17; notes/pipeline.md). When does each measure START, reach HALFWAY and FINISH its change?
    python src/transition_fig.py    # -> figures/transition_windows.png, notes/transition_windows.md
progress = (y - plateau) / (final - plateau), plateau = median of y over 0.1-0.3 t_gen, final = y at the reference
checkpoint (same as progress_fig.py). t_q = time after which progress stays >= q until the reference checkpoint,
for q = 0.1 (start), 0.5 (halfway), 0.9 (finish); x = step / clean t_gen. Left panel: one example run's curves.
Right panel: one bar per run from t_0.1 to t_0.9, with a tick at t_0.5. Reads saved outputs only; uses hindsight.
"""

import glob, os, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header
from versions import require_one_laser_version

EXAMPLE = os.environ.get("EXAMPLE", "zp113_f03_tf_s2")
QS = (0.1, 0.5, 0.9)
XMAX = 1.5
dirs = sorted(glob.glob("runs/zp113_f03_*")) + sorted(glob.glob("runs/zp97_f03_*"))
require_one_laser_version(dirs)
NAMES = {
    "acc": "clean test accuracy",
    "rest": "rest share (non-circuit signal)",
    "ov": "overlap of top-2K directions with circuit",
    "circ": "circuit share of W_L norm",
    "erank": "effective rank of W_L",
}
CC = {"acc": "black", "rest": "tab:orange", "ov": "tab:green", "circ": "tab:blue", "erank": "tab:purple"}
SET = {
    "wd0.3": ("tab:orange", "p=113, wd 0.3"),
    "wd1": ("tab:green", "p=113, wd 1"),
    "wd3": ("tab:pink", "p=113, wd 3"),
    "p97": ("tab:blue", "p=97, wd 1"),
}
T = {k: [] for k in NAMES}
tags = []
ex = None
for d in dirs:
    name = os.path.basename(d)
    need = ["laser.npz", "neuron_q3.npz", "recompute_k.npz", "spectra.npz"]
    if not all(os.path.exists(f"{d}/{f}") for f in need):
        continue
    L, Q, R, S = (np.load(f"{d}/{f}") for f in need)
    st = L["step"].astype(float)
    tc = L["base_acc/tc"]
    if not (tc >= 0.95).any():
        continue
    tg = float(st[np.argmax(tc >= 0.95)])
    ref = float(L["ref_step"])
    raw = {
        "acc": (st, tc),
        "rest": (Q["step"].astype(float), Q["s"]),
        "ov": (R["step"].astype(float), R["ov"]),
        "circ": (R["step"].astype(float), R["C"] / np.maximum(R["C"] + R["M"], 1e-12)),
        "erank": (S["step"].astype(float), S["erank/w_l"]),
    }
    tags.append("wd0.3" if "wd0.3" in name else "wd3" if "wd3" in name else "p97" if "zp97" in name else "wd1")
    curves = {}
    for k, (x, y) in raw.items():
        w = (x >= 0.1 * tg) & (x <= 0.3 * tg)
        y0 = float(np.median(y[w]))
        y1 = float(y[int(np.argmin(abs(x - ref)))])
        m = (x >= 0.1 * tg) & (x <= ref)
        xs = x[m] / tg
        p = (y[m] - y0) / (y1 - y0)
        curves[k] = (xs, p)
        tq = []
        for q in QS:
            below = np.where(p < q)[0]  # last checkpoint still below q; t_q is the next one
            tq.append(
                float(xs[0]) if len(below) == 0 else (float(xs[below[-1] + 1]) if below[-1] + 1 < len(xs) else np.nan)
            )
        T[k].append(tq)
    if name == EXAMPLE:
        ex = (name, curves)
T = {k: np.array(v) for k, v in T.items()}
order = sorted(NAMES, key=lambda k: np.nanmedian(T[k][:, 1]))

fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1, 1.5]))
if ex:
    for k in order:
        xs, p = ex[1][k]
        a0.plot(xs, np.clip(p, -0.05, 1.05), color=CC[k], lw=1.8, label=NAMES[k])
    for q, lab in zip(QS, ("start (10%)", "halfway (50%)", "finish (90%)")):
        a0.axhline(q, color="gray", ls=":", lw=1)
        a0.text(0.02, q + 0.015, lab, fontsize=8, color="gray")
    a0.axvline(1, color="gray", ls="--", lw=1)
    a0.set_xlim(0, XMAX)
    a0.set_ylim(-0.05, 1.05)
    a0.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a0.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    a0.set_ylabel("how far the measure has moved\n(0% = plateau value, 100% = end-of-training value)", fontsize=9)
    a0.set_xlabel("training time as a fraction of the grok step (1.0 = the grok)", fontsize=9)
    a0.set_title(f"progress of each measure vs training time, one run as an example ({ex[0]})", fontsize=10)
    a0.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.86))
seen = set()
n = len(tags)
for r, k in enumerate(order[::-1]):
    for i in range(n):
        y = r + (i - (n - 1) / 2) * 0.062
        lo, mid, hi = T[k][i]
        c, lab = SET[tags[i]]
        end = hi if np.isfinite(hi) else XMAX
        a1.plot(
            [lo, min(end, XMAX)], [y, y], color=c, lw=2.2, solid_capstyle="butt", label=None if tags[i] in seen else lab
        )
        seen.add(tags[i])
        if np.isfinite(mid):
            a1.plot([mid], [y], marker="|", color="black", ms=6, mew=1.3)
        if not np.isfinite(hi) or hi > XMAX:
            a1.plot([XMAX], [y], marker=">", color=c, ms=4, clip_on=False)
    a1.text(
        1.02,
        r,
        "median " + " / ".join(f"{np.nanmedian(T[k][:, j]):.2f}" for j in range(3)),
        transform=a1.get_yaxis_transform(),
        va="center",
        fontsize=8,
    )
a1.axvline(1, color="gray", ls="--", lw=1)
a1.set_xlim(0.1, XMAX)
a1.set_ylim(-0.55, len(order) - 0.45)
a1.set_yticks(range(len(order)))
a1.set_yticklabels([NAMES[k] for k in order[::-1]], fontsize=9)
a1.grid(axis="x", alpha=0.3)
a1.set_xlabel("training time as a fraction of the grok step (1.0 = the grok)", fontsize=9)
a1.set_title("transition window of each measure vs training time, all 12 runs", fontsize=10)
a1.legend(frameon=False, fontsize=8, loc="lower right")
a1.text(1.02, len(order) - 0.5, "start / half / finish", transform=a1.get_yaxis_transform(), fontsize=8, color="gray")
header(fig, "When each measure changes: progress (left) and transition windows (right) vs training time as a fraction of the grok step",
       "Right: one bar per run and measure from 10% to 90% of the measure's change, tick = halfway; dashed = the grok. Descriptive (transition windows).")
fig.savefig("figures/transition_windows.png", dpi=200)
out = [
    "# Transition windows (src/transition_fig.py) -- EXPLORATORY, outside rules 1-17",
    "",
    "t_q = step / clean t_gen after which the measure's progress stays >= q (to the reference checkpoint). Median (range) over 12 runs.",
    "",
    "| measure | start (10%) | halfway (50%) | finish (90%) | start earlier than accuracy's start in |",
    "|---|---|---|---|---|",
]
for k in order:
    v = T[k]
    f = lambda j: f"{np.nanmedian(v[:, j]):.2f} ({np.nanmin(v[:, j]):.2f}-{np.nanmax(v[:, j]):.2f})"
    out.append(f"| {NAMES[k]} | {f(0)} | {f(1)} | {f(2)} | {int((v[:, 0] < T['acc'][:, 0]).sum())}/{len(v)} |")
open("notes/transition_windows.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
