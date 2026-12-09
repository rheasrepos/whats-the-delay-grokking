"""Two descriptive figures for the check-in, from saved outputs only (no new metric):
    figures/checkin_rule15.png   rest share at 0.8 t_gen per run: uncut, after the rank-2K W_L cut, end of training,
                                 with the rule-15 halfway mark  (runs/<r>/neuron_q3.npz)
    figures/checkin_rule16.png   cut minus restart clean grok step per base run, by cell (runs/ct_zp*/metrics.npz)
    python src/checkin_figs.py
"""

import glob, os, re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

rows = []
for d in sorted(glob.glob("runs/zp113_f03_*")) + sorted(glob.glob("runs/zp97_f03_*")):
    if not os.path.exists(f"{d}/neuron_q3.npz"):
        continue
    Q = np.load(f"{d}/neuron_q3.npz")
    M = np.load(f"{d}/metrics.npz")
    tg = float(M["step"][np.argmax(M["test_acc"] >= 0.95)])
    i = int(np.argmin(abs(Q["step"] - 0.8 * tg)))
    rows.append(
        (
            os.path.basename(d).replace("_f03", "").replace("_tf", "_wd1"),
            float(Q["s"][i]),
            float(Q["s_cut2K"][i]),
            float(Q["s_ref"]),
        )
    )
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(rows))
ax.scatter(x, [r[1] for r in rows], c="black", s=45, label="uncut, at 0.8 t_gen", zorder=3)
ax.scatter(x, [r[2] for r in rows], c="tab:red", s=45, marker="s", label="after the rank-2K cut", zorder=3)
ax.scatter(x, [r[3] for r in rows], c="tab:blue", s=45, marker="^", label="end of training (reference)", zorder=3)
for j, r in enumerate(rows):
    ax.plot([j, j], [r[3], r[1]], c="lightgray", lw=1, zorder=1)
    h = (r[1] + r[3]) / 2
    ax.plot(
        [j - 0.3, j + 0.3],
        [h, h],
        c="gray",
        ls="--",
        lw=1.2,
        zorder=2,
        label="halfway mark (rule 15)" if j == 0 else None,
    )
ax.set_xticks(x)
ax.set_xticklabels([r[0] for r in rows], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("rest share of the MLP logit signal (0-1)")
ax.set_xlabel("base run")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=8)
npass = sum(r[2] <= (r[1] + r[3]) / 2 for r in rows)
header(fig, "Rest share (non-circuit share of the MLP logit signal) vs base run: uncut at 0.8 of the grok, after the rank-2K cut, end of training",
       f"One column per base run; the dotted mark is halfway from the uncut value to the end-of-training value. The cut reaches it in "
       f"{npass} of {len(rows)} runs. Pre-registered (rule 15).")
fig.savefig("figures/checkin_rule15.png", dpi=200)
plt.close(fig)

cells = {}
for d in sorted(glob.glob("runs/ct_zp*")):
    m = re.match(r"ct_(\S+)_f([\d.]+)_(\w+)$", os.path.basename(d))
    if not m or not os.path.exists(f"{d}/metrics.npz"):
        continue
    M = np.load(f"{d}/metrics.npz")
    ok = M["test_acc_clean"] >= 0.95
    cells.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = float(M["step"][np.argmax(ok)]) if ok.any() else np.nan
order = [(f, c) for f in ("0.5", "0.8") for c in ("wu_val", "wout_val", "wu_2K")]
names = {"wu_val": "W_U, val. rank", "wout_val": "W_out, val. rank", "wu_2K": "W_U, rank 2K"}
fig, ax = plt.subplots(figsize=(9, 4.2))
for j, (f, c) in enumerate(order):
    v = np.array([r[c] - r["restart"] for (b, ff), r in sorted(cells.items()) if ff == f and c in r and "restart" in r])
    wd3 = np.array(["wd3" in b for (b, ff), r in sorted(cells.items()) if ff == f and c in r and "restart" in r])
    jit = np.linspace(-0.18, 0.18, len(v))
    ax.scatter(j + jit[~wd3], v[~wd3], c="tab:blue", s=40, label="weight decay 1" if j == 0 else None, zorder=3)
    ax.scatter(j + jit[wd3], v[wd3], c="tab:orange", s=40, marker="s", label="weight decay 3" if j == 0 else None, zorder=3)
    ax.plot([j - 0.3, j + 0.3], [np.nanmedian(v)] * 2, c="black", lw=1.5)
    ax.text(j, ax.get_ylim()[1], "", ha="center")
    ax.annotate(f"{int((v < 0).sum())}/{len(v)}", (j, 420), ha="center", fontsize=9)
ax.axhline(0, c="gray", ls="--", lw=1)
ax.set_ylim(-2000, 600)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([f"start {f} t_gen\n{names[c]}" for f, c in order], fontsize=8)
ax.set_ylabel("clean grok step, cut minus restart (training steps)")
ax.set_xlabel("start of continued training and what was cut")
ax.legend(frameon=False, fontsize=8, loc="lower left")
header(fig, "Steps saved by a rank cut before continued training vs start point and what was cut",
       "One dot per base run (weight decay 1 and 3); below 0 = the cut run groks sooner than the uncut restart; bar = median; n/6 = runs below 0. "
       "Pre-registered (rule 16). Not shown: a random subspace of the same rank and norm gives the same speedup (rule 18, notes/v14_norm_control.md).")
fig.savefig("figures/checkin_rule16.png", dpi=200)
plt.close(fig)
print("wrote figures/checkin_rule15.png and figures/checkin_rule16.png")
