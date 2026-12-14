"""Figure for the hold and zeroing tests (Dec 7; DESCRIPTIVE; registered in notes/pipeline.md, Dec 7). numpy only.

    python src/holdzero_fig.py      # -> figures/holdzero.png

T = steps from the start to the first evaluation with clean test accuracy >= 0.95 (as src/v57_summary.py). One panel per
start (0.25 of the clean grok; 0.8 once the ct57z8 runs exist). One grey line per fresh base through: no edit (restart),
key part held, random part held (mean of the draws), key part zeroed, random part zeroed (mean of the draws); the
individual random draws are small marks. A run that never reaches 0.95 within its budget is drawn as an x on the top
row. No new measure: the same T as the summaries.
"""
import json, os, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
START = {
    "0.25": [("no edit\n(restart)", ["ct32_{b}_f0.25_restart"]),
             ("key part\nheld", ["ct57_{b}_f0.25_hold_key"]),
             ("random part\nheld", ["ct57_{b}_f0.25_hold_rand", "ct57_{b}_f0.25_hold_rand_r1", "ct57_{b}_f0.25_hold_rand_r2"]),
             ("key part\nzeroed", ["ct57z_{b}_f0.25_zero_key"]),
             ("random part\nzeroed", ["ct57z_{b}_f0.25_zero_rand", "ct57z_{b}_f0.25_zero_rand_r1", "ct57z_{b}_f0.25_zero_rand_r2"])],
    "0.8": [("no edit\n(restart)", ["ct32_{b}_f0.8_restart"]),
            ("key part\nzeroed", ["ct57z8_{b}_f0.8_zero_key"]),
            ("random part\nzeroed", [f"ct57z8_{{b}}_f0.8_zero_rand_r{r}" for r in range(3)])],
}


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    i = np.where(M["test_acc_clean"] >= 0.95)[0]
    return np.inf if not len(i) else float(M["step"][i[0]] - t0)


panels = [(f, c) for f, c in START.items() if T(c[1][1][0].format(b=BASES[0])) is not None]
fig, axs = plt.subplots(1, len(panels), figsize=(9.0 if len(panels) == 1 else 6.4 * len(panels), 5.0), sharey=True, squeeze=False)
allv = [T(n.format(b=b)) for _, conds in panels for _, ns in conds for n in ns for b in BASES]
fin = [v for v in allv if v is not None and np.isfinite(v)]
top = max(fin) * 2.2
for ax, (f, conds) in zip(axs[0], panels):
    for b in BASES:
        ys = []
        for j, (lab, ns) in enumerate(conds):
            v = [T(n.format(b=b)) for n in ns]
            if any(x is None for x in v):
                ys.append(np.nan)
                continue
            if len(v) > 1:
                ax.scatter([j + 0.12] * len(v), [min(x, top) for x in v], s=10, marker="^", color="#3498db", zorder=3)
            m = np.inf if any(np.isinf(v)) else float(np.mean(v))
            ys.append(m)
        yy = np.array([min(y, top) if not np.isnan(y) else np.nan for y in ys])
        ax.plot(range(len(conds)), yy, color="0.7", lw=1, zorder=1)
        for j, y in enumerate(ys):
            if np.isnan(y):
                continue
            if np.isinf(y):
                ax.scatter([j], [top], marker="x", color="#e74c3c", s=50, zorder=4)
            else:
                cc = "#333333" if "restart" in conds[j][0] else ("#3498db" if "random" in conds[j][0] else "#ff8c42")  # Dec 14 audit: role colors (restart grey, key orange, random blue)
                ax.scatter([j], [y], color=cc, s=28, zorder=4)
    ax.axhline(top, color="#e74c3c", lw=0.6, ls=":")
    ax.text(len(conds) - 0.5, top, "did not reach 0.95", color="#e74c3c", fontsize=7.5, ha="right", va="bottom")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c[0] for c in conds], fontsize=8.5)
    ax.set_yscale("log")
    ax.set_xlim(-0.4, len(conds) - 0.4)
    ax.set_title(f"start at {f} of the clean grok step", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
ticks = [t for t in (500, 1000, 2000, 5000, 10000, 20000, 50000) if min(fin) / 1.5 <= t <= top]
axs[0][0].set_yticks(ticks)
axs[0][0].set_yticklabels([f"{t:,}" for t in ticks])
axs[0][0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axs[0][0].set_ylabel("training steps from the start\nto clean accuracy >= 0.95 (log scale)")
header(fig, "Steps to clean accuracy >= 0.95 vs what is done to W_E's key-frequency part, 6 fresh base runs",
       "Held = reset to its value at the start after every step; zeroed = set to 0 and kept at 0. Grey line = one base run; dot = "
       "that run (random: mean of its 3 draws, draws as small triangles); x = never within the budget. Descriptive.")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/holdzero.png", dpi=180, bbox_inches="tight")
print("wrote figures/holdzero.png;", "panels:", [f for f, _ in panels])
