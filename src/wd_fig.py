"""TA items 3 + 6: do the no-hindsight signals move with the grok time across weight decay?

    python src/wd_fig.py            # all runs/zp113_f03_* with laser.npz + spectra.npz

For each run, three leads (steps before t_gen = first step with test acc >= 95%):
    cut unlock    first checkpoint where the best W_U rank cut raises clean-test accuracy by >= 5 points
    ||C|| > ||M|| first checkpoint where the Fourier-circuit part of W_L outweighs the rest (Frobenius)
    rank onset    first checkpoint (after 0.25 t_gen) where eff. rank of W_L is 10% below its plateau
Plots lead vs t_gen on log-log axes, color = weight decay, and writes figures/summary_fig6_wd.png.
Runs whose reference checkpoint precedes t_gen (did not finish grokking in budget) are drawn hollow.
"""

import glob, os, re
import numpy as np
from versions import require_one_laser_version

require_one_laser_version()  # stop if runs mix laser.py versions
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

WD_COL = {"0.3": "#45b7d1", "1": "#9b59b6", "3": "#ff6b6b"}
rows = []
for d in sorted(glob.glob("runs/zp113_f03_*")):
    if not all(os.path.exists(f"{d}/{f}") for f in ["laser.npz", "spectra.npz", "metrics.npz"]):
        continue
    L, S, M = np.load(f"{d}/laser.npz"), np.load(f"{d}/spectra.npz"), np.load(f"{d}/metrics.npz")
    tg = float(M["step"][np.argmax(M["test_acc"] >= 0.95)])
    st = L["step"]
    pre = st < tg
    gain = L["acc/w_u/tc"].max(1) - L["base_acc/tc"]
    first = lambda mask, s: float(tg - s[np.argmax(mask)]) if mask.any() else np.nan
    ss, er = S["step"], S["erank/w_l"]
    plat = (ss >= 0.25 * tg) & (ss <= 0.5 * tg)
    e0 = np.median(er[plat])
    wd = re.findall(r"_wd([\d.]+)_", d)
    wd = wd[0] if wd else "1"
    rows.append(
        dict(
            name=os.path.basename(d),
            wd=wd,
            tg=tg,
            done=int(L["ref_step"]) > tg,
            unlock=first(pre & (gain >= 0.05), st),
            cm=first(pre & (L["q3/C_norm"] > L["q3/M_norm"]), st),
            rank=first((ss >= 0.25 * tg) & (er <= 0.9 * e0), ss),
        )
    )

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
titles = {
    "unlock": "first W_U rank-cut unlock (+5 points)",
    "cm": "circuit outweighs rest (‖C‖ > ‖M‖)",
    "rank": "10% drop in effective rank of W_L",
}
for ax, key in zip(axes, titles):
    for r in rows:
        if np.isfinite(r[key]) and r[key] > 0:
            c = WD_COL[r["wd"]]
            ax.scatter(r["tg"], r[key], s=55, color=c if r["done"] else "none", edgecolors=c, linewidths=1.8)
    x = np.array([3e3, 1e5])
    for f, ls in [(0.1, "--"), (0.3, ":")]:
        ax.plot(x, f * x, c="#333333", lw=1, ls=ls, label=f"lead = {f:g} × t_gen")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(titles[key], fontsize=9.5)
    ax.set_xlabel("grok step t_gen (training steps, log scale)")
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("lead: training steps before the grok (log scale)")
for wd, c in WD_COL.items():
    axes[2].scatter([], [], color=c, s=55, label=f"weight decay {wd}")
axes[2].scatter([], [], color="none", edgecolors="#333333", s=55, label="did not finish grokking")
axes[2].legend(fontsize=8, loc="lower right")
header(fig, "Lead of three early signals (training steps before the grok) vs the run's grok step, by weight decay",
       "One dot per base run (12 runs: p = 113 at weight decay 0.3, 1, 3 and p = 97). Dashed lines: lead = 0.1 and 0.3 of the grok step. "
       "Descriptive (rules 1-3, 7, 15).")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/summary_fig6_wd.png", dpi=200)
print(f"{'run':22s} {'t_gen':>6s} {'unlock':>7s} {'C>M':>7s} {'rank':>7s}")
for r in rows:
    print(
        f"{r['name']:22s} {r['tg']:6.0f} {r['unlock']:7.0f} {r['cm']:7.0f} {r['rank']:7.0f}{'' if r['done'] else '  (not finished)'}"
    )
