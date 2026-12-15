"""Steps to grok vs how much of the edit is kept (partial projection alpha; fewer frequencies K), from notes/v36_rule36_37.md (rule 37).
    python src/blog_strip_fig.py -> figures/strip_edit.png"""
import re
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
L = open("notes/v36_rule36_37.md").read(); L = L[L.index("## Rule 37"):]
rows = [[x.strip() for x in l.strip().strip("|").split("|")] for l in L.split("\n") if l.startswith("| zp")]
num = lambda c: float(re.match(r"[\d.]+", c).group(0))
TEAL, ORANGE, GREY = "#1fa89f", "#e8711c", "#6b6b6b"
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for r in rows:
    full, a25, a50, a75, k1, k2, rs = num(r[1]), num(r[2]), num(r[3]), num(r[4]), num(r[5]), num(r[6]), num(r[7])
    axs[0].plot([0.25, 0.5, 0.75, 1.0], [a25, a50, a75, full], "o-", color=TEAL, alpha=0.75, lw=1.2, ms=4)
    axs[0].scatter([0], [rs], color=GREY, s=22, zorder=3)
    axs[1].plot([1, 2, 3], [k1, k2, full], "o-", color=TEAL, alpha=0.75, lw=1.2, ms=4)
    axs[1].scatter([0], [rs], color=GREY, s=22, zorder=3)
for ax in axs:
    ax.set_yscale("log"); ax.grid(alpha=0.3, which="major")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].scatter([1.0] * len(rows), [num(r[1]) for r in rows], color=ORANGE, s=34, zorder=4)
axs[1].scatter([3] * len(rows), [num(r[1]) for r in rows], color=ORANGE, s=34, zorder=4)
axs[0].set_xticks([0, 0.25, 0.5, 0.75, 1.0]); axs[0].set_xticklabels(["no edit\n(restart)", "0.25", "0.5", "0.75", "1\n(full edit)"])
axs[0].set_xlabel(r"share of the edit applied, $\alpha$")
axs[1].set_xticks([0, 1, 2, 3]); axs[1].set_xticklabels(["no edit\n(restart)", "K = 1", "K = 2", "full K\n(3-4)"])
axs[1].set_xlabel("frequencies kept, K")
axs[0].set_ylabel("steps to clean acc. >= 0.95\n(log scale)")
from matplotlib.ticker import FixedLocator, FixedFormatter
for ax in axs:
    ax.yaxis.set_major_locator(FixedLocator([200, 500, 1000, 2000, 5000, 10000])); ax.yaxis.set_major_formatter(FixedFormatter(["200", "500", "1,000", "2,000", "5,000", "10,000"])); ax.yaxis.set_minor_locator(FixedLocator([]))
axs[0].set_title(r"Steps to grok vs share of the edit applied ($\alpha$)", fontsize=11)
axs[1].set_title("Steps to grok vs frequencies kept (K)", fontsize=11)
fig.suptitle("How much of the edit is needed: partial projection and fewer frequencies, edit at 0.5 of the grok", x=0.01, ha="left", fontsize=12)
fig.text(0.01, 0.90, "One line per base run (seeds 0-2, weight decay 1 and 3); orange = the full edit; grey = no edit (restart, scored every 100 steps; the rest every 10). Descriptive.", fontsize=8.5, color="#555")
fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig("figures/strip_edit.png", dpi=200)
print("wrote figures/strip_edit.png")
