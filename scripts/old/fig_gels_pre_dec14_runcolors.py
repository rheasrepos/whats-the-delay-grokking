"""Category gels (Dec 14, Rhea's request): the open-search spike raster split into one panel per kind of measure.
Reads figures/open_search_spikes_holdout_postmem.json (src/open_search_export.py). Style only: same spikes, same runs.
Bold row label = measure named in notes/open_search_rule.md before the hold-out run; others are exploratory.

    python src/fig_gels.py   -> figures/open_search_gels.png
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import palette as PALM
from figstyle import header

D = json.load(open("figures/open_search_spikes_holdout_postmem.json"))
M, runs = D["measures"], D["runs"]
PRE = {"four/w_e", "four/w_u", "four/neur", "erank/w_u", "erank/w_l", "erank/w_out", "loss/test", "fro/w_u",
       "grad/norm", "bias/b_in", "bias/b_out", "wd/sqnorm"}
def cat(k):
    if k.startswith("four/") or k == "hs/neur_key": return "Fourier structure"
    if k.startswith(("erank/", "srank/")): return "Rank (effective, stable)"
    if k.startswith(("fro/", "s1/")): return "Size (norm, top singular value)"
    if k in ("attn_ab", "dead"): return "Attention pattern and neurons"
    return "Training signals (accuracy, loss, gradient, weight decay, biases)"
CATS = ["Fourier structure", "Attention pattern and neurons", "Rank (effective, stable)",
        "Size (norm, top singular value)", "Training signals (accuracy, loss, gradient, weight decay, biases)"]
XMIN, XMAX = 200, 1.3e5  # Dec 14: absolute training steps, log axis (same scale for every run)
groups = {c: [] for c in CATS}
for k in M:
    if k == "dead":
        continue  # no spikes in any run
    bt = [M[k][r]["big_t"] for r in runs if r in M[k] and M[k][r]["big_t"] is not None]
    groups[cat(k)].append((np.median(bt) if bt else 9, k))
for c in CATS:
    groups[c].sort()
col = lambda r: PALM.WD["0.3"] if "wd0.3" in r else PALM.WD["3"]
heights = [max(len(groups[c]), 2) for c in CATS]
fig, axes = plt.subplots(len(CATS), 1, figsize=(9, 0.2 * sum(heights) + 3.2), sharex=True,
                         gridspec_kw={"height_ratios": heights, "hspace": 0.35})
for ax, c in zip(axes, CATS):
    rows = [k for _, k in groups[c]]
    for i, k in enumerate(rows):
        for j, r in enumerate(runs):
            m = M[k].get(r)
            if not m or not m["t"]:
                continue
            t, h = np.array(m["step"], float), np.array(m["h"])
            sel = t <= XMAX
            ax.scatter(t[sel], np.full(sel.sum(), i + (j - 2.5) * 0.11), s=6 + 30 * h[sel], marker="|",
                       linewidths=1.2, color=col(r))
    for r in runs:
        ax.axvline(D["tgen_step"][r], color=col(r), ls="--", lw=0.9, alpha=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=6.5)
    for lab in ax.get_yticklabels():
        if lab.get_text() in PRE:
            lab.set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_title(c, fontsize=8.5, loc="left", color=PALM.INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[-1].set_xscale("log"); axes[-1].set_xlim(XMIN, XMAX)
axes[-1].set_xlabel("training step (log scale); dashed = each run's clean grok step, in its color")
from matplotlib.lines import Line2D
LEG = dict(handles=[Line2D([], [], color=PALM.WD["0.3"], marker="|", ls="", ms=9, label="weight decay 0.3 (3 runs; grok at 62,455-71,192 steps)"),
                        Line2D([], [], color=PALM.WD["3"], marker="|", ls="", ms=9, label="weight decay 3 (3 runs; grok at 3,805-9,596 steps)")],
               fontsize=7, frameon=False, ncol=2)
import warnings; warnings.filterwarnings("ignore", message=".*tight_layout.*")
header(fig, "Spike time vs training step, by kind of measure",
       "Held-out runs (p = 113), all on the same axis of training steps. One row per measure, one tick per spike in its speed of change "
       "(tick size = spike height); spikes before 1.5x each run's memorization step (450-1,200 steps) are ignored. All 6 runs grok. Bold = measures named before the hold-out run; others exploratory. "
       "Rows sorted by median time of each run's largest spike relative to its grok.")
import warnings
H = fig.get_size_inches()[1]
fig.subplots_adjust(top=1 - 1.05 / H, bottom=0.6 / H, left=0.13, right=0.98)
fig.legend(loc="upper right", bbox_to_anchor=(0.98, 1 - 0.72 / H), **LEG)
fig.savefig("figures/open_search_gels.png", dpi=200)
print("wrote figures/open_search_gels.png")
