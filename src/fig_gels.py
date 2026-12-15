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
SUBV = __import__("os").environ.get("SUBSET", "")  # Dec 14: "1" = main-text rows, "2" = the rest (appendix)
SUB = SUBV in ("1", "2")
ALIGN = os.environ.get("ALIGN", "") == "1"  # Dec 15: x = (step - t_mem) / (grok - t_mem), so every run memorizes at 0 and groks at 1
X0, X1 = -0.05, 1.4
def xf(r, t):
    return (np.asarray(t, float) - D["tmem_step"][r]) / (D["tgen_step"][r] - D["tmem_step"][r]) if ALIGN else np.asarray(t, float)
FS = 8.5 if ALIGN else 6.5
def nwin(k):
    return sum(1 for r in runs if M[k].get(r, {}).get("big_in_window"))
groups = {c: [] for c in CATS}
for k in M:
    if k == "dead":
        continue  # no spikes in any run
    main = k in PRE or nwin(k) >= 3
    if (SUBV == "1" and not main) or (SUBV == "2" and main):
        continue  # SUBSET: keep pre-registered measures and any measure whose largest spike is at the grok in >= 3 of 6 runs
    bt = [M[k][r]["big_t"] for r in runs if r in M[k] and M[k][r]["big_t"] is not None]
    groups[cat(k)].append((np.median(bt) if bt else 9, k))
for c in CATS:
    groups[c].sort()
# Dec 14: one color per run (blues = weight decay 0.3, warm = weight decay 3), raddotcom palette
RUNCOL = dict(zip(runs, ["#1f6fb2", "#1c8fb0", "#1fa89f", "#c0392b", "#d68910", "#7d3c98"]))
col = lambda r: RUNCOL[r]
short = lambda r: ("wd 0.3" if "wd0.3" in r else "wd 3") + ", seed " + r.split("_s")[-1]
CATS = [c for c in CATS if groups[c]]
heights = [max(len(groups[c]), 2) for c in CATS]
fig, axes = plt.subplots(len(CATS), 1, figsize=((11, 0.3 * sum(heights) + 3.6) if ALIGN else (9, 0.2 * sum(heights) + 3.2)), sharex=True,
                         gridspec_kw={"height_ratios": heights, "hspace": 0.35})
for ax, c in zip(axes, CATS):
    rows = [k for _, k in groups[c]]
    for i, k in enumerate(rows):
        for j, r in enumerate(runs):
            m = M[k].get(r)
            if not m or not m["t"]:
                continue
            t, h = xf(r, m["step"]), np.array(m["h"])
            sel = (t <= X1) if ALIGN else (t <= XMAX)
            ax.scatter(t[sel], np.full(sel.sum(), i + (j - 2.5) * 0.11), s=6 + 30 * h[sel], marker="|",
                       linewidths=1.2, color=col(r))
    if ALIGN:
        ax.axvline(1, color="#333", ls="--", lw=1.3); ax.axvline(0, color="#999", ls=":", lw=1.1)
    else:
        for r in runs:
            ax.axvline(D["tgen_step"][r], color=col(r), ls="--", lw=1.1, alpha=0.9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=FS)
    for lab in ax.get_yticklabels():
        if lab.get_text() in PRE:
            lab.set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_title(c, fontsize=10 if ALIGN else 8.5, loc="left", color=PALM.INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
if ALIGN:
    axes[-1].set_xlim(X0, X1)
else:
    axes[-1].set_xscale("log"); axes[-1].set_xlim(XMIN, XMAX)
for ax in (() if ALIGN else (axes[0],)):  # Dec 14: label each run's grok line so lines of similar color can be told apart
    for r in runs:
        k = int(r.split("_s")[-1])  # stagger so neighbouring grok lines' labels do not overlap
        top = ax is axes[0]
        ax.annotate("s" + str(k), (D["tgen_step"][r], 1.0 if top else 0.0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, (2 + 8 * k) if top else -(14 + 8 * k)), textcoords="offset points", color=col(r), fontsize=6.5,
                    fontweight="bold", ha="center", va="bottom" if top else "top", annotation_clip=False)
axes[-1].set_xlabel("(training step - memorization step) / (grok step - memorization step): 0 = memorized (dotted), 1 = grokked (dashed), same for every run" if ALIGN else "training step (log scale); dashed = each run's clean grok step, in its color")
from matplotlib.lines import Line2D
LEG = dict(handles=[Line2D([], [], color=col(r), marker="|", ls="--", lw=1, ms=9,
                           label=f"{short(r)} (grok at {int(D['tgen_step'][r]):,})") for r in runs],
               fontsize=8.5 if ALIGN else 7, frameon=False, ncol=3)
import warnings; warnings.filterwarnings("ignore", message=".*tight_layout.*")
header(fig, ("Spike time vs position in the m-g plateau, by kind of measure" if ALIGN else "Spike time vs training step, by kind of measure") + {"1": ": measures that line up with the grok, and pre-registered contrasts", "2": ": the other measures", "": ""}[SUBV],
       ("Held-out runs (p = 113); each run's plateau stretched so memorization is at 0 and the grok at 1 (weight decay 0.3 plateaus are about 10 times longer in steps). One row" if ALIGN else "Held-out runs (p = 113), all on the same axis of training steps. One row") + " per measure, one tick per spike in its speed of change "
       "(tick size = spike height); spikes before 1.5x each run's memorization step (450-1,200 steps) are ignored. All 6 runs grok. Bold = measures named before the hold-out run; others exploratory. "
       "Rows sorted by median time of each run's largest spike relative to its grok."
       + {"1": " Shown: the 12 measures named before the hold-out run, plus exploratory measures whose largest spike is at the grok in at least 3 of 6 runs (22 of 53; the other 31 are in a second figure).",
          "2": " Shown: the other 31 of 53 measures, all exploratory, whose largest spike is away from the grok in at least 4 of 6 runs.", "": ""}[SUBV])
import warnings
H = fig.get_size_inches()[1]
if ALIGN:
    fig.subplots_adjust(top=1 - 1.45 / H, bottom=1.35 / H, left=0.12, right=0.98)
    fig.legend(loc="lower center", bbox_to_anchor=(0.55, 0.05 / H), **LEG)
else:
    fig.subplots_adjust(top=1 - 1.5 / H, bottom=1.25 / H, left=0.13, right=0.98)
    fig.legend(loc="lower center", bbox_to_anchor=(0.55, 0.02 / H), **LEG)  # Dec 15: legend below, clear of the subtitle
OUT = {"1": "figures/open_search_gels_main.png", "2": "figures/open_search_gels_rest.png", "": "figures/open_search_gels.png"}[SUBV]
if ALIGN: OUT = OUT.replace(".png", "_scaled.png")
fig.savefig(OUT, dpi=200)
print("wrote", OUT)
