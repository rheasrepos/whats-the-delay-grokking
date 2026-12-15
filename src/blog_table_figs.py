"""Figures for tables that are hard to read (Dec 15, Prof. Sharma's note): each reads the notes table it plots.
    python src/blog_table_figs.py   -> figures/tbl_removal.png, tbl_signtests.png, tbl_transition.png, tbl_lasting.png"""
import re, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ORANGE, TEAL, BLUE, GREY, GREEN, RED, DARK = "#e8711c", "#1fa89f", "#1f6fb2", "#8a8a8a", "#2e8b2a", "#c0392b", "#333333"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
def rows(f, start="| zp"):
    return [[x.strip() for x in l.strip().strip("|").split("|")] for l in open(f"notes/{f}.md") if l.startswith(start)]
def title(fig, t, sub, y=0.985):
    fig.suptitle(t, x=0.01, ha="left", fontsize=13, y=y); fig.text(0.01, y - 0.065, sub, fontsize=9, color="#555")
def spines(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)

# 1. removing the key part from a trained model (notes/ablate57.md, ablate57n.md, ablate57r.md)
cond = collections.OrderedDict((k, []) for k in ["intact", "key part zeroed", "random directions,\nsame norm removed",
                                                  "top-2K SVD\ndirections zeroed", "shrunk to the same norm,\ndirection kept",
                                                  "random part of the\nsame dimension zeroed"])
for r in rows("ablate57"):
    cond["intact"].append(float(r[2].split("/")[0])); cond["key part zeroed"].append(float(r[3].split("/")[0]))
for r in rows("ablate57n"):
    c, a = r[2], float(r[3])
    if c.startswith("shrink"): cond["shrunk to the same norm,\ndirection kept"].append(a)
    elif c.startswith("random, norm-matched"): cond["random directions,\nsame norm removed"].append(a)
    elif "SVD" in c: cond["top-2K SVD\ndirections zeroed"].append(a)
for r in rows("ablate57r"):
    for c in r[2:5]: cond["random part of the\nsame dimension zeroed"].append(float(c.split("/")[0]))
cols = [GREY, ORANGE, BLUE, "#7d3c98", DARK, BLUE]
fig, ax = plt.subplots(figsize=(10, 4.4))
rng = np.random.default_rng(0)
for i, (k, v) in enumerate(cond.items()):
    ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=28, color=cols[i], alpha=.85, edgecolor="white", lw=.5)
    ax.hlines(np.median(v), i - .3, i + .3, color=cols[i], lw=2.5)
ax.set_xticks(range(len(cond))); ax.set_xticklabels(cond.keys(), fontsize=9); ax.set_ylabel("clean test accuracy"); ax.set_ylim(-0.03, 1.05); spines(ax)
title(fig, "Clean accuracy vs change to W_E in the trained model (no retraining)",
      "6 fresh base runs (seeds 3-5, weight decay 1 and 3); one dot per run and random draw; bar = median.")
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("figures/tbl_removal.png", dpi=200); plt.close(fig)

# 2. sign tests (notes/signtests.md)
st = [r for r in rows("signtests", "| r") + rows("signtests", "| p97")]
st = [[x.replace("wrong", "other").replace("Wrong", "Other") for x in r] for r in st]
st = [r for r in st if re.match(r"(r\d|p97)", r[0])]
st.sort(key=lambda r: float(r[4]))
lab = [r[1].replace("recipe", "method").replace("tmem trigger", "time trigger").replace(", tmem", ", time trigger")
       .replace("four trigger", "Fourier trigger").replace(", four", ", Fourier trigger").replace(" (seed 0)", "").replace(" (cells)", "") for r in st]
p, ph = np.array([float(r[3]) for r in st]), np.array([float(r[4]) for r in st])
fig, ax = plt.subplots(figsize=(10, 11))
y = np.arange(len(st))
ax.scatter(p, y, s=22, color=GREY, label="p (one test)", zorder=3)
ax.scatter(ph, y, s=30, color=[GREEN if v < .05 else RED for v in ph], label="Holm-adjusted p (all 41)", zorder=4)
ax.axvline(0.05, color=DARK, ls="--", lw=1); ax.text(0.052, -1.2, "0.05", fontsize=9)
ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels([f"{l} ({r[2]})" for l, r in zip(lab, st)], fontsize=7.5); ax.invert_yaxis()
ax.set_xlabel("p-value (log scale)"); spines(ax); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=9, frameon=False)
title(fig, "Sign-test p-value vs claim, before and after Holm correction",
      "One-sided sign test per cited count (runs in parentheses). Green = survives correction (3 of 41); red = does not.", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig("figures/tbl_signtests.png", dpi=200); plt.close(fig)

# 3. transition windows (notes/transition_windows.md)
tw = [[x.strip() for x in l.strip().strip("|").split("|")] for l in open("notes/transition_windows.md") if l.startswith("| ") and not l.startswith("| measure") and "---" not in l]
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, r in enumerate(tw):
    med = [float(x.split()[0]) for x in r[1:4]]
    c = DARK if "accuracy" in r[0] else BLUE
    ax.plot([med[0], med[2]], [i, i], color=c, lw=6, alpha=.45, solid_capstyle="round")
    ax.scatter(med[1], i, color=c, s=60, zorder=3, edgecolor="white")
ax.axvline(1, color=DARK, ls="--", lw=1); ax.text(1.005, -0.6, "grok", fontsize=9)
ax.set_yticks(range(len(tw))); ax.set_yticklabels([r[0] for r in tw], fontsize=9); ax.invert_yaxis()
ax.set_xlabel("training step / grok step"); spines(ax)
title(fig, "When each measure moves vs training step / grok step",
      "Bar = from 10% to 90% of the way to its final value, dot = 50%; medians over 12 base runs. Black = clean test accuracy.")
fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig("figures/tbl_transition.png", dpi=200); plt.close(fig)

# 4. does the method still win if the grok must last (notes/robust55.md, 55b recipe table)
L = open("notes/robust55.md").read(); L = L[L.index("## 55b: recipe sooner than its controls"):]
rb = [[x.strip() for x in l.strip().strip("|").split("|")] for l in L.split("\n") if l.startswith("| ") and "---" not in l and not l.startswith("| setting")]
sets = list(dict.fromkeys(r[0].replace("rule 22, seeds 3-5", "fresh seeds 3-5") for r in rb))
M = np.zeros((len(sets), 4)); T = [[""] * 4 for _ in sets]
for r in rb:
    i = sets.index(r[0].replace("rule 22, seeds 3-5", "fresh seeds 3-5")); j0 = 0 if r[1] == "rand0" else 2
    for k, c in enumerate(r[2:4]):
        a, b = map(int, c.split("/")); M[i, j0 + k] = a / b; T[i][j0 + k] = c
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.imshow(M, cmap="Greens", vmin=0.5, vmax=1, aspect="auto")
for i in range(len(sets)):
    for j in range(4): ax.text(j, i, T[i][j], ha="center", va="center", fontsize=10, color="white" if M[i, j] > .9 else DARK)
ax.set_xticks(range(4)); ax.set_xticklabels(["vs random subspace:\ngroks first", "vs random subspace:\nstays grokked", "vs no edit:\ngroks first", "vs no edit:\nstays grokked"], fontsize=9)
ax.set_yticks(range(len(sets))); ax.set_yticklabels(sets, fontsize=9)
title(fig, "Share of runs where the method groks sooner vs setting and comparison",
      "Cells = runs where the method is sooner / runs compared; darker = closer to all. 'Stays grokked' = never drops below 0.95 again.")
fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig("figures/tbl_lasting.png", dpi=200); plt.close(fig)
print("wrote figures/tbl_removal.png tbl_signtests.png tbl_transition.png tbl_lasting.png", {k.replace(chr(10), ' '): len(v) for k, v in cond.items()}, len(st))
