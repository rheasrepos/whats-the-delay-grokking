"""Report figures (Dec 1; plots of existing results only, no new metric). numpy + matplotlib.
    python src/figs_report.py   # -> figures/report_actII.png, figures/report_transfer.png
T = steps from the edit (start step) to the first evaluation with clean test accuracy >= 0.95; runs that never reach it
within their budget are counted and listed in the caption (Dec 1: one, ct27_zp113_f03_L2_wd3_s1_four_rand0, in Fig 2).
Fig 1 (rules 32, 46, 47a; seeds 3-5): own-frequency Fourier edit vs wrong-frequency Fourier (mean of 3 draws) vs random
token subspace of the same size and norm (mean of 3 draws) vs the uncut continuation, at 0.25 / 0.5 / 0.8 of the grok.
Fig 2 (rules 22, p = 97, 27, 44, 49): rule 22's recipe vs its fixed-seed random control vs the uncut continuation, both
triggers, in every setting the recipe was transferred to unchanged.
"""

import glob, json, os
import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import palette as PALM  # Dec 13 raddotcom colors

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#1f6fb2", "#e8711c", "#1fa89f", "#999999", "#333333", "#666666"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
    }
)


NEVER = []


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    i = np.where(M["test_acc_clean"] >= 0.95)[0]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    if not len(i):
        NEVER.append(name)
    return float(M["step"][i[0]] - t0) if len(i) else np.inf


def mean3(names):
    v = [T(n) for n in names]
    return None if None in v else float(np.mean(v))


# ---- Figure 1
BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
CONDS = [
    ("own\nFourier", ORANGE, "o"),  # Dec 14: palette roles (edit orange, wrong teal, random blue)
    ("wrong\nFourier", AQUA, "s"),
    ("random\nsubspace", BLUE, "^"),
    ("no\nedit", GRAY, "D"),
]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
for ax, f in zip(axs, (0.25, 0.5, 0.8)):
    for b in BASES:
        v = [
            T(f"ct32_{b}_f{f}_we_four"),
            mean3([f"ct46_{b}_f{f}_we_fwrong{r}" for r in range(3)]),
            mean3([f"ct47_{b}_f{f}_we_four_rand{r}" for r in range(3)]),
            T(f"ct32_{b}_f{f}_restart"),
        ]
        if None in v:
            continue
        ax.plot(range(4), v, color="#bbbbbb", lw=1, zorder=1)
        for i, (lab, c, m) in enumerate(CONDS):
            ax.scatter(i, v[i], s=46, color=c, marker=m, edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels([c[0] for c in CONDS])
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([30, 100, 200, 300, 500, 1000, 3000, 10000, 30000]))  # Dec 14 audit: readable ticks
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(f"edit at {f:g} of the grok", color=INK, fontsize=10)
axs[0].set_ylabel("steps from the edit to\nclean acc. >= 0.95 (log scale)")
fig.suptitle(
    "Steps from the W_E edit to clean accuracy >= 0.95, by edit and edit time (fresh seeds 3-5)",
    fontsize=10.5,
    color=INK,
    x=0.01,
    ha="left",
)
fig.text(
    0.01,
    -0.03,
    "Fresh seeds 3-5 (wd 1 and 3), one line per base run. Wrong-frequency and random: mean of 3 draws. Rules 32, 46, 47a.",
    fontsize=8.5,
    color=INK2,
)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/report_actII.png", dpi=200, bbox_inches="tight")

# ---- Figure 2
SETS = [
    ("seeds 3-5", "ct18_zp113_f03_*"),
    ("p = 97", "ct22_zp97_f03_*"),
    ("2 layers", "ct27_zp113_f03_L2_*"),
    ("width 256", "ct44_zp113_f03_tf_d256_*"),
    ("width 512", "ct44_zp113_f03_tf_d512_*"),
    ("n = 111", "ct49_zp111_f03_*"),
    ("n = 115", "ct49_zp115_f03_*"),
]
C2 = [("method", ORANGE, "o", -0.22), ("random subspace", BLUE, "^", 0.0), ("no edit", GRAY, "D", 0.22)]  # Dec 14: palette roles
fig, ax = plt.subplots(figsize=(10, 4))
top = 0
rng = np.random.default_rng(0)
for xi, (lab, pat) in enumerate(SETS):
    for cname, c, m, dx in C2:
        suf = {"method": "recipe", "random subspace": "rand0", "no edit": "restart"}[cname]
        vals = [T(os.path.basename(d)) for d in sorted(glob.glob(f"runs/{pat}_{suf}"))]
        vals = [v for v in vals if v is not None]
        fin = [v for v in vals if np.isfinite(v)]
        top = max([top] + fin)
        xs = xi + dx + rng.uniform(-0.06, 0.06, len(vals))
        ax.scatter(
            xs[np.isfinite(vals)],
            [v for v in vals if np.isfinite(v)],
            s=26,
            color=c,
            marker=m,
            edgecolor="white",
            linewidth=1,
            zorder=3,
            label=cname if xi == 0 else None,
        )
        if fin:
            ax.plot([xi + dx - 0.09, xi + dx + 0.09], [np.median(fin)] * 2, color=INK, lw=2, zorder=4)
ax.set_xticks(range(len(SETS)))
ax.set_xticklabels([s[0] for s in SETS])
ax.set_yscale("log")
ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([30, 100, 200, 300, 500, 1000, 3000, 10000, 30000]))  # Dec 14 audit: readable ticks
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel("steps from the edit to\nclean acc. >= 0.95 (log scale)")
ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9, markerscale=1.6)
ax.set_title(
    "Steps from the edit to clean accuracy >= 0.95: the no-hindsight method (calibrated on seeds 0-2), random control, no edit",
    loc="left",
    fontsize=10.5,
    color=INK,
)
fig.text(
    0.01,
    -0.08,
    "Both triggers per base run; black ticks = medians of runs that reached 0.95. Random control = one fixed draw (seed 0).\n"
    "One random-control run never reached 0.95 (2 layers, wd 3 seed 1, four trigger) and is not drawn. Rules 22, p = 97, 27, 44, 49.",
    fontsize=8.5,
    color=INK2,
)
fig.savefig("figures/report_transfer.png", dpi=200, bbox_inches="tight")
print(
    "wrote figures/report_actII.png, figures/report_transfer.png; never reached clean 0.95:",
    sorted(set(NEVER)) or "none",
)
