"""EXPLORATORY: do the measures move TOGETHER, and is that pattern of togetherness the same across runs?
An RSA-style comparison of the measures' dynamics (Nov 17, Rhea's request).

    python src/open_search_rsa.py              # explore runs -> notes/open_search_rsa_explore.md, figures/open_search_rsa_explore.png
    HOLDOUT=1 python src/open_search_rsa.py    # refused until notes/open_search_rule.md exists

For each run and measure: speed of change after 1.5 x t_mem (|change between checkpoints| per step, divided by the
measure's range), put on a common time grid of 0.1 to 1.5 of the clean grok step (200 points, linear interpolation).
Similarity matrix of a run = Pearson correlation between the measures' speed curves (measures x measures).
A group's matrix = the element-wise mean over its runs.
  Explore mode: split-half check inside the explore runs (p = 113 runs vs p = 97 runs): Spearman correlation of the
  two matrices' upper triangles, with a permutation p-value (measure labels shuffled 10000 times).
  Hold-out mode: the same comparison, explore matrix vs held-out matrix.
Measures: the ones Rhea chose for the hold-out rule, plus the objective markers if present.
"""

import os, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

EXPLORE = [
    "runs/zp113_f03_tf_s0",
    "runs/zp113_f03_tf_s1",
    "runs/zp113_f03_tf_s2",
    "runs/zp97_f03_tf_s0",
    "runs/zp97_f03_tf_s1",
    "runs/zp97_f03_tf_s2",
]
HOLD = [
    "runs/zp113_f03_wd0.3_s0",
    "runs/zp113_f03_wd0.3_s1",
    "runs/zp113_f03_wd0.3_s2",
    "runs/zp113_f03_wd3_s0",
    "runs/zp113_f03_wd3_s1",
    "runs/zp113_f03_wd3_s2",
]
MEAS = [
    "four/w_e",
    "four/w_u",
    "four/neur",
    "erank/w_u",
    "erank/w_l",
    "erank/w_out",
    "fro/w_u",
    "loss/test",
    "acc/clean",
    "grad/norm",
    "bias/b_in",
    "bias/b_out",
    "wd/sqnorm",
]
holdout = os.environ.get("HOLDOUT") == "1"
if holdout and not os.path.exists("notes/open_search_rule.md"):
    sys.exit("STOPPED: write notes/open_search_rule.md first.")
GRID = np.linspace(0.1, 1.5, 200)


def load(d):
    Z = dict(np.load(f"{d}/open_search.npz"))
    fx = f"{d}/open_search_extra.npz"
    if os.path.exists(fx):
        X = np.load(fx)
        Z.update({k: X[k] for k in X.files if k != "step"})
    st = Z["step"].astype(float)
    tg = st[np.argmax(Z["acc/clean"] >= 0.95)]
    tm = st[np.argmax(Z["acc/train"] >= 0.99)]
    curves = {}
    for k in MEAS:
        if k not in Z:
            continue
        v = Z[k].astype(float)
        rng = v.max() - v.min()
        if rng <= 1e-12:
            continue
        rate = np.abs(np.diff(v)) / np.diff(st) / rng
        t = st[1:]
        keep = t > 1.5 * tm
        curves[k] = np.interp(GRID, t[keep] / tg, rate[keep] * tg, left=np.nan, right=np.nan)
    return curves


def matrix(dirs, names):
    Ms = []
    for d in dirs:
        c = load(d)
        A = np.array([c[k] for k in names])
        ok = np.isfinite(A).all(0)
        Ms.append(np.corrcoef(A[:, ok]))
    return np.nanmean(Ms, 0)


def rsa(A, B, nperm=10000, seed=0):
    iu = np.triu_indices(len(A), 1)
    rk = lambda v: np.argsort(np.argsort(v))
    r = np.corrcoef(rk(A[iu]), rk(B[iu]))[0, 1]
    g = np.random.default_rng(seed)
    null = []
    for _ in range(nperm):
        pm = g.permutation(len(B))
        null.append(np.corrcoef(rk(A[iu]), rk(B[np.ix_(pm, pm)][iu]))[0, 1])
    return r, (1 + sum(n >= r for n in null)) / (1 + nperm)


common = None
for d in EXPLORE + (HOLD if holdout else []):
    if not os.path.exists(f"{d}/open_search.npz"):
        sys.exit(f"missing {d}/open_search.npz")
    ks = set(load(d))
    common = ks if common is None else common & ks
names = [k for k in MEAS if k in common]
E = matrix(EXPLORE, names)
if holdout:
    A, B, la, lb = E, matrix(HOLD, names), "explore", "held-out"
else:
    A, B, la, lb = matrix(EXPLORE[:3], names), matrix(EXPLORE[3:], names), "explore p = 113", "explore p = 97"
r, p = rsa(A, B)
tag = "holdout" if holdout else "explore"
out = [
    f"# Measures moving together: RSA-style comparison, {tag.upper()} (EXPLORATORY; src/open_search_rsa.py)",
    "",
    f"Measures: {', '.join(names)}.",
    f"Similarity of the two matrices ({la} vs {lb}): Spearman r = {r:.2f}, "
    f"permutation p = {p:.4f} (10000 label shuffles).",
    "",
    f"Mean correlation of speed-of-change curves ({'explore' if not holdout else 'explore | held-out'}):",
    "",
    "| | " + " | ".join(names) + " |",
    "|---|" + "---|" * len(names),
]
for i, a in enumerate(names):
    out.append(f"| {a} | " + " | ".join(f"{E[i, j]:+.2f}" for j in range(len(names))) + " |")
open(f"notes/open_search_rsa_{tag}.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
for ax, M, lab in zip(axs, (A, B), (la, lb)):
    im = ax.imshow(M, vmin=-1, vmax=1, cmap=__import__("palette").DIV)
    ax.set_title(lab, fontsize=10)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=70, fontsize=7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
fig.colorbar(im, ax=axs, shrink=0.8, label="correlation of speed-of-change curves")
header(fig, "Correlation between measures' speed-of-change curves, measure vs measure, for two groups of runs",
       f"Each cell: correlation of when two measures change fastest over training (+1 = same moments). Spearman r between the two panels = {r:.2f} "
       f"(p = {p:.4f}). Exploratory; definitions in the script docstring.")
os.makedirs("figures", exist_ok=True)
fig.savefig(f"figures/open_search_rsa_{tag}.png", dpi=180, bbox_inches="tight")
print("wrote figure")
