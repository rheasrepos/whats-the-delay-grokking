"""EXPLORATORY (added Nov 13 after seeing v6-v8 results, so outside rules 1-16): why does the cut help only late?
No training, no new cut grid. Reads checkpoints + laser.npz + recompute_k.npz; writes notes/cut_mechanism.md.
Same definitions as recompute_k.py (neuron-level key set, Wc = W_L centered over outputs, C = F_K F_K^T Wc, M = Wc - C).
Grok step = first checkpoint with CLEAN test acc >= 0.95 (as in fixed_points.py). Gain = validation-selected cut
accuracy minus uncut, both on the report half (fine/sel_acc/<cut> - base_acc/rp).

A. Is gain ~ log(||C||/||M||) more than a shared time trend?
   (i) across runs at matched fractions of t_gen (Spearman, n = runs), (ii) pooled partial correlation controlling
   for the fraction of t_gen (cubic in f), (iii) within-run correlation of first differences.
B. Top-k subspace criterion: r_k = ||U_k U_k^T C||_F / ||U_k U_k^T M||_F with U_k the top-k left singular vectors of
   Wc, k = 2K (label-free). First pre-grok checkpoint with r_k > 1 vs first with W_L gain >= 5 points, next to the
   Frobenius ||C|| > ||M|| crossing.
"""

import glob, json, os, re
import numpy as np
from versions import require_one_laser_version

require_one_laser_version()  # stop if runs mix laser.py versions
import torch

KEYS = {}
for line in open("notes/key_check.md"):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]


def fourier_F(p, key):
    c = np.arange(p)
    cols = []
    for k in key:
        for f in (np.cos(2 * np.pi * k * c / p), np.sin(2 * np.pi * k * c / p)):
            cols.append(f / np.linalg.norm(f))
    return np.stack(cols, 1)


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def resid(y, f):
    X = np.stack([np.ones_like(f), f, f**2, f**3], 1)
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def first(st, mask):
    i = np.where(mask)[0]
    return int(st[i[0]]) if len(i) else None


FR = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
runs, rowsB = {}, []
for d in sorted(glob.glob("runs/zp113_f03_*")) + sorted(glob.glob("runs/zp97_f03_*")):
    name = os.path.basename(d)
    if name not in KEYS or not os.path.exists(f"{d}/recompute_k.npz"):
        continue
    L = np.load(f"{d}/laser.npz")
    R = np.load(f"{d}/recompute_k.npz")
    p = json.load(open(f"{d}/config.json"))["p"]
    st = L["step"]
    tg = float(st[np.argmax(L["base_acc/tc"] >= 0.95)])
    tm = float(st[np.argmax(L["base_acc/tr"] >= 0.99)])
    pre = (st > tm) & (st < tg)
    base = L["base_acc/rp"]
    gain = {c: L[f"fine/sel_acc/{c}"] - base for c in ("w_u", "w_out", "w_l")}
    lcm = np.log(np.maximum(R["C"], 1e-12) / np.maximum(R["M"], 1e-12))
    FK = fourier_F(p, KEYS[name])
    k = 2 * len(KEYS[name])
    rk = np.full(len(st), np.nan)
    for i in np.where(pre)[0]:
        sd = torch.load(f"{d}/ckpt_{st[i]}.pt", map_location="cpu")
        WL = sd["unembed.weight"].numpy().astype(np.float64) @ sd["blocks.0.mlp_out.weight"].numpy().astype(np.float64)
        Wc = WL - WL.mean(0, keepdims=True)
        C = FK @ (FK.T @ Wc)
        U = np.linalg.svd(Wc, full_matrices=False)[0][:, :k]
        rk[i] = np.linalg.norm(U.T @ C) / max(np.linalg.norm(U.T @ (Wc - C)), 1e-12)
    runs[name] = dict(f=st[pre] / tg, lcm=lcm[pre], gain={c: g[pre] for c, g in gain.items()})
    rowsB.append(
        f"| {name} | {tg:.0f} | {k} | {first(st, pre & (gain['w_l'] >= 0.05))} | {first(st, pre & (rk > 1))} | "
        f"{first(st, pre & (lcm > 0))} | {np.nanmax(rk):.2f} |"
    )
    print(rowsB[-1], flush=True)

out = [
    "# Cut mechanism (src/cut_mechanism.py) -- EXPLORATORY, defined after seeing results; not a pre-registered test",
    "",
    f"Runs: {len(runs)} (neuron-level key set; runs excluded by rule 4 are left out).",
    "",
    "## A. Gain vs log(||C||/||M||), controlling for time",
    "",
    "(i) Across runs at matched fractions of t_gen (Spearman; nearest checkpoint per run):",
    "",
    "| f | " + " | ".join(f"{c}" for c in ("w_u", "w_out", "w_l")) + " |",
    "|---|---|---|---|",
]
for f in FR:
    cells = []
    for c in ("w_u", "w_out", "w_l"):
        x = [r["lcm"][np.argmin(abs(r["f"] - f))] for r in runs.values()]
        y = [r["gain"][c][np.argmin(abs(r["f"] - f))] for r in runs.values()]
        cells.append(f"{spearman(np.array(x), np.array(y)):+.2f}")
    out.append(f"| {f} | " + " | ".join(cells) + " |")
out += [
    "",
    "(ii) Pooled partial correlation controlling for f (cubic), and (iii) median within-run correlation of first differences:",
    "",
    "| cut | raw pooled r | partial r given f | within-run diff r (median, range) |",
    "|---|---|---|---|",
]
for c in ("w_u", "w_out", "w_l"):
    f = np.concatenate([r["f"] for r in runs.values()])
    x = np.concatenate([r["lcm"] for r in runs.values()])
    y = np.concatenate([r["gain"][c] for r in runs.values()])
    dr = [np.corrcoef(np.diff(r["lcm"]), np.diff(r["gain"][c]))[0, 1] for r in runs.values()]
    out.append(
        f"| {c} | {np.corrcoef(x, y)[0, 1]:+.2f} | {np.corrcoef(resid(x, f), resid(y, f))[0, 1]:+.2f} | "
        f"{np.median(dr):+.2f} ({min(dr):+.2f} to {max(dr):+.2f}) |"
    )
out += [
    "",
    "## B. Top-k subspace criterion (k = 2K, label-free)",
    "",
    "| run | t_gen (clean) | k | first W_L gain >= 5 pts | first r_k > 1 | first ||C||_F > ||M||_F | max r_k pre-grok |",
    "|---|---|---|---|---|---|---|",
] + rowsB
open("notes/cut_mechanism.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
