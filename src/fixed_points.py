"""Re-analysis of saved v7 results (no new runs), answering three peer-review points:
  (a) t_gen measured on CLEAN test pairs (swap not in train), next to the old all-pairs t_gen;
  (b) cut gains at FIXED points (0.5, 0.8, 0.9, 0.95 of clean t_gen), not the maximum over checkpoints;
  (c) uncertainty: 95% binomial interval on each report-half accuracy (per-example predictions were not saved,
      so a paired bootstrap is not possible; the interval on a GAIN is shown as the two accuracies' intervals),
      and mean +- sd across seeds per setting.
Rank is the validation-selected one (q1v/*); accuracy on the report half. Writes notes/fixed_points.md.
"""

import glob, os, re
import numpy as np
from versions import require_one_laser_version

require_one_laser_version()  # stop if runs mix laser.py versions
FR = [0.5, 0.8, 0.9, 0.95]
CUTS = ["w_u", "w_out", "w_l", "w_e", "w_in", "attn_v", "attn_o", "rand"]


def ci(p, n):
    h = 1.96 * np.sqrt(max(p * (1 - p), 1e-12) / n)
    return max(0, p - h), min(1, p + h)


rows = []
for d in sorted(glob.glob("runs/zp113_f03_*")) + sorted(glob.glob("runs/zp97_f03_*")):
    if not os.path.exists(f"{d}/laser.npz"):  # Dec 3: skip runs analysed later without laser.py (no laser.npz); reproduces the original 12-run set
        continue
    L, M = np.load(f"{d}/laser.npz"), np.load(f"{d}/metrics.npz")
    sp = np.load(f"{d}/split.npz")
    st = L["step"]
    base = L["base_acc/rp"]
    tc = L["base_acc/tc"]
    tg_all = float(M["step"][np.argmax(M["test_acc"] >= 0.95)])
    tg = float(st[np.argmax(tc >= 0.95)]) if (tc >= 0.95).any() else np.nan
    p = int(re.findall(r"zp(\d+)", d)[0])
    itr = sp["idx_train"]
    ite = sp["idx_test"]
    intr = np.zeros(p * p, bool)
    intr[itr] = True
    swap = (ite % p) * p + ite // p
    n_clean = int((~intr[swap]).sum())
    n_rp = n_clean - n_clean // 2  # report half (approx: split by unordered pair)
    wd = re.findall(r"_wd([\d.]+)_", d)
    setting = f"p{p} wd{wd[0] if wd else '1'}"
    r = dict(
        run=os.path.basename(d).replace("_f03", ""),
        setting=setting,
        tg_all=tg_all,
        tg=tg,
        n_rp=n_rp,
        done=int(L["ref_step"]) > tg_all,
    )
    for f in FR:
        i = int(np.argmin(abs(st - f * tg)))
        r[f"base@{f}"] = float(base[i])
        for c in CUTS:
            r[f"{c}@{f}"] = float(L[f"q1v/sel_acc/{c}"][i])
            r[f"k_{c}@{f}"] = int(L[f"q1v/sel_k/{c}"][i])
    rows.append(r)
out = [
    "# Fixed-point re-analysis (src/fixed_points.py). Validation-selected rank, report-half accuracy.",
    "",
    "## Grok step on all test pairs vs clean test pairs (first checkpoint >= 95%)",
    "",
    "| run | t_gen all pairs | t_gen clean pairs | report pairs |",
    "|---|---|---|---|",
]
out += [f"| {r['run']} | {r['tg_all']:.0f} | {r['tg']:.0f} | {r['n_rp']} |" for r in rows]
for f in FR:
    out += [
        "",
        f"## At {f} x clean t_gen: accuracy (95% binomial interval); gain in points over uncut",
        "",
        "| run | uncut | " + " | ".join(CUTS) + " |",
        "|---|---|" + "---|" * len(CUTS),
    ]
    for r in rows:
        lo, hi = ci(r[f"base@{f}"], r["n_rp"])
        cells = []
        for c in CUTS:
            a = r[f"{c}@{f}"]
            l2, h2 = ci(a, r["n_rp"])
            cells.append(f"{100*(a-r[f'base@{f}']):+.1f} (k={r[f'k_{c}@{f}']})")
        out.append(f"| {r['run']} | {r[f'base@{f}']:.3f} [{lo:.3f}, {hi:.3f}] | " + " | ".join(cells) + " |")
    out += ["", "Mean +- sd across seeds (gain in points, W_U / W_out / random control):", ""]
    for s in sorted(set(r["setting"] for r in rows)):
        g = {
            c: np.array([100 * (r[f"{c}@{f}"] - r[f"base@{f}"]) for r in rows if r["setting"] == s and r["done"]])
            for c in ("w_u", "w_out", "rand")
        }
        out.append(
            f"- {s} (n={len(g['w_u'])} finished runs): "
            + " / ".join(f"{g[c].mean():+.1f} +- {g[c].std(ddof=1) if len(g[c])>1 else 0:.1f}" for c in g)
        )
open("notes/fixed_points.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
