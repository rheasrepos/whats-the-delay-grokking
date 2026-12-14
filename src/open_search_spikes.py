"""EXPLORATORY: where do the spikes of every open_search measure fall, relative to the grok? EXPLORE runs only by
default (same split and same guard as src/open_search_summary.py).

    python src/open_search_spikes.py              # -> notes/open_search_spikes_explore.md, figures/open_search_spikes_explore.png
    HOLDOUT=1 python src/open_search_spikes.py    # refused until notes/open_search_rule.md exists

Spike definition (fixed before looking at any real output):
  rate(t)  = |change in the measure between consecutive checkpoints| / steps between them,
             divided by the measure's own range over the run (max - min), so every measure is on the same scale.
  spike    = a local maximum of rate(t) that is at least 3 x the median rate of that measure in that run.
  Times are fractions of the clean grok step t_gen (1.0 = the grok). 'Near the grok' = within 0.9 to 1.1.
Reported per measure: number of spikes per run, time of the largest spike, and in how many runs the largest spike
is near the grok. The figure is a raster: one row per measure, one tick per spike, color = run, x = time / t_gen.
POST_MEM=1 (added Nov 17 AFTER seeing the explore output; logged in notes/pipeline.md): only spikes after 1.5 x t_mem
count, so the memorization phase at the start of training is ignored. Output names end in _postmem.
Windows (Nov 17, Rhea's decision for the hold-out rule): PRIMARY = the largest spike lands within NCK = 2 checkpoints
(sampled iterations) of the grok checkpoint, either side; secondary = within 0.9-1.1 and 0.8-1.2 of the grok step.
Measures in runs/<r>/open_search_extra.npz (gradient norm, bias norms, weight-decay term) are included when present.
Caveat: clean accuracy itself jumps at the grok by definition, and nearly everything else changes because of the
same transition, so lining up with the grok is expected; the informative part is what spikes EARLY or not at all.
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
holdout = os.environ.get("HOLDOUT") == "1"
if holdout and not os.path.exists("notes/open_search_rule.md"):
    sys.exit(
        "STOPPED: write notes/open_search_rule.md (what you will check on the held-out runs, and the pass mark) first."
    )
dirs = HOLD if holdout else EXPLORE
tag = "holdout" if holdout else "explore"
POST = os.environ.get("POST_MEM") == "1"  # Nov 17 variant (post-hoc, logged): ignore spikes before 1.5 x t_mem
if POST:
    tag += "_postmem"
XMAX = 1.5
NCK = int(os.environ.get("NCK", "2"))  # Nov 17, Rhea: primary window = within 2 checkpoints of the grok checkpoint


def spikes(st, v, tmin=-1.0):
    rng = v.max() - v.min()
    if rng <= 1e-12:
        return np.array([]), np.array([]), np.array([], int)
    rate = np.abs(np.diff(v)) / np.diff(st) / rng
    t = st[1:]
    idx = np.arange(1, len(st))
    if tmin > 0:
        keep = t > tmin
        rate, t, idx = rate[keep], t[keep], idx[keep]
    if len(rate) == 0:
        return np.array([]), np.array([]), np.array([], int)
    thr = 3 * np.median(rate)
    pk = [
        i
        for i in range(len(rate))
        if rate[i] >= thr
        and rate[i] > 0
        and (i == 0 or rate[i] >= rate[i - 1])
        and (i == len(rate) - 1 or rate[i] >= rate[i + 1])
    ]
    return t[pk], rate[pk], idx[pk]


S = {}
names = []
for d in dirs:
    f = f"{d}/open_search.npz"
    if not os.path.exists(f):
        print(f"missing {f}, skipped")
        continue
    Z = dict(np.load(f))
    st = Z["step"].astype(float)
    ig = int(np.argmax(Z["acc/clean"] >= 0.95))
    tg = st[ig]
    fx = f"{d}/open_search_extra.npz"
    if os.path.exists(fx):
        X = np.load(fx)
        assert np.array_equal(X["step"], Z["step"]), f"{d}: extra steps differ"
        Z.update({k: X[k] for k in X.files if k != "step"})
    tmin = 1.5 * st[np.argmax(Z["acc/train"] >= 0.99)] if POST else -1.0
    r = os.path.basename(d)
    names.append(r)
    for k in Z:
        if k in ("step", "ref_step"):
            continue
        v = Z[k].astype(float)
        if v.ndim != 1 or not np.isfinite(v).all():
            continue
        t, h, ix = spikes(st, v, tmin)
        S.setdefault(k, {})[r] = (t / tg, h, ix - ig)
if not S:
    sys.exit("no open_search.npz files found")

rows = []
for k, per in S.items():
    big = [per[r][0][np.argmax(per[r][1])] for r in per if len(per[r][0])]
    bigi = [per[r][2][np.argmax(per[r][1])] for r in per if len(per[r][0])]
    nck = sum(1 for i in bigi if abs(i) <= NCK)
    near = sum(1 for x in big if 0.9 <= x <= 1.1)
    near2 = sum(1 for x in big if 0.8 <= x <= 1.2)
    early = sum(1 for x in big if x < 0.9)
    cnt = [len(per[r][0]) for r in per]
    rows.append(
        (
            np.median(big) if big else 9e9,
            k,
            f"{np.median(cnt):.0f} ({min(cnt)} to {max(cnt)})",
            f"{np.median(big):.2f} ({min(big):.2f} to {max(big):.2f})" if big else "-",
            f"{nck}/{len(per)}",
            f"{near}/{len(per)}",
            f"{near2}/{len(per)}",
            f"{early}/{len(per)}",
        )
    )
rows.sort()
out = [
    f"# Spikes of every open-search measure, {tag.upper()} runs (EXPLORATORY; src/open_search_spikes.py)",
    "",
    f"Runs: {', '.join(names)}. Spike definition in the script docstring. Times: fraction of the clean grok step.",
    "",
    f"| measure | spikes per run | largest spike at | within {NCK} checkpoints of the grok (primary) | 0.9-1.1 | 0.8-1.2 | before 0.9 |",
    "|---|---|---|---|---|---|---|",
] + [f"| {k} | {a} | {b} | {c} | {c1} | {c2} | {e} |" for _, k, a, b, c, c1, c2, e in rows]
allbig = [per[r][0][np.argmax(per[r][1])] for per in S.values() for r in per if len(per[r][0])]
out += [
    "",
    f"Over all measures and runs: largest spike near the grok in {sum(0.9 <= x <= 1.1 for x in allbig)} of {len(allbig)}, "
    f"before 0.9 in {sum(x < 0.9 for x in allbig)}, after 1.1 in {sum(x > 1.1 for x in allbig)}.",
]
os.makedirs("notes", exist_ok=True)
open(f"notes/open_search_spikes_{tag}.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))

order = [k for _, k, *_ in rows]
fig, ax = plt.subplots(figsize=(9, 0.22 * len(order) + 1.5))
import palette as PALM  # Dec 14: raddotcom palette (was tab10)
cols = [PALM.CYCLE[j % len(PALM.CYCLE)] for j in range(len(names))]
for i, k in enumerate(order):
    for j, r in enumerate(names):
        if r not in S[k]:
            continue
        t, h, _ = S[k][r]
        m = t <= XMAX
        if not m.any():
            continue
        ax.scatter(
            t[m],
            np.full(m.sum(), i + (j - len(names) / 2) * 0.1),
            s=6 + 30 * h[m] / max(h.max(), 1e-12),
            color=cols[j],
            marker="|",
            linewidths=1.2,
            label=r if i == 0 else None,
        )
ax.axvline(1.0, color="gray", ls="--", lw=0.8)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=6)
ax.set_xlim(0, XMAX)
ax.set_xlabel("training step / clean grok step (1.0 = the grok, dashed)")
ax.set_ylabel("measure")
ax.invert_yaxis()
ax.legend(fontsize=6, loc="lower right", frameon=False)
header(fig, f"When each saved measure spikes vs training time ({tag} runs)",
       "One row per measure, one color per run; each tick is a spike (a local maximum of the measure's speed of change >= 3x its median rate), "
       "tick size = spike height. Exploratory; measure names are defined in notes/measure_names.md.")
os.makedirs("figures", exist_ok=True)
fig.savefig(f"figures/open_search_spikes_{tag}.png", dpi=200)
print("wrote figure")
