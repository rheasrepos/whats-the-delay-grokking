"""EXPLORATORY: timing of every open_search.npz measure, on the EXPLORE runs only by default.

    python src/open_search_summary.py                 # explore runs -> notes/open_search_explore.md
    HOLDOUT=1 python src/open_search_summary.py       # held-out runs -> notes/open_search_holdout.md

Explore runs: weight decay 1 at p = 113 and p = 97 (6 runs). Held-out runs: weight decay 0.3 and 3 (6 runs).
The held-out table is refused until notes/open_search_rule.md exists: write down which patterns you will check, and
what counts as holding up, after reading the explore table and BEFORE looking at the held-out runs.

Times are fractions of the clean grok step t_gen (first checkpoint with clean test accuracy >= 0.95).
  onset      NO HINDSIGHT: first checkpoint after t_mem (train acc first >= 0.99) where the measure has moved 10% away
             from its value at t_mem (relative change; for accuracies and 'dead', which start near 0, an absolute
             change of 0.10). Computable during training.
  t10 / t50  HINDSIGHT: first checkpoint after which the measure stays at least 10% / 50% of the way from its t_mem
             value to its value at the reference checkpoint (same idea as notes/transition_windows.md).
  peak       time of the fastest change per step between t_mem and the reference checkpoint.
  dir        direction of the change from t_mem to the reference checkpoint (+ up, - down), in how many runs.
'before acc' = runs where the onset comes before clean accuracy's own onset.
Measures with the hs/ prefix use the end-of-training key set: hindsight by construction.
"""

import glob, os, sys
import numpy as np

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
OUT_MD = "notes/open_search_holdout.md" if holdout else "notes/open_search_explore.md"


ABS = ("acc/", "dead")  # values that start near 0: onset = an absolute change of 0.10 instead of 10% relative


def timings(st, v, tm, ref, tg, key=""):
    after = (st > tm) & (st <= ref)
    im = int(np.argmin(abs(st - tm)))
    ir = int(np.argmin(abs(st - ref)))
    v0, v1 = v[im], v[ir]
    res = {"dir": np.sign(v1 - v0)}
    rel = np.abs(v - v0) if key.startswith(ABS) else np.abs(v - v0) / max(abs(v0), 1e-12)
    on = np.where(after & (rel >= 0.10))[0]
    res["onset"] = st[on[0]] / tg if len(on) else np.nan
    span = v1 - v0
    for q in (0.10, 0.50):
        if abs(span) < 1e-12:
            res[f"t{int(q*100)}"] = np.nan
            continue
        prog = (v - v0) / span
        ok = np.where(after & (prog >= q))[0]
        good = [i for i in ok if (prog[i : ir + 1] >= q).all()]
        res[f"t{int(q*100)}"] = st[good[0]] / tg if good else np.nan
    idx = np.where(after)[0]
    if len(idx) > 1:
        rate = np.abs(np.diff(v[idx])) / np.diff(st[idx])
        res["peak"] = st[idx[1:]][np.argmax(rate)] / tg
    else:
        res["peak"] = np.nan
    return res


R = {}
for d in dirs:
    f = f"{d}/open_search.npz"
    if not os.path.exists(f):
        print(f"missing {f}, skipped")
        continue
    Z = dict(np.load(f))
    st = Z["step"].astype(float)
    tc = Z["acc/clean"]
    tr = Z["acc/train"]
    fx = f"{d}/open_search_extra.npz"
    if os.path.exists(fx):
        X = np.load(fx)
        assert np.array_equal(X["step"], Z["step"]), f"{d}: extra steps differ"
        Z.update({k: X[k] for k in X.files if k != "step"})
    tg = st[np.argmax(tc >= 0.95)]
    tm = st[np.argmax(tr >= 0.99)]
    ref = float(Z["ref_step"])
    for k in Z:
        if "/" not in k and k not in ("attn_ab", "dead"):
            continue
        v = Z[k].astype(float)
        if v.ndim != 1 or not np.isfinite(v).all():
            continue
        R.setdefault(k, {})[os.path.basename(d)] = timings(st, v, tm, ref, tg, k)
if not R:
    sys.exit("no open_search.npz files found for these runs")
n = len(next(iter(R.values())))


def ms(x):
    x = np.array(x, float)
    x = x[np.isfinite(x)]
    return f"{np.median(x):.2f} ({x.min():.2f} to {x.max():.2f})" if len(x) else "-"


acc_on = {r: R["acc/clean"][r]["onset"] for r in R["acc/clean"]}
rows = []
for k, per in R.items():
    on = [per[r]["onset"] for r in per]
    before = sum(
        1
        for r in per
        if np.isfinite(per[r]["onset"]) and np.isfinite(acc_on.get(r, np.nan)) and per[r]["onset"] < acc_on[r]
    )
    dirs_ = [per[r]["dir"] for r in per]
    rows.append(
        (
            np.nanmedian(on) if np.isfinite(on).any() else 9e9,
            k,
            ms(on),
            ms([per[r]["t10"] for r in per]),
            ms([per[r]["t50"] for r in per]),
            ms([per[r]["peak"] for r in per]),
            f"+{sum(x > 0 for x in dirs_)} / -{sum(x < 0 for x in dirs_)}",
            f"{before}/{len(per)}",
        )
    )
rows.sort()
out = [
    f"# Open search, {'HELD-OUT' if holdout else 'EXPLORE'} runs (EXPLORATORY; src/open_search_summary.py)",
    "",
    f"Runs: {', '.join(os.path.basename(d) for d in dirs)} ({n} with data). Definitions in the script docstring.",
    "Sorted by median onset. Times are fractions of the clean grok step. hs/ = hindsight measure.",
    "",
    "| measure | onset, no hindsight | t10 (hindsight) | t50 (hindsight) | fastest change | direction | onset before accuracy's |",
    "|---|---|---|---|---|---|---|",
]
out += [f"| {k} | {a} | {b} | {c} | {pk} | {dr} | {bf} |" for _, k, a, b, c, pk, dr, bf in rows]
out += [
    "",
    "Reading guide: almost every measure moves near the grok (the grok is a common cause), so a coincidence in time",
    "means little on its own. Look for an order that is the same in every run, then write it in",
    "notes/open_search_rule.md with a pass mark before running HOLDOUT=1.",
]
os.makedirs("notes", exist_ok=True)
open(OUT_MD, "w").write("\n".join(out) + "\n")
print("\n".join(out))
