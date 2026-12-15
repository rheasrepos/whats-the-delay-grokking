"""EXPLORATORY export (Dec 14, Rhea's request): per-run spike times of every open-search measure, for the category
gels figure and the onion-skin widget, and a per-run check of the measures that split 3-3. Reads the same files as
src/open_search_spikes.py with the SAME spike definition (function copied unchanged); that script is not modified.

    HOLDOUT=1 POST_MEM=1 python src/open_search_export.py
      -> figures/open_search_spikes_<tag>.json, notes/open_search_spikes_perrun_<tag>.md
POST HOC: the weight-decay grouping below was asked after seeing the 3-3 split (Dec 14); no pass mark.
"""
import os, sys, json
import numpy as np

EXPLORE = ["runs/zp113_f03_tf_s0", "runs/zp113_f03_tf_s1", "runs/zp113_f03_tf_s2",
           "runs/zp97_f03_tf_s0", "runs/zp97_f03_tf_s1", "runs/zp97_f03_tf_s2"]
HOLD = ["runs/zp113_f03_wd0.3_s0", "runs/zp113_f03_wd0.3_s1", "runs/zp113_f03_wd0.3_s2",
        "runs/zp113_f03_wd3_s0", "runs/zp113_f03_wd3_s1", "runs/zp113_f03_wd3_s2"]
holdout = os.environ.get("HOLDOUT") == "1"
dirs = HOLD if holdout else EXPLORE
tag = "holdout" if holdout else "explore"
POST = os.environ.get("POST_MEM") == "1"
if POST:
    tag += "_postmem"
NCK = 2


def spikes(st, v, tmin=-1.0):  # copied unchanged from src/open_search_spikes.py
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
    pk = [i for i in range(len(rate)) if rate[i] >= thr and rate[i] > 0
          and (i == 0 or rate[i] >= rate[i - 1]) and (i == len(rate) - 1 or rate[i] >= rate[i + 1])]
    return t[pk], rate[pk], idx[pk]


out = {"tag": tag, "runs": [], "measures": {}, "acc": {}, "tmem": {}, "tgen_step": {}, "tmem_step": {}}
for d in dirs:
    Z = dict(np.load(f"{d}/open_search.npz"))
    st = Z["step"].astype(float)
    ig = int(np.argmax(Z["acc/clean"] >= 0.95)); tg = st[ig]
    fx = f"{d}/open_search_extra.npz"
    if os.path.exists(fx):
        X = np.load(fx); Z.update({k: X[k] for k in X.files if k != "step"})
    tm = st[np.argmax(Z["acc/train"] >= 0.99)]
    tmin = 1.5 * tm if POST else -1.0
    r = os.path.basename(d); out["runs"].append(r)
    out["acc"][r] = {"t": (st / tg).round(4).tolist(), "clean": Z["acc/clean"].astype(float).round(4).tolist(),
                     "train": Z["acc/train"].astype(float).round(4).tolist()}
    out["tmem"][r] = float(round(1.5 * tm / tg, 4))
    out["tgen_step"][r] = float(tg); out["tmem_step"][r] = float(tm)  # Dec 14: absolute steps for the same-scale views
    out["acc"][r]["step"] = st.astype(int).tolist()
    for k in Z:
        if k in ("step", "ref_step"):
            continue
        v = Z[k].astype(float)
        if v.ndim != 1 or not np.isfinite(v).all():
            continue
        t, h, ix = spikes(st, v, tmin)
        big = int(np.argmax(h)) if len(h) else -1
        out["measures"].setdefault(k, {})[r] = {
            "t": (t / tg).round(4).tolist(), "step": t.astype(int).tolist(), "h": (h / h.max()).round(4).tolist() if len(h) else [],
            "big_t": float(round(t[big] / tg, 4)) if big >= 0 else None,
            "big_in_window": bool(abs(ix[big] - ig) <= NCK) if big >= 0 else False}
os.makedirs("figures", exist_ok=True)
json.dump(out, open(f"figures/open_search_spikes_{tag}.json", "w"))

wd = lambda r: r.split("_")[2]
lines = [f"# Per-run largest spike of each open-search measure, {tag} (EXPLORATORY; src/open_search_export.py)", "",
         "Cell = time of the run's largest spike / clean grok step; * = within 2 checkpoints of the grok (the primary window).",
         "Weight-decay grouping is POST HOC (asked Dec 14 after seeing the 3-3 splits); no pass mark.", "",
         "| measure | " + " | ".join(out["runs"]) + " | in window, by group |", "|---|" + "---|" * (len(out["runs"]) + 1)]
groups = sorted(set(map(wd, out["runs"])))
split_rows = []
for k, per in sorted(out["measures"].items()):
    cells, cnt = [], {g: 0 for g in groups}
    for r in out["runs"]:
        m = per.get(r)
        if not m or m["big_t"] is None:
            cells.append("-"); continue
        cells.append(f"{m['big_t']:.2f}{'*' if m['big_in_window'] else ''}")
        cnt[wd(r)] += m["big_in_window"]
    n = sum(cnt.values())
    g = ", ".join(f"{x}: {cnt[x]}/3" for x in groups)
    lines.append(f"| {k} | " + " | ".join(cells) + f" | {g} |")
    if n == 3:
        split_rows.append((k, cnt))
lines += ["", f"Measures with exactly 3 of 6 in the window: {len(split_rows)}."]
full = [k for k, c in split_rows if max(c.values()) == 3]
lines.append(f"Of these, all 3 in one weight-decay group: {len(full)} ({', '.join(f'{k} ({[g for g in groups if c[g]==3][0]})' for k, c in split_rows if max(c.values())==3)}).")
open(f"notes/open_search_spikes_perrun_{tag}.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
