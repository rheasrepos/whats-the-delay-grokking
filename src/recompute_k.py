"""Correction 14: recompute everything that depends on the key-frequency set with the NEURON-LEVEL K (key_check.py).
No new training and no new cut grid: reads checkpoints + laser.npz (v7) and writes runs/<name>/recompute_k.npz
and notes/recompute_k.md.
Per checkpoint (same definitions as laser.py, only F_K changes):
  C = F_K F_K^T Wc, M = Wc - C (Wc = W_L centered over output tokens); ||C||_F, ||M||_F
  overlap(k*) = (1/2K)||F_K^T U_{k*}||^2 ;  Q3 at k*: cut keeps ||U U^T C||/||C||, removes 1 - ||U U^T M||/||M||;
  training (t -> reference checkpoint) keeps ||C_ref||/||C_t||, removes 1 - ||M_ref||/||M_t||
Q2: validation-chosen best k from the saved fine grid (fine/sel_k/*) at the pre-grok peak and at 0.9/0.95 t_gen,
vs predicted k* = 2K.
"""

import glob, json, os, re
import numpy as np
from versions import require_one_laser_version

require_one_laser_version()  # stop if runs mix laser.py versions
import torch

# v12: env overrides so a sweep gets its own notes (same pattern as key_check.py); defaults reproduce the original.
RUN_GLOBS = os.environ.get("RUN_GLOBS", "runs/zp113_f03_* runs/zp97_f03_*").split()
KEY_MD = os.environ.get("KEY_MD", "notes/key_check.md")
OUT_MD = os.environ.get("OUT_MD", "notes/recompute_k.md")
KEYS = {}  # filled from notes/key_check.md (neuron-level keys at the reference checkpoint)
for line in open(KEY_MD):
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


out = [
    "# Correction 14: K from the neuron level (src/recompute_k.py)",
    "",
    "| run | neuron K | k* = 2K | old k* | best k W_U / W_out / W_L at pre-grok peak | at 0.95 t_gen | overlap(k*) at ref | Q3 at 0.8 t_gen: cut keeps C / removes M | training keeps C / removes M | ||C||>||M|| lead (steps) |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for d in [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]:
    name = os.path.basename(d)
    if name not in KEYS:
        continue
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    L = np.load(f"{d}/laser.npz")
    M = np.load(f"{d}/metrics.npz")
    key = KEYS[name]
    K = len(key)
    ks = 2 * K
    FK = fourier_F(p, key)
    st = L["step"]
    ref = int(L["ref_step"])
    tg = float(M["step"][np.argmax(M["test_acc"] >= 0.95)])
    pre = st < tg
    if ref <= tg:  # reference checkpoint precedes the grok (wd0.3_s2): excluded, as in the rules
        out.append(f"| {name} | excluded: reference checkpoint {ref} precedes the grok ({tg:.0f}) | | | | | | | | |")
        continue
    res = {k: [] for k in ["C", "M", "ov", "cutC", "cutM"]}
    for s in st:
        sd = torch.load(f"{d}/ckpt_{s}.pt", map_location="cpu")
        WL = sd["unembed.weight"].numpy().astype(np.float64) @ sd["blocks.0.mlp_out.weight"].numpy().astype(np.float64)
        Wc = WL - WL.mean(0, keepdims=True)
        C = FK @ (FK.T @ Wc)
        Mm = Wc - C
        U = np.linalg.svd(Wc, full_matrices=False)[0][:, :ks]
        res["C"].append(np.linalg.norm(C))
        res["M"].append(np.linalg.norm(Mm))
        res["ov"].append(float(np.sum((FK.T @ U) ** 2) / ks))
        res["cutC"].append(np.linalg.norm(U @ (U.T @ C)) / max(np.linalg.norm(C), 1e-12))
        res["cutM"].append(1 - np.linalg.norm(U @ (U.T @ Mm)) / max(np.linalg.norm(Mm), 1e-12))
    res = {k: np.array(v) for k, v in res.items()}
    iref = int(np.where(st == ref)[0][0])
    res["trainC"] = res["C"][iref] / np.maximum(res["C"], 1e-12)
    res["trainM"] = 1 - res["M"][iref] / np.maximum(res["M"], 1e-12)
    i8 = int(np.argmin(abs(st - 0.8 * tg)))
    i95 = int(np.argmin(abs(st - 0.95 * tg)))
    base = L["base_acc/rp"]
    bk_peak, bk95 = [], []
    for c in ("w_u", "w_out", "w_l"):
        g = np.where(pre, L[f"fine/sel_acc/{c}"] - base, -9)
        bk_peak.append(int(L[f"fine/sel_k/{c}"][int(np.argmax(g))]))
        bk95.append(int(L[f"fine/sel_k/{c}"][i95]))
    cm = np.where(pre & (res["C"] > res["M"]))[0]
    lead = f"{tg - st[cm[0]]:.0f}" if len(cm) else "never"
    np.savez(f"{d}/recompute_k.npz", key=np.array(key), kstar=ks, step=st, **res)
    row = (
        f"| {name} | {K} | {ks} | {int(L['kstar'])} | {bk_peak} | {bk95} | {res['ov'][iref]:.2f} | "
        f"{res['cutC'][i8]:.2f} / {res['cutM'][i8]:.2f} | {res['trainC'][i8]:.2f} / {res['trainM'][i8]:.2f} | {lead} |"
    )
    out.append(row)
    print(row, flush=True)
open(OUT_MD, "w").write("\n".join(out) + "\n")
