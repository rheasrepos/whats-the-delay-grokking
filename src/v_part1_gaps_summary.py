"""Rules 3, 7, 10 and 12 (Nov 10-11; DESCRIPTIVE read-out of saved results; Dec 3). numpy only, nothing recomputed.
    python src/v_part1_gaps_summary.py      # -> notes/v_part1_gaps.md

Until Dec 3 these four rules had results only in runs/<r>/laser.npz, runs/<r>/spectra.npz and the laser_v7 logs, with
no summary file. This script reads the saved arrays as written by src/laser.py (v7) and src/spectra.py and prints them
with each rule's own definition (notes/pipeline.md, Nov 10-11). No new metric, no pass mark beyond the rules' own.
Runs: the 12 base runs (zp113_f03_{tf,wd0.3,wd3}_s0-2, zp97_f03_tf_s0-2).

Rules 3 and 7 (effective-rank onset; spectra.npz): lead = 1 - onset / t_gen, with t_gen as stored by spectra.py.
  rule 3 ("uses t_gen"): first checkpoint at or after 0.25 t_gen with effective rank <= 0.9 x the median over
          0.25-0.5 t_gen;  rule 7 (online, no hindsight): first checkpoint after t_mem (train acc >= 0.99) with
          effective rank <= 0.9 x its value at t_mem. 'never' = no such checkpoint.
Rule 10 (attention cuts W_Q, W_K, W_V, W_O) under rules 1-2: at each checkpoint the rank (or no cut) is chosen on the
  validation half, accuracy is read on the report half (laser.npz q1v/sel_acc/<m>); unlock = first checkpoint before
  t_gen where that beats the uncut report-half accuracy (base_acc/rp) by >= 5 points. t_gen as laser.py defines it
  (first evaluation with all-pairs test accuracy >= 0.95). Also the best pre-grok gain in points.
  The output-side cuts W_out, W_U, W_L, W_in, W_E and the controls are listed with the same read-out for comparison.
Rule 12 (greedy composed cuts, LASER's procedure): accepted (matrix, rank) steps and report-half accuracy after each.
Rule 4: a run whose reference checkpoint precedes t_gen is flagged.
"""
import os
import numpy as np

RUNS = [f"zp113_f03_{w}_s{s}" for w in ("tf", "wd0.3", "wd3") for s in (0, 1, 2)] + [f"zp97_f03_tf_s{s}" for s in (0, 1, 2)]
ATTN = ["attn_q", "attn_k", "attn_v", "attn_o"]
OTHER = ["w_out", "w_u", "w_l", "w_in", "w_e", "rand", "bottom"]
SPEC = ["w_e", "attn_q", "attn_k", "attn_v", "attn_o", "w_in", "w_out", "w_u", "w_l"]
FRACS = ["0.5", "0.8", "0.9", "0.95", "ref"]


def t_gen_laser(d):
    M = np.load(f"{d}/metrics.npz")
    ok = M["test_acc"] >= 0.95
    return float(M["step"][np.argmax(ok)]) if ok.any() else np.nan


def unlock(L, m, tg):
    st, gain = L["step"], L[f"q1v/sel_acc/{m}"] - L["base_acc/rp"]
    pre = st < tg
    hit = np.where(pre & (gain >= 0.05))[0]
    best = int(np.argmax(np.where(pre, gain, -np.inf)))
    lead = f"{1 - st[hit[0]] / tg:.2f}" if len(hit) else "never"
    return lead, f"{100 * gain[best]:+.1f} @{st[best] / tg:.2f} k={int(L[f'q1v/sel_k/{m}'][best])}"


out = ["# Rules 3, 7, 10, 12: read-out of saved Part 1 results (DESCRIPTIVE; src/v_part1_gaps_summary.py)", "",
       "Definitions in the script header. Numbers are read from runs/<r>/laser.npz (laser.py v7) and runs/<r>/spectra.npz.", ""]
rows3, rows10, rows12, flags = [], [], [], []
for r in RUNS:
    d = f"runs/{r}"
    if not (os.path.exists(f"{d}/laser.npz") and os.path.exists(f"{d}/spectra.npz")):
        flags.append(f"{r}: laser.npz or spectra.npz missing")
        continue
    L, S = np.load(f"{d}/laser.npz", allow_pickle=True), np.load(f"{d}/spectra.npz", allow_pickle=True)
    tg = t_gen_laser(d)
    if float(L["ref_step"]) < tg:
        flags.append(f"{r}: reference checkpoint {int(L['ref_step'])} precedes t_gen {tg:.0f} (rule 4)")
    tgs = float(S["t_gen"])
    f = lambda v: "never" if not np.isfinite(v) else f"{1 - v / tgs:.2f}"
    rows3.append(f"| {r} | " + " | ".join(f"{f(float(S[f'onset/{m}']))} / {f(float(S[f'onset_online/{m}']))}" for m in SPEC) + " |")
    cells = [unlock(L, m, tg) for m in ATTN + OTHER]
    rows10.append(f"| {r} | {tg:.0f} | " + " | ".join(f"{u} ({b})" for u, b in cells) + " |")
    for fr in FRACS:
        if f"greedy/{fr}/mats" not in L:
            continue
        steps = " -> ".join(f"{m}:{int(k)} ({100 * a:.1f})" for m, k, a in zip(L[f"greedy/{fr}/mats"], L[f"greedy/{fr}/ks"], L[f"greedy/{fr}/rp"]))
        rows12.append(f"| {r} | {fr} | {int(L[f'greedy/{fr}/step'])} | {steps} |")
out += ["## Rules 3 and 7: effective-rank onset lead (fraction of t_gen before the grok); 'uses t_gen' / online", "",
        "| run | " + " | ".join(SPEC) + " |", "|---|" + "---|" * len(SPEC)] + rows3
out += ["", "## Rule 10 (attention cuts) with rules 1-2: unlock lead (fraction of t_gen) and best pre-grok gain (points @ step/t_gen, rank)", "",
        "| run | t_gen (all pairs) | " + " | ".join(ATTN + OTHER) + " |", "|---|---|" + "---|" * len(ATTN + OTHER)] + rows10
n_un = {m: sum(row.split(" | ")[2 + i].startswith("never") is False for row in rows10) for i, m in enumerate(ATTN + OTHER)}
out += ["", "Runs with an unlock (of " + str(len(rows10)) + "): " + ", ".join(f"{m} {v}" for m, v in n_un.items())]
out += ["", "## Rule 12: greedy composed cuts, accepted steps as matrix:rank (report-half clean accuracy, %); 'none:0' = uncut", "",
        "| run | checkpoint (frac of t_gen) | step | accepted steps |", "|---|---|---|---|"] + rows12
out += ["", "## Flags", ""] + [f"- {x}" for x in flags or ["none"]]
os.makedirs("notes", exist_ok=True)
open("notes/v_part1_gaps.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[-(len(flags or [1]) + 6):]))
