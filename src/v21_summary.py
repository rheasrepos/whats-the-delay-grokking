"""Rule 25 summary (v21, repeated cuts). Reads runs/ct21_* and the one-shot runs.   python src/v21_summary.py -> notes/v21_rule25.md"""

import os, re
import numpy as np

INF = float("inf")
BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
RESTARTS = ["restart", "restart_rep", "restart_p1", "restart_p2", "restart_p3"]
PAIRS = [("wu_2K_rep500", "wu_2K"), ("we_four_rep50", "we_four")]


def load(name):
    for pre in ("ct21", "ct15", "ct14", "ct"):
        f = f"runs/{pre}_{name}/metrics.npz"
        if os.path.exists(f):
            return np.load(f)
    return None


def grok(name):
    M = load(name)
    if M is None:
        return None
    a = M["test_acc_clean"]
    return float(M["step"][np.argmax(a >= 0.95)]) if (a >= 0.95).any() else INF


def lost(name):
    M = load(name)
    a = M["test_acc_clean"]
    if not (a >= 0.95).any():
        return "-"
    i = int(np.argmax(a >= 0.95))
    return "yes" if (a[i:] < 0.95).any() else "no"


def band(b):
    rs = [grok(f"{b}_f0.5_{r}") for r in RESTARTS]
    return (max(rs) - min(rs)) if None not in rs and max(rs) < INF else None


def freq_sets(b):
    p = f"logs/ct21_{b}_f0.5_we_four_rep50.log"
    if not os.path.exists(p):
        return "-"
    fs = re.findall(r"fourier w_e: frequencies \[([^\]]*)\]", open(p).read())
    sets = [tuple(sorted(int(x) for x in f.split(","))) for f in fs]
    return f"{len(sets)} re-projections, {len(set(sets))} distinct sets" if sets else "-"


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = [
    "# Rule 25 (v21): repeated cuts vs the one-shot cut",
    "",
    "Start 0.5, old 6 bases, evaluation every 100 steps. PRIMARY: repeated groks sooner than its one-shot (any amount)",
    "in >= 4 of 6 (Rhea's prediction: yes). 'band' = sooner by more than the restart noise band.",
    "",
]
for rep, one in PAIRS:
    ok = bd = n = 0
    for b in BASES:
        gr, go, nb = grok(f"{b}_f0.5_{rep}"), grok(f"{b}_f0.5_{one}"), band(b)
        if None in (gr, go):
            continue
        n += 1
        if gr < go:
            ok += 1
        if nb is not None and gr < INF and (go == INF or go - gr > nb):
            bd += 1
    v = "PASS" if n == 6 and ok >= 4 else ("FAIL" if n == 6 else "incomplete")
    out.append(f"- {rep} vs {one}: sooner {ok}/{n}, band {bd}/{n} -> **{v}**")
out += [
    "",
    "| base | wu_2K_rep500 | wu_2K (one-shot) | we_four_rep50 | we_four (one-shot) | restart | noise band | rep500 lost grok? | rep50 lost grok? | rep50 frequency sets |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for b in BASES:
    names = [f"{b}_f0.5_{c}" for c in ("wu_2K_rep500", "wu_2K", "we_four_rep50", "we_four", "restart")]
    l1 = lost(names[0]) if load(names[0]) is not None else "-"
    l2 = lost(names[2]) if load(names[2]) is not None else "-"
    out.append(
        f"| {b} | " + " | ".join(fm(grok(n)) for n in names) + f" | {fm(band(b))} | {l1} | {l2} | {freq_sets(b)} |"
    )
open("notes/v21_rule25.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
