"""Rule 23 summary (v19, basis-free W_E projections). Reads runs/ct19_* and the reused ct15/ct16/ct14/ct runs.
    python src/v19_summary.py      # -> notes/v19_rule23.md
Definitions and pass marks: notes/pipeline.md rule 23 (fixed before any v19 run).
"""

import os, re
import numpy as np

INF = float("inf")
BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
RESTARTS = ["restart", "restart_rep", "restart_p1", "restart_p2", "restart_p3"]
CONDS = ["we_learn", "we_learn_auto", "we_grad", "we_grad_auto"]


def grok(name):
    f = f"runs/{name}/metrics.npz"
    if not os.path.exists(f):
        return None
    M = np.load(f)
    a = M["test_acc_clean"]
    return float(M["step"][np.argmax(a >= 0.95)]) if (a >= 0.95).any() else INF


def get(base, c):
    for pre in ("ct19", "ct16", "ct15", "ct14", "ct"):
        g = grok(f"{pre}_{base}_f0.5_{c}")
        if g is not None:
            return g
    return None


def band(base):
    rs = [get(base, r) for r in RESTARTS]
    return (max(rs) - min(rs)) if None not in rs and max(rs) < INF else None


def info(base, c):
    p = f"logs/ct19_{base}_f0.5_{c}.log"
    if not os.path.exists(p):
        return {}
    t = open(p).read()
    d = {}
    m = re.search(r"(learn|grad) w_e: rank (\d+).*?: ([\d.]+) \(chance ~([\d.]+)\)", t)
    if m:
        d.update(rank=int(m.group(2)), ov=float(m.group(3)), chance=float(m.group(4)))
    m = re.search(r"iter 299 training loss ([\d.]+)", t)
    if m:
        d["lloss"] = float(m.group(1))
    m = re.search(r"step\s+\d+\s+train [\d.]+/([\d.]+)", t)
    if m:
        d["tracc"] = float(m.group(1))
    return d


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = [
    "# Rule 23 (v19): basis-free W_E projections (training data only) vs the Fourier projection",
    "",
    "Start 0.5, old 6 bases, evaluation every 100 steps. A: sooner than we_four_rand0 (any amount). B: within the",
    "restart noise band of we_four. Pass mark: >= 4 of 6, per condition (4 tries per primary).",
    "",
]
for c in CONDS:
    a = b = n = 0
    for base in BASES:
        g, gr, gf, nb = get(base, c), get(base, "we_four_rand0"), get(base, "we_four"), band(base)
        if None in (g, gr, gf, nb):
            continue
        n += 1
        if g < gr:
            a += 1
        if g < INF and gf < INF and abs(g - gf) <= nb:
            b += 1
    va = "PASS" if n == 6 and a >= 4 else ("FAIL" if n == 6 else "incomplete")
    vb = "PASS" if n == 6 and b >= 4 else ("FAIL" if n == 6 else "incomplete")
    out.append(f"- {c}: A (beats random) {a}/{n} -> **{va}**; B (matches Fourier) {b}/{n} -> **{vb}**")
out += [
    "",
    "| base | " + " | ".join(CONDS) + " | we_four | we_four_rand0 | we_svd | restart | noise band |",
    "|---|" + "---|" * (len(CONDS) + 5),
]
for base in BASES:
    out.append(
        f"| {base} | "
        + " | ".join(fm(get(base, c)) for c in CONDS)
        + " | "
        + " | ".join(fm(get(base, c)) for c in ("we_four", "we_four_rand0", "we_svd", "restart"))
        + f" | {fm(band(base))} |"
    )
out += [
    "",
    "## Reported (not pass/fail)",
    "",
    "| base | condition | rank | Fourier overlap (chance) | learned-projector training loss | train acc right after cut |",
    "|---|---|---|---|---|---|",
]
for base in BASES:
    for c in CONDS:
        d = info(base, c)
        if not d:
            continue
        out.append(
            f"| {base} | {c} | {d.get('rank', '-')} | {d.get('ov', float('nan')):.2f} ({d.get('chance', float('nan')):.2f}) | "
            f"{d.get('lloss', '-')} | {d.get('tracc', '-')} |"
        )
open("notes/v19_rule23.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
