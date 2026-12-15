"""Rule 19 summary (v15). Reads runs/ct15_* plus the reused rule-16 (ct_) and rule-18 (ct14_) restarts at 0.5 and 0.8.
    python src/v15_summary.py      # -> notes/v15_rule19.md
Definitions and pass marks: notes/pipeline.md rule 19 (fixed before any v15 run).
"""

import glob, os, re
import numpy as np

INF = float("inf")
BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
RESTARTS = ["restart", "restart_rep", "restart_p1", "restart_p2", "restart_p3"]


def grok(name):
    f = f"runs/{name}/metrics.npz"
    if not os.path.exists(f):
        return None
    M = np.load(f)
    a = M["test_acc_clean"]
    return float(M["step"][np.argmax(a >= 0.95)]) if (a >= 0.95).any() else INF


def get(base, f, c):
    for pre in ("ct15", "ct14", "ct"):
        g = grok(f"{pre}_{base}_f{f}_{c}")
        if g is not None:
            return g
    return None


def fmt(x):
    return "-" if x is None else ("never" if x == INF else f"{x:.0f}")


def compare(f, a, b):  # a sooner than b?  returns (any count, band count, n, median b - a)
    anyc = band = n = 0
    diffs = []
    for base in BASES:
        ga, gb = get(base, f, a), get(base, f, b)
        rs = [get(base, f, r) for r in RESTARTS]
        if ga is None or gb is None:
            continue
        n += 1
        nb = (max(rs) - min(rs)) if None not in rs and max(rs) < INF else INF
        if ga < gb:
            anyc += 1
        if ga < INF and (gb == INF or gb - ga > nb):
            band += 1
        if ga < INF and gb < INF:
            diffs.append(gb - ga)
    return anyc, band, n, (np.median(diffs) if diffs else np.nan)


out = [
    "# Rule 19 (v15): what about low rank speeds training, and does Fourier-projecting W_E bring the grok forward?",
    "",
    "Counts = base runs (of 6) where the first condition groks sooner. 'any' = any amount sooner (pass mark, Rhea);",
    "'band' = sooner by more than the noise band of 5 restarts at that start (secondary). Ties are not sooner.",
    "",
]
a, b, n, md = compare(0.5, "we_four", "we_four_rand0")
verdict = "PASS" if n == 6 and a >= 4 else ("FAIL" if n == 6 else "incomplete")
out += [
    "## PRIMARY: we_four sooner than we_four_rand0 at start 0.5",
    "",
    f"any {a}/{n}, band {b}/{n}, median steps saved {md:.0f}. Pass mark: at least 4 of 6 (any). -> **{verdict}**",
    "",
]
rows = [
    ("0.5", "we_four", "restart"),
    ("0.25", "we_four", "we_four_rand0"),
    ("0.25", "we_four", "restart"),
    ("0.8", "we_four", "we_four_rand0"),
    ("0.8", "we_four", "restart"),
    ("0.8", "wu_4K_rand0", "restart"),
    ("0.8", "wu_r32_rand0", "restart"),
    ("0.8", "wu_r64_rand0", "restart"),
    ("0.8", "wout_2K_rand0", "restart"),
    ("0.8", "win_2K_rand0", "restart"),
    ("0.8", "we_2K_rand0", "restart"),
    ("0.25", "wu_2K", "restart"),
    ("0.25", "wu_2K_rand0", "restart"),
    ("0.1", "wu_2K", "restart"),
    ("0.1", "wu_2K_rand0", "restart"),
]
out += [
    "## Secondary (no claim alone)",
    "",
    "| start | condition | vs | any | band | median steps saved |",
    "|---|---|---|---|---|---|",
]
res = {}
for f, c, v in rows:
    a, b, n, md = compare(float(f), c, v)
    res[(f, c, v)] = (a, n)
    out.append(f"| {f} | {c} | {v} | {a}/{n} | {b}/{n} | {md:.0f} |")
a1, n1 = res[("0.1", "wu_2K", "restart")]
a2, n2 = res[("0.25", "wu_2K", "restart")]
if n1 == 6 and n2 == 6:
    pred = "holds" if a1 <= 2 and a2 <= 2 else ("refuted" if a1 >= 4 or a2 >= 4 else "inconclusive")
else:
    pred = "incomplete"
out += [
    "",
    f"Check-in prediction (cuts before ~0.3 give little speedup): wu_2K sooner than restart {a1}/{n1} at 0.1, "
    f"{a2}/{n2} at 0.25 -> **{pred}** (holds: <= 2 of 6 at both; refuted: >= 4 of 6 at either).",
    "",
    "## Grok steps per base run",
    "",
    "| base | start | " + " | ".join(RESTARTS + ["condition grok steps"]) + " |",
    "|---|---|" + "---|" * (len(RESTARTS) + 1),
]
for f in ("0.1", "0.25", "0.5", "0.8"):
    for base in BASES:
        conds = sorted(
            {
                re.match(rf"ct15_{base}_f{f}_(\w+)$", os.path.basename(x)).group(1)
                for x in glob.glob(f"runs/ct15_{base}_f{f}_*")
            }
            - set(RESTARTS)
        )
        out.append(
            f"| {base} | {f} | "
            + " | ".join(fmt(get(base, float(f), r)) for r in RESTARTS)
            + " | "
            + ", ".join(f"{c} {fmt(get(base, float(f), c))}" for c in conds)
            + " |"
        )
open("notes/v15_rule19.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
