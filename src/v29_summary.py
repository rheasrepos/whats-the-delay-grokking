"""Rules 29-30 summary. Reads runs/ct29_* and the reused ct/ct14/ct15 runs.  python src/v29_summary.py -> notes/v29_rule29_30.md"""

import os
import numpy as np

INF = float("inf")
BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
RESTARTS = ["restart", "restart_rep", "restart_p1", "restart_p2", "restart_p3"]


def grok(b, c):
    for pre in ("ct29", "ct15", "ct14", "ct"):
        f = f"runs/{pre}_{b}_f0.5_{c}/metrics.npz"
        if os.path.exists(f):
            M = np.load(f)
            a = M["test_acc_clean"]
            return float(M["step"][np.argmax(a >= 0.95)]) if (a >= 0.95).any() else INF
    return None


def band(b):
    rs = [grok(b, r) for r in RESTARTS]
    return (max(rs) - min(rs)) if None not in rs and max(rs) < INF else None


def count(a, vs, sooner=True):
    ok = bd = n = 0
    diffs = []
    for b in BASES:
        ga, gb, nb = grok(b, a), grok(b, vs), band(b)
        if None in (ga, gb):
            continue
        n += 1
        hit = (ga < gb) if sooner else (ga > gb)
        ok += hit
        if nb is not None and hit and (INF in (ga, gb) or abs(gb - ga) > nb):
            bd += 1
        if ga < INF and gb < INF:
            diffs.append(gb - ga)
    return ok, bd, n, (np.median(diffs) if diffs else np.nan)


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = ["# Rules 29-30: is W_E slow or blocked? and the W_E shrink control (start 0.5, old 6 bases, eval every 100)", ""]
tests = [
    ("Rule 29 A", "we_lr10", "restart", True, "W_E lr x10 sooner than restart"),
    ("Rule 29 B", "we_lr0", "restart", False, "W_E frozen LATER than restart (never counts as later)"),
    ("Rule 30", "we_four", "we_scale", True, "Fourier cut sooner than norm-matched shrink of W_E"),
    (
        "Rule 20 addendum",
        "we_svd_nm",
        "we_four_rand0",
        True,
        "norm-matched SVD cut of W_E sooner than the random projection (removes rule 20's norm confound)",
    ),
]
for tag, a, vs, sooner, desc in tests:
    ok, bd, n, md = count(a, vs, sooner)
    v = "PASS" if n == 6 and ok >= 4 else ("FAIL" if n == 6 else "incomplete")
    out.append(f"- {tag} PRIMARY, {desc}: {ok}/{n} (beyond band {bd}/{n}; median steps {md:+.0f}) -> **{v}**")
out += ["", "Reported (no claim alone):"]
for a, vs, sooner, desc in (
    ("we_lr3", "restart", True, "W_E lr x3 sooner than restart"),
    ("wu_lr10", "restart", True, "W_U lr x10 sooner than restart (specificity control)"),
    ("we_lr10", "wu_lr10", True, "W_E x10 sooner than W_U x10"),
    ("we_scale", "restart", True, "shrink alone sooner than restart"),
    ("we_lr10", "we_four", True, "W_E lr x10 sooner than the Fourier cut"),
):
    ok, bd, n, md = count(a, vs, sooner)
    out.append(f"- {desc}: {ok}/{n} (band {bd}/{n}; median {md:+.0f})")
conds = ["we_lr10", "we_lr3", "we_lr0", "wu_lr10", "we_scale", "we_svd_nm", "we_four", "we_four_rand0", "restart"]
out += ["", "| base | " + " | ".join(conds) + " | noise band |", "|---|" + "---|" * (len(conds) + 1)]
for b in BASES:
    out.append(f"| {b} | " + " | ".join(fm(grok(b, c)) for c in conds) + f" | {fm(band(b))} |")
open("notes/v29_rule29_30.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
