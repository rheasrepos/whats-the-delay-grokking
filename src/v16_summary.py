"""Rule 20 summary (v16, LASER on W_E). Reads runs/ct16_* and the reused ct15_/ct14_/ct_ runs (training is deterministic).
    python src/v16_summary.py      # -> notes/v16_rule20.md
Definitions and pass marks: notes/pipeline.md rule 20 (fixed before any v16 run).
"""

import os, re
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
    for pre in ("ct16", "ct15", "ct14", "ct"):
        g = grok(f"{pre}_{base}_f{f}_{c}")
        if g is not None:
            return g
    return None


def band(base, f):
    rs = [get(base, f, r) for r in RESTARTS]
    return (max(rs) - min(rs)) if None not in rs and max(rs) < INF else None


def compare(f, a, b, tie_ok):
    """a vs b over the 6 bases. pass = a sooner (tie_ok: or tied). band = a sooner by more than the noise band."""
    ok = bd = n = 0
    diffs = []
    nb_known = 0
    for base in BASES:
        ga, gb = get(base, f, a), get(base, f, b)
        if ga is None or gb is None:
            continue
        n += 1
        nb = band(base, f)
        if ga < gb or (tie_ok and ga == gb):
            ok += 1
        if nb is not None:
            nb_known += 1
            if ga < INF and (gb == INF or gb - ga > nb):
                bd += 1
        if ga < INF and gb < INF:
            diffs.append(gb - ga)
    return ok, bd, nb_known, n, (np.median(diffs) if diffs else np.nan)


def overlap(base, f, c):
    p = f"logs/ct16_{base}_f{f}_{c}.log"
    if not os.path.exists(p):
        return None
    m = re.search(r"overlap of top-\d+ SVD directions .*?: ([\d.]+) \(chance ~([\d.]+)\)", open(p).read())
    return (float(m.group(1)), float(m.group(2))) if m else None


fmt = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = [
    "# Rule 20 (v16): LASER (SVD) cut of W_E's token rows vs the Fourier projection and the random projection",
    "",
    "Counts = base runs (of 6). 'band' = sooner by more than the noise band of 5 restarts at that start (secondary; only",
    "where all 5 restarts exist). Median = steps saved by the first condition (positive = sooner).",
    "",
]
verdict = {}
for prim, vs, tie in (("A", "we_four_rand0", False), ("B", "we_four", True)):
    out += [f"## PRIMARY {prim}: we_svd {'at or before' if tie else 'sooner than'} {vs} at start 0.5 (either rank)", ""]
    best = []
    for c in ("we_svd", "we_svd4K"):
        ok, bd, nk, n, md = compare(0.5, c, vs, tie)
        best.append((ok, n))
        out.append(f"- {c}: {ok}/{n}; band {bd}/{nk}; median steps saved {md:.0f}")
    done = all(n == 6 for _, n in best)
    passed = any(ok >= 4 for ok, n in best if n == 6)
    verdict[prim] = "PASS" if passed else ("FAIL" if done else "incomplete")
    out += ["", f"Pass mark: at least 4 of 6 with either rank (two tries). -> **{verdict[prim]}**", ""]
out += [
    "## All starts (secondary)",
    "",
    "| start | condition | vs | sooner (B: or tied) | band | median saved |",
    "|---|---|---|---|---|---|",
]
for f in (0.25, 0.5, 0.8):
    for c in ("we_svd", "we_svd4K"):
        for vs, tie in (("we_four_rand0", False), ("we_four", True), ("restart", False)):
            ok, bd, nk, n, md = compare(f, c, vs, tie)
            out.append(f"| {f} | {c} | {vs} | {ok}/{n} | {bd}/{nk} | {md:.0f} |")
out += [
    "",
    "## Grok steps",
    "",
    "| base | start | we_svd | we_svd4K | we_four | we_four_rand0 | restart | SVD-Fourier overlap (chance) |",
    "|---|---|---|---|---|---|---|---|",
]
for f in (0.25, 0.5, 0.8):
    for b in BASES:
        o = overlap(b, f, "we_svd")
        out.append(
            f"| {b} | {f} | "
            + " | ".join(fmt(get(b, f, c)) for c in ("we_svd", "we_svd4K", "we_four", "we_four_rand0", "restart"))
            + f" | {'-' if o is None else f'{o[0]:.2f} ({o[1]:.2f})'} |"
        )
out += [
    "",
    "Overlap is EXPLORATORY (printed at the cut by train.py): share of the top-(2K+1) SVD directions inside the",
    "constant + top-K Fourier subspace of W_E at that checkpoint.",
]
open("notes/v16_rule20.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
