"""Rule 18 summary (v14): norm-matched controls for the W_U rank-2K cut in cut-then-train.

    python src/v14_summary.py        # writes notes/v14_norm_control.md

Reads runs/ct_<base>_f<start>_{restart,wu_2K} (rule 16, reused) and runs/ct14_<base>_f<start>_* (rule 18).
Every definition and pass mark is in notes/pipeline.md rule 18 and was fixed before any ct14 run existed.
"""

import glob, os, re
import numpy as np

OUT_MD = os.environ.get("OUT_MD", "notes/v14_norm_control.md")
INF = float("inf")


def grok(d):
    """(clean grok step or inf if never reached, clean accuracy at the first evaluation); None if the run is missing."""
    f = f"{d}/metrics.npz"
    if not os.path.exists(f):
        return None
    M = np.load(f)
    a = M["test_acc_clean"]
    return (float(M["step"][np.argmax(a >= 0.95)]) if (a >= 0.95).any() else INF, float(a[0]))


def fmt(x):
    return "-" if x is None else ("never" if x == INF else f"{x:.0f}")


cells = {}
for d in sorted(glob.glob("runs/ct14_zp*")):
    m = re.match(r"ct14_(\S+)_f([\d.]+)_(\w+)$", os.path.basename(d))
    if m and grok(d):
        cells.setdefault((m.group(2), m.group(1)), {})[m.group(3)] = grok(d)
for (f, base), r in cells.items():
    for c in ("restart", "wu_2K"):
        g = grok(f"runs/ct_{base}_f{f}_{c}")
        if g:
            r[c] = g
out = [
    "# Rule 18 (v14): norm-matched controls for the W_U rank-2K cut (src/v14_summary.py)",
    "",
    "Clean-pair grok step = first evaluation (every 100 steps) with clean accuracy >= 0.95. 'never' = not within the budget.",
    "Noise band = max minus min grok step over restart, restart_rep and restart_p1-3. 'A sooner than B' needs",
    "grok(B) - grok(A) > noise band; anything else is a tie and counts as not sooner. Primary cell: start 0.8.",
    "",
]
NEED = [
    "restart",
    "wu_2K",
    "wu_2K_scale",
    "wu_2K_rand0",
    "wu_2K_rand1",
    "wu_2K_rand2",
    "restart_rep",
    "restart_p1",
    "restart_p2",
    "restart_p3",
]
if not cells:
    out.append("No ct14 runs found yet.")
for f in sorted({k[0] for k in cells}, reverse=True):
    out += [
        f"## Start {f} t_gen" + (" (PRIMARY)" if f == "0.8" else " (secondary, no claim alone)"),
        "",
        "| base run | restart | rep | p1 / p2 / p3 | noise band | wu_2K | scale | rand 0 / 1 / 2 (median) | P1 cut < scale | P2 cut < rand | N1 scale < restart | rule 16 recount cut < restart |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    tally = {"P1": [], "P2": [], "N1": [], "R16": []}
    after = {}
    for (ff, base), r in sorted(cells.items()):
        if ff != f:
            continue
        miss = [c for c in NEED if c not in r]
        if miss:
            out.append(f"| {base} | incomplete: missing {', '.join(miss)} |||||||||||")
            continue
        g = {c: r[c][0] for c in NEED}
        rs = [g[c] for c in ("restart", "restart_rep", "restart_p1", "restart_p2", "restart_p3")]
        band = (max(rs) - min(rs)) if max(rs) < INF else INF
        rand = float(np.median([g[f"wu_2K_rand{j}"] for j in (0, 1, 2)]))

        def sooner(a, b):  # is a sooner than b by more than the noise band?
            if a == INF:
                return False
            if b == INF:
                return True
            return (b - a) > band

        v = {
            "P1": sooner(g["wu_2K"], g["wu_2K_scale"]),
            "P2": sooner(g["wu_2K"], rand),
            "N1": sooner(g["wu_2K_scale"], g["restart"]),
            "R16": sooner(g["wu_2K"], g["restart"]),
        }
        for k in v:
            tally[k].append(v[k])
        for c in NEED:
            after.setdefault(c, []).append(r[c][1])
        out.append(
            f"| {base} | {fmt(g['restart'])} | {fmt(g['restart_rep'])} | "
            + " / ".join(fmt(g[f"restart_p{j}"]) for j in (1, 2, 3))
            + f" | {fmt(band)} | {fmt(g['wu_2K'])} | {fmt(g['wu_2K_scale'])} | "
            + " / ".join(fmt(g[f"wu_2K_rand{j}"]) for j in (0, 1, 2))
            + f" ({fmt(rand)}) | "
            + " | ".join("yes" if v[k] else "no" for k in ("P1", "P2", "N1", "R16"))
            + " |"
        )
    n = len(tally["P1"])
    if n:
        c = {k: sum(tally[k]) for k in tally}
        out += [
            "",
            f"Counts over {n} complete base runs (pass mark: at least 5 of 6): P1 {c['P1']}/{n}, P2 {c['P2']}/{n}, "
            f"N1 {c['N1']}/{n}; rule 16 recount with the noise band (description only) {c['R16']}/{n}.",
        ]
        if n == 6:
            p1, p2, n1 = c["P1"] >= 5, c["P2"] >= 5, c["N1"] >= 5
            if p1 and p2:
                verdict = "P1 and P2 pass: the speedup is not explained by norm at this cell."
            elif p1:
                verdict = "P1 passes, P2 fails: beyond norm, but a random subspace of the same rank does as well. Say exactly that."
            elif n1:
                verdict = (
                    "P1 fails and N1 passes: the rule 16 speedup for this cut cannot be separated from a norm effect."
                )
            else:
                verdict = "P1 fails and N1 fails: inconclusive."
            out.append(
                "Reading fixed in rule 18: " + verdict + ("" if f == "0.8" else " (Secondary start: description only.)")
            )
        else:
            out.append("Fewer than 6 complete base runs: no verdict.")
        out += [
            "",
            "Median clean accuracy at the first evaluation (right after the operation): "
            + ", ".join(
                f"{c_} {np.median(after[c_]):.3f}"
                for c_ in ("restart", "wu_2K", "wu_2K_scale", "wu_2K_rand0", "restart_p1")
            )
            + ".",
        ]
    out.append("")
kept = []
for lg in sorted(glob.glob("logs/ct14_*_wu_2K_scale.log")):
    m = re.search(r"keeps ([\d.]+) of squared norm", open(lg).read())
    if m:
        kept.append(float(m.group(1)))
if kept:
    out.append(
        f"Share of W_U squared norm the rank-2K truncation keeps (from the scale runs' logs): median {np.median(kept):.3f}, range {min(kept):.3f} to {max(kept):.3f}."
    )
os.makedirs(os.path.dirname(OUT_MD) or ".", exist_ok=True)
open(OUT_MD, "w").write("\n".join(out) + "\n")
print("\n".join(out))
