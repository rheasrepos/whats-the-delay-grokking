"""Rule 22 summary (v18, no-hindsight recipe on new seeds 3-5). Reads runs/ct18_*.
    python src/v18_summary.py      # -> notes/v18_rule22.md
T = clean grok step - cut step (evaluated every 10 steps). Ties are not sooner. Pass marks: notes/pipeline.md rule 22.
"""

import json, os
import numpy as np

INF = float("inf")
NEW = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
if os.environ.get("RECIPE_NEW"):
    NEW = [x.split(":")[0] for x in os.environ["RECIPE_NEW"].split()]
RPREFIX = os.environ.get("RECIPE_PREFIX", "ct18")
OUT = os.environ.get("RECIPE_OUT", "notes/v18_rule22.md")
TITLE = os.environ.get("RECIPE_TITLE", "seeds 3-5")
# pass marks fixed in notes/pipeline.md: >= 4 of 6 (rule 22, seeds 3-5); >= 2 of 3 (p = 97, Nov 22). Dec 4: the p = 97
# file used to print the 6-run wording ("incomplete (3/6)"); the mark now follows the number of bases.
NEED = {6: 4, 3: 2}[len(NEW)]


def run(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return t0, (float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF)


def base_grok(b):
    f = f"runs/{b}/metrics.npz"
    if not os.path.exists(f):
        return None
    M = np.load(f)
    if "test_acc_clean" not in M.files:  # old base runs: clean accuracy lives in laser.npz
        L = np.load(f"runs/{b}/laser.npz")
        a = L["base_acc/tc"]
        return float(L["step"][np.argmax(a >= 0.95)]) if (a >= 0.95).any() else INF
    a = M["test_acc_clean"]
    return float(M["step"][np.argmax(a >= 0.95)]) if (a >= 0.95).any() else INF


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = [
    f"# Rule 22 (v18): no-hindsight recipe (W_E Fourier projection, K and timing read off during training), {TITLE}",
    "",
]
table = [
    "| base | trigger | cut step | cut as fraction of base grok (hindsight, report only) | T recipe | T rand0 | T restart |",
    "|---|---|---|---|---|---|---|",
]
for trig in ("tmem", "four") + (("mid",) if os.environ.get("RECIPE_MID") else ()):
    for vs in ("restart", "rand0"):
        ok = n = 0
        saved = []
        for b in NEW:
            r, v = run(f"{RPREFIX}_{b}_{trig}_recipe"), run(f"{RPREFIX}_{b}_{trig}_{vs}")
            if r is None or v is None:
                continue
            n += 1
            if r[1] < v[1]:
                ok += 1
            if r[1] < INF and v[1] < INF:
                saved.append(v[1] - r[1])
        N = len(NEW)
        verdict = "PASS" if n == N and ok >= NEED else ("FAIL" if n == N else f"incomplete ({n}/{N})")
        out.append(
            f"- {'PRIMARY' if trig != 'mid' else 'REPORTED (midpoint)'} trigger {trig}, recipe sooner than {vs}: {ok}/{n}, median steps saved "
            f"{np.median(saved) if saved else float('nan'):.0f} -> **{verdict}** (pass: >= {NEED} of {N})"
        )
    for b in NEW:
        r = run(f"{RPREFIX}_{b}_{trig}_recipe")
        g = base_grok(b)
        if r is None:
            table.append(f"| {b} | {trig} | - | - | - | - | - |")
            continue
        fr = "-" if g in (None, INF) else f"{r[0] / g:.2f}"
        table.append(
            f"| {b} | {trig} | {r[0]} | {fr} | "
            + " | ".join(fm((run(f"{RPREFIX}_{b}_{trig}_{c}") or (0, None))[1]) for c in ("recipe", "rand0", "restart"))
            + " |"
        )
out += [
    "",
    "A base run with no 'four' trigger (tau never reached) has no row for that trigger and counts as not passing.",
    "",
] + table
open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out))
