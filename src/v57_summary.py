"""Rule 57E summary (Dec 4; numpy only): does holding the circuit's part of W_E fixed stop or slow grokking?

    python src/v57_summary.py      # -> notes/v57_rule57E.md

T = steps from the start (0.25 of the base's clean grok) to the first evaluation with clean accuracy >= 0.95; sustained
T = the same, but accuracy must then stay >= 0.95 at every later evaluation (rule 55b). 'never' = not within the budget.
Comparison: ct32_<base>_f0.25_restart (same start, nothing held). Descriptive table; the reading is Rhea's.
"""
import glob, json, os
import numpy as np

BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
CONDS = [("ct32_{b}_f0.25_restart", "nothing held (ct32 restart)"), ("ct57_{b}_f0.25_hold_key", "key subspace held"),
         ("ct57_{b}_f0.25_hold_rand", "random subspace held")]


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a, s = M["test_acc_clean"], M["step"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    hit = np.where(a >= 0.95)[0]
    first = float(s[hit[0]] - t0) if len(hit) else np.inf
    below = np.where(a < 0.95)[0]
    sus = np.inf if not len(hit) else (float(s[hit[0]] - t0) if not len(below) or below[-1] < hit[0]
                                       else (float(s[below[-1] + 1] - t0) if below[-1] + 1 < len(s) else np.inf))
    return first, sus, float(a[-1]), int(s[-1] - t0)


f = lambda v: "never" if v == np.inf else f"{v:.0f}"
rows = []
for b in BASES:
    cells = []
    for pat, _ in CONDS:
        r = T(pat.format(b=b))
        cells.append("missing" if r is None else f"{f(r[0])} / {f(r[1])} (final clean acc {r[2]:.3f}, {r[3]} steps run)")
    rows.append(f"| {b} | " + " | ".join(cells) + " |")
out = ["# Rule 57E: hold W_E's circuit subspace fixed from 0.25 of the grok (src/v57_summary.py)", "",
       "Cells: T / sustained T (steps from the start to clean accuracy >= 0.95; sustained = stays >= 0.95 afterwards).",
       "Key subspace = cos/sin of the frequencies the base run ends with (definition B at its last checkpoint; hindsight).", "",
       "| base | " + " | ".join(c for _, c in CONDS) + " |", "|---|" + "---|" * len(CONDS)] + rows
open("notes/v57_rule57E.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
