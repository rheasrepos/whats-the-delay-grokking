"""Rule 32 summary. Reads runs/ct32_*.    python src/v32_summary.py -> notes/v32_rule32.md"""

import json, os
import numpy as np

INF = float("inf")
BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
STARTS = (0.25, 0.5, 0.8)
WIN = 600


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
rows = []
ok = sh = n = 0
for b in BASES:
    tf = [T(f"ct32_{b}_f{f}_we_four") for f in STARTS]
    tr = [T(f"ct32_{b}_f{f}_restart") for f in STARTS]
    if None in tf + tr:
        rows.append(f"| {b} | " + " | ".join(fm(x) for x in tf + tr) + " | - | - |")
        continue
    n += 1
    within = all(x < WIN for x in tf)
    shrink = tr[0] > tr[1] > tr[2]
    ok += within
    sh += shrink
    rows.append(
        f"| {b} | "
        + " | ".join(fm(x) for x in tf + tr)
        + f" | {'yes' if within else 'no'} | {'yes' if shrink else 'no'} |"
    )
v = "PASS" if n == 6 and ok >= 4 else ("FAIL" if n == 6 else f"incomplete ({n}/6)")
out = [
    "# Rule 32: is the time from the W_E Fourier cut to the grok constant across cut times? (fresh seeds 3-5)",
    "",
    f"PRIMARY: T(we_four) < {WIN} steps at all three starts (0.25, 0.5, 0.8 of the grok) in >= 4 of 6 -> {ok}/{n} -> **{v}**",
    f"Secondary: restart T shrinks strictly from 0.25 to 0.5 to 0.8 in {sh}/{n}.",
    "",
    "| base | we_four 0.25 | we_four 0.5 | we_four 0.8 | restart 0.25 | restart 0.5 | restart 0.8 | all < 600? | restart shrinks? |",
    "|---|---|---|---|---|---|---|---|---|",
] + rows
open("notes/v32_rule32.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
