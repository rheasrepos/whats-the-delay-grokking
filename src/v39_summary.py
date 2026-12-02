"""Rules 39-41 summary (descriptive by Rhea's choice: no predictions). Reads runs/ct39_* (10-step evaluation) and ct20 we_four.
    python src/v39_summary.py -> notes/v39_rule39_41.md"""

import json, os
import numpy as np

INF = float("inf")
B = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
r = lambda a, b: "" if None in (a, b) or INF in (a, b) or b == 0 else f" ({a / b:.2f}x)"
out = [
    "# Rules 39-41 (descriptive; src/v39_summary.py). T = steps from the intervention to clean test >= 0.95, 10-step evaluation.",
    "",
    "## Rule 39: swap W_E between times in the same run",
    "",
    "| base | restart at 0.25 | 0.25 + W_E from 0.9 | restart at 0.9 | 0.9 + W_E from 0.25 |",
    "|---|---|---|---|---|",
]
for b in B:
    r25, s25, r90, s90 = (
        T(f"ct39_{b}_f{f}_{c}")
        for f, c in (("0.25", "restart"), ("0.25", "we_from_late"), ("0.9", "restart"), ("0.9", "we_from_early"))
    )
    out.append(f"| {b} | {fm(r25)} | {fm(s25)}{r(s25, r25)} | {fm(r90)} | {fm(s90)}{r(s90, r90)} |")
out += [
    "",
    "## Rule 40: remove W_E's top-K frequencies at 0.8",
    "",
    "| base | restart at 0.8 | frequencies removed at 0.8 |",
    "|---|---|---|",
]
for b in B:
    r80, o80 = T(f"ct39_{b}_f0.8_restart"), T(f"ct39_{b}_f0.8_we_fourout")
    out.append(f"| {b} | {fm(r80)} | {fm(o80)}{r(o80, r80)} |")
out += [
    "",
    "## Rule 41: after the Fourier cut at 0.5, train ONLY W_in and its bias",
    "",
    "| base | we_four (ct20) | W_in only |",
    "|---|---|---|",
]
for b in B:
    f4, wi = T(f"ct20_{b}_f0.5_we_four"), T(f"ct39_{b}_f0.5_we_four_winonly")
    out.append(f"| {b} | {fm(f4)} | {fm(wi)}{r(wi, f4)} |")
open("notes/v39_rule39_41.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
