"""Rules 36-37 summary (descriptive by Rhea's choice: no predictions). Reads runs/ct36_*; reference = ct20 we_four (10-step).
    python src/v36_summary.py -> notes/v36_rule36_37.md"""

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


def restart(b):
    for pre, c in (("ct", "restart"), ("ct14", "restart_rep")):
        t = T(f"{pre}_{b}_f0.5_{c}")
        if t is not None:
            return t


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
GROUPS = [
    ("Rule 36: strip the network after the Fourier cut", ["we_four_freezeE", "we_four_readout", "we_four_uniattn"]),
    (
        "Rule 37: strip the edit (partial projection alpha; fewer frequencies K)",
        ["we_fpart25", "we_fpart50", "we_fpart75", "we_four_K1", "we_four_K2"],
    ),
]
out = [
    "# Rules 36-37 (descriptive; src/v36_summary.py)",
    "",
    "T = steps from the cut (start 0.5) to clean test >= 0.95, 10-step evaluation. Reference: we_four = full Fourier cut (ct20, 10-step);",
    "restart from ct/ct14 (100-step evaluation). 'x we_four' = T / T(we_four).",
    "",
]
for title, conds in GROUPS:
    out += [
        f"## {title}",
        "",
        "| base | we_four | " + " | ".join(conds) + " | restart |",
        "|---|---|" + "---|" * len(conds) + "---|",
    ]
    for b in B:
        tf = T(f"ct20_{b}_f0.5_we_four")
        cells = []
        for c in conds:
            t = T(f"ct36_{b}_f0.5_{c}")
            cells.append(fm(t) + ("" if t in (None, INF) or not tf else f" ({t / tf:.1f}x)"))
        out.append(f"| {b} | {fm(tf)} | " + " | ".join(cells) + f" | {fm(restart(b))} |")
    out.append("")
open("notes/v36_rule36_37.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
