"""Rule 53 summary (DESCRIPTIVE): cuts rescaled back to the original Frobenius norm (Omnigrok check).
    python src/v53_summary.py -> notes/v53_rule53_rescale.md
T = clean grok step - start step (10-step evaluation). At 0.5 the unrescaled cut and restart are the ct23 factorial runs
(fx_0100 W_U 2K, fx_1000 W_E Fourier, fx_0000 restart); at 0.8 they are ct53 wu_2K and restart. 'never' = not within budget.
"""

import json, os
import numpy as np

BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    i = np.where(M["test_acc_clean"] >= 0.95)[0]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return float(M["step"][i[0]] - t0) if len(i) else np.inf


fm = lambda v: "missing" if v is None else ("never" if not np.isfinite(v) else f"{v:.0f}")
rt = lambda a, b: f"{a / b:.2f}" if (a is not None and b and np.isfinite(a) and np.isfinite(b)) else "-"
CELLS = [
    ("W_U rank 2K", 0.5, "ct23_{b}_f0.5_fx_0100", "ct53_{b}_f0.5_wu_2K_onorm", "ct23_{b}_f0.5_fx_0000"),
    ("W_U rank 2K", 0.8, "ct53_{b}_f0.8_wu_2K", "ct53_{b}_f0.8_wu_2K_onorm", "ct53_{b}_f0.8_restart"),
    ("W_E Fourier", 0.5, "ct23_{b}_f0.5_fx_1000", "ct53_{b}_f0.5_we_four_onorm", "ct23_{b}_f0.5_fx_0000"),
]
out = [
    "# Rule 53: cuts rescaled back to the original norm (DESCRIPTIVE; src/v53_summary.py)",
    "",
    "| cut | start | base | T cut | T cut rescaled to original norm | T restart | cut / restart | rescaled / restart |",
    "|---|---|---|---|---|---|---|---|",
]
for lab, f, a, r, z in CELLS:
    for b in BASES:
        ta, tr, tz = T(a.format(b=b)), T(r.format(b=b)), T(z.format(b=b))
        out.append(f"| {lab} | {f} | {b} | {fm(ta)} | {fm(tr)} | {fm(tz)} | {rt(ta, tz)} | {rt(tr, tz)} |")
open("notes/v53_rule53_rescale.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
