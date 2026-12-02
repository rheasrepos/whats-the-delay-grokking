"""Rule 24 summary (v20, re-init control). Reads runs/ct20_*.    python src/v20_summary.py  -> notes/v20_rule24.md"""

import json, os
import numpy as np

INF = float("inf")
BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF


def scratch(b):
    L = np.load(f"runs/{b}/laser.npz")
    a = L["base_acc/tc"]
    return float(L["step"][np.argmax(a >= 0.95)])  # old base runs: clean acc lives in laser.npz


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
ok = n = 0
rows = []
for b in BASES:
    tf, tr, to = (T(f"ct20_{b}_f0.5_{c}") for c in ("we_four", "we_four_reinit", "reinit_only"))
    if None in (tf, tr):
        continue
    n += 1
    passed = tr > 2 * tf
    ok += passed
    ratio = "inf" if tr == INF else f"{tr / tf:.1f}"
    rows.append(f"| {b} | {fm(tf)} | {fm(tr)} | {ratio} | {fm(to)} | {scratch(b):.0f} | {'yes' if passed else 'no'} |")
v = "PASS" if n == 6 and ok >= 4 else ("FAIL" if n == 6 else "incomplete")
out = [
    "# Rule 24 (v20): re-initialise everything except the Fourier-projected W_E",
    "",
    "T = steps from the cut to the clean grok (10-step evaluation). PRIMARY: T(we_four_reinit) > 2 x T(we_four).",
    "",
    f"Pass in {ok}/{n} (mark >= 4 of 6) -> **{v}**. PASS = the rest of the network held a circuit W_E was holding back;",
    "FAIL = a clean embedding alone makes the task fast to learn.",
    "",
    "| base | T we_four | T we_four_reinit | ratio | T reinit_only (W_E uncut) | from-scratch grok step | > 2x? |",
    "|---|---|---|---|---|---|---|",
] + rows
open("notes/v20_rule24.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
