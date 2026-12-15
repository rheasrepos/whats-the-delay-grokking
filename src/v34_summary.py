"""Rules 34-35 summary.   python src/v34_summary.py -> notes/v34_rule34_35.md"""

import json, os
import numpy as np

INF = float("inf")


def T(name, rel=True):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"] if rel else 0
    return float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = ["# Rules 34-35 (src/v34_summary.py)", ""]
B = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
g = [T(f"ct34_{b}_f0.5_wu_lr0", rel=False) for b in B]
n = sum(x is not None for x in g)
ok = sum(x is not None and x < INF for x in g)
v = "PASS" if n == 6 and ok >= 4 else ("FAIL" if n == 6 else f"incomplete ({n}/6)")
out += [
    "## Rule 34: freeze W_U from start 0.5 (W_E frozen never grokked in 6/6, rule 29)",
    "",
    f"PRIMARY (Rhea's prediction: freezing W_U still groks): groks within the budget in {ok}/{n} -> **{v}**",
    "",
    "| base | W_U frozen: grok step | W_E frozen (rule 29) | restart |",
    "|---|---|---|---|",
]
for b, x in zip(B, g):

    def first(*names):
        for nm in names:
            t = T(nm, rel=False)
            if t is not None:
                return t

    out.append(
        f"| {b} | {fm(x)} | {fm(T(f'ct29_{b}_f0.5_we_lr0', rel=False))} | {fm(first(f'ct_{b}_f0.5_restart', f'ct14_{b}_f0.5_restart_rep'))} |"
    )
M_ = [f"zpmul113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zpmul113_f03_wd3_s{s}" for s in (0, 1, 2)]
rows = []
a = b_ = n = 0
for m in M_:
    tl, tr, ti = (T(f"ct35_{m}_f0.5_{c}") for c in ("we_logfour", "we_logrand0", "we_four"))
    if None in (tl, tr, ti):
        rows.append(f"| {m} | {fm(tl)} | {fm(tr)} | {fm(ti)} |")
        continue
    n += 1
    a += tl < tr
    b_ += tl < ti
    rows.append(f"| {m} | {fm(tl)} | {fm(tr)} | {fm(ti)} |")
va = "PASS" if n == 6 and a >= 4 else ("FAIL" if n == 6 else f"incomplete ({n}/6)")
vb = "PASS" if n == 6 and b_ >= 4 else ("FAIL" if n == 6 else f"incomplete ({n}/6)")
out += [
    "",
    "## Rule 35: multiplication with the right basis (start 0.5; T = steps from the cut to the clean grok, 10-step eval)",
    "",
    f"PRIMARY A: log-Fourier sooner than its random control in {a}/{n} -> **{va}**",
    f"PRIMARY B: log-Fourier sooner than index-Fourier in {b_}/{n} -> **{vb}**",
    "",
    "| base | T log-Fourier | T log-matched random | T index-Fourier |",
    "|---|---|---|---|",
] + rows
open("notes/v34_rule34_35.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
