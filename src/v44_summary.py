"""Rule 44 summary (v44: the rule-22 recipe, unchanged, at widths 256 and 512). Reads runs/ct44_*.
    python src/v44_summary.py      # -> notes/v44_rule44_width.md
T = clean grok step - cut step (evaluated every 10 steps). Ties are not sooner. A trigger that never fires gives no runs
for that base and counts as not sooner. Pass mark (notes/pipeline.md, rule 44): at EACH width, for both triggers
(tmem, four) and against both controls (rand0, restart), the recipe is sooner in >= 2 of 3 seeds; PASS if all 8 hold.
"""

import json, os
import numpy as np

INF = float("inf")
WIDTHS = {256: [f"zp113_f03_tf_d256_s{s}" for s in (6, 7, 8)], 512: [f"zp113_f03_tf_d512_s{s}" for s in (6, 7, 8)]}
PRE, OUT = "ct44", "notes/v44_rule44_width.md"


def run(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return t0, (float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF)


def base(b):
    f = f"runs/{b}/metrics.npz"
    if not os.path.exists(f):
        return None, None
    M = np.load(f)
    st = M["step"]
    tm = float(st[np.argmax(M["train_acc"] >= 0.99)]) if (M["train_acc"] >= 0.99).any() else None
    tg = float(st[np.argmax(M["test_acc_clean"] >= 0.95)]) if (M["test_acc_clean"] >= 0.95).any() else INF
    return tm, tg


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = ["# Rule 44 (v44): the rule-22 recipe, unchanged, at widths 256 and 512 (p = 113, wd 1, seeds 6-8)", ""]
allok, table = True, [
    "| width | base | t_mem | base grok (clean) | trigger | cut step | cut / base grok | T recipe | T rand0 | T restart | recipe / restart |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for w, bases in WIDTHS.items():
    for trig in ("tmem", "four"):
        for vs in ("rand0", "restart"):
            ok = 0
            for b in bases:
                r, v = run(f"{PRE}_{b}_{trig}_recipe"), run(f"{PRE}_{b}_{trig}_{vs}")
                if r is not None and v is not None and r[1] < v[1]:
                    ok += 1
            good = ok >= 2
            allok &= good
            out.append(f"- width {w}, trigger {trig}, recipe sooner than {vs}: {ok}/3 -> {'yes' if good else 'no'}")
        for b in bases:
            tm, tg = base(b)
            r = run(f"{PRE}_{b}_{trig}_recipe")
            if r is None:
                table.append(f"| {w} | {b} | {fm(tm)} | {fm(tg)} | {trig} | (did not fire / not run) | | | | | |")
                continue
            T = {c: (run(f"{PRE}_{b}_{trig}_{c}") or (0, None))[1] for c in ("recipe", "rand0", "restart")}
            ratio = (
                f"{T['recipe'] / T['restart']:.2f}"
                if T["recipe"] not in (None, INF) and T["restart"] not in (None, INF, 0)
                else "-"
            )
            fr = f"{r[0] / tg:.2f}" if tg not in (None, INF) else "-"
            table.append(
                f"| {w} | {b} | {fm(tm)} | {fm(tg)} | {trig} | {r[0]} | {fr} | {fm(T['recipe'])} | {fm(T['rand0'])} | {fm(T['restart'])} | {ratio} |"
            )
done = all(run(f"{PRE}_{b}_tmem_recipe") is not None for bs in WIDTHS.values() for b in bs)
out.insert(
    2,
    f"## Verdict: **{'PASS' if allok and done else ('FAIL' if done else 'incomplete')}** (all 8 width x trigger x control cells need >= 2/3)\n",
)
out += [
    "",
    "A cut placed after the base run's own grok (cut / base grok > 1) is shown as is: the recipe was not re-tuned for width.",
    "",
] + table
open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out))
