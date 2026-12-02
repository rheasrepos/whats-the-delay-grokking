"""Rule 49 summary (DESCRIPTIVE): composite moduli n = 111 (3 x 37) and 115 (5 x 23), wd 1, seeds 0-2; rule 22's recipe
unchanged (p = 113 calibration).   python src/v49_summary.py -> notes/v49_rule49_composite.md   (torch for the last checkpoint)
Per base: t_mem, clean grok step, K (s* share rule on W_E at the last checkpoint), W_E's top-K frequencies there and which
share a factor with n (gcd(k, n) > 1). Recipe: T = clean grok step - cut step for recipe / rand0 / restart per trigger.
rand0 = rtok seed 0 (the fixed-seed control, as in rules 22 and 44). No pass mark.
"""

import glob, json, math, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recipe_plan import spectrum, share_curve, load_calib

INF = float("inf")
_, _, s_star = load_calib()


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return t0, (float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF)


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = [
    "# Rule 49: composite moduli n = 111 and 115 (DESCRIPTIVE; src/v49_summary.py)",
    "",
    "| n | base | t_mem | clean grok | K | top-K frequencies of W_E (last ckpt) | sharing a factor with n |",
    "|---|---|---|---|---|---|---|",
]
rec = [
    "",
    "## Rule 22 recipe, unchanged",
    "",
    "| base | trigger | cut step | cut / base grok | T recipe | T rand0 | T restart |",
    "|---|---|---|---|---|---|---|",
]
import torch

for n in (111, 115):
    for s in (0, 1, 2):
        b = f"zp{n}_f03_tf_s{s}"
        d = f"runs/{b}"
        if not os.path.exists(f"{d}/metrics.npz"):
            out.append(f"| {n} | {b} | missing |||||")
            continue
        M = np.load(f"{d}/metrics.npz")
        st = M["step"]
        tm = float(st[np.argmax(M["train_acc"] >= 0.99)]) if (M["train_acc"] >= 0.99).any() else None
        tg = float(st[np.argmax(M["test_acc_clean"] >= 0.95)]) if (M["test_acc_clean"] >= 0.95).any() else INF
        last = max(glob.glob(f"{d}/ckpt_*.pt"), key=lambda q: int(re.findall(r"ckpt_(\d+)", q)[0]))
        W = torch.load(last, map_location="cpu")["embed.weight"].double().numpy()[:n]
        K = int(np.argmax(share_curve(W, n) >= s_star) + 1)
        top = (np.argsort(spectrum(W, n))[::-1][:K] + 1).tolist()
        sh = [k for k in top if math.gcd(k, n) > 1]
        out.append(f"| {n} | {b} | {fm(tm)} | {fm(tg)} | {K} | {top} | {sh if sh else 'none'} |")
        for trig in ("tmem", "four"):
            r = T(f"ct49_{b}_{trig}_recipe")
            if r is None:
                rec.append(f"| {b} | {trig} | (did not fire / not run) |||||")
                continue
            fr = f"{r[0] / tg:.2f}" if tg not in (None, INF) else "-"
            rec.append(
                f"| {b} | {trig} | {r[0]} | {fr} | {fm(r[1])} | {fm((T(f'ct49_{b}_{trig}_rand0') or (0, None))[1])} | {fm((T(f'ct49_{b}_{trig}_restart') or (0, None))[1])} |"
            )
open("notes/v49_rule49_composite.md", "w").write("\n".join(out + rec) + "\n")
print("\n".join(out + rec))
