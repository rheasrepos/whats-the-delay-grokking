"""Rule 47a summary (DESCRIPTIVE): four conditions at the same checkpoint and K, seeds 3-5, starts 0.25 / 0.5 / 0.8:
we_four (ct32), wrong-frequency Fourier (ct46, mean of 3 draws), random token subspace (ct47, mean of 3 draws, a
different subspace per base), restart (ct32).   python src/v47_summary.py -> notes/v47_rule47a_rand.md
T = first evaluation with clean test accuracy >= 0.95 minus the start step; a draw that never groks makes the mean 'never'.
"""

import json, os
import numpy as np

BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return "missing"
    M = np.load(f"{d}/metrics.npz")
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    i = np.where(M["test_acc_clean"] >= 0.95)[0]
    return None if not len(i) else int(M["step"][i[0]] - t0)


def mean3(names):
    v = [T(n) for n in names]
    if "missing" in v:
        return "missing", v
    return (float(np.mean(v)) if None not in v else None), v


fmt = lambda v: "never" if v is None else ("missing" if v == "missing" else f"{v:.0f}")
out = [
    "# Rule 47a: random token subspace (a different one per base) at the rule-32/46 checkpoints (DESCRIPTIVE; src/v47_summary.py)",
    "",
    "| base | start | T we_four | T wrong Fourier (mean of 3) | T random draws | T random (mean of 3) | random / wrong | T restart |",
    "|---|---|---|---|---|---|---|---|",
]
cnt = {}
for f in (0.25, 0.5, 0.8):
    c = cnt[f] = dict(n=0, rand_slower_than_wrong=0, rand_sooner_than_restart=0, rand_slower_than_four=0)
    for b in BASES:
        t4, tr = T(f"ct32_{b}_f{f}_we_four"), T(f"ct32_{b}_f{f}_restart")
        tw, _ = mean3([f"ct46_{b}_f{f}_we_fwrong{r}" for r in range(3)])
        trn, dr = mean3([f"ct47_{b}_f{f}_we_four_rand{r}" for r in range(3)])
        if "missing" in (t4, tr, tw, trn):
            out.append(f"| {b} | {f} | {fmt(t4)} | {fmt(tw)} | {', '.join(map(fmt, dr))} | incomplete | | {fmt(tr)} |")
            continue
        c["n"] += 1
        inf = lambda v: np.inf if v is None else v
        c["rand_slower_than_wrong"] += inf(trn) > inf(tw)
        c["rand_sooner_than_restart"] += inf(trn) < inf(tr)
        c["rand_slower_than_four"] += inf(trn) > inf(t4)
        ratio = f"{trn / tw:.2f}" if (trn is not None and tw) else "-"
        out.append(
            f"| {b} | {f} | {fmt(t4)} | {fmt(tw)} | {', '.join(map(fmt, dr))} | {fmt(trn)} | {ratio} | {fmt(tr)} |"
        )
out += ["", "## Counts (descriptive; means over draws)", ""]
for f, c in cnt.items():
    out.append(
        f"- start {f}: of {c['n']} bases, random slower than wrong-frequency Fourier in {c['rand_slower_than_wrong']}; "
        f"slower than the real Fourier cut in {c['rand_slower_than_four']}; sooner than the restart in {c['rand_sooner_than_restart']}"
    )
os.makedirs("notes", exist_ok=True)
open("notes/v47_rule47a_rand.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
