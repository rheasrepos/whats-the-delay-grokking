"""57F summary (Dec 4; DESCRIPTIVE): W_E's key part (or a random part) zeroed at 0.25 of the grok and kept at 0 while
training. torch (end keys), on the Mac.

    python src/v57z_summary.py      # -> notes/v57z_rule57F.md

T / sustained T as src/v57_summary.py (function copied unchanged). End keys = definition B at each run's last checkpoint; 'n in
zeroed' = how many of them are among the keys that were zeroed (the base's last-checkpoint keys, as in the plan).
'Fourier circuit' (line fixed Dec 4 night, before any result; Rhea): a run's end K is no larger than the largest K among
the 6 bases (last checkpoint) and their restart and hold runs (Kmax, computed from the runs present). Applied only to
zeroed runs that reach clean accuracy 0.95 (the reading concerns runs that grok); others are 'did not grok: no label'.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, ckpts, data, sd, keys_b
from zero57_common import base_info
from model import make_model_from_config

CONDS = [("ct32_{b}_f0.25_restart", "nothing changed (ct32 restart)"), ("ct57_{b}_f0.25_hold_key", "key part held"),
         ("ct57_{b}_f0.25_hold_rand", "random part held"), ("ct57z_{b}_f0.25_zero_key", "key part zeroed and kept at 0"),
         ("ct57z_{b}_f0.25_zero_rand", "random part zeroed and kept at 0")]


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


def end_keys(name, b, p):
    d = f"runs/{name}"
    cfg = json.load(open(f"{d}/config.json"))
    model = make_model_from_config(cfg, p).double().eval()
    _, (xc, yc) = data(f"runs/{b}", p)  # same split as the base (same seed and train_frac)
    model.load_state_dict(sd(ckpts(d)[max(ckpts(d))]))
    return sorted(keys_b(model, p, xc, yc))


f = lambda v: "never" if v == np.inf else f"{v:.0f}"
rows, kinfo, never, normalK = [], [], {c: 0 for _, c in CONDS}, []
for b in BASES:
    if not os.path.exists(f"runs/{b}/config.json"):
        continue
    _, p, _, zk, _, _, _ = base_info(b)
    normalK.append(len(zk))
    cells, ks = [], []
    for i, (pat, c) in enumerate(CONDS):
        n = pat.format(b=b)
        r = T(n)
        if r is None:
            cells.append("missing")
            ks.append((None, None))
            continue
        never[c] += r[0] == np.inf
        cells.append(f"{f(r[0])} / {f(r[1])} (final clean acc {r[2]:.3f}, {r[3]} steps run)")
        ek = end_keys(n, b, p)
        ks.append((ek, r[0] < np.inf))
        if i < 3:  # restart and the two hold runs: normal-range reference
            normalK.append(len(ek))
    rows.append(f"| {b} | " + " | ".join(cells) + " |")
    kinfo.append((b, zk, ks))
Kmax = max(normalK) if normalK else None
krows = []
for b, zk, ks in kinfo:
    kc = []
    for i, (ek, grok) in enumerate(ks):
        if ek is None:
            kc.append("missing")
            continue
        tag = ("" if i < 3 else ", did not grok: no label" if not grok else
               ", Fourier circuit" if len(ek) <= Kmax else ", NOT within normal K")
        kc.append(f"{ek} (K = {len(ek)}; {len(set(ek) & set(zk))} of {len(ek)} in zeroed{tag})")
    krows.append(f"| {b} | {zk} | " + " | ".join(kc) + " |")
out = ["# 57F: W_E's key part zeroed at 0.25 of the grok and kept at 0 (DESCRIPTIVE; src/v57z_summary.py)", "",
       "Cells: T / sustained T (steps from the start to clean accuracy >= 0.95; sustained = stays >= 0.95 afterwards).", "",
       "| base | " + " | ".join(c for _, c in CONDS) + " |", "|---|" + "---|" * len(CONDS)] + rows + [
       "", "Never reached clean accuracy 0.95 within the budget: " + "; ".join(f"{c}: {v}" for c, v in never.items()), "",
       "## Keys each run ends with (definition B at its last checkpoint) and how many are among the zeroed keys", "",
       f"Normal-range K: largest K among bases, restart and hold runs = {Kmax}. Zeroed runs with K <= {Kmax} are labelled "
       "'Fourier circuit' (line fixed before any result).", "",
       "| base | zeroed keys (base's last checkpoint) | " + " | ".join(c for _, c in CONDS) + " |",
       "|---|---|" + "---|" * len(CONDS)] + krows
open("notes/v57z_rule57F.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
