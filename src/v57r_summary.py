"""Dec 5 (POST HOC; notes/pipeline.md, Dec 5): random-control draws for the 57E hold and 57F zeroing tests. torch, on the Mac.

    python src/v57r_summary.py      # -> notes/v57r_rand_draws.md

T / sustained T and end keys as src/v57z_summary.py (functions copied unchanged). Seed 0 = the original draw, shared across
bases with the same K; r1, r2 = rule 47a seeds, one per base. 'Fourier circuit' label and Kmax exactly as fixed Dec 4 (Kmax
from the bases, restart and the original hold runs), given only to zeroed runs that reach clean accuracy 0.95.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, ckpts, data, sd, keys_b
from zero57_common import base_info
from model import make_model_from_config

REF = ["ct32_{b}_f0.25_restart", "ct57_{b}_f0.25_hold_key", "ct57_{b}_f0.25_hold_rand"]
HOLD = [("ct57_{b}_f0.25_hold_rand", "held, seed 0 (shared)"), ("ct57_{b}_f0.25_hold_rand_r1", "held, draw r1"),
        ("ct57_{b}_f0.25_hold_rand_r2", "held, draw r2")]
ZERO = [("ct57z_{b}_f0.25_zero_rand", "zeroed, seed 0 (shared)"), ("ct57z_{b}_f0.25_zero_rand_r1", "zeroed, draw r1"),
        ("ct57z_{b}_f0.25_zero_rand_r2", "zeroed, draw r2")]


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
cell = lambda r: "missing" if r is None else f"{f(r[0])} / {f(r[1])} (final clean acc {r[2]:.3f})"
normalK, info = [], []
for b in BASES:
    if not os.path.exists(f"runs/{b}/config.json"):
        continue
    _, p, _, zk, _, _, _ = base_info(b)
    normalK.append(len(zk))
    for pat in REF:
        if T(pat.format(b=b)) is not None:
            normalK.append(len(end_keys(pat.format(b=b), b, p)))
    info.append((b, p, zk))
Kmax = max(normalK) if normalK else None
rows, krows, never = [], [], {c: 0 for _, c in HOLD + ZERO}
for b, p, zk in info:
    rest = T(REF[0].format(b=b))
    cells = [cell(rest)]
    kc = []
    for pat, c in HOLD + ZERO:
        r = T(pat.format(b=b))
        cells.append(cell(r))
        if r is not None:
            never[c] += r[0] == np.inf
    for pat, c in ZERO:
        n = pat.format(b=b)
        r = T(n)
        if r is None:
            kc.append("missing")
            continue
        ek = end_keys(n, b, p)
        tag = "did not grok: no label" if r[0] == np.inf else ("Fourier circuit" if len(ek) <= Kmax else "NOT within normal K")
        kc.append(f"{ek} (K = {len(ek)}; {len(set(ek) & set(zk))} of {len(ek)} in the base's keys; {tag})")
    rows.append(f"| {b} | " + " | ".join(cells) + " |")
    krows.append(f"| {b} | {zk} | " + " | ".join(kc) + " |")
out = ["# Random-control draws for the hold and zeroing tests (POST HOC, Dec 5; src/v57r_summary.py)", "",
       "Cells: T / sustained T (steps from the 0.25 start to clean accuracy >= 0.95; sustained = stays >= 0.95 afterwards).",
       "Seed 0 = original draw, shared across bases with the same K; r1, r2 = one draw per base (rule 47a seeds).", "",
       "| base | restart | " + " | ".join(c for _, c in HOLD + ZERO) + " |", "|---|---|" + "---|" * len(HOLD + ZERO)] + rows + [
       "", "Never reached clean accuracy 0.95 within the budget: " + "; ".join(f"{c}: {v}" for c, v in never.items()), "",
       "## Keys the random-zeroed runs end with (definition B, last checkpoint)", "",
       f"Kmax (as fixed Dec 4: bases, restart and original hold runs) = {Kmax}.", "",
       "| base | base's keys | " + " | ".join(c for _, c in ZERO) + " |", "|---|---|" + "---|" * len(ZERO)] + krows
open("notes/v57r_rand_draws.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
