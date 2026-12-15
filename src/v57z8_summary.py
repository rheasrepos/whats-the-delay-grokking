"""57F at the 0.8 start (Dec 7, POST HOC, DESCRIPTIVE; notes/pipeline.md, Dec 7). torch (end keys), on the Mac.

    python src/v57z8_summary.py      # -> notes/v57z8_zero80.md

T / sustained T and end keys as src/v57z_summary.py (functions copied unchanged). Comparison: ct32_<base>_f0.8_restart.
'Fourier circuit' label with Kmax exactly as fixed Dec 4 (bases, the 0.25 restarts, the 0.25 hold runs), given only to
zeroed runs that reach clean accuracy 0.95. Also printed: the key part's share of W_E's squared norm at the start, before
zeroing (how much was removed).
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, ckpts, data, sd, keys_b, share_in
from zero57_common import base_info, basis
from model import make_model_from_config

REF = ["ct32_{b}_f0.25_restart", "ct57_{b}_f0.25_hold_key", "ct57_{b}_f0.25_hold_rand"]
CONDS = [("ct32_{b}_f0.8_restart", "nothing changed (ct32 restart)"), ("ct57z8_{b}_f0.8_zero_key", "key part zeroed"),
         ("ct57z8_{b}_f0.8_zero_rand_r0", "random part zeroed, r0"), ("ct57z8_{b}_f0.8_zero_rand_r1", "random part zeroed, r1"),
         ("ct57z8_{b}_f0.8_zero_rand_r2", "random part zeroed, r2")]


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
rows, krows, never = [], [], {c: 0 for _, c in CONDS}
for b, p, zk in info:
    cells, kc, sh = [], [], "missing"
    zs = f"runs/{b}/zero80_zero_key_start.pt"
    if os.path.exists(f"runs/ct57z8_{b}_f0.8_zero_key/config.json"):
        st = json.load(open(f"runs/ct57z8_{b}_f0.8_zero_key/config.json"))["start_step"]
        W = torch.load(ckpts(f"runs/{b}")[st], map_location="cpu")["embed.weight"][:p].double()
        sh = f"{share_in(torch.tensor(basis(p, 'key', zk)), W):.3f}"
    for i, (pat, c) in enumerate(CONDS):
        n = pat.format(b=b)
        r = T(n)
        cells.append(cell(r))
        if r is None:
            if i:
                kc.append("missing")
            continue
        never[c] += r[0] == np.inf
        if i == 0:
            continue
        ek = end_keys(n, b, p)
        tag = "did not grok: no label" if r[0] == np.inf else ("Fourier circuit" if len(ek) <= Kmax else "NOT within normal K")
        kc.append(f"{ek} (K = {len(ek)}; {len(set(ek) & set(zk))} of {len(ek)} in the zeroed keys; {tag})")
    rows.append(f"| {b} | {sh} | " + " | ".join(cells) + " |")
    krows.append(f"| {b} | {zk} | " + " | ".join(kc) + " |")
out = ["# 57F at the 0.8 start: W_E's key part (or a random part) zeroed and kept at 0 (POST HOC, Dec 7; src/v57z8_summary.py)", "",
       "Cells: T / sustained T (steps from the 0.8 start to clean accuracy >= 0.95; sustained = stays >= 0.95 afterwards).",
       "Key share at start = share of W_E's squared norm in the key subspace at the 0.8 checkpoint, before zeroing.", "",
       "| base | key share at start | " + " | ".join(c for _, c in CONDS) + " |", "|---|---|" + "---|" * len(CONDS)] + rows + [
       "", "Never reached clean accuracy 0.95 within the budget: " + "; ".join(f"{c}: {v}" for c, v in never.items()), "",
       "## Keys the zeroed runs end with (definition B, last checkpoint)", "",
       f"Kmax (as fixed Dec 4) = {Kmax}.", "",
       "| base | zeroed keys | " + " | ".join(c for _, c in CONDS[1:]) + " |", "|---|---|" + "---|" * (len(CONDS) - 1)] + krows
open("notes/v57z8_zero80.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
