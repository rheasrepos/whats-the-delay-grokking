"""EXPLORATORY (Nov 17, outside rules 1-17): do the headline results depend on thresholded accuracy metrics?
Motivated by Schaeffer, Miranda & Koyejo 2023 ("Are Emergent Abilities of LLMs a Mirage?"): a sharp, thresholded
metric can create or hide an effect that a continuous quantity shows differently. Reads saved outputs only.

    python src/mirage_checks.py        # writes notes/mirage_checks.md

Definitions were fixed before any of these loss curves were looked at. Nothing here replaces a rule-1-16 verdict.

A. Rule 16 at other accuracy thresholds. Clean-pair grok step = first evaluation with clean accuracy >= T, for
   T in 0.5, 0.8, 0.9, 0.95 (rule 16), 0.99. Cut minus restart; count of base runs where it is negative.
   A run that never reaches T counts as not negative unless the restart also never reaches it (then it is dropped).
B. Rule 16 with a continuous measure: the test loss logged every 100 steps in each continuation's metrics.npz.
   CAVEAT: this is the loss on ALL test pairs (clean-pair loss was not saved), so it includes the ~27% of test pairs
   whose swap is in training; and with no LayerNorm a cut changes the logit scale, which moves the loss by itself.
   B1 = log10(loss_cut / loss_restart) at the first evaluation (right after the cut).
   B2 = mean of log10(loss_cut / loss_restart) over the evaluations both runs have, up to the restart's clean grok
        step (T = 0.95). Negative = the cut run has lower test loss over that window.
C. The Nov 10 audit redone on all runs with the neuron-level rank: does the cut's loss fall before the uncut loss?
   Loss on the report half of the clean test pairs (laser.npz base_loss/rp and fine/loss/<cut>/rp at k = 2K).
   Half-drop step = first checkpoint after t_mem where the loss is <= half of its own maximum after t_mem.
   Lead = (uncut half-drop - cut half-drop) / t_gen; positive = the cut's loss falls first.
   Also: share of checkpoints between t_mem and t_gen where the cut's loss is below the uncut loss.
D. Unlock threshold: lead / t_gen of the first pre-grok checkpoint where the validation-selected W_U cut beats the
   uncut model by >= 3, 5 (rule 2) and 10 points on the report half. All runs read laser.npz (version 7).
"""

import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from versions import require_one_laser_version
except ImportError:
    require_one_laser_version = None

RUN_GLOBS = os.environ.get("RUN_GLOBS", "runs/zp113_f03_* runs/zp97_f03_*").split()
CT_GLOB = os.environ.get("CT_GLOB", "runs/ct_zp*")
KEY_MD = os.environ.get("KEY_MD", "notes/key_check.md")
OUT_MD = os.environ.get("OUT_MD", "notes/mirage_checks.md")
TS = [0.5, 0.8, 0.9, 0.95, 0.99]
CUTS = ["wu_val", "wout_val", "wu_2K"]
out = [
    "# Mirage checks (src/mirage_checks.py) -- EXPLORATORY, outside rules 1-17",
    "",
    "Definitions are in the script's docstring and were fixed before the loss curves were looked at.",
    "",
]


def first(step, mask):
    i = np.where(mask)[0]
    return float(step[i[0]]) if len(i) else np.nan


def med(v):
    v = np.array(v, float)
    v = v[np.isfinite(v)]
    return (f"{np.median(v):+.3f}", f"{v.min():+.3f} to {v.max():+.3f}") if len(v) else ("-", "-")


# ---------- A and B: cut-then-train ----------
cells = {}
for d in sorted(glob.glob(CT_GLOB)):
    m = re.match(r"ct_(\S+)_f([\d.]+)_(\w+)$", os.path.basename(d))
    if m and os.path.exists(f"{d}/metrics.npz"):
        cells.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = np.load(f"{d}/metrics.npz")
A = {}
B1 = {}
B2 = {}
for (base, f), r in sorted(cells.items()):
    if "restart" not in r:
        continue
    R = r["restart"]
    gr = {T: first(R["step"], R["test_acc_clean"] >= T) for T in TS}
    for c in CUTS:
        if c not in r:
            continue
        M = r[c]
        for T in TS:
            gc = first(M["step"], M["test_acc_clean"] >= T)
            if np.isnan(gr[T]) and np.isnan(gc):
                continue  # neither reaches T: dropped
            neg = (not np.isnan(gc)) and (np.isnan(gr[T]) or gc < gr[T])
            A.setdefault((f, c, T), []).append((neg, gc - gr[T]))
        common = np.intersect1d(R["step"], M["step"])
        if len(common) == 0:
            continue
        lr = np.log10(np.maximum(R["test_loss"][np.isin(R["step"], common)], 1e-12))
        lc = np.log10(np.maximum(M["test_loss"][np.isin(M["step"], common)], 1e-12))
        B1.setdefault((f, c), []).append(lc[0] - lr[0])
        w = common <= (gr[0.95] if np.isfinite(gr[0.95]) else common[-1])
        B2.setdefault((f, c), []).append(float(np.mean((lc - lr)[w])))
out += [
    "## A. Rule 16 at other clean-accuracy thresholds (cut minus restart; negative = cut reaches it sooner)",
    "",
    "| start | cut | " + " | ".join(f"T = {T}" for T in TS) + " |",
    "|---|---|" + "---|" * len(TS),
]
for f in sorted({k[0] for k in A}):
    for c in CUTS:
        row = []
        for T in TS:
            v = A.get((f, c, T), [])
            d_ = [x[1] for x in v if np.isfinite(x[1])]
            row.append(
                f"{sum(x[0] for x in v)}/{len(v)}" + (f" (median {np.median(d_):+.0f})" if d_ else "") if v else "-"
            )
        out.append(f"| {f} | {c} | " + " | ".join(row) + " |")
out += [
    "",
    "Cell entry: base runs where the cut is sooner / base runs counted, and the median step difference. "
    "T = 0.95 is rule 16 itself.",
    "",
    "## B. Rule 16 with the logged test loss (ALL test pairs; see the caveat in the docstring)",
    "",
    "| start | cut | n | B1 right after the cut: lower in | B1 median (range) | B2 over the window: lower in | B2 median (range) |",
    "|---|---|---|---|---|---|---|",
]
for f, c in sorted(B1):
    a, b = np.array(B1[(f, c)]), np.array(B2[(f, c)])
    m1, m2 = med(a), med(b)
    out.append(
        f"| {f} | {c} | {len(a)} | {(a < 0).sum()}/{len(a)} | {m1[0]} ({m1[1]}) | {(b < 0).sum()}/{len(b)} | {m2[0]} ({m2[1]}) |"
    )
out += ["", "Values are log10(loss_cut / loss_restart); negative = the cut run has the lower test loss.", ""]

# ---------- C and D: saved laser outputs ----------
dirs = [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]
if require_one_laser_version:
    require_one_laser_version(dirs)
KEYS = {}
if os.path.exists(KEY_MD):
    for line in open(KEY_MD):
        m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
        if m:
            KEYS[m.group(1)] = len(m.group(3).split(","))
out += [
    "## C. Does the cut's clean-pair loss fall before the uncut loss? (rank 2K, report half)",
    "",
    "| run | 2K | uncut half-drop step | lead / t_gen: W_U | W_out | W_L | share of pre-grok checkpoints with cut loss below uncut: W_U | W_out | W_L |",
    "|---|---|---|---|---|---|---|---|---|",
]
rowsD = []
for d in dirs:
    name = os.path.basename(d)
    if not os.path.exists(f"{d}/laser.npz"):
        continue
    L = np.load(f"{d}/laser.npz")
    st = L["step"].astype(float)
    tc = L["base_acc/tc"]
    tr = L["base_acc/tr"]
    if not (tc >= 0.95).any() or int(L["ref_step"]) <= st[np.argmax(tc >= 0.95)] or name not in KEYS:
        out.append(f"| {name} | excluded (rule 4, or no key set) ||||||||")
        continue
    tg = float(st[np.argmax(tc >= 0.95)])
    tm = float(st[np.argmax(tr >= 0.99)])
    after = st > tm
    pre = after & (st < tg)
    k2 = 2 * KEYS[name]
    ks = list(L["fine/ks"])
    j = ks.index(k2) if k2 in ks else None

    def half(loss):
        return first(st, after & (loss <= 0.5 * loss[after].max()))

    hu = half(L["base_loss/rp"])
    lead, share = [], []
    for c in ("w_u", "w_out", "w_l"):
        if j is None:
            lead.append("-")
            share.append("-")
            continue
        lc = L[f"fine/loss/{c}/rp"][:, j]
        hc = half(lc)
        lead.append(f"{(hu - hc) / tg:+.3f}" if np.isfinite(hu) and np.isfinite(hc) else "-")
        share.append(f"{float((lc[pre] < L['base_loss/rp'][pre]).mean()):.2f}" if pre.any() else "-")
    out.append(f"| {name} | {k2} | {hu:.0f} | " + " | ".join(lead) + " | " + " | ".join(share) + " |")
    gain = L["fine/sel_acc/w_u"] - L["base_acc/rp"]
    r = [name]
    for th in (0.03, 0.05, 0.10):
        s = first(st, (st < tg) & (gain >= th))
        r.append(f"{(tg - s) / tg:.3f}" if np.isfinite(s) else "-")
    rowsD.append("| " + " | ".join(r) + " |")
out += [
    "",
    "Positive lead = the cut's loss reaches half of its own peak before the uncut loss does.",
    "",
    "## D. Unlock threshold for the validation-selected W_U cut (lead / t_gen; '-' = never before the grok)",
    "",
    "| run | >= 3 points | >= 5 points (rule 2) | >= 10 points |",
    "|---|---|---|---|",
] + rowsD
os.makedirs(os.path.dirname(OUT_MD) or ".", exist_ok=True)
open(OUT_MD, "w").write("\n".join(out) + "\n")
print("\n".join(out))
