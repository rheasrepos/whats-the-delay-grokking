"""Rule 33a (Nov 23, EXPLORATORY by Rhea's choice: no pass mark, definitions fixed before computing).
Does one statistic of W_E, taken right after an intervention, predict how long the run then takes to grok, across
very different interventions?

    python src/we_stat_vs_T.py        # -> notes/we_stat_vs_T.md, figures/we_stat_vs_T.png

Runs: every saved continuation of the p = 113 1-layer base runs (prefixes ct, ct14, ct15, ct15b, ct16, ct17, ct19, ct20,
ct23, ct29 = EXPLORE; ct32 = HELD-OUT). A continuation is INCLUDED if, at its first saved checkpoint, the only weight that
differs from the base checkpoint it started from is W_E (or nothing differs: a plain restart). Deterministic
duplicates (the same W_E at the same start under another prefix, e.g. ct15b, ct20 we_four, ct23 fx_1000, restart_rep)
are counted once, keeping the first in prefix order. Runs that changed any other
weight at the start (W_U/W_out/W_in cuts, factorial cells, re-initialisation, Gaussian perturbation) are EXCLUDED, and
so are runs whose intervention is not visible in the step-0 weights (learning-rate scaling, repeated cuts: ct21, lr runs
in ct29) - one W_E number cannot see those. Excluded runs are counted and reported, not used.
Statistics of W_E's token rows at that checkpoint:
  four/w_e   (PRIMARY) share of non-constant Fourier energy in the 5 strongest frequencies (open-search definition)
  key share  share of non-constant Fourier energy in the base run's own key frequencies (notes/key_check.md; hindsight)
Outcome: T = clean grok step - start step (never grokked = largest rank). Reported: Spearman rho(stat, T) on EXPLORE and
on HELD-OUT, and within each condition name (descriptive). Also rho(start fraction, T) as the obvious confound.
"""

import glob, json, os, re, sys
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header
from open_search import freq_share_1d

INF = float("inf")
EXPLORE_PRE = ["ct", "ct14", "ct15", "ct15b", "ct16", "ct17", "ct19", "ct20", "ct23", "ct29"]
HELD_PRE = ["ct32"]
KEYS = {}
for line in open("notes/key_check.md"):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]


def key_share(W, p, keys):
    P = (np.abs(np.fft.fft(W, axis=0)) ** 2).sum(1)
    per = np.array([P[k] + P[p - k] for k in range(1, (p - 1) // 2 + 1)])
    return float(sum(per[k - 1] for k in keys) / max(per.sum(), 1e-30))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rk = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(rk(x), rk(y))[0, 1])


def partial(x, y, z):
    """Spearman partial correlation of x and y given z: Pearson partial on ranks."""
    rk = lambda v: np.argsort(np.argsort(np.asarray(v, float), kind="stable"), kind="stable").astype(float)
    if len(x) < 4:
        return np.nan
    X, Y, Z = rk(x), rk(y), rk(z)
    c = np.corrcoef([X, Y, Z])
    rxy, rxz, ryz = c[0, 1], c[0, 2], c[1, 2]
    return float((rxy - rxz * ryz) / np.sqrt(max((1 - rxz**2) * (1 - ryz**2), 1e-12)))


rows, excl, seen = {"EXPLORE": [], "HELD-OUT": []}, {"EXPLORE": {}, "HELD-OUT": {}}, set()
for grp, pres in (("EXPLORE", EXPLORE_PRE), ("HELD-OUT", HELD_PRE)):
    for pre in pres:
        for d in sorted(glob.glob(f"runs/{pre}_zp113_f03_*")):
            nm = os.path.basename(d)
            m = re.match(rf"{pre}_(zp113_f03_(?:tf|wd3)_s\d)_f([\d.]+)_(\w+)$", nm)
            if not m or not os.path.exists(f"{d}/metrics.npz"):
                continue
            base, f, cond = m.groups()
            cfg = json.load(open(f"{d}/config.json"))
            if cfg.get("lr_scale") or cfg.get("cut_every") or cfg.get("reinit_except") or cfg.get("perturb"):
                excl[grp][cond] = excl[grp].get(cond, 0) + 1
                continue
            t0 = int(cfg["start_step"])
            c0 = f"{d}/ckpt_{t0}.pt"
            b0 = f"runs/{base}/ckpt_{t0}.pt"
            if not (os.path.exists(c0) and os.path.exists(b0)):
                excl[grp][cond + " (no step-0 ckpt)"] = excl[grp].get(cond + " (no step-0 ckpt)", 0) + 1
                continue
            sd, sb = torch.load(c0, map_location="cpu"), torch.load(b0, map_location="cpu")
            other = [k for k in sd if k != "embed.weight" and not torch.equal(sd[k], sb[k])]
            if other:
                excl[grp][cond] = excl[grp].get(cond, 0) + 1
                continue
            p = int(cfg["p"])
            W = sd["embed.weight"].double().numpy()[:p]
            M = np.load(f"{d}/metrics.npz")
            a = M["test_acc_clean"]
            T = float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF
            fw = freq_share_1d(W, p)
            sig = (base, t0, round(fw, 9), round(float(np.abs(W).sum()), 6))
            if (
                sig in seen
            ):  # the same intervention rerun under another prefix (deterministic duplicate): keep the first
                excl[grp]["duplicate of an earlier run"] = excl[grp].get("duplicate of an earlier run", 0) + 1
                continue
            seen.add(sig)
            rows[grp].append(
                dict(
                    run=nm,
                    base=base,
                    f=float(f),
                    cond=cond,
                    T=T,
                    four=fw,
                    key=key_share(W, p, KEYS[base]) if base in KEYS else np.nan,
                )
            )
        print(grp, pre, "done", flush=True)

out = [
    "# Rule 33a (EXPLORATORY): one W_E statistic after the intervention vs time to grok (src/we_stat_vs_T.py)",
    "",
    "Definitions and inclusion rule in the script docstring. No pass mark (Rhea: 'just see what happens').",
    "",
]
for grp in ("EXPLORE", "HELD-OUT"):
    R = rows[grp]
    if not R:
        out.append(f"## {grp}: no runs yet")
        continue
    T = [r["T"] for r in R]
    out += [
        f"## {grp}: {len(R)} runs included; excluded by rule: "
        + (", ".join(f"{k} {v}" for k, v in sorted(excl[grp].items())) or "none"),
        "",
        f"- Spearman rho(four/w_e, T) = {spearman([r['four'] for r in R], T):+.2f}  (PRIMARY statistic)",
        f"- Spearman rho(key share, T) = {spearman([r['key'] for r in R], T):+.2f}  (hindsight statistic)",
        f"- Spearman rho(start fraction, T) = {spearman([r['f'] for r in R], T):+.2f}  (confound)",
        f"- PARTIAL Spearman rho(four/w_e, T | start fraction) = {partial([r['four'] for r in R], T, [r['f'] for r in R]):+.2f}  (Nov 24 follow-up)",
        "- within each start fraction: "
        + ", ".join(
            f"{f0}: rho {spearman([r['four'] for r in R if r['f'] == f0], [r['T'] for r in R if r['f'] == f0]):+.2f} (n {sum(r['f'] == f0 for r in R)})"
            for f0 in sorted({r["f"] for r in R})
        ),
        "",
        "| condition | n | rho(four/w_e, T) within condition | median four/w_e | median T |",
        "|---|---|---|---|---|",
    ]
    for c in sorted({r["cond"] for r in R}):
        S = [r for r in R if r["cond"] == c]
        out.append(
            f"| {c} | {len(S)} | {spearman([r['four'] for r in S], [r['T'] for r in S]):+.2f} | "
            f"{np.median([r['four'] for r in S]):.3f} | {np.median([r['T'] for r in S]):.0f} |"
        )
    out.append("")
open("notes/we_stat_vs_T.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, grp in zip(axs, ("EXPLORE", "HELD-OUT")):
    R = rows[grp]
    conds = sorted({r["cond"] for r in R})
    for i, c in enumerate(conds):
        S = [r for r in R if r["cond"] == c and r["T"] < INF]
        ax.scatter([r["four"] for r in S], [r["T"] for r in S], s=14, label=c, color=plt.cm.tab20(i % 20))
    ax.set_yscale("log")
    ax.set_xlabel("Fourier concentration of W_E right after the intervention (share of energy in its top 5 frequencies)")
    ax.set_title(f"{grp.lower()} runs", fontsize=10)
    if R:
        ax.legend(fontsize=6, ncol=2)
axs[0].set_ylabel("training steps from the intervention to clean accuracy >= 0.95 (log scale)")
header(fig, "Steps to the clean grok vs Fourier concentration of W_E right after the intervention, by condition",
       "One dot per run; conditions in the legend (code names as in notes/we_stat_vs_T.md). Exploratory (rule 33a), no pass mark.")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/we_stat_vs_T.png", dpi=160, bbox_inches="tight")
print("wrote figure")
