"""EXPLORATORY training-dynamics scan over every saved run (Nov 24). numpy + matplotlib only; reads metrics.npz/config.json.
Thresholds fixed in this docstring BEFORE the first run of this script (chosen to match the Honors ML project's scan so the
two are comparable; that project is separate and is not read here).

    python src/dynamics_scan.py      # -> notes/dynamics_scan.md, figures/dynamics_scan.png

Per run (acc = clean test accuracy where saved, else all-pairs test accuracy, flagged):
  late drop     final acc more than 0.05 below the run's own peak acc (after the peak was >= 0.95)
  loss spike    after train acc first reaches 0.99: an evaluation whose train loss is > 10 x the median of the previous
                5 evaluations; also the lowest train acc after fitting ("train dip")
  base runs only (prefix zp*; 40000-step runs): t_mem (train acc >= 0.99), t_gen (acc >= 0.95), plateau = t_gen - t_mem,
                and test-loss timing: step of the test-loss peak and the first step after it where test loss is below half
                of the peak, both as fractions of t_gen ("does test loss move before accuracy?")
Continuations stop 1000 steps after the all-pairs grok, so late drops are mainly visible in base runs.
"""

import glob, json, os, re, time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header


def load(d):
    for _ in range(5):
        try:
            return np.load(f"{d}/metrics.npz"), json.load(open(f"{d}/config.json"))
        except OSError:
            time.sleep(1)
    return None, None


rows, base, flagged = [], [], []
for d in sorted(glob.glob("runs/*")):
    if not os.path.exists(f"{d}/metrics.npz") or os.path.basename(d).startswith("smoke"):
        continue
    M, c = load(d)
    if M is None:
        continue
    nm = os.path.basename(d)
    st = M["step"]
    tr, tl = M["train_acc"], M["train_loss"]
    clean = "test_acc_clean" in M.files
    acc = M["test_acc_clean"] if clean else M["test_acc"]
    pk = int(np.argmax(acc))
    drop = bool(acc[pk] >= 0.95 and acc[-1] < acc[pk] - 0.05)
    fit = np.where(tr >= 0.99)[0]
    spikes = 0
    dip = np.nan
    if len(fit):
        i0 = fit[0]
        dip = float(tr[i0:].min())
        for i in range(i0 + 5, len(tl)):
            if tl[i] > 10 * np.median(tl[i - 5 : i]) and tl[i] > 1e-3:
                spikes += 1
    pre = nm.split("_")[0]
    rows.append(
        dict(run=nm, pre=pre, clean=clean, peak=float(acc[pk]), final=float(acc[-1]), drop=drop, spikes=spikes, dip=dip)
    )
    if re.match(r"zp(mul)?\d+_f03_", nm) and len(fit) and (acc >= 0.95).any():
        tm = float(st[fit[0]])
        tg = float(st[np.argmax(acc >= 0.95)])
        te = M["test_loss"]
        ip = int(np.argmax(te))
        half = np.where((np.arange(len(te)) > ip) & (te < 0.5 * te[ip]))[0]
        base.append(
            dict(
                run=nm,
                wd=c.get("wd"),
                clean=clean,
                t_mem=tm,
                t_gen=tg,
                plateau=tg - tm,
                peak_te=float(st[ip]) / tg,
                half_te=(float(st[half[0]]) / tg) if len(half) else np.nan,
                M=M,
                acc=acc,
            )
        )

out = [
    "# Training-dynamics scan (EXPLORATORY; src/dynamics_scan.py; thresholds in the docstring)",
    "",
    f"Runs scanned: {len(rows)}. 'acc' = clean test accuracy where saved ({sum(r['clean'] for r in rows)} runs), else all-pairs test accuracy.",
    "",
    "## By prefix",
    "",
    "| prefix | runs | late drop (> 0.05 below peak) | runs with train-loss spikes | median train dip after fitting |",
    "|---|---|---|---|---|",
]
for p in sorted({r["pre"] for r in rows}):
    R = [r for r in rows if r["pre"] == p]
    out.append(
        f"| {p} | {len(R)} | {sum(r['drop'] for r in R)} | {sum(r['spikes'] > 0 for r in R)} | {np.nanmedian([r['dip'] for r in R]):.3f} |"
    )
out += [
    "",
    "## Runs with a late drop",
    "",
    "| run | peak acc | final acc | spikes | train dip |",
    "|---|---|---|---|---|",
]
out += [
    f"| {r['run']} | {r['peak']:.3f} | {r['final']:.3f} | {r['spikes']} | {r['dip']:.3f} |" for r in rows if r["drop"]
] or ["| none | | | | |"]
out += [
    "",
    "## Base runs: phases and test-loss timing (fractions of the grok step t_gen)",
    "",
    "| run | wd | clean acc? | t_mem | t_gen | plateau | test-loss peak / t_gen | test loss below half its peak / t_gen |",
    "|---|---|---|---|---|---|---|---|",
]
out += [
    f"| {b['run']} | {b['wd']} | {'yes' if b['clean'] else 'no'} | {b['t_mem']:.0f} | {b['t_gen']:.0f} | {b['plateau']:.0f} | {b['peak_te']:.2f} | {b['half_te']:.2f} |"
    for b in base
]
open("notes/dynamics_scan.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for b in base:
    M = b["M"]
    x = M["step"] / b["t_gen"]
    axs[0].plot(x, M["test_loss"], lw=0.8, alpha=0.6)
    axs[1].plot(x, b["acc"], lw=0.8, alpha=0.6)
for ax, t in zip(axs, ("test loss (log scale) vs training time", "test accuracy (clean pairs where saved) vs training time")):
    ax.axvline(1, color="k", ls="--", lw=0.8)
    ax.set_xlim(0, 2)
    ax.set_xlabel("training step / grok step (1 = the grok)")
    ax.set_title(t, fontsize=10)
axs[0].set_yscale("log")
axs[0].set_ylabel("test loss (log scale)")
axs[1].set_ylabel("test accuracy")
header(fig, f"Test loss and test accuracy vs training time, every saved base run ({len(base)} runs)",
       "One faint line per run, time rescaled so that the grok is at 1 (dashed). Exploratory scan, no pass mark.")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/dynamics_scan.png", dpi=160, bbox_inches="tight")
print("wrote figure")
