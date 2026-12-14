"""Per-run rank-cut figures, redrawn at the neuron-level 2K (replaces figures/<run>_laser.png and _laser_curves.png,
which used the superseded k*). Descriptive only: reads saved outputs, recomputes nothing.

    python src/laser_run_fig.py          # the 12 base runs -> figures/<run>_laser_2K.png

One column of panels per run, all on the same time axis (step / clean grok step; dashed line = grok, dotted = t_mem),
so spikes, dips and opposite movements line up vertically:
  A  clean test accuracy: uncut, and after a rank-2K cut of W_U, W_out and W_L          (laser.npz fine grid)
  B  rank chosen on the validation half for each cut, with the 2K line                  (laser.npz fine/sel_k)
  C  measures whose largest post-memorization change falls at the grok in the explore runs, each rescaled to 0-1
     over the run: Fourier concentration of W_E and W_U, effective rank of W_U and W_L, plus "rest share"
                                                                                         (open_search.npz, neuron_q3.npz)
  D  speed of change of the panel-C measures (|change| per step, rescaled to each measure's peak): the spikes
2K = 2 x the neuron-level key-frequency count in notes/key_check.md.
"""

import glob, os, re, sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header
from versions import require_one_laser_version

RUN_GLOBS = os.environ.get("RUN_GLOBS", "runs/zp113_f03_* runs/zp97_f03_*").split()
KEY_MD = os.environ.get("KEY_MD", "notes/key_check.md")
XMAX = 1.5
KEYS = {}
for line in open(KEY_MD):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = len(m.group(3).split(","))
CUTC = {"w_u": "tab:red", "w_out": "tab:blue", "w_l": "tab:green"}
OS = [
    ("four/w_e", "Fourier concentration of W_E", "tab:purple"),
    ("four/w_u", "Fourier concentration of W_U", "tab:pink"),
    ("erank/w_u", "effective rank of W_U", "tab:red"),
    ("erank/w_l", "effective rank of W_L", "tab:green"),
]


def unit(v):
    r = v.max() - v.min()
    return (v - v.min()) / r if r > 1e-12 else v * 0


dirs = [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]
require_one_laser_version(dirs)
os.makedirs("figures", exist_ok=True)
for d in dirs:
    name = os.path.basename(d)
    if name not in KEYS:
        print(f"{name}: no key set, skipped")
        continue
    L = np.load(f"{d}/laser.npz")
    st = L["step"].astype(float)
    tc = L["base_acc/tc"]
    tr = L["base_acc/tr"]
    tg = st[np.argmax(tc >= 0.95)]
    tm = st[np.argmax(tr >= 0.99)] / tg
    x = st / tg
    m = x <= XMAX
    k2 = 2 * KEYS[name]
    ks = list(L["fine/ks"])
    j = ks.index(k2)
    fig, ax = plt.subplots(4, 1, figsize=(7.5, 9.5), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 0.9, 1.1, 0.9]))
    ax[0].plot(x[m], tc[m], c="k", lw=1.6, label="uncut")
    for c, col in CUTC.items():
        ax[0].plot(
            x[m], L[f"fine/acc/{c}/tc"][m, j], c=col, lw=1.1, label=f"{c.upper()} cut to rank {k2} (2K)"
        )
    ax[0].set_ylabel("clean test accuracy")
    ax[0].set_ylim(-0.02, 1.02)
    ax[0].legend(fontsize=7, loc="center left", frameon=False)
    for c, col in CUTC.items():
        sk = L[f"fine/sel_k/{c}"].astype(float)
        sk[sk <= 0] = np.nan
        ax[1].step(x[m], sk[m], where="post", c=col, lw=1.0, label=c.upper())
    ax[1].axhline(k2, c="gray", ls="--", lw=0.9)
    ax[1].text(XMAX * 0.99, k2, f" 2K = {k2}", va="bottom", ha="right", fontsize=7)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("rank picked on the\nvalidation half (log scale)")
    ax[1].legend(fontsize=7, frameon=False, ncol=3)
    held = ("wd0.3" in name or "wd3" in name) and not os.path.exists(
        "notes/open_search_rule.md"
    )  # keep the hold-out blind
    have = os.path.exists(f"{d}/open_search.npz") and not held
    Z = np.load(f"{d}/open_search.npz") if have else None
    series = []
    if have:
        for k, lab, col in OS:
            series.append((Z["step"].astype(float) / tg, Z[k].astype(float), lab, col))
    if os.path.exists(f"{d}/neuron_q3.npz"):
        Q = np.load(f"{d}/neuron_q3.npz")
        series.append((Q["step"].astype(float) / tg, Q["s"].astype(float), "rest share (non-circuit part)", "tab:orange"))
    for xs, v, lab, col in series:
        mm = xs <= XMAX
        ax[2].plot(xs[mm], unit(v)[mm], c=col, lw=1.1, label=lab)
        rate = np.abs(np.diff(v)) / np.diff(xs)
        rate = rate / max(rate[xs[1:] > tm * 1.5].max() if (xs[1:] > tm * 1.5).any() else rate.max(), 1e-12)
        mr = xs[1:] <= XMAX
        ax[3].plot(xs[1:][mr], np.clip(rate[mr], 0, 1.2), c=col, lw=0.9)
    ax[2].set_ylabel("measure, rescaled\nto 0-1 within the run")
    ax[2].legend(fontsize=7, frameon=False, ncol=2, loc="center left")
    ax[3].set_ylabel("speed of change of\nthe measure (1 = its peak\nafter memorization)")
    ax[3].set_ylim(0, 1.25)
    for a in ax:
        a.axvline(1.0, c="gray", ls="--", lw=0.8)
        a.axvline(tm, c="gray", ls=":", lw=0.8)
        a.grid(alpha=0.2)
    ax[0].text(tm, 0.93, " memorized", color="gray", fontsize=7, va="top")  # Dec 13: label the dotted line (Rhea)
    ax[0].text(1.0, 0.08, " grokked", color="gray", fontsize=7, va="center")
    ax[3].set_xlim(0, XMAX)
    ax[3].set_xlabel("training step / clean grok step (dashed = the grok, dotted = memorization)")
    header(fig, f"Clean test accuracy, rank picked, internal measures and their speed of change vs training time: run {name}",
           f"Top: uncut run and the three output-side matrices cut to rank 2K = {k2} (K = {KEYS[name]} key frequencies; clean grok step {tg:.0f}). "
           "Second: the rank the validation half picks over time. Third and fourth: open-search measures and the rest share, each rescaled, and how fast they change. "
           "Descriptive: the rank-cut accuracy test, the rest-share test and the open search of measures.")
    fig.savefig(f"figures/{name}_laser_2K.png", dpi=170)
    plt.close(fig)
    print(
        f"{name}: figures/{name}_laser_2K.png"
        + (
            "  (hold-out run: open-search curves hidden until notes/open_search_rule.md exists)"
            if held
            else "" if have else "  (no open_search.npz: panels C-D partial)"
        )
    )
