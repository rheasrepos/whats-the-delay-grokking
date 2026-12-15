"""Three-seed summary figures for the mid-point check-in.

    python src/summary_figs.py runs/zp113_f03_tf_s0 runs/zp113_f03_tf_s1 runs/zp113_f03_tf_s2 [--exclude-k 1]

Reads metrics.npz + laser.npz from each run and writes figures/summary_*.png:
    fig1_training      train/test accuracy per seed, natural grok step marked
    fig2_q1_unlock     test accuracy: uncut model vs the best cut (best rank per checkpoint), per cut, per seed
    fig3_q3_removed    what the rank-k* cut keeps/removes vs what training (t -> end) keeps/removes
    fig4_early_warning ||C||_F vs ||M||_F and subspace overlap, aligned to each seed's grok step
    fig5_q2_rank       best rank after grokking vs predicted k* = 2K
--exclude-k: seeds whose key frequencies are unreliable (K-dependent panels skipped for them, marked in the figure).
"""

import argparse, os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

# Reference categorical palette, fixed order (dataviz skill palette.md): cuts always keep the same color
CUT_COLORS = {"w_out": "#1f6fb2", "w_u": "#1fa89f", "w_l": "#2e8b2a", "w_in": "#e0a416", "w_e": "#e8711c"}  # Dec 13: raddotcom (src/palette.py)
CUT_LABELS = {"w_out": "W_out", "w_u": "W_U", "w_l": "W_L (product)", "w_in": "MLP input", "w_e": "embedding"}
INK, INK2, GRID, SURF = "#333333", "#666666", "#e6e6e6", "#ffffff"
BASE = "#333333"  # uncut model: neutral ink, not a series color

plt.rcParams.update(
    {
        "figure.facecolor": SURF,
        "axes.facecolor": SURF,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "font.size": 10,
        "legend.frameon": False,
    }
)


def load(run):
    L, M = np.load(os.path.join(run, "laser.npz")), np.load(os.path.join(run, "metrics.npz"))
    ms, tr, te = M["step"], M["train_acc"], M["test_acc"]
    d = dict(
        name=os.path.basename(run),
        L=L,
        ms=ms,
        tr=tr,
        te=te,
        t_mem=float(ms[np.argmax(tr >= 0.99)]),
        t_gen=float(ms[np.argmax(te >= 0.95)]),
    )
    d["base"] = np.interp(L["step"], ms, te)
    # clean test split (swap of the pair not in training) if the run was analyzed with laser.py v4+
    d["split"] = "tc" if "base_acc/tc" in L.files else "te"
    if d["split"] == "tc":
        d["base"] = L["base_acc/tc"]
    return d


def seed_label(d):
    return "seed " + d["name"].split("_s")[-1]


def fig1(runs, out):
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.2), sharey=True)
    for ax, d in zip(axes, runs):
        s = np.maximum(d["ms"], 1)
        ax.plot(s, d["tr"], c="#999999", label="training accuracy")
        ax.plot(s, d["te"], c="#333333", ls="--", label="test accuracy (all pairs)")
        if d["split"] == "tc":
            ax.plot(
                np.maximum(d["L"]["step"], 1),
                d["L"]["base_acc/tc"],
                c="#2bc416", lw=2.4,
                label="clean test accuracy (swap not in training)",
            )
        # Dec 12: the grok marked here is the CLEAN one (first laser.npz checkpoint with clean test acc >= 0.95), as everywhere else
        tg = float(d["L"]["step"][np.argmax(d["L"]["base_acc/tc"] >= 0.95)]) if d["split"] == "tc" else d["t_gen"]
        ax.axvline(tg, c=INK2, ls="--", lw=1)
        ax.text(tg, 0.5, f" grok\n step {tg:.0f}", color=INK2, fontsize=8, va="center")
        ax.set_xscale("log")
        ax.set_title(seed_label(d))
        ax.set_xlabel("training step (log scale)")
    axes[0].set_ylabel("accuracy (0-1)")
    axes[0].legend(loc="center left")
    header(fig, "Training, test and clean test accuracy vs training step, p = 113 with 30% of pairs in training",
           "One panel per seed; dashed = the grok (clean test accuracy reaches 0.95). The plateau in all-pairs test accuracy before the grok is "
           "commutativity: pairs whose swap (b, a) was trained are right, pairs whose swap was not trained stay at chance.")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig2(runs, out):
    """Gain of the best cut over the uncut model (accuracy points), memorized-but-not-grokked window only."""
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.4), sharey=True)
    for ax, d in zip(axes, runs):
        L = d["L"]
        x = L["step"] / d["t_gen"]
        m = (L["step"] > d["t_mem"]) & (x <= 1.0)
        ax.axhline(0, c=INK, lw=1)
        for c in [c for c in CUT_COLORS if f"acc/{c}/te" in L.files]:
            gain = 100 * (L[f"acc/{c}/{d['split']}"].max(1) - d["base"])
            ax.plot(x[m], gain[m], c=CUT_COLORS[c], lw=1.8, label=f"best {CUT_LABELS[c]} cut")
        ax.set_title(seed_label(d))
        ax.set_xlabel("checkpoint step / grok step")
        ax.set_ylim(-5, 20)
        which = "clean test" if d["split"] == "tc" else "test"
        ax.text(
            0.02,
            17.5,
            f"uncut {which} acc during this window: ~{100*np.median(d['base'][m]):.0f}%",
            fontsize=8,
            color=INK2,
        )
    axes[0].set_ylabel("test acc gain over uncut model\n(percentage points)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Q1: no cut reaches 95% before training does. The best cut's head start (clean test pairs) grows from "
        "~70% of the way and peaks at 6-15 points just before the grok",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig3(runs, out, excl):
    ok = [d for d in runs if d["name"] not in excl]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for d, ls in zip(ok, ["-", "--", ":"]):
        L = d["L"]
        x = L["step"] / d["t_gen"]
        m = (x > 0.05) & (x <= 0.9)
        axes[0].plot(x[m], L["q3/cut_circuit_kept"][m], c=CUT_COLORS["w_l"], ls=ls, label=f"cut, {seed_label(d)}")
        axes[0].plot(x[m], L["q3/train_circuit_kept"][m], c=INK2, ls=ls, label=f"training, {seed_label(d)}")
        axes[1].plot(x[m], L["q3/cut_remainder_removed"][m], c=CUT_COLORS["w_l"], ls=ls)
        axes[1].plot(x[m], L["q3/train_remainder_removed"][m], c=INK2, ls=ls)
    axes[0].set_title("fraction of the circuit kept")
    axes[1].set_title("fraction of the memorization removed")
    for ax in axes:
        ax.set_xlabel("checkpoint step / grok step (up to 90% of the way)")
        ax.set_ylim(0, 1.05)
    axes[0].legend(fontsize=8, loc="lower right")
    note = f" (excluded: {', '.join(excl)} — key frequencies unreliable)" if excl else ""
    fig.suptitle(
        "Q3: the cut keeps the circuit as well as training does, but removes far less memorization" + note,
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig4(runs, out, excl):
    ok = [d for d in runs if d["name"] not in excl]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for d, ls in zip(ok, ["-", "--", ":"]):
        L = d["L"]
        x = L["step"] - d["t_gen"]
        m = L["step"] >= d["t_mem"]
        axes[0].plot(x[m], L["q3/C_norm"][m], c=CUT_COLORS["w_l"], ls=ls, label=f"‖C‖ circuit, {seed_label(d)}")
        axes[0].plot(x[m], L["q3/M_norm"][m], c=INK2, ls=ls, label=f"‖M‖ rest, {seed_label(d)}")
        axes[1].plot(x[m], L["overlap"][m], c=CUT_COLORS["w_out"], ls=ls, label=seed_label(d))
    for ax in axes:
        ax.axvline(0, c=INK, lw=1)
        ax.set_xlabel("steps relative to the grok (0 = test acc reaches 95%)")
        ax.set_xlim(-15000, 6000)
    axes[0].set_title("circuit vs memorization in W_L (Frobenius norm)")
    axes[0].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.98))
    axes[1].set_title("overlap of top-k* SVD directions with the circuit")
    axes[1].set_ylim(0, 1)
    axes[1].axhline(0.5, c=INK2, lw=1, ls="--")
    axes[1].legend(fontsize=8)
    leads = []
    for d in ok:
        L = d["L"]
        cr = L["q3/C_norm"] > L["q3/M_norm"]
        if cr.any():
            leads.append(d["t_gen"] - L["step"][np.argmax(cr)])
    rng_txt = f"{min(leads):,.0f}-{max(leads):,.0f}" if leads else "n/a"
    fig.suptitle(
        f"Early warning: the circuit overtakes memorization {rng_txt} steps before test accuracy jumps",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig5(runs, out, excl):
    ok = [d for d in runs if d["name"] not in excl]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    cuts = [c for c in CUT_COLORS if all(f"q2/best_k/{c}" in d["L"].files for d in ok)]
    w = 0.8 / len(cuts)
    for j, c in enumerate(cuts):
        best = [np.median(d["L"][f"q2/best_k/{c}"][d["L"]["step"] >= d["t_gen"]]) for d in ok]
        ax.bar(
            np.arange(len(ok)) + (j - (len(cuts) - 1) / 2) * w,
            best,
            width=w - 0.02,
            color=CUT_COLORS[c],
            label=CUT_LABELS[c],
        )
    for i, d in enumerate(ok):
        k = int(d["L"]["kstar"])
        ax.hlines(k, i - 0.42, i + 0.42, colors=INK, lw=2)
        ax.text(i + 0.43, k, f"predicted\n{k}", fontsize=8, va="center", color=INK)
    ax.set_xticks(range(len(ok)))
    ax.set_xticklabels([seed_label(d) for d in ok])
    ax.set_ylabel("best rank after the grok (median)")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Q2: best rank vs predicted rank 2 × (number of key frequencies)", loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--exclude-k", default="", help="comma list of seed numbers with unreliable key frequencies")
    a = ap.parse_args()
    runs = [load(r) for r in a.runs]
    excl = {d["name"] for d in runs if a.exclude_k and d["name"].split("_s")[-1] in a.exclude_k.split(",")}
    figd = os.path.join(os.path.dirname(__file__), "..", "figures")
    os.makedirs(figd, exist_ok=True)
    fig1(runs, os.path.join(figd, "summary_fig1_training.png"))
    fig2(runs, os.path.join(figd, "summary_fig2_q1_unlock.png"))
    fig3(runs, os.path.join(figd, "summary_fig3_q3_removed.png"), excl)
    fig4(runs, os.path.join(figd, "summary_fig4_early_warning.png"), excl)
    fig5(runs, os.path.join(figd, "summary_fig5_q2_rank.png"), excl)
    print("wrote 5 figures to", os.path.abspath(figd))
