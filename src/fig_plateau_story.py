"""Plateau story (Dec 14, Rhea's request; DESCRIPTIVE, post hoc): continuous curves, not spikes, for the 6 held-out runs,
one color per run (same colors as figures/open_search_gels*.png). Two versions of the same curves:
  figures/plateau_story_steps.png   x = training step (log scale), the same axis for every run; dashed = each run's grok
  figures/plateau_story_aligned.png x = step / t_gen on a log axis: every grok at 1. On a log axis dividing by t_gen only
                                    SHIFTS each curve (no stretching); memorization lands at a different x per run (dotted)
  figures/plateau_story_scaled.png  x = (step - t_mem) / (t_gen - t_mem): 0 = memorized, 1 = grok, so every plateau is
                                    stretched to the same width (by a different amount per run)
t_mem = first checkpoint with train accuracy >= 0.99; t_gen = first with clean test accuracy >= 0.95.
Sources (nothing recomputed): runs/<r>/open_search.npz (+ open_search_extra.npz), neuron_q3.npz (rest share s),
recompute_k.npz (circuit share C / (C + M)). Rest and circuit share use the end-of-training key frequencies (hindsight).
tau = 0.1920 from notes/recipe_calib.md (calibrated on runs 0-2 at wd 1 and 3; only wd3_s0-s2 overlap with these runs).

    python src/fig_plateau_story.py
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import palette as PALM
from figstyle import header

RUNS = ["zp113_f03_wd0.3_s0", "zp113_f03_wd0.3_s1", "zp113_f03_wd0.3_s2",
        "zp113_f03_wd3_s0", "zp113_f03_wd3_s1", "zp113_f03_wd3_s2"]
COL = dict(zip(RUNS, ["#3498db", "#45b7d1", "#4ecdc4", "#e74c3c", "#f39c12", "#9b59b6"]))
TAU = 0.1920
PANELS = [("clean", "clean test accuracy"),
          ("four_we", "W_E Fourier concentration (top-5 share)"),
          ("four_wu", "W_U Fourier concentration (top-5 share)"),
          ("circ", "circuit share of W_L norm, ||C|| / (||C|| + ||M||)\n(uses hindsight)"),
          ("rest", "rest share of the MLP output signal\n(uses hindsight)"),
          ("wd", "sum of squared weights (what weight decay shrinks),\nrelative to its value at memorization")]
R = {}
for r in RUNS:
    Z = dict(np.load(f"runs/{r}/open_search.npz"))
    X = np.load(f"runs/{r}/open_search_extra.npz")
    Q = np.load(f"runs/{r}/neuron_q3.npz")
    K = np.load(f"runs/{r}/recompute_k.npz")
    st = Z["step"].astype(float)
    tg = st[np.argmax(Z["acc/clean"] >= 0.95)]
    tm = st[np.argmax(Z["acc/train"] >= 0.99)]
    wd = X["wd/sqnorm"].astype(float)
    R[r] = dict(tm=tm, tg=tg, curves={
        "clean": (st, Z["acc/clean"]), "four_we": (st, Z["four/w_e"]), "four_wu": (st, Z["four/w_u"]),
        "circ": (K["step"].astype(float), K["C"] / np.maximum(K["C"] + K["M"], 1e-12)),
        "rest": (Q["step"].astype(float), Q["s"]),
        "wd": (st, wd / wd[np.argmax(st >= tm)])})


def lab(r):
    return ("wd 0.3" if "wd0.3" in r else "wd 3") + ", seed " + r.split("_s")[-1]


for mode in ("steps", "aligned", "scaled"):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True)
    for r in RUNS:
        tm, tg = R[r]["tm"], R[r]["tg"]
        for ax, (k, _) in zip(axs.flat, PANELS):
            x, y = R[r]["curves"][k]
            x = np.asarray(x, float)
            if mode == "scaled":
                xx = (x - tm) / (tg - tm)
            elif mode == "aligned":
                xx = np.where(x > 0, x / tg, np.nan)
            else:
                xx = np.where(x > 0, x, np.nan)
            extra = f" (grok {int(tg):,})" if mode == "steps" else f" (plateau {int(tg - tm):,} steps)"
            ax.plot(xx, y, color=COL[r], lw=1.8 if k == "clean" else 1.3, alpha=0.9,
                    label=lab(r) + extra if k == "clean" else None)
            if mode == "steps":
                ax.axvline(tg, color=COL[r], ls="--", lw=0.8, alpha=0.8)
            if mode == "aligned":
                ax.axvline(tm / tg, color=COL[r], ls=":", lw=0.9, alpha=0.9)
    YL = {"clean": "share of clean test pairs correct", "four_we": "share of W_E's energy\nin its top 5 frequencies",
          "four_wu": "share of W_U's energy\nin its top 5 frequencies", "circ": "circuit share (0-1)",
          "rest": "non-circuit share of\nMLP logit signal (0-1)", "wd": "sum of squared weights /\nvalue at memorization"}
    for ax, (k, ttl) in zip(axs.flat, PANELS):
        ax.set_title(ttl, fontsize=8.5, loc="left")
        ax.set_ylabel(YL[k], fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if mode == "scaled":
            ax.axvline(0, color=PALM.INK2, ls=":", lw=0.9)
            ax.axvline(1, color=PALM.INK2, ls="--", lw=0.9)
            ax.set_xlim(-0.1, 1.3)
        elif mode == "aligned":
            ax.set_xscale("log")
            ax.set_xlim(1.5e-3, 3)
            ax.axvline(1, color=PALM.INK2, ls="--", lw=0.9)
        else:
            ax.set_xscale("log")
            ax.set_xlim(100, 1.3e5)
        if k == "four_we":
            ax.axhline(TAU, color=PALM.INK, lw=0.8, ls="-.")
            ax.text(0.99, TAU, "recipe threshold 0.192 ", transform=ax.get_yaxis_transform(), fontsize=6.5,
                    ha="right", va="bottom", color=PALM.INK)
    xl = {"scaled": "share of the run's plateau (0 = memorized, 1 = grok)",
          "aligned": "step / the run's grok step (log; 1 = grok)",
          "steps": "training step (log scale)"}[mode]
    for ax in axs[1]:
        ax.set_xlabel(xl, fontsize=8.5)
    axs[0][0].legend(fontsize=6.5, frameon=False, loc="upper left")
    if mode == "aligned":
        title = "Six measures vs training step relative to each run's grok (log scale; all groks at 1)"
        sub = ("Held-out runs, p = 113. On a log axis, dividing by each run's grok step shifts its curve without stretching it, so shapes and "
               "durations in log terms are kept; memorization (dotted, in each run's color) lands at 0.007-0.092 of the grok. Weight decay 3 runs grok at "
               "3,805-9,596 steps, weight decay 0.3 at 62,455-71,192. Dashed = the grok. Circuit and rest share use hindsight. Descriptive, post hoc.")
    elif mode == "scaled":
        title = "Six measures vs share of each run's plateau (memorization = 0, grok = 1)"
        sub = ("Held-out runs, p = 113. Each run is stretched by a different amount (its plateau lasts 3,455-9,296 steps at weight decay 3 "
               "and 61,805-70,692 at weight decay 0.3), so equal x is the same fraction of that run's plateau, not the same number of steps. Dotted = memorized, dashed = grok. "
               "Descriptive, post hoc.")
    else:
        title = "Six measures vs training step, all runs on the same axis"
        sub = ("Held-out runs, p = 113; one color per run. Weight decay 3 runs grok at 3,805-9,596 steps, weight decay 0.3 runs at "
               "62,455-71,192; dashed = each run's grok, in its color. Circuit and rest share use the end-of-training key frequencies (hindsight). Descriptive, post hoc.")
    header(fig, title, sub)
    out = f"figures/plateau_story_{mode}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("wrote", out)
# W_E Fourier concentration at the grok, per run (for the caption / check)
for r in RUNS:
    st, v = R[r]["curves"]["four_we"]
    i = int(np.argmax(st >= R[r]["tg"]))
    j = int(np.argmax(v >= TAU)) if (v >= TAU).any() else -1
    print(r, f"four/w_e at grok {v[i]:.3f}; first crosses tau at step {int(st[j]) if j >= 0 else None} "
             f"({(st[j] - R[r]['tm']) / (R[r]['tg'] - R[r]['tm']):.2f} of the plateau)")
