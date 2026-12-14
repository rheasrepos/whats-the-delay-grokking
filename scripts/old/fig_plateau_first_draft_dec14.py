"""Plateau-scaled curves (Dec 14, Rhea's request; DESCRIPTIVE, post hoc). Every held-out run's x-axis is rescaled so
memorization (first checkpoint with train accuracy >= 0.99) is 0 and the grok (first clean accuracy >= 0.95) is 1:
x = (step - t_mem) / (t_gen - t_mem). Each run is stretched by a different amount (its plateau lasts 3,455 to 70,692
steps), so equal x means the same fraction of that run's own plateau, not the same number of steps.
Reads runs/<r>/open_search.npz (+ open_search_extra.npz); nothing recomputed.

    python src/fig_plateau.py   -> figures/plateau_scaled.png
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
TAU = 0.1920  # notes/recipe_calib.md (median four/w_e at 0.5 t_gen over the 6 calibration runs)
PANELS = [("acc/clean", "clean test accuracy", "raw"),
          ("four/w_e", "W_E Fourier concentration\n(top-5 share)", "raw"),
          ("four/w_u", "W_U Fourier concentration\n(top-5 share)", "raw"),
          ("hs/neur_key", "neurons' key-frequency share\n(uses hindsight)", "raw"),
          ("erank/w_l", "effective rank of W_L\n(relative to memorization)", "rel"),
          ("wd/sqnorm", "sum of squared weights\n(relative to memorization)", "rel")]
fig, axs = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
info = []
for r in RUNS:
    Z = dict(np.load(f"runs/{r}/open_search.npz"))
    X = np.load(f"runs/{r}/open_search_extra.npz")
    Z.update({k: X[k] for k in X.files if k != "step"})
    st = Z["step"].astype(float)
    tg = st[np.argmax(Z["acc/clean"] >= 0.95)]
    tm = st[np.argmax(Z["acc/train"] >= 0.99)]
    x = (st - tm) / (tg - tm)
    info.append((r, tm, tg))
    lab = ("wd 0.3" if "wd0.3" in r else "wd 3") + ", seed " + r.split("_s")[-1] + f" (plateau {int(tg - tm):,} steps)"
    for ax, (k, ttl, mode) in zip(axs.flat, PANELS):
        v = Z[k].astype(float)
        if mode == "rel":
            v = v / v[np.argmax(st >= tm)]
        lw = 1.8 if k == "acc/clean" else 1.3
        ax.plot(x, v, color=COL[r], lw=lw, alpha=0.9, label=lab if k == "acc/clean" else None)
for ax, (k, ttl, mode) in zip(axs.flat, PANELS):
    ax.axvline(0, color=PALM.INK2, ls=":", lw=0.9)
    ax.axvline(1, color=PALM.INK2, ls="--", lw=0.9)
    ax.set_title(ttl, fontsize=9, loc="left")
    ax.set_xlim(-0.1, 1.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if k == "four/w_e":
        ax.axhline(TAU, color=PALM.INK, lw=0.8, ls="-.")
        ax.text(1.28, TAU, "recipe threshold 0.192", fontsize=6.5, ha="right", va="bottom", color=PALM.INK)
for ax in axs[1]:
    ax.set_xlabel("share of the plateau (0 = memorized, 1 = grok)")
axs[0][0].legend(fontsize=6.5, frameon=False, loc="upper left")
header(fig, "Six measures vs share of each run's plateau (memorization = 0, grok = 1)",
       "Held-out runs, p = 113. Each run is stretched by a different amount: its plateau lasts 3,455-9,296 steps at weight decay 3 and "
       "61,805-70,692 at weight decay 0.3, so equal x is the same fraction of that run's own plateau, not the same number of steps. "
       "Dotted = memorized, dashed = grok. Descriptive, post hoc.")
fig.savefig("figures/plateau_scaled.png", dpi=200)
for r, tm, tg in info:
    print(r, "t_mem", int(tm), "t_gen", int(tg), "plateau", int(tg - tm))
