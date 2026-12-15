"""Replot figures/barlow_r.png from the cached runs/<r>/barlow_r.npz (Dec 15; no torch needed). Same data and layout as
src/barlow_r.py; only the y-axis label is shortened so it no longer runs off the figure. Style only."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import palette  # noqa: F401  (applies the shared palette, as the other blog figures)
from figstyle import header
EXPLORE = ["zp113_f03_tf_s0", "zp113_f03_tf_s1", "zp113_f03_tf_s2", "zp97_f03_tf_s0", "zp97_f03_tf_s1", "zp97_f03_tf_s2"]
HOLD = ["zp113_f03_wd0.3_s0", "zp113_f03_wd0.3_s1", "zp113_f03_wd0.3_s2", "zp113_f03_wd3_s0", "zp113_f03_wd3_s1", "zp113_f03_wd3_s2"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (grp, names) in zip(axs, (("explore", EXPLORE), ("held-out", HOLD))):
    for b in names:
        r = np.load(f"runs/{b}/barlow_r.npz")
        ax.plot(r["step"] / float(r["t_gen"]), r["R"], color="#1fa89f", lw=1.2, alpha=0.8)
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xlim(0, 1.6)
    ax.set_xlabel("training step / clean grok step (1 = the grok, dashed)")
    ax.set_title(f"{grp} runs", fontsize=10)
    pass  # Dec 15: one grey line per run, no legend
axs[0].set_ylabel("neuron redundancy R\n(mean squared correlation)")
header(fig, "Neuron redundancy R vs training time, explore and held-out base runs",
       "One line per run; R = mean squared correlation between MLP neuron activations over the input grid. Pre-registered (rule 26): R was predicted to fall at the grok.")
fig.savefig("figures/barlow_r.png", dpi=160, bbox_inches="tight")
print("wrote figures/barlow_r.png")
