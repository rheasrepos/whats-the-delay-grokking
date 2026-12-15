"""Redraw figures/grad57.png from the saved runs/<base>/grad57.npz (no torch, no recompute). Same plot as src/grad57.py.
    python src/grad57_plot.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figstyle import header
BASES = ["zp113_f03_tf_s3", "zp113_f03_tf_s4", "zp113_f03_tf_s5", "zp113_f03_wd3_s3", "zp113_f03_wd3_s4", "zp113_f03_wd3_s5"]
RUN_COLORS = {"tf_s3": "#4ecdc4", "tf_s4": "#ff8c42", "tf_s5": "#4caf3f", "wd3_s3": "#3498db", "wd3_s4": "#9b59b6", "wd3_s5": "#e74c3c"}
curves = {}
for b in BASES:
    z = np.load(f"runs/{b}/grad57.npz")
    curves[b] = (z["step"] / float(z["t_gen"]), z["grad_share"], z["update_share"], z["weight_share"], float(z["baseline"]))
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for b, (xs, g, u, w, base) in curves.items():
    lab = b.replace("zp113_f03_", "")
    for ax, v in zip(axs, (g, u, w)):
        ax.plot(xs, v, lw=1, label=lab, color=RUN_COLORS[lab])
for ax, ttl in zip(axs, ("gradient of the training loss on W_E", "actual change of W_E between checkpoints", "W_E itself")):
    ax.axvline(1, color="gray", ls=":", lw=1)
    ax.axhline(np.mean([c[4] for c in curves.values()]), color="gray", lw=0.8, ls="--")
    ax.set(xscale="log", xlabel="training step / clean grok step (log scale; 1 = the grok, dotted)")
    ax.set_title(f"{ttl}:\nshare in the circuit's subspace vs training time", fontsize=10)
axs[0].set_ylabel("share of squared norm in the\nconstant + key-frequency subspace (0-1)")
axs[0].legend(fontsize=7, title="base run", title_fontsize=7)
header(fig, "Share of W_E's gradient, actual update and weights that lies in the final circuit's subspace vs training time, 6 fresh base runs",
       "Subspace = constant + cos/sin of the key frequencies the run ends with (hindsight). Dashed = the share a random subspace of that size would hold, (2K+1)/p. Descriptive.")
fig.savefig("figures/grad57.png", dpi=160, bbox_inches="tight")
print("wrote figures/grad57.png from saved npz")
