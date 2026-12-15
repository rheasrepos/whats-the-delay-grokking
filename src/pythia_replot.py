"""Replot figures/pythia_edit.png from runs_pythia/pythia_edit.csv without torch (Dec 15), in the post's color key:
no edit = black, Fourier edit = orange, random subspace = blue, SVD cut = grey (cuts are uncolored)."""
import csv, collections
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = list(csv.DictReader(open("runs_pythia/pythia_edit.csv")))
agg = collections.defaultdict(list)
for r in R: agg[(int(r["step"]), "rand" if r["edit"].startswith("rand") else r["edit"])].append(r)
S = sorted({k[0] for k in agg})
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for e, c, ls, lab in (("none", "#333333", "-", "no edit"), ("fourier", "#e8711c", "-", "Fourier edit"), ("rand", "#1f6fb2", "-", "random subspace"), ("svd", "#8a8a8a", "--", "SVD cut")):
    axs[0].plot(S, [np.mean([float(r["acc_num"]) for r in agg[(s, e)]]) for s in S], "o-", color=c, ls=ls, label=lab)
axs[0].set(xscale="log", xlabel="Pythia-160m training step (log scale)", ylabel="addition accuracy (top answer among 0-98)",
           title="Addition accuracy vs training step, by edit")
axs[0].legend(fontsize=9, frameon=False)
axs[1].plot(S, [float(agg[(s, "none")][0]["periodic_share"]) for s in S], "o-", color="#333333", label="periods 2, 5 and 10")
axs[1].axhline(float(agg[(S[0], "none")][0]["chance_share"]), color="gray", ls=":", label="random subspace of that size")
axs[1].set(xscale="log", xlabel="Pythia-160m training step (log scale)", ylabel="share of number-embedding energy",
           title="Periodic share of number embeddings vs training step")
axs[1].legend(fontsize=9, frameon=False)
for ax in axs:
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig("figures/pythia_edit.png", dpi=180)
print("wrote figures/pythia_edit.png")
