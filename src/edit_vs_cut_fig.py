"""Schematic: LASER rank cut vs W_E Fourier edit, both shown on the SAME toy matrix (Dec 13, presentation only).
ILLUSTRATION, not run data: the toy matrix is 3 Fourier modes over a = 0..112 plus noise, 16 columns.
  cut  (laser.py):  W -> U_k U_k^T W        keep the top-k singular directions of W itself
  edit (train.py):  W_E -> B B^T W_E        B = orthonormal [constant, cos/sin of the K strongest frequencies of W_E]
Both are projections onto a small subspace of the token axis; they differ in where the subspace comes from.

    python src/edit_vs_cut_fig.py  ->  presentation_figures/edit_vs_cut.png (+ .svg)
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import palette as PALM

p, d, k, K = 113, 16, 4, 2
a = np.arange(p)
rng = np.random.default_rng(0)
W = np.zeros((p, d))
for f, amp in [(5, 1.0), (18, 0.8), (27, 0.35)]:
    W += amp * np.outer(np.cos(2 * np.pi * f * a / p), rng.standard_normal(d))
    W += amp * np.outer(np.sin(2 * np.pi * f * a / p), rng.standard_normal(d))
W += 0.55 * rng.standard_normal((p, d))

# LASER-style cut: top-k singular directions
U, S, Vt = np.linalg.svd(W, full_matrices=False)
Wk = (U[:, :k] * S[:k]) @ Vt[:k]
# Fourier edit: constant + cos/sin of the K strongest frequencies (by power of W over the token axis)
fr = np.arange(1, (p - 1) // 2 + 1)
C = np.cos(2 * np.pi * np.outer(a, fr) / p) * np.sqrt(2 / p)
Sn = np.sin(2 * np.pi * np.outer(a, fr) / p) * np.sqrt(2 / p)
power = (C.T @ W) ** 2 + (Sn.T @ W) ** 2
power = power.sum(1)
top = fr[np.argsort(power)[::-1][:K]]
B = np.column_stack([np.ones(p) / np.sqrt(p)] + [C[:, f - 1] for f in top] + [Sn[:, f - 1] for f in top])
WE = B @ (B.T @ W)

vm = np.abs(W).max()
fig = plt.figure(figsize=(13, 7.2), dpi=200)
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1.25, 1.25, 1], hspace=0.55, wspace=0.35, left=0.05, right=0.98, top=0.86,
                      bottom=0.1)
CUTC, EDITC = "#1fa89f", "#e8711c"  # Dec 15: cut uncolored (grey), edit orange, per the post's color key


def heat(ax, M, title):
    ax.imshow(M, aspect="auto", cmap=PALM.DIV, vmin=-vm, vmax=vm, interpolation="nearest")
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("column (d)", fontsize=8)
    ax.set_ylabel("row = number a (0..112)", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([0, 56, 112])


# row 1: cut
heat(fig.add_subplot(gs[0, 0]), W, "matrix W")
ax = fig.add_subplot(gs[0, 1])
ax.bar(np.arange(1, 17), S, color=[CUTC if i < k else PALM.LIGHT for i in range(16)])
ax.set_title(f"its singular values: keep the top k = {k}", fontsize=10, loc="left")
ax.set_xlabel("singular direction", fontsize=8)
ax = fig.add_subplot(gs[0, 2])
for i in range(k):
    ax.plot(a, U[:, i] + 0.35 * (k - 1 - i), color=CUTC, lw=1)
ax.set_title("kept directions: learned from W itself", fontsize=10, loc="left")
ax.set_xlabel("number a", fontsize=8); ax.set_yticks([])
heat(fig.add_subplot(gs[0, 3]), Wk, f"after the cut: rank {k}")
# row 2: edit
heat(fig.add_subplot(gs[1, 0]), W, "same matrix (as W_E)")
ax = fig.add_subplot(gs[1, 1])
ax.bar(fr, power, color=[EDITC if f in top else PALM.LIGHT for f in fr], width=1.0)
ax.set_title(f"its power per frequency: keep the top K = {K}", fontsize=10, loc="left")
ax.set_xlabel("frequency k (1..56)", fontsize=8)
ax = fig.add_subplot(gs[1, 2])
cols = [B[:, 0]] + [B[:, 1 + i] for i in range(2 * K)]
labs = ["constant"] + [f"cos k={f}" for f in top] + [f"sin k={f}" for f in top]
for i, (c, l) in enumerate(zip(cols, labs)):
    ax.plot(a, c + 0.35 * (len(cols) - 1 - i), color=EDITC if i else PALM.INK2, lw=1)
    ax.text(114, 0.35 * (len(cols) - 1 - i), l, fontsize=7, va="center")
ax.set_xlim(0, 135)
ax.set_title("kept directions: fixed cos/sin waves", fontsize=10, loc="left")
ax.set_xlabel("number a", fontsize=8); ax.set_yticks([])
heat(fig.add_subplot(gs[1, 3]), WE, f"after the edit: rank {2 * K + 1}")

fig.text(0.05, 0.965, "LASER rank cut vs W_E Fourier edit: both keep a small subspace; they differ in where it comes from",
         fontsize=13, va="top")
fig.text(0.05, 0.925, "Illustration on a toy 113 x 16 matrix (3 Fourier modes + noise), not run data. In the runs the cut "
         "acts on W_U, W_out or W_L and the edit on W_E (114 x 128; the '=' row is untouched), K = 2-6.",
         fontsize=8.5, color="0.4", va="top")
fig.text(0.05, 0.495, r"LASER cut:   $W \;\rightarrow\; U_k\,U_k^{\top} W$   (top-$k$ singular directions of $W$; "
         r"no retraining, or then keep training)", fontsize=10.5, color=CUTC, va="center")
fig.text(0.05, 0.03, r"Fourier edit:   $W_E \;\rightarrow\; B\,B^{\top} W_E$,   $B = [\,\mathbf{1}/\sqrt{p},\;"
         r"\cos(2\pi k a/p),\;\sin(2\pi k a/p)\,]_{k \in \mathrm{top}\,K}$   (then keep training)",
         fontsize=10.5, color=EDITC, va="center")
out = os.path.join(os.path.dirname(__file__), "..", "presentation_figures", "edit_vs_cut.png")
fig.savefig(out, facecolor="white")
fig.savefig(out[:-4] + ".svg", facecolor="white")
print(out, "top frequencies:", top)
