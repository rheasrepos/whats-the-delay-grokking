"""Rule 54 (Dec 1; DESCRIPTIVE; saved checkpoints only): are the singular directions beyond 2K Fourier modes at non-key
frequencies? (TA midterm feedback, Nov 17.)   python src/svdirs54.py -> notes/svdirs54.md, figures/svdirs54.png  (torch)

Runs: the 12 base runs in notes/key_check.md (key sets and K from there), at the reference checkpoint (laser.npz ref_step).
Matrices: W_U (p x d) and W_L = W_U W_out (p x d_mlp). For each left singular direction u_i (a vector over the p output
tokens), i = 1..24: its energy over the token-axis Fourier modes (constant, and each frequency k = cos + sin pair):
  key      share at the run's key frequencies
  top_nk   share at its single strongest NON-key frequency
  rest     everything else (constant + all other non-key frequencies)
Reported per run and matrix: medians over i <= 2K and over 2K < i <= 24, the count of directions 2K+1..24 with
top_nk >= 0.5, and which non-key frequencies those are. No pass mark.
"""

import glob, json, os, re
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

KEYS = {}
for line in open("notes/key_check.md"):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]


def shares(u, p, key):
    P = np.abs(np.fft.fft(u)) ** 2
    tot = P.sum()
    per = np.array([P[k] + P[p - k] for k in range(1, (p - 1) // 2 + 1)]) / tot
    ks = np.arange(1, (p - 1) // 2 + 1)
    isk = np.isin(ks, key)
    nk = np.where(isk, 0, per)
    j = int(np.argmax(nk))
    return per[isk].sum(), nk[j], int(ks[j])


out = [
    "# Rule 54: what are the singular directions beyond 2K? (DESCRIPTIVE; src/svdirs54.py)",
    "",
    "Shares of each left singular direction's token-axis Fourier energy. Medians over directions.",
    "",
    "| run | matrix | K | i <= 2K: key / top non-key | 2K < i <= 24: key / top non-key / rest | directions 2K+1..24 with top non-key >= 0.5 | those frequencies |",
    "|---|---|---|---|---|---|---|",
]
curves = {"W_U": [], "W_L": []}
for d in sorted(glob.glob("runs/zp113_f03_*") + glob.glob("runs/zp97_f03_*")):
    name = os.path.basename(d)
    if name not in KEYS or not os.path.exists(f"{d}/laser.npz"):
        continue
    p = json.load(open(f"{d}/config.json"))["p"]
    key = KEYS[name]
    K = len(key)
    ref = int(np.load(f"{d}/laser.npz")["ref_step"])
    sd = torch.load(f"{d}/ckpt_{ref}.pt", map_location="cpu")
    WU = sd["unembed.weight"].double().numpy()
    WL = WU @ sd["blocks.0.mlp_out.weight"].double().numpy()
    for mn, W in (("W_U", WU), ("W_L", WL)):
        U, S, _ = np.linalg.svd(W, full_matrices=False)
        R = [shares(U[:, i], p, key) for i in range(24)]
        a = np.array([[r[0], r[1]] for r in R])
        lo, hi = a[: 2 * K], a[2 * K :]
        strong = [(i + 1, R[i][2]) for i in range(2 * K, 24) if R[i][1] >= 0.5]
        out.append(
            f"| {name} | {mn} | {K} | {np.median(lo[:, 0]):.2f} / {np.median(lo[:, 1]):.2f} | "
            f"{np.median(hi[:, 0]):.2f} / {np.median(hi[:, 1]):.2f} / {np.median(1 - hi.sum(1)):.2f} | {len(strong)}/{24 - 2 * K} | "
            f"{sorted(set(f for _, f in strong)) if strong else '-'} |"
        )
        curves[mn].append((K, a))
        print(out[-1], flush=True)
open("notes/svdirs54.md", "w").write("\n".join(out) + "\n")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (mn, cs) in zip(axs, curves.items()):
    for K, a in cs:
        x = np.arange(1, 25) / (2 * K)
        ax.plot(x, a[:, 0], color="#257de0", lw=0.9, alpha=0.6)
        ax.plot(x, a[:, 1], color="#f47230", lw=0.9, alpha=0.6)
    ax.axvline(1, color="#8a8a8a", ls=":")
    ax.set(xlabel="singular direction index / 2K (1 = the circuit's size, dotted)", title=f"{mn}: Fourier shares vs singular direction index")
axs[0].set_ylabel("share of the direction's token-axis Fourier energy (0-1)")
axs[0].plot([], [], color="#257de0", label="key frequencies")
axs[0].plot([], [], color="#f47230", label="strongest non-key frequency")
axs[0].legend(frameon=False, fontsize=8)
header(fig, "Fourier content of each singular direction vs its index, W_U and W_L, 6 base runs",
       "Blue: energy in the key frequencies; orange: in the single strongest non-key frequency. One pair of lines per run; the first 24 left singular directions. Descriptive (rule 54).")
fig.savefig("figures/svdirs54.png", dpi=200, bbox_inches="tight")
print("wrote notes/svdirs54.md and figures/svdirs54.png")
