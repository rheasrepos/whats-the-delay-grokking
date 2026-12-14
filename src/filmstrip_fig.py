"""Film-strip visualization across training stages (rows) and weight objects (columns)
for zp113_f03_tf_s0 (base run + ct16 blind SVD cut + ct15b W_E Fourier cut).

Output: figures/filmstrip_zp113_s0.png
"""

import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import palette as PALM  # Dec 13 raddotcom colors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "runs", "zp113_f03_tf_s0")
CT_SVD = os.path.join(ROOT, "runs", "ct16_zp113_f03_tf_s0_f0.5_we_svd")
CT_FOUR = os.path.join(ROOT, "runs", "ct15b_zp113_f03_tf_s0_f0.5_we_four")
OUT_PNG = os.path.join(ROOT, "figures", "filmstrip_zp113_s0.png")

cfg = json.load(open(os.path.join(BASE, "config.json")))
p = cfg["p"]
split = np.load(os.path.join(BASE, "split.npz"))
idx_tr = split["idx_train"]
idx_te = split["idx_test"]
tr_set = set(idx_tr.tolist())
clean_mask = np.array([((idx % p) * p + (idx // p)) not in tr_set for idx in idx_te])
clean_idx = idx_te[clean_mask]
clean_targets = ((clean_idx // p) + (clean_idx % p)) % p

g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
all_a = g.ravel()
all_b = h.ravel()
x_all = torch.tensor(np.stack([all_a, all_b, np.full(p * p, p)], axis=1), dtype=torch.long)

# Dominant key frequency for zp113_f03_tf_s0 (keys = [5, 18, 27, 48])
K0 = 5
tokens = np.arange(p)
phase_color = (K0 * tokens) % p

FRAMES = [
    ("1. Memorization\n(step 500)", os.path.join(BASE, "ckpt_500.pt"), "#666666"),
    ("2. Mid-Plateau\n(step 9,034 | 0.5 t_gen)", os.path.join(BASE, "ckpt_9034.pt"), "#666666"),
    ("3a. Blind SVD Cut\n(W_E, +0 steps)", os.path.join(CT_SVD, "ckpt_9034.pt"), "#3498db"),
    ("3b. W_E Fourier Cut\n(+0 steps)", os.path.join(CT_FOUR, "ckpt_9034.pt"), "#ff8c42"),
    ("3c. W_E Fourier Cut\n(+300 steps)", os.path.join(CT_FOUR, "ckpt_9334.pt"), "#f39c12"),
    ("4. Natural Grok\n(step 17,897 | t_gen)", os.path.join(BASE, "ckpt_17897.pt"), "#666666"),
    ("5. Post-Grok Ref\n(step 39,203)", os.path.join(BASE, "ckpt_39203.pt"), "#333333"),
]


def erank(M):
    s = np.linalg.svd(M, compute_uv=False)
    p_s = (s**2) / max(np.sum(s**2), 1e-30)
    p_s = p_s[p_s > 1e-12]
    return float(np.exp(-np.sum(p_s * np.log(p_s))))


def freq_plane(M, k):
    """Orthonormal 2D basis in R^d spanned by the cos/sin(2*pi*k*t/p) components of M (p x d)."""
    ang = 2.0 * np.pi * k * np.arange(p) / p
    c_vec = np.cos(ang) @ M
    s_vec = np.sin(ang) @ M
    Q, _ = np.linalg.qr(np.stack([c_vec, s_vec], axis=1))
    return Q[:, :2]


# Fix the reference camera planes (from ref checkpoint 39203) so all rows share the same 2D view
ref_sd = torch.load(FRAMES[-1][1], map_location="cpu")
WE_ref = ref_sd["embed.weight"][:p].numpy().astype(np.float64)
WU_ref = ref_sd["unembed.weight"][:p].numpy().astype(np.float64)
P_WE = freq_plane(WE_ref, K0)
P_WU = freq_plane(WU_ref, K0)

# Pick two complementary (quadrature) MLP neurons tuned to frequency K0 at the ref checkpoint
with torch.no_grad():
    ref_model = make_model_from_config(cfg, p).eval()
    ref_model.load_state_dict(ref_sd)
    blk_r = ref_model.blocks[0]
    x_slice = torch.tensor(np.stack([np.zeros(p, int), np.arange(p), np.full(p, p)], axis=1), dtype=torch.long)
    r0 = ref_model.embed(x_slice) + ref_model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a0, _ = blk_r.attn(r0, r0, r0, attn_mask=mask, need_weights=False)
    act_ref = F.relu(blk_r.mlp_in((r0 + a0)[:, -1])).numpy().astype(np.float64)  # (p, 512)
    F_act = np.fft.rfft(act_ref, axis=0)  # (p//2+1, 512)
    pow_k0 = np.abs(F_act[K0]) ** 2
    n1 = int(np.argmax(pow_k0))
    # Pick n2 with strong K0 power and phase ~90 deg from n1
    ph1 = np.angle(F_act[K0, n1])
    score2 = pow_k0 * (np.abs(np.sin(np.angle(F_act[K0]) - ph1)) ** 2)
    score2[n1] = -1.0
    n2 = int(np.argmax(score2))


@torch.no_grad()
def extract_frame(ckpt_path):
    model = make_model_from_config(cfg, p).eval()
    sd = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(sd)
    blk = model.blocks[0]

    WE = sd["embed.weight"][:p].numpy().astype(np.float64)
    WU = sd["unembed.weight"][:p].numpy().astype(np.float64)

    # Attention weight matrices (Q, K, V from in_proj_weight, O from out_proj.weight)
    in_proj = sd["blocks.0.attn.in_proj_weight"].numpy().astype(np.float64)
    d = in_proj.shape[1]
    WQ, WK, WV = in_proj[:d], in_proj[d : 2 * d], in_proj[2 * d :]
    WO = sd["blocks.0.attn.out_proj.weight"].numpy().astype(np.float64)
    attn_specs = {}
    attn_eranks = []
    for name, M in [("Q", WQ), ("K", WK), ("V", WV), ("O", WO)]:
        sv = np.linalg.svd(M, compute_uv=False)
        attn_specs[name] = sv[:32] / max(sv[0], 1e-12)
        attn_eranks.append(erank(M))

    # Forward pass on all (a, b)
    r = model.embed(x_all) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a_out, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    h_pre = (r + a_out)[:, -1]
    mlp_act = F.relu(blk.mlp_in(h_pre)).numpy().astype(np.float64)
    mlp_out = blk.mlp_out(torch.from_numpy(mlp_act.astype(np.float32)))
    logits = model.unembed(h_pre + mlp_out)[:, :p].numpy().astype(np.float64)

    preds = logits[clean_idx].argmax(axis=1)
    clean_acc = float((preds == clean_targets).mean())

    # Slice a=0, b=0..p-1 for the two tracked K0 neurons
    mlp_slice = mlp_act[:p]  # row a=0 is indices 0..p-1
    loop_xy = np.stack([mlp_slice[:, n1], mlp_slice[:, n2]], axis=1)

    # Centered logit surface for c=0
    logits_c = logits - logits.mean(axis=1, keepdims=True)
    surf_c0 = logits_c[:, 0].reshape(p, p)

    WL = WU @ sd["blocks.0.mlp_out.weight"].numpy().astype(np.float64)

    return {
        "WE_proj": (WE - WE.mean(0)) @ P_WE,
        "WE_erank": erank(WE),
        "attn_specs": attn_specs,
        "attn_erank": float(np.mean(attn_eranks)),
        "loop_xy": loop_xy,
        "surf_c0": surf_c0,
        "WL_erank": erank(WL),
        "WU_proj": (WU - WU.mean(0)) @ P_WU,
        "WU_erank": erank(WU),
        "clean_acc": clean_acc,
    }


fig, axes = plt.subplots(
    len(FRAMES),
    5,
    figsize=(17.5, 2.75 * len(FRAMES)),
    gridspec_kw={"wspace": 0.24, "hspace": 0.28},
)

col_titles = [
    f"$W_E$ (Input Embeddings)\nFixed $k={K0}$ plane (113 tokens)",
    "Attention ($W_{Q,K,V,O}$)\nNormalized singular values (top 32)",
    f"$W_{{in}}$ & MLP Neurons\nTracked $k={K0}$ pair (n{n1}, n{n2}), a=0",
    "$W_{out}$ / $W_L$ Logit Surface\nLogit(c=0) over (a, b)",
    f"$W_U$ (Unembedding)\nFixed $k={K0}$ plane (113 answers)",
]

attn_colors = {"Q": "#45b7d1", "K": "#4ecdc4", "V": "#feca57", "O": "#9b59b6"}
order_k0 = np.argsort(phase_color)

for r_idx, (label, path, accent) in enumerate(FRAMES):
    print(f"Processing row {r_idx + 1}/{len(FRAMES)}: {label.splitlines()[0]} ...", flush=True)
    d = extract_frame(path)

    # Col 0: W_E fixed k=5 plane
    ax = axes[r_idx, 0]
    xy = d["WE_proj"]
    ax.plot(xy[order_k0, 0], xy[order_k0, 1], color="#bbbbbb", lw=0.6, zorder=1)
    ax.scatter(xy[:, 0], xy[:, 1], c=phase_color, cmap="hsv", s=18, edgecolors="none", zorder=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylabel(
        f"{label}\nclean acc: {d['clean_acc']:.2f}",
        fontsize=9.2,
        fontweight="bold",
        color=accent,
        rotation=0,
        labelpad=14,
        va="center",
        ha="right",
    )
    ax.text(
        0.03,
        0.95,
        f"erank={d['WE_erank']:.1f}",
        transform=ax.transAxes,
        fontsize=7.5,
        va="top",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5),
    )

    # Col 1: Attention singular-value spectra
    ax = axes[r_idx, 1]
    xs = np.arange(1, 33)
    for name in ("Q", "K", "V", "O"):
        ax.plot(xs, d["attn_specs"][name], label=f"W_{name}", color=attn_colors[name], lw=1.4, alpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(1, 32)
    ax.tick_params(labelsize=7)
    if r_idx == 0:
        ax.legend(fontsize=6.5, ncol=2, loc="upper right", frameon=True, framealpha=0.85)
    if r_idx < len(FRAMES) - 1:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("Singular value index", fontsize=7.5)
    ax.text(
        0.04,
        0.12,
        f"mean erank={d['attn_erank']:.1f}",
        transform=ax.transAxes,
        fontsize=7.5,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5),
    )

    # Col 2: Tracked MLP neuron-pair loop (a=0, b=0..p-1)
    ax = axes[r_idx, 2]
    lxy = d["loop_xy"]
    ax.plot(lxy[order_k0, 0], lxy[order_k0, 1], color="#bbbbbb", lw=0.7, zorder=1)
    ax.scatter(lxy[:, 0], lxy[:, 1], c=phase_color, cmap="hsv", s=16, edgecolors="none", zorder=2)
    ax.set_xticks([])
    ax.set_yticks([])

    # Col 3: Logit(c=0) surface over (a, b)
    ax = axes[r_idx, 3]
    vmax = max(np.percentile(np.abs(d["surf_c0"]), 99), 1e-3)
    ax.imshow(d["surf_c0"], cmap=PALM.DIV, vmin=-vmax, vmax=vmax, origin="lower", aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.03,
        0.95,
        f"erank(W_L)={d['WL_erank']:.1f}",
        transform=ax.transAxes,
        fontsize=7.5,
        va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5),
    )

    # Col 4: W_U fixed k=5 plane
    ax = axes[r_idx, 4]
    uxy = d["WU_proj"]
    ax.plot(uxy[order_k0, 0], uxy[order_k0, 1], color="#bbbbbb", lw=0.6, zorder=1)
    ax.scatter(uxy[:, 0], uxy[:, 1], c=phase_color, cmap="hsv", s=18, edgecolors="none", zorder=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.03,
        0.95,
        f"erank={d['WU_erank']:.1f}",
        transform=ax.transAxes,
        fontsize=7.5,
        va="top",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5),
    )

    # Highlight intervention rows
    if r_idx in (2, 3, 4):
        for c_idx in range(5):
            for sp in axes[r_idx, c_idx].spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(2.0)

for c_idx, title in enumerate(col_titles):
    axes[0, c_idx].set_title(title, fontsize=10.2, fontweight="bold", pad=10)

fig.suptitle(
    "Embeddings, attention spectra, MLP neurons, logit surface and unembedding vs training time and rank cut, run zp113_f03_tf_s0",
    fontsize=13,
    fontweight="bold",
    y=0.992,
    x=0.01,
    ha="left",
)
fig.text(0.01, 0.972, "One row per checkpoint or cut (labels at left, with clean test accuracy); one column per part of the model (titles at top). "
         "p = 113, weight decay 1, K = 4 key frequencies [5, 18, 27, 48]. Descriptive.", fontsize=9, color="gray", ha="left")
plt.subplots_adjust(left=0.175, right=0.985, top=0.935, bottom=0.035)
plt.savefig(OUT_PNG, dpi=180)
print(f"Saved {OUT_PNG}")
