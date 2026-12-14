"""Schematic of the transformer in src/model.py, with the matrices each slide changes or measures highlighted.
Presentation only (Dec 13): no data, no results. Boxes follow model.py: embed (W_E) + pos -> attention
(nn.MultiheadAttention: W_Q, W_K, W_V packed in in_proj, W_O = out_proj) -> residual -> mlp_in (W_in) -> ReLU
(d_mlp neurons) -> mlp_out (W_out) -> residual -> unembed (W_U) at the '=' position. W_L = W_U W_out.

    python src/arch_diagram.py   ->  presentation_figures/keys/key_<name>.png
"""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

CHANGED, MEASURED, PLAIN, EDGE, STREAM = "#e66101", "#3b7dd8", "#f2f2f2", "#8a8a8a", "#4d4d4d"
OUT = os.path.join(os.path.dirname(__file__), "..", "presentation_figures", "keys")
NAMES = ["W_E", "W_QKV", "W_O", "W_in", "neurons", "W_out", "W_U"]

VARIANTS = {
    # name: (title, changed, measured, W_L role)
    "plain": ("1-layer transformer (src/model.py): d_model 128, 4 heads, 512 MLP neurons", [], [], None),
    "read_we": ("read W_E (circle figure)", [], ["W_E"], None),
    "train_all": ("plain training: every matrix trained", [], NAMES, None),
    "cut": ("LASER cut: W_U, W_out or W_L to rank k, no retraining", ["W_U", "W_out"], [], "changed"),
    "cut_measure": ("LASER cut, then read rest share (neurons) and effective rank of W_L",
                    ["W_U", "W_out"], ["neurons"], "changed"),
    "cut_train": ("cut W_U, W_out or W_L, then keep training", ["W_U", "W_out"], [], "changed"),
    "neurons": ("measured: MLP neurons (redundancy, rest share)", [], ["neurons"], None),
    "open_search": ("open search: ~48 measures; passed = Fourier of W_E, W_U; eff. rank of W_L",
                    [], ["W_E", "W_U"], "measured"),
    "grad_we": ("measured: gradient on W_E", [], ["W_E"], None),
    "edit": ("edit: project W_E onto K Fourier frequencies, then keep training", ["W_E"], [], None),
    "holdzero": ("hold or zero W_E's key (or random) part during training", ["W_E"], [], None),
    "edit_trace": ("edit W_E; then read Fourier of W_U and eff. rank of W_L", ["W_E"], ["W_U"], "measured"),
    "all_weights": ("all weights at once (loss surface, mode connectivity)", NAMES, [], None),
}


def _col(n, changed, measured):
    return CHANGED if n in changed else MEASURED if n in measured else PLAIN


def _box(ax, x, y, w, h, label, fc, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc,
                                ec=EDGE if fc == PLAIN else fc, lw=0.9))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
            color="black" if fc == PLAIN else "white")


def _arrow(ax, xy, xytext, color=STREAM, lw=1.0):
    ax.annotate("", xy=xy, xytext=xytext, arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, mutation_scale=7,
                                                          shrinkA=0, shrinkB=0))


def _plus(ax, x, y):
    ax.add_patch(plt.Circle((x, y), 0.17, fc="white", ec=STREAM, lw=1.0, zorder=3))
    ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=9, zorder=4)


def draw(name, title, changed, measured, wl):
    fig, ax = plt.subplots(figsize=(11.0, 4.6), dpi=300)
    ax.set_xlim(-0.2, 14.0)
    ax.set_ylim(-0.9, 5.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ys = 0.9  # residual stream at the '=' position
    # inputs and embedding
    ax.text(0.0, ys, "a, b, =", ha="left", va="center", fontsize=7.5)
    _arrow(ax, (1.05, ys), (0.75, ys))
    _box(ax, 1.05, ys - 0.45, 1.2, 0.9, "W_E\n+ pos", _col("W_E", changed, measured))
    # residual stream
    ax.plot([2.25, 11.0], [ys, ys], color=STREAM, lw=2.0, solid_capstyle="round", zorder=1)
    ax.text(2.4, ys - 0.32, "residual stream", fontsize=6.5, color="0.4", ha="left", va="top")
    # attention: 4 heads, then W_O, added back at '+'
    c = _col("W_QKV", changed, measured)
    hx, hw, hh = 3.0, 1.9, 0.48
    ax.plot([2.7, 2.7], [ys, 1.85 + 3 * 0.62 + hh / 2], color=STREAM, lw=1.0)
    for i in range(4):
        y = 1.85 + i * 0.62
        _arrow(ax, (hx, y + hh / 2), (2.7, y + hh / 2))
        _box(ax, hx, y, hw, hh, f"head {4 - i}: W_Q W_K W_V", c, fs=5.8)
        _arrow(ax, (5.4, 2.0 + 1.5 * 0.62 + 0.05 + (i - 1.5) * 0.18), (hx + hw, y + hh / 2), lw=0.8)
    ax.text(hx + hw / 2, 1.85 + 4 * 0.62 + 0.05, "attention (4 heads, 32 dims each)\nreads a, b, =; writes at =",
            ha="center", va="bottom", fontsize=6.3, color="0.35")
    _box(ax, 5.4, 2.35, 0.8, 1.2, "W_O", _col("W_O", changed, measured))
    ax.plot([6.2, 6.55], [2.95, 2.95], color=STREAM, lw=1.0)
    _arrow(ax, (6.55, ys + 0.17), (6.55, 2.95))
    _plus(ax, 6.55, ys)
    # MLP: branch up, W_in -> ReLU neurons -> W_out, added back at '+'
    ax.plot([7.0, 7.0], [ys, 2.95], color=STREAM, lw=1.0)
    _arrow(ax, (7.3, 2.95), (7.0, 2.95))
    _box(ax, 7.3, 2.5, 0.8, 0.9, "W_in", _col("W_in", changed, measured))
    _arrow(ax, (8.4, 2.95), (8.1, 2.95))
    _box(ax, 8.4, 2.4, 1.35, 1.1, "ReLU\n512 neurons", _col("neurons", changed, measured))
    _arrow(ax, (10.05, 2.95), (9.75, 2.95))
    _box(ax, 10.05, 2.5, 0.85, 0.9, "W_out", _col("W_out", changed, measured))
    ax.text(8.95, 3.62, "MLP", ha="center", va="bottom", fontsize=6.5, color="0.35")
    ax.plot([10.9, 11.2], [2.95, 2.95], color=STREAM, lw=1.0)
    _arrow(ax, (11.2, ys + 0.17), (11.2, 2.95))
    _plus(ax, 11.2, ys)
    # unembedding at '='
    ax.plot([11.37, 11.6], [ys, ys], color=STREAM, lw=2.0)
    _box(ax, 11.6, ys - 0.45, 0.9, 0.9, "W_U", _col("W_U", changed, measured))
    _arrow(ax, (13.05, ys), (12.5, ys))
    ax.text(13.1, ys, "logits\n(113)", ha="left", va="center", fontsize=7)
    # W_L = W_U W_out
    bc = CHANGED if wl == "changed" else MEASURED if wl == "measured" else "0.55"
    ax.annotate("", xy=(12.05, ys + 0.47), xytext=(10.9, 2.75),
                arrowprops=dict(arrowstyle="-", lw=1.6 if wl else 0.8, color=bc, ls="--",
                                connectionstyle="arc3,rad=-0.35"))
    ax.text(12.2, 2.35, "W_L = W_U W_out", ha="left", va="center", fontsize=6.8, color=bc if wl else "0.45")
    ax.text(-0.15, 5.85, title, ha="left", va="top", fontsize=8.5)
    if changed or measured or wl:
        ax.text(-0.15, -0.75, "orange = changed      blue = measured", ha="left", va="center", fontsize=6.3, color="0.35")
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"key_{name}.png")
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    fig.savefig(p[:-4] + ".svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


if __name__ == "__main__":
    for k, v in VARIANTS.items():
        print(draw(k, *v))
