"""Schematic of the transformer in src/model.py, with the matrices each slide changes or measures highlighted.
Presentation only (Dec 13): no data, no results. Matrices are drawn as grids with their shapes (rows x columns of the
nn.Linear / nn.Embedding weight), colored with the per-matrix palette of src/summary_figs.py (CUT_COLORS).
Flow follows model.py: embed (W_E) + pos -> attention (nn.MultiheadAttention, 4 heads of 32 dims: W_Q, W_K, W_V packed
in in_proj; W_O = out_proj) -> residual add -> mlp_in (W_in) -> ReLU (512 neurons) -> mlp_out (W_out) -> residual add
-> unembed (W_U) at the '=' position. W_L = W_U W_out. Insets sketch the operation (rank-k cut, Fourier edit, hold/zero).

    python src/arch_diagram.py   ->  presentation_figures/keys/key_<name>.png (+ .svg)
"""
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

# per-matrix colors: src/summary_figs.py CUT_COLORS; attention and W_O are not plotted there, so grey
MC = {"W_E": "#e87ba4", "W_in": "#eda100", "W_out": "#2a78d6", "W_U": "#eb6834", "W_L": "#1baf7a",
      "W_QKV": "#8c8c8c", "W_O": "#8c8c8c", "neurons": "#8c8c8c"}
STREAM, GREY = "#4d4d4d", "#bdbdbd"
OUT = os.path.join(os.path.dirname(__file__), "..", "presentation_figures", "keys")
NAMES = ["W_E", "W_QKV", "W_O", "W_in", "neurons", "W_out", "W_U"]

VARIANTS = {
    # name: (title, changed, measured, W_L role, inset)
    "plain": ("1-layer transformer (src/model.py): d_model 128, 4 heads, 512 MLP neurons", [], [], None, None),
    "read_we": ("read W_E (circle figure)", [], ["W_E"], None, None),
    "train_all": ("plain training: every matrix trained", [], NAMES, None, None),
    "cut": ("LASER cut: W_U, W_out or W_L to rank k, no retraining", ["W_U", "W_out"], [], "changed", "svd"),
    "cut_measure": ("LASER cut, then read rest share (neurons) and effective rank of W_L",
                    ["W_U", "W_out"], ["neurons"], "changed", "svd"),
    "cut_train": ("cut W_U, W_out or W_L to rank k, then keep training", ["W_U", "W_out"], [], "changed", "svd"),
    "neurons": ("measured: MLP neurons (redundancy, rest share)", [], ["neurons"], None, None),
    "open_search": ("open search: ~48 measures; passed = Fourier of W_E, W_U; eff. rank of W_L",
                    [], ["W_E", "W_U"], "measured", None),
    "grad_we": ("measured: gradient on W_E", [], ["W_E"], None, None),
    "edit": ("edit: project W_E onto K Fourier frequencies, then keep training", ["W_E"], [], None, "fourier"),
    "holdzero": ("hold or zero W_E's key (or random) part during training", ["W_E"], [], None, "holdzero"),
    "edit_trace": ("edit W_E; then read Fourier of W_U and eff. rank of W_L", ["W_E"], ["W_U"], "measured", "fourier"),
    "all_weights": ("all weights at once (loss surface, mode connectivity)", NAMES, [], None, None),
}


def matrix(ax, x, y, w, h, color, focus, measured=False, nr=6, nc=6, label=None, dims=None, tag=None):
    """A matrix as a grid. focus: full color; otherwise a faint tint. measured: hatched."""
    a = 0.85 if focus else 0.16
    ax.add_patch(Rectangle((x, y), w, h, fc=color, alpha=a, ec="none", zorder=2))
    if measured and focus:
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="white", hatch="////", lw=0, zorder=3))
    for i in range(1, nc):
        ax.plot([x + w * i / nc] * 2, [y, y + h], color="white" if focus else color, lw=0.4, alpha=0.9, zorder=3)
    for j in range(1, nr):
        ax.plot([x, x + w], [y + h * j / nr] * 2, color="white" if focus else color, lw=0.4, alpha=0.9, zorder=3)
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=color if focus else GREY, lw=1.6 if focus else 0.7, zorder=4))
    if label:
        ax.text(x + w / 2, y + h + 0.06, label, ha="center", va="bottom", fontsize=7.5,
                color="black" if focus else "0.35", fontweight="bold" if focus else "normal")
    if dims:
        ax.text(x + w / 2, y - 0.06, dims, ha="center", va="top", fontsize=5.5, color="0.45")
    if tag:
        ax.text(x + w / 2, y + h / 2, tag, ha="center", va="center", fontsize=6, color="white", fontweight="bold",
                zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc=color, ec="none"))


def arrow(ax, xy, xytext, lw=1.0, color=STREAM):
    ax.annotate("", xy=xy, xytext=xytext, arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, mutation_scale=7,
                                                          shrinkA=0, shrinkB=0), zorder=1)


def plus(ax, x, y):
    ax.add_patch(Circle((x, y), 0.15, fc="white", ec=STREAM, lw=1.0, zorder=5))
    ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=8, zorder=6)


def inset_svd(ax, x0, y0, color):
    ax.text(x0, y0 + 1.15, "rank-k cut (LASER):  W  =  U Σ Vᵀ,  keep the top k singular directions, drop the rest",
            fontsize=6.8, va="bottom")
    n, k, s = 8, 2, 0.12
    matrix(ax, x0, y0, n * s, n * s, color, True, nr=n, nc=n, dims="W (W_U, W_out or W_L)")
    ax.text(x0 + n * s + 0.18, y0 + n * s / 2, "≈", fontsize=11, ha="center", va="center")
    xu = x0 + n * s + 0.36
    for c in range(n):  # U: columns
        col = color if c < k else GREY
        ax.add_patch(Rectangle((xu + c * s, y0), s, n * s, fc=col, alpha=0.85 if c < k else 0.35, ec="white", lw=0.4))
    ax.text(xu + n * s / 2, y0 - 0.06, "U (columns)", ha="center", va="top", fontsize=5.5, color="0.45")
    xs = xu + n * s + 0.15
    for c in range(n):  # Sigma diagonal
        col = color if c < k else GREY
        ax.add_patch(Rectangle((xs + c * s, y0 + (n - 1 - c) * s), s, s, fc=col, alpha=0.85 if c < k else 0.35,
                               ec="white", lw=0.4))
    ax.add_patch(Rectangle((xs, y0), n * s, n * s, fc="none", ec=GREY, lw=0.5))
    ax.text(xs + n * s / 2, y0 - 0.06, "Σ (singular values)", ha="center", va="top", fontsize=5.5, color="0.45")
    xv = xs + n * s + 0.15
    for r in range(n):  # V^T: rows
        col = color if r < k else GREY
        ax.add_patch(Rectangle((xv, y0 + (n - 1 - r) * s), n * s, s, fc=col, alpha=0.85 if r < k else 0.35,
                               ec="white", lw=0.4))
    ax.text(xv + n * s / 2, y0 - 0.06, "Vᵀ (rows)", ha="center", va="top", fontsize=5.5, color="0.45")
    ax.text(xv + n * s + 0.2, y0 + n * s / 2, "colored = kept (k)\ngrey = set to 0", fontsize=6, va="center",
            color="0.3")


def _waves(ax, x0, y0, w, h, freqs, color, lw=1.0, noise=0.0, seed=0):
    a = np.linspace(0, 1, 113)
    v = sum(np.cos(2 * np.pi * f * a + 0.7 * i) for i, f in enumerate(freqs)) / max(1, len(freqs))
    if noise:
        v = 0.45 * v + noise * np.random.default_rng(seed).standard_normal(a.size)
    v = (v - v.min()) / (v.max() - v.min() + 1e-9)
    ax.plot(x0 + a * w, y0 + 0.1 * h + 0.8 * h * v, color=color, lw=lw)
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=GREY, lw=0.5))


def inset_fourier(ax, x0, y0, color):
    ax.text(x0, y0 + 1.15, "Fourier edit: each column of W_E, read over a = 0 .. 112, is replaced by its best fit from"
            " the constant + cos/sin of K frequencies", fontsize=6.8, va="bottom")
    _waves(ax, x0, y0, 1.6, 0.9, [3, 7], GREY, lw=0.8, noise=0.35, seed=1)
    ax.text(x0 + 0.8, y0 - 0.06, "one column of W_E before (vs a)", ha="center", va="top", fontsize=5.5, color="0.45")
    arrow(ax, (x0 + 2.25, y0 + 0.45), (x0 + 1.75, y0 + 0.45))
    _waves(ax, x0 + 2.4, y0, 1.6, 0.9, [3, 7], color, lw=1.3)
    ax.text(x0 + 3.2, y0 - 0.06, "after: constant + K frequencies", ha="center", va="top", fontsize=5.5, color="0.45")
    for i, f in enumerate([3, 7]):
        _waves(ax, x0 + 4.3 + i * 0.95, y0 + 0.15, 0.8, 0.6, [f], color, lw=0.9)
        ax.text(x0 + 4.7 + i * 0.95, y0 + 0.08, f"frequency k = {f}" if i == 0 else f"k = {f}", ha="center",
                va="top", fontsize=5.3, color="0.45")
    ax.text(x0 + 6.3, y0 + 0.45, "(illustration; K = 2-6 in the runs)", fontsize=5.5, va="center", color="0.45")


def inset_holdzero(ax, x0, y0, color):
    ax.text(x0, y0 + 1.15, "hold / zero: split W_E into its key-frequency part and the rest; after every training step"
            " reset the key part (hold) or set it to 0 (zero)", fontsize=6.8, va="bottom")
    _waves(ax, x0, y0, 1.6, 0.9, [3, 7], GREY, lw=0.8, noise=0.35, seed=1)
    ax.text(x0 + 0.8, y0 - 0.06, "W_E (one column)", ha="center", va="top", fontsize=5.5, color="0.45")
    ax.text(x0 + 1.85, y0 + 0.45, "=", fontsize=11, ha="center", va="center")
    _waves(ax, x0 + 2.1, y0, 1.6, 0.9, [3, 7], color, lw=1.3)
    ax.text(x0 + 2.9, y0 - 0.06, "key part (finished run's keys)", ha="center", va="top", fontsize=5.5, color="0.45")
    ax.text(x0 + 3.95, y0 + 0.45, "+", fontsize=11, ha="center", va="center")
    _waves(ax, x0 + 4.2, y0, 1.6, 0.9, [], GREY, lw=0.8, noise=0.5, seed=2)
    ax.text(x0 + 5.0, y0 - 0.06, "rest", ha="center", va="top", fontsize=5.5, color="0.45")
    ax.text(x0 + 6.1, y0 + 0.45, "control: the same for a\nrandom part of equal size", fontsize=6, va="center",
            color="0.3")


def draw(name, title, changed, measured, wl, inset):
    tall = inset is not None
    fig, ax = plt.subplots(figsize=(11.0, 5.6 if tall else 4.2), dpi=300)
    ax.set_xlim(-0.2, 12.6)
    ax.set_ylim(-2.4 if tall else -0.5, 5.3)
    ax.set_aspect("equal")
    ax.axis("off")
    foc = lambda n: n in changed or n in measured
    ys = 0.9
    ax.text(-0.1, ys, "a, b, =", ha="left", va="center", fontsize=7.5)
    arrow(ax, (0.95, ys), (0.62, ys))
    matrix(ax, 0.95, ys - 0.4, 0.8, 0.8, MC["W_E"], foc("W_E"), "W_E" in measured, label="W_E (+ pos)",
           dims="114 x 128", tag=("HOLD / ZERO" if inset == "holdzero" else "EDIT") if "W_E" in changed and len(changed) == 1 else None)
    ax.plot([1.75, 10.2], [ys, ys], color=STREAM, lw=2.0, solid_capstyle="round", zorder=1)
    ax.text(1.9, ys - 0.22, "residual stream (at '=')", fontsize=6, color="0.4", ha="left", va="top")
    # attention: 4 heads x (W_Q, W_K, W_V), each 32 x 128
    ax.plot([2.2, 2.2], [ys, 4.15], color=STREAM, lw=1.0, zorder=1)
    for i in range(4):
        yh = 2.0 + i * 0.6
        arrow(ax, (2.6, yh + 0.17), (2.2, yh + 0.17))
        ax.text(2.4, yh + 0.24, f"h{4 - i}", fontsize=5.5, ha="center", va="bottom", color="0.4")
        for j, q in enumerate("QKV"):
            matrix(ax, 2.6 + j * 0.5, yh, 0.42, 0.34, MC["W_QKV"], foc("W_QKV"), "W_QKV" in measured, nr=2, nc=4)
            if i == 3:
                ax.text(2.81 + j * 0.5, yh + 0.4, f"W_{q}", ha="center", va="bottom", fontsize=6.3)
        arrow(ax, (4.25, 2.95 + (i - 1.5) * 0.12), (4.1, yh + 0.17), lw=0.7)
    ax.text(3.3, 4.65, "attention: 4 heads (32 dims each), reads a, b, = ; writes at =", ha="center", va="bottom",
            fontsize=6, color="0.35")
    ax.text(3.35, 1.88, "each 32 x 128", ha="center", va="top", fontsize=5.5, color="0.45")
    matrix(ax, 4.25, 2.55, 0.8, 0.8, MC["W_O"], foc("W_O"), "W_O" in measured, label="W_O", dims="128 x 128")
    ax.plot([5.05, 5.45], [2.95, 2.95], color=STREAM, lw=1.0)
    arrow(ax, (5.45, ys + 0.15), (5.45, 2.95))
    plus(ax, 5.45, ys)
    # MLP
    ax.plot([5.85, 5.85], [ys, 2.95], color=STREAM, lw=1.0, zorder=1)
    arrow(ax, (6.05, 2.95), (5.85, 2.95))
    matrix(ax, 6.05, 2.15, 0.5, 1.6, MC["W_in"], foc("W_in"), "W_in" in measured, nr=10, nc=3, label="W_in",
           dims="512 x 128")
    arrow(ax, (6.95, 2.95), (6.6, 2.95))
    matrix(ax, 6.95, 2.15, 0.16, 1.6, MC["neurons"], foc("neurons"), "neurons" in measured, nr=10, nc=1)
    ax.text(7.03, 2.08, "ReLU\n512\nneurons", ha="center", va="top", fontsize=6,
            fontweight="bold" if foc("neurons") else "normal")
    arrow(ax, (7.35, 2.95), (7.15, 2.95))
    matrix(ax, 7.35, 2.7, 1.6, 0.5, MC["W_out"], foc("W_out"), "W_out" in measured, nr=3, nc=10, label="W_out",
           dims="128 x 512", tag="CUT" if "W_out" in changed else None)
    ax.text(7.3, 4.65, "MLP", ha="center", va="bottom", fontsize=6, color="0.35")
    ax.plot([8.95, 9.45], [2.95, 2.95], color=STREAM, lw=1.0)
    arrow(ax, (9.45, ys + 0.15), (9.45, 2.95))
    plus(ax, 9.45, ys)
    matrix(ax, 10.2, ys - 0.4, 0.8, 0.8, MC["W_U"], foc("W_U"), "W_U" in measured, label="W_U", dims="113 x 128",
           tag="CUT" if "W_U" in changed else None)
    arrow(ax, (11.4, ys), (11.0, ys))
    ax.text(11.45, ys, "logits\n(113)", ha="left", va="center", fontsize=7)
    # W_L = W_U W_out
    on = wl is not None
    ax.annotate("", xy=(10.6, ys + 0.62), xytext=(8.95, 3.05),
                arrowprops=dict(arrowstyle="-", lw=1.8 if on else 0.8, color=MC["W_L"] if on else GREY, ls="--",
                                connectionstyle="arc3,rad=-0.35"))
    ax.text(10.95, 2.7, "W_L = W_U W_out\n(113 x 512)" + ("\nCUT" if wl == "changed" else "\nmeasured" if on else ""),
            ha="left", va="center", fontsize=6.5, color=MC["W_L"] if on else "0.45",
            fontweight="bold" if on else "normal")
    ax.text(-0.15, 5.25, title, ha="left", va="top", fontsize=8.5)
    if changed or measured or wl:
        ax.text(-0.15, (-2.3 if tall else -0.4), "bright = used by this slide; hatched = measured; CUT / EDIT = changed;"
                " faint = untouched. Colors match the matrix colors in the figures.", fontsize=5.8, color="0.35",
                va="bottom")
    if inset == "svd":
        inset_svd(ax, 0.2, -1.75, MC["W_U"])
    elif inset == "fourier":
        inset_fourier(ax, 0.2, -1.75, MC["W_E"])
    elif inset == "holdzero":
        inset_holdzero(ax, 0.2, -1.75, MC["W_E"])
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"key_{name}.png")
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    fig.savefig(p[:-4] + ".svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


if __name__ == "__main__":
    for k, v in VARIANTS.items():
        print(draw(k, *v))
