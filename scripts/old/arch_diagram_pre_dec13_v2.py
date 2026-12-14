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

CHANGED, MEASURED, PLAIN = "#e66101", "#3b7dd8", "#e8e8e8"
OUT = os.path.join(os.path.dirname(__file__), "..", "presentation_figures", "keys")

# (name, x, width, label); x in axis units
BOXES = [
    ("W_E", 0.95, 0.95, "W_E\n(+ pos)"),
    ("W_QKV", 2.3, 1.0, "W_Q, W_K,\nW_V"),
    ("W_O", 3.7, 0.7, "W_O"),
    ("W_in", 4.85, 0.75, "W_in"),
    ("neurons", 6.0, 1.2, "ReLU\n512 neurons"),
    ("W_out", 7.6, 0.75, "W_out"),
    ("W_U", 8.75, 0.75, "W_U"),
]

VARIANTS = {
    # name: (title, changed, measured, W_L role)
    "plain": ("1-layer transformer (model.py): d_model 128, 4 heads, 512 MLP neurons", [], [], None),
    "read_we": ("read W_E (circle figure)", [], ["W_E"], None),
    "train_all": ("plain training: every matrix trained", [], [n for n, *_ in BOXES], None),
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
    "all_weights": ("all weights at once (loss surface, mode connectivity)", [n for n, *_ in BOXES], [], None),
}


def draw(name, title, changed, measured, wl):
    fig, ax = plt.subplots(figsize=(7.2, 1.9), dpi=200)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.75, 1.75)
    ax.axis("off")
    y, h = 0.15, 0.8
    ax.text(0.02, y + h / 2, "a b =", ha="left", va="center", fontsize=7.5)
    ax.annotate("", xy=(0.93, y + h / 2), xytext=(0.66, y + h / 2), arrowprops=dict(arrowstyle="->", lw=0.8))
    prev = None
    for n, x, w, lab in BOXES:
        col = CHANGED if n in changed else MEASURED if n in measured else PLAIN
        txt = "white" if col != PLAIN else "black"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec="0.4", lw=0.6))
        ax.text(x + w / 2, y + h / 2, lab, ha="center", va="center", fontsize=7, color=txt)
        if prev is not None:
            ax.annotate("", xy=(x - 0.02, y + h / 2), xytext=(prev + 0.02, y + h / 2), arrowprops=dict(arrowstyle="->", lw=0.8))
        prev = x + w
    ax.annotate("", xy=(9.95, y + h / 2), xytext=(prev + 0.02, y + h / 2), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(10.05, y + h / 2, "logits", ha="left", va="center", fontsize=8)
    ax.text(3.35, y + h + 0.12, "attention", ha="center", va="bottom", fontsize=7, color="0.35")
    ax.text(6.6, y + h + 0.12, "MLP", ha="center", va="bottom", fontsize=7, color="0.35")
    # W_L bracket under W_out .. W_U
    bc = CHANGED if wl == "changed" else MEASURED if wl == "measured" else "0.5"
    x0, x1 = 7.6, 9.5
    ax.plot([x0, x0, x1, x1], [y - 0.08, y - 0.22, y - 0.22, y - 0.08], color=bc, lw=1.4 if wl else 0.7)
    ax.text((x0 + x1) / 2, y - 0.3, "W_L = W_U W_out", ha="center", va="top", fontsize=7, color=bc if wl else "0.4")
    ax.text(0.05, 1.7, title, ha="left", va="top", fontsize=8.5)
    if changed or measured or wl:
        ax.text(0.05, -0.62, "orange = changed      blue = measured", ha="left", va="center", fontsize=6.5, color="0.35")
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"key_{name}.png")
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


if __name__ == "__main__":
    for k, v in VARIANTS.items():
        print(draw(k, *v))
