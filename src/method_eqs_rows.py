"""Method slide, Dec 14 (b): one math-only image per row; labels and plain-text notes go on the slide as text (Rhea's request).
    python src/method_eqs_rows.py   # -> presentation_figures/method_rows/eq_*.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
EQ = {
    "clean": r"$(a, b) \notin \mathrm{train}\ \ \mathrm{and}\ \ (b, a) \notin \mathrm{train}$",
    "T": r"$T = \min\{\, t : \mathrm{clean\ acc}(t_0 + t) \geq 0.95 \,\}$",
    "saved": r"$1 - T_{\mathrm{edit}} \,/\, T_{\mathrm{restart}}$",
    "hold": r"hold: $W_E \leftarrow (I - P)\,W_E + P\,W_E^{(t_0)}$      zero: $W_E \leftarrow (I - P)\,W_E$",
}
os.makedirs("presentation_figures/method_rows", exist_ok=True)
for k, s in EQ.items():
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, s, fontsize=26, color="#333333")
    fig.savefig(f"presentation_figures/method_rows/eq_{k}.png", dpi=200, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)
print("ok")
