"""Method-slide equations as an image (presentation only; no data). Dec 14.
    python src/method_eqs_fig.py   # -> presentation_figures/s03_method_equations.png/.svg
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from palette import MAT

INK = "#333333"
rows = [
    ("Rank cut (LASER)", r"$W \;\to\; U_k U_k^{\top} W \;=\; U_k \Sigma_k V_k^{\top}$",
     r"$W \in \{W_U,\ W_{out},\ W_L = W_U W_{out}\}$, top-$k$ singular directions, no retraining"),
    ("Fourier edit of $W_E$", r"$W_E \;\to\; B B^{\top} W_E$",
     r"$B = \left[\, \mathbf{1},\ \cos\frac{2\pi k a}{p},\ \sin\frac{2\pi k a}{p} \,\right]_{k \in \mathrm{top}\text{-}K}$, columns normalized, then keep training"),
    ("Hold / zero", r"hold: $W_E \leftarrow (I - P)\,W_E + P\,W_E^{(t_0)}$   zero: $W_E \leftarrow (I - P)\,W_E$",
     r"after every step; $P = B B^{\top}$ on the key frequencies (or on a random subspace of the same size)"),
    ("Clean pairs", r"$(a, b) \notin \mathrm{train}$ and $(b, a) \notin \mathrm{train}$", ""),
    ("Time to grok", r"$T = \min\{\, t : \mathrm{clean\ acc}(t_0 + t) \geq 0.95 \,\}$",
     r"$t_0$ = the step of the cut or edit; restart = same checkpoint, no change"),
    ("Share of time saved", r"$1 - T_{\mathrm{edit}} \,/\, T_{\mathrm{restart}}$", ""),
]
fig = plt.figure(figsize=(10, 4.6))
y = 0.95
for name, eq, sub in rows:
    fig.text(0.01, y, name, fontsize=12, color="#666666", va="top")
    fig.text(0.24, y + 0.01, eq, fontsize=16, color=INK, va="top")
    if sub:
        fig.text(0.24, y - 0.075, sub, fontsize=10, color="#666666", va="top")
    y -= 0.165
os.makedirs("presentation_figures", exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(f"presentation_figures/s03_method_equations.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote presentation_figures/s03_method_equations.png/.svg")
