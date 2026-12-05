"""Dec 5 (POST HOC): 57G's random control with draws r = 1, 2 per base (rule 47a seeds); the seed-0 draw shown beside them.
No training. torch, on the Mac.

    python src/ablate57r.py      # -> notes/ablate57r.md
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, evaluate
from zero57_common import basis, zeroed, base_info, draw_seed

rows = []
for b in BASES:
    if not os.path.exists(f"runs/{b}/config.json"):
        continue
    cfg, p, model, keys, (x, y), (xc, yc), _ = base_info(b)
    P0 = {k: v.clone() for k, v in model.state_dict().items()}
    W = P0["embed.weight"][:p]
    cells = []
    for sd_ in (0, draw_seed(cfg, 1), draw_seed(cfg, 2)):
        Pz = zeroed(P0, p, basis(p, "rand", keys, sd_))
        removed = float(1 - Pz["embed.weight"][:p].pow(2).sum() / W.pow(2).sum())
        L, A = evaluate(model, Pz, x, y, xc, yc)
        cells.append(f"{A:.3f} / {L:.4f} (seed {sd_}; removes {removed:.3f})")
    rows.append(f"| {b} | {keys} | " + " | ".join(cells) + " |")
    print(rows[-1], flush=True)
out = ["# 57G random control, more draws (POST HOC, Dec 5; src/ablate57r.py)", "",
       "Last checkpoint of each fresh base; W_E's component in a random 2K-dim token-axis subspace set to 0, no training.",
       "Cells: clean accuracy / training loss (seed; share of W_E's squared norm removed). Seed 0 = the draw in notes/ablate57.md,",
       "shared across bases with the same K; r1, r2 = rule 47a seeds (100 i + 10 s + r), one per base.", "",
       "| base | keys | seed 0 (shared) | draw r1 | draw r2 |", "|---|---|---|---|---|"] + rows
open("notes/ablate57r.md", "w").write("\n".join(out) + "\n")
print("wrote notes/ablate57r.md")
