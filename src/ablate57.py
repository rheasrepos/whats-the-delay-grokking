"""57G (Dec 4; DESCRIPTIVE; definition in notes/pipeline.md, Dec 4 night): zero W_E's key-frequency part in each fresh
base's trained model (last checkpoint), no training, against zeroing a random subspace of the same size. torch, on the Mac.

    python src/ablate57.py      # -> notes/ablate57.md
"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, evaluate
from zero57_common import basis, zeroed, base_info

rows = []
for b in BASES:
    if not os.path.exists(f"runs/{b}/config.json"):
        continue
    cfg, p, model, keys, (x, y), (xc, yc), _ = base_info(b)
    P0 = {k: v.clone() for k, v in model.state_dict().items()}
    W = P0["embed.weight"][:p]
    cells = []
    L, A = evaluate(model, P0, x, y, xc, yc)
    cells.append(f"{A:.3f} / {L:.4f}")
    for kind in ("key", "rand"):
        H = basis(p, kind, keys)
        Pz = zeroed(P0, p, H)
        removed = float(1 - Pz["embed.weight"][:p].pow(2).sum() / W.pow(2).sum())
        L, A = evaluate(model, Pz, x, y, xc, yc)
        cells.append(f"{A:.3f} / {L:.4f} (removes {removed:.3f} of W_E)")
    rows.append(f"| {b} | {keys} | " + " | ".join(cells) + " |")
    print(rows[-1], flush=True)
out = ["# 57G: zero W_E's key-frequency part in the trained model, no training (DESCRIPTIVE; src/ablate57.py)", "",
       "Last checkpoint of each fresh base. Key subspace = cos/sin of the definition-B keys at that checkpoint (2K directions,",
       "no constant); random = a random 2K-dim token-axis subspace (seed 0). Cells: clean accuracy / training loss; 'removes' =",
       "share of the squared norm of W_E's token rows set to 0.", "",
       "| base | keys | intact | key part zeroed | random part zeroed |", "|---|---|---|---|---|"] + rows
os.makedirs("notes", exist_ok=True)
open("notes/ablate57.md", "w").write("\n".join(out) + "\n")
print("wrote notes/ablate57.md")
