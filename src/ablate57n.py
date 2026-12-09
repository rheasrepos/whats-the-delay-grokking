"""57G norm-matched controls (Dec 7, POST HOC, DESCRIPTIVE; definitions in notes/pipeline.md, Dec 7). Trained model, no
training. torch, on the Mac.

    python src/ablate57n.py      # -> notes/ablate57n.md

At each fresh base's last checkpoint, W_E's token rows are changed in one way, everything else unchanged:
  key zeroed      the 57G key condition (cos/sin of the definition-B keys, 2K directions) - repeated here for reference
  shrink          token rows scaled down to the norm left after key-zeroing (same norm loss, no direction removed)
  random, matched the leading m columns of a random p x p orthonormal basis (QR of a Gaussian, rule-47a seed
                  100 i + 10 s + r, r = 0, 1, 2) zeroed, m = smallest m whose removal takes at least the key part's share
  top SVD         the top 2K left singular directions of the token rows zeroed
Reported: clean accuracy, training loss, share of W_E's squared norm removed, and m for the random rows.
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, evaluate
from zero57_common import basis, zeroed, base_info, draw_seed


def with_rows(P, p, rows):
    Q = {k: v.clone() for k, v in P.items()}
    Q["embed.weight"][:p] = rows.to(Q["embed.weight"].dtype)
    return Q


out_rows = []
for b in BASES:
    if not os.path.exists(f"runs/{b}/config.json"):
        continue
    cfg, p, model, keys, (x, y), (xc, yc), _ = base_info(b)
    P0 = {k: v.clone() for k, v in model.state_dict().items()}
    W = P0["embed.weight"][:p].double()
    tot = float(W.pow(2).sum())
    res = []
    Pk = zeroed(P0, p, basis(p, "key", keys))
    share = 1 - float(Pk["embed.weight"][:p].double().pow(2).sum()) / tot
    L, A = evaluate(model, Pk, x, y, xc, yc)
    res.append(("key zeroed", A, L, share, ""))
    Ps = with_rows(P0, p, W * np.sqrt(1 - share))
    L, A = evaluate(model, Ps, x, y, xc, yc)
    res.append(("shrink to the same norm", A, L, share, ""))
    for r in range(3):
        sd_ = draw_seed(cfg, r)
        Q, _ = np.linalg.qr(np.random.default_rng(sd_).standard_normal((p, p)))
        Qt = torch.tensor(Q)
        cum = np.cumsum((Qt.T @ W).pow(2).sum(1).numpy()) / tot
        m = int(np.argmax(cum >= share) + 1)
        H = Qt[:, :m]
        Pr = with_rows(P0, p, W - H @ (H.T @ W))
        L, A = evaluate(model, Pr, x, y, xc, yc)
        res.append((f"random, norm-matched (seed {sd_})", A, L, float(cum[m - 1]), f"m = {m}"))
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    H = U[:, : 2 * len(keys)]
    Pt = with_rows(P0, p, W - H @ (H.T @ W))
    L, A = evaluate(model, Pt, x, y, xc, yc)
    res.append((f"top {2 * len(keys)} SVD directions", A, L, 1 - float((W - H @ (H.T @ W)).pow(2).sum()) / tot, ""))
    for nm, A, L, sh, note in res:
        out_rows.append(f"| {b} | {keys} | {nm} | {A:.3f} | {L:.4f} | {sh:.3f} | {note} |")
        print(out_rows[-1], flush=True)
out = ["# 57G norm-matched controls: trained model, no training (POST HOC, Dec 7; src/ablate57n.py)", "",
       "Last checkpoint of each fresh base; W_E's token rows changed as named, nothing else. Intact accuracy and the original",
       "random-zeroed rows are in notes/ablate57.md and notes/ablate57r.md.", "",
       "| base | keys | change to W_E | clean accuracy | training loss | share of W_E's squared norm removed | note |",
       "|---|---|---|---|---|---|---|"] + out_rows
os.makedirs("notes", exist_ok=True)
open("notes/ablate57n.md", "w").write("\n".join(out) + "\n")
print("wrote notes/ablate57n.md")
