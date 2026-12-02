"""Rule 50 summary (DESCRIPTIVE): per-matrix weight decay, p = 113, wd 1, seeds 0-2, from scratch.
    python src/v50_summary.py -> notes/v50_rule50_wd.md   (torch for the last checkpoint)
wdall = decay on every parameter (fresh reference, same code); wdUO = decay ONLY on W_U and W_out; wdxUO = decay on every
parameter EXCEPT W_U and W_out. Reported: t_mem (train acc >= 0.99), clean grok step (clean test >= 0.95; 'never' within
the 40k budget), final train / clean acc, effective rank (Roy & Vetterli) and Frobenius norm of W_L = W_U W_out at the last
checkpoint. No pass mark.
"""

import glob, os, re
import numpy as np, torch

INF = float("inf")


def erank(A):
    s = np.linalg.svd(A, compute_uv=False)
    q = s / s.sum()
    q = q[q > 0]
    return float(np.exp(-(q * np.log(q)).sum()))


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
out = [
    "# Rule 50: per-matrix weight decay (DESCRIPTIVE; src/v50_summary.py)",
    "",
    "| seed | condition | t_mem | clean grok | final train acc | final clean acc | erank W_L (last) | norm W_L (last) |",
    "|---|---|---|---|---|---|---|---|",
]
for s in (0, 1, 2):
    for c in ("wdall", "wdUO", "wdxUO"):
        d = f"runs/zp113_f03_{c}_s{s}"
        if not os.path.exists(f"{d}/metrics.npz"):
            out.append(f"| {s} | {c} | missing ||||||")
            continue
        M = np.load(f"{d}/metrics.npz")
        st = M["step"]
        tm = float(st[np.argmax(M["train_acc"] >= 0.99)]) if (M["train_acc"] >= 0.99).any() else None
        tg = float(st[np.argmax(M["test_acc_clean"] >= 0.95)]) if (M["test_acc_clean"] >= 0.95).any() else INF
        last = max(glob.glob(f"{d}/ckpt_*.pt"), key=lambda q: int(re.findall(r"ckpt_(\d+)", q)[0]))
        sd = torch.load(last, map_location="cpu")
        WL = sd["unembed.weight"].double().numpy() @ sd["blocks.0.mlp_out.weight"].double().numpy()
        out.append(
            f"| {s} | {c} | {fm(tm)} | {fm(tg)} | {M['train_acc'][-1]:.3f} | {M['test_acc_clean'][-1]:.3f} | {erank(WL):.1f} | {np.linalg.norm(WL):.1f} |"
        )
open("notes/v50_rule50_wd.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
