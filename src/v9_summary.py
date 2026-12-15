"""v9 robustness check (NOT part of rules 1-16): does the Nanda-matched setup change the results?
Compares zp113_f03_tf_s{0,1,2} (our init, trainable MLP biases, float32 loss) with nanda113_f03_s{0,1,2}
(train.py --nanda_init; otherwise identical: p=113, 30% train, wd 1, 40000 steps, same seeds and splits).
Reports per seed: grok step (all test pairs, acc >= 0.95; same definition as neuron_q3.py), clean-pair grok step
(laser.npz base_acc/tc >= 0.95; same as cut_train_plan.py), rest share at 0.8 t_gen (uncut, rank-2K cut, ref) from
runs/<r>/neuron_q3.npz, and, for our runs, how much logit signal the trainable b_out carries next to the neurons at
the reference checkpoint: p^2 ||c(W_U b_out)||^2 / ||N c(W_U W_out)^T||^2  (c = center over outputs).
Writes notes/v9_nanda_match.md."""

import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from model import make_model_from_config


@torch.no_grad()
def bias_ratio(d, step):
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    m = make_model_from_config(cfg, p).eval()
    sd = torch.load(f"{d}/ckpt_{step}.pt", map_location="cpu")
    m.load_state_dict(sd)
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = m.blocks[0]
    r = m.embed(x) + m.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    N = F.relu(blk.mlp_in((r + a)[:, -1])).double().numpy()
    WU = sd["unembed.weight"].double().numpy()
    WL = WU @ sd["blocks.0.mlp_out.weight"].double().numpy()
    WL -= WL.mean(0, keepdims=True)
    bc = WU @ sd["blocks.0.mlp_out.bias"].double().numpy()
    bc -= bc.mean()
    return p * p * float(bc @ bc) / float(np.linalg.norm(N @ WL.T) ** 2)


def row(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return f"| {name} | not trained |||||||"
    M = np.load(f"{d}/metrics.npz")
    ok = M["test_acc"] >= 0.95
    tg = int(M["step"][np.argmax(ok)]) if ok.any() else None
    out = [name, str(tg) if tg else "no grok", "-", "-", "-", "-", "-"]
    if os.path.exists(f"{d}/laser.npz"):
        L = np.load(f"{d}/laser.npz")
        tc = L["base_acc/tc"] >= 0.95
        out[2] = str(int(L["step"][np.argmax(tc)])) if tc.any() else "no grok"
        if os.path.exists(f"{d}/neuron_q3.npz") and tg:
            Q = np.load(f"{d}/neuron_q3.npz")
            i = int(np.argmin(abs(Q["step"] - 0.8 * tg)))
            out[3:6] = [f"{Q['s'][i]:.3f}", f"{Q['s_cut2K'][i]:.3f}", f"{float(Q['s_ref']):.3f}"]
        if not json.load(open(f"{d}/config.json")).get("nanda_init"):
            out[6] = f"{bias_ratio(d, int(L['ref_step'])):.4f}"
        else:
            out[6] = "0 (frozen)"
    return "| " + " | ".join(out) + " |"


lines = [
    "# v9: Nanda-match robustness check (src/v9_summary.py)",
    "",
    "Exploratory robustness check, outside rules 1-16. nanda = train.py --nanda_init (weights N(0, 0.8/sqrt(128)),",
    "biases zero and frozen, float64 loss). Rest share columns are at 0.8 t_gen, as in rule 15.",
    "",
    "| run | grok step (all pairs) | clean grok step | rest share uncut | rest share cut 2K | rest share ref | b_out / neuron logit energy (ref) |",
    "|---|---|---|---|---|---|---|",
]
for s in (0, 1, 2):
    for name in (f"zp113_f03_tf_s{s}", f"nanda113_f03_s{s}"):
        r = row(name)
        lines.append(r)
        print(r, flush=True)
open("notes/v9_nanda_match.md", "w").write("\n".join(lines) + "\n")
