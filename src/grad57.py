"""Rule 57C (Dec 4; DESCRIPTIVE; definition in notes/pipeline.md, Dec 4): how much of the push on W_E points into the
circuit, over training. Saved checkpoints of the 6 fresh bases; no training. torch, run on the Mac.

    python src/grad57.py      # -> notes/grad57.md, figures/grad57.png, runs/<base>/grad57.npz

Keys: definition B at the base's LAST checkpoint (the circuit the run ends with; hindsight). B = orthonormal basis over the
token index: constant + cos/sin of each key (2K + 1 columns). At every saved checkpoint:
  grad share    ||B B^T G||^2 / ||G||^2, G = d(full-batch training cross-entropy)/d(W_E token rows), no weight-decay term
  update share  the same for dW = W_E(next checkpoint) - W_E(this checkpoint): the actual change (AdamW + weight decay)
  weight share  the same for W_E itself
  baseline      (2K + 1) / p: the average share of a random subspace of that size
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from figstyle import header
from r57_common import BASES, ckpts, data, sd, first, keys_b, token_basis, share_in

rows, curves = [], {}
for b in BASES:
    d = f"runs/{b}"
    if not os.path.exists(f"{d}/config.json"):
        continue
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).double()
    (x, y), (xc, yc) = data(d, p)
    M = np.load(f"{d}/metrics.npz")
    tg = first(M, "test_acc_clean", 0.95)
    CK = sorted(ckpts(d).items())
    model.eval()
    model.load_state_dict(sd(CK[-1][1]))
    keys = sorted(keys_b(model, p, xc, yc))
    B = token_basis(p, keys)
    base = B.shape[1] / p
    st, g, u, w = [], [], [], []
    prev = None
    for s, q in CK:
        P = sd(q)
        model.load_state_dict(P)
        model.zero_grad()
        F.cross_entropy(model(x), y).backward()
        G = model.embed.weight.grad[:p].detach()
        We = P["embed.weight"][:p]
        if prev is not None:
            u.append(share_in(B, We - prev))
        st.append(s)
        g.append(share_in(B, G))
        w.append(share_in(B, We))
        prev = We
    st, g, w, u = np.array(st), np.array(g), np.array(w), np.array(u + [np.nan])
    np.savez(f"{d}/grad57.npz", step=st, grad_share=g, update_share=u, weight_share=w, keys=keys, baseline=base, t_gen=tg)
    curves[b] = (st / tg, g, u, w, base)
    pick = lambda arr, f: arr[int(np.argmin(abs(st - f * tg)))]
    rows.append(f"| {b} | {keys} | {tg} | {base:.3f} | " + " | ".join(f"{pick(g, f):.3f} / {pick(u, f):.3f} / {pick(w, f):.3f}"
                                                                          for f in (0.1, 0.25, 0.5, 0.8, 1.0)) + " |")
    print(rows[-1], flush=True)
out = ["# Rule 57C: share of the push on W_E inside the circuit's subspace (DESCRIPTIVE; src/grad57.py)", "",
       "Each cell: gradient share / actual-update share / weight share at the checkpoint nearest that fraction of the clean grok.",
       "Subspace = constant + cos/sin of the keys the run ends with (hindsight). Baseline = (2K+1)/p.", "",
       "| base | keys (last checkpoint) | clean grok step | baseline | 0.1 | 0.25 | 0.5 | 0.8 | 1.0 |", "|---|---|---|---|---|---|---|---|---|"] + rows
os.makedirs("notes", exist_ok=True)
open("notes/grad57.md", "w").write("\n".join(out) + "\n")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Dec 14 cosmetic: six distinct palette colors (tf_s3 and wd3_s3 were two similar blues)
RUN_COLORS = {"tf_s3": "#0b5a55", "tf_s4": "#137a73", "tf_s5": "#1fa89f", "wd3_s3": "#4cbfb7", "wd3_s4": "#7fd3cc", "wd3_s5": "#b0e6e1"}  # Dec 15: neutral greys (runs are not conditions)
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for b, (xs, g, u, w, base) in curves.items():
    lab = b.replace("zp113_f03_", "")
    for ax, v in zip(axs, (g, u, w)):
        ax.plot(xs, v, lw=1, label=lab, color=RUN_COLORS.get(lab))
for ax, ttl in zip(axs, ("gradient of the training loss on W_E", "actual change of W_E between checkpoints", "W_E itself")):
    ax.axvline(1, color="gray", ls=":", lw=1)
    ax.axhline(np.mean([c[4] for c in curves.values()]), color="gray", lw=0.8, ls="--")
    ax.set(xscale="log", xlabel="training step / clean grok step (log scale; 1 = the grok, dotted)")
    ax.set_title(f"{ttl}:\nshare in the circuit's subspace vs training time", fontsize=10)
axs[0].set_ylabel("share of squared norm in the\nconstant + key-frequency subspace (0-1)")
axs[0].legend(fontsize=7, title="base run", title_fontsize=7)
header(fig, "Share of W_E's gradient, actual update and weights that lies in the final circuit's subspace vs training time, 6 fresh base runs",
       "Subspace = constant + cos/sin of the key frequencies the run ends with (hindsight). Dashed = the share a random subspace of that size would hold, (2K+1)/p. Descriptive.")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/grad57.png", dpi=160, bbox_inches="tight")
print("wrote notes/grad57.md, figures/grad57.png")
