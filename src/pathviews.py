"""Circuit-free views of one training run (POST HOC, DESCRIPTIVE; notes/pipeline.md, Dec 8). Saved checkpoints only, no
training; no Fourier basis, key frequency or edit enters anything here. torch, CPU, float64 (helpers from r57_common.py).

    python src/pathviews.py                  # plane + embedding cloud + answer table -> runs/<base>/pathviews.npz, notes/pathviews.md
    python src/pathviews.py --neuron         # also the neuron surfaces (rules confirmed by Rhea, Dec 8)

plane    centre = last checkpoint; directions = top-2 principal components of (checkpoint - last) over all checkpoints,
         all parameters flattened together (Li et al. 2018, Sec. 7.2); coordinates in units of |ckpt_0 - last|.
         41 x 41 grid covering every projected checkpoint with a 25% margin; training loss and clean test error at each
         point (r57_common.evaluate, the rule 57 D evaluation). Off-plane share = distance from the plane / distance from
         the centre.
cloud    W_E token rows minus the last checkpoint's mean token row, projected onto the top-3 principal components of the
         last checkpoint's centred token rows; per checkpoint, share of its own centred variance inside those 3 axes.
table    every pair (a, b): correct / wrong and loss on the true answer; pair kinds 0 = training, 1 = swapped-training
         (test pair whose swap is in training), 2 = clean.
neuron   (only with --neuron) two neurons, both chosen at the last checkpoint (ties: lowest index): (1) largest |W_out column|,
         (2) largest mean activation over all 113 x 113 inputs. Their ReLU outputs at the '=' position over all inputs, at
         each checkpoint (stored once if both rules pick the same neuron).
"""
import argparse, json, os, sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from r57_common import ckpts, data, sd, evaluate

BASE = os.environ.get("PATHVIEWS_BASE", "zp113_f03_tf_s3")
N = int(os.environ.get("PATHVIEWS_GRID", 41))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuron", action="store_true")
    a = ap.parse_args()
    d = f"runs/{BASE}"
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).double().eval()
    (x, y), (xc, yc) = data(d, p)
    ck = ckpts(d)
    steps = sorted(ck)
    print(f"{BASE}: {len(steps)} checkpoints, steps {steps[0]}..{steps[-1]}", flush=True)
    last = sd(ck[steps[-1]])
    keys = list(last)
    sizes = [last[k].numel() for k in keys]
    flat = lambda P: torch.cat([P[k].reshape(-1) for k in keys])
    o = flat(last)

    # ---------------------------------------------------------------- plane: PCA of the path (Gram matrix, exact)
    X = torch.stack([flat(sd(ck[s])) - o for s in steps])  # (n_ckpt, n_param), float64
    G = X @ X.T
    ev, V = torch.linalg.eigh(G)  # ascending
    ev, V = ev.flip(0), V.flip(1)
    var_share = (ev[:2].sum() / ev.sum()).item()
    U = X.T @ V[:, :2] / ev[:2].sqrt()  # orthonormal principal directions in parameter space
    assert torch.allclose(U.T @ U, torch.eye(2, dtype=U.dtype), atol=1e-8)
    unit = (flat(sd(ck[steps[0]])) - o).norm().item()
    C = (X @ U).numpy() / unit  # (n_ckpt, 2) coordinates
    resid = X - (X @ U) @ U.T
    off = (resid.norm(dim=1) / X.norm(dim=1).clamp_min(1e-300)).numpy()
    off[-1] = 0.0  # the centre itself
    pad = lambda v: (v.min() - 0.25 * (v.max() - v.min()), v.max() + 0.25 * (v.max() - v.min()))
    (xlo, xhi), (ylo, yhi) = pad(C[:, 0]), pad(C[:, 1])
    A, B = np.linspace(xlo, xhi, N), np.linspace(ylo, yhi, N)

    def unflat(v):
        out, i = {}, 0
        for k, s in zip(keys, sizes):
            out[k] = v[i: i + s].reshape(last[k].shape)
            i += s
        return out

    Lg, Eg = np.zeros((N, N)), np.zeros((N, N))  # [i, j] = (A[i], B[j])
    for i, ai in enumerate(A):
        for j, bj in enumerate(B):
            lt, ac = evaluate(model, unflat(o + unit * (ai * U[:, 0] + bj * U[:, 1])), x, y, xc, yc)
            Lg[i, j], Eg[i, j] = lt, 1 - ac
        print(f"  plane row {i + 1}/{N}", flush=True)
    # sanity: the centre's grid-free loss equals the last checkpoint's own loss
    l_last, a_last = evaluate(model, last, x, y, xc, yc)
    del X, resid

    # ---------------------------------------------------------------- embedding cloud
    T_last = last["embed.weight"][:p]
    mu = T_last.mean(0, keepdim=True)
    _, Sv, Vh = torch.linalg.svd(T_last - mu, full_matrices=False)
    Q = Vh[:3].T  # (d_model, 3)
    cloud, cloud_share = [], []
    # ---------------------------------------------------------------- answer table (+ neuron)
    S = np.load(f"{d}/split.npz")
    itr = S["idx_train"]
    allp = np.arange(p * p)
    kind = np.full(p * p, 2, np.int8)
    kind[itr] = 0
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    swapped = in_tr[(allp % p) * p + allp // p] & ~in_tr
    kind[swapped] = 1
    xa = torch.tensor(np.stack([allp // p, allp % p, np.full(p * p, p)], 1))
    ya = torch.tensor((allp // p + allp % p) % p)
    correct = np.zeros((len(steps), p * p), bool)
    tloss = np.zeros((len(steps), p * p), np.float32)
    nidx = []
    if a.neuron:
        n1 = int(torch.argmax(last["blocks.0.mlp_out.weight"].norm(dim=0)).item())  # torch.argmax returns the first maximum
        with torch.no_grad():
            _, hl = functional_call(model, last, (xa,), {"return_hidden": True})
        n2 = int(torch.argmax(hl["neurons"].mean(0)).item())
        nidx = [n1] if n1 == n2 else [n1, n2]
        print(f"neurons: largest |W_out column| -> {n1}; largest mean activation -> {n2}", flush=True)
    neuron = np.zeros((len(steps), len(nidx), p * p), np.float32) if a.neuron else None
    for t, s in enumerate(steps):
        P = sd(ck[s])
        Tt = P["embed.weight"][:p]
        Z = Tt - mu
        cloud.append((Z @ Q).numpy())
        Zc = Tt - Tt.mean(0, keepdim=True)
        cloud_share.append(float(((Zc @ Q) ** 2).sum() / (Zc**2).sum()))
        with torch.no_grad():
            if a.neuron:
                logits, hid = functional_call(model, P, (xa,), {"return_hidden": True})
                neuron[t] = hid["neurons"][:, nidx].T.numpy()
            else:
                logits = functional_call(model, P, (xa,))
            correct[t] = (logits.argmax(-1) == ya).numpy()
            tloss[t] = F.cross_entropy(logits, ya, reduction="none").numpy()
    # sanity: the table's clean accuracy at each checkpoint equals evaluate()'s clean accuracy
    for t in (0, len(steps) // 2, len(steps) - 1):
        _, acc = evaluate(model, sd(ck[steps[t]]), x, y, xc, yc)
        assert abs(correct[t][kind == 2].mean() - acc) < 1e-12, (steps[t], correct[t][kind == 2].mean(), acc)

    out = dict(steps=np.array(steps), A=A, B=B, loss=Lg, err=Eg, traj=C, off=off, var_share=var_share, unit=unit,
               cloud=np.array(cloud, np.float32), cloud_share=np.array(cloud_share), cloud_axes_share=float((Sv[:3] ** 2).sum() / (Sv**2).sum()),
               correct=correct, tloss=tloss, kind=kind)
    if a.neuron:
        out.update(neuron=neuron, neuron_idx=np.array(nidx), neuron_rules=np.array(["largest |W_out column|", "largest mean activation"][: len(nidx)] if len(nidx) == 2 else ["largest |W_out column| and largest mean activation"]))
    np.savez_compressed(f"{d}/pathviews.npz", **out)
    md = ["# Circuit-free views of one run (POST HOC, DESCRIPTIVE; src/pathviews.py; notes/pipeline.md Dec 8)", "",
          f"Base {BASE}; {len(steps)} checkpoints, steps {steps[0]} to {steps[-1]}. Nothing here uses a Fourier basis, key frequencies or an edit.", "",
          "## Path-plane loss surface", "",
          f"Share of the path's variance in the top 2 principal components: {var_share:.3f}.",
          f"Off-plane share of the checkpoints: median {np.median(off[:-1]):.3f}, max {off[:-1].max():.3f} (0 = on the plane).",
          f"Unit = |ckpt_0 - last| = {unit:.4g}. Grid x {A[0]:.3f}..{A[-1]:.3f}, y {B[0]:.3f}..{B[-1]:.3f}, {N} x {N}.",
          f"Training loss on the grid: min {Lg.min():.3g}, max {Lg.max():.3g}; last checkpoint itself: training loss {l_last:.3g}, clean accuracy {a_last:.3f}.", "",
          "## Embedding cloud", "",
          f"Axes = top 3 principal components of the last checkpoint's centred token rows; they hold {out['cloud_axes_share']:.3f} of its variance.",
          f"Share of each checkpoint's own centred variance in those axes: step {steps[0]}: {cloud_share[0]:.3f}; median {np.median(cloud_share):.3f}; step {steps[-1]}: {cloud_share[-1]:.3f}.", "",
          "## Answer table", "",
          f"Pairs: {int((kind == 0).sum())} training, {int((kind == 1).sum())} swapped-training, {int((kind == 2).sum())} clean."]
    for t in (0, len(steps) // 4, len(steps) // 2, 3 * len(steps) // 4, len(steps) - 1):
        md.append(f"- step {steps[t]}: accuracy training {correct[t][kind == 0].mean():.3f}, swapped {correct[t][kind == 1].mean():.3f}, clean {correct[t][kind == 2].mean():.3f}")
    if a.neuron:
        md += ["", "## Neuron surfaces", "", f"Largest |W_out column| at the last checkpoint: neuron {nidx[0]}; largest mean activation: neuron {nidx[-1]}"
               + (" (the same neuron)." if len(nidx) == 1 else ".")]
    open("notes/pathviews.md", "w").write("\n".join(md) + "\n")
    print("wrote", f"{d}/pathviews.npz", "and notes/pathviews.md")


if __name__ == "__main__":
    main()
