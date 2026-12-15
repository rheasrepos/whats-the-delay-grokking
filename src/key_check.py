"""Detection check: how many key frequencies does each run use? Three definitions, same checkpoints.

    python src/key_check.py            # all runs/zp113_f03_* and runs/zp97_f03_*; writes notes/key_check.md

  (A) laser.py v7 ("W_L output axis"): smallest K such that projecting W_L's output-token axis onto the top-K
      frequencies keeps test accuracy within 0.01 of the full model. (Read from laser.npz.)
  (B) an earlier project / Nanda-style "neuron level": take the MLP neurons at '=' as functions of (a, b), 2-D FFT,
      keep only modes (0,0), (+-k,0), (0,+-k), (+-k,+-k) for the top-K frequencies (ranked by neuron power in those
      modes), re-run mlp_out -> residual -> unembed. Smallest K whose clean-test accuracy is within 0.01 of the full
      model. (Same ablation as an earlier project's src/ablate_leftover.py, with K chosen instead of fixed at 5.)
  (C) embedding: the 5 strongest frequencies of the token embedding (an earlier project's defect.py key_frequencies).
Also reports, for K = 5: key-only clean-test accuracy, and overlap of the frequency sets.
Evaluated at the reference checkpoint (as laser.py) AND at the final checkpoint.
"""

import glob, json, os, re, sys
import numpy as np
from versions import require_one_laser_version

require_one_laser_version()  # stop if runs mix laser.py versions
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from model import make_model_from_config

# v9: env overrides so the Nanda-match runs get their own notes; defaults reproduce the original behaviour.
RUN_GLOBS = os.environ.get("RUN_GLOBS", "runs/zp113_f03_* runs/zp97_f03_*").split()
KEY_MD = os.environ.get("KEY_MD", "notes/key_check.md")


@torch.no_grad()
def internals(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = model.blocks[0]
    r = model.embed(x) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    r = (r + a)[:, -1]
    n = F.relu(blk.mlp_in(r))
    return r, n


@torch.no_grad()
def readout(model, r, n):
    return model.unembed(r + model.blocks[0].mlp_out(n)).numpy()


def mode_mask(p, keys):
    m = np.zeros((p, p), bool)
    m[0, 0] = True
    for k in keys:
        for s in (k, p - k):
            m[s, 0] = m[0, s] = True
            for t in (k, p - k):
                m[s, t] = True
    return m


def check(model, p, idx, y):
    r, n = internals(model, p)
    full = readout(model, r, n)
    acc_full = float((full[idx].argmax(1) == y[idx]).mean())
    Fh = np.fft.fft2(n.numpy().reshape(p, p, -1), axes=(0, 1))
    P = (np.abs(Fh) ** 2).sum(2)
    power = np.array([P[mode_mask(p, [k]) & ~mode_mask(p, [])].sum() for k in range(1, p // 2 + 1)])
    order = (np.argsort(power)[::-1] + 1).tolist()
    accs = []
    key5 = np.real(np.fft.ifft2(Fh * mode_mask(p, order[:5])[:, :, None], axes=(0, 1))).reshape(p * p, -1)
    acc5 = float((readout(model, r, torch.tensor(key5, dtype=n.dtype))[idx].argmax(1) == y[idx]).mean())
    for K in range(1, p // 2 + 1):
        key = np.real(np.fft.ifft2(Fh * mode_mask(p, order[:K])[:, :, None], axes=(0, 1))).reshape(p * p, -1)
        acc = float((readout(model, r, torch.tensor(key, dtype=n.dtype))[idx].argmax(1) == y[idx]).mean())
        accs.append(acc)
        if acc >= acc_full - 0.01:
            return K, order[:K], acc_full, acc5, order
    return p // 2, order, acc_full, acc5, order


def emb_keys(model, p, K=5):
    E = model.embed.weight.detach().numpy()[:p]
    c = np.arange(p)
    pw = []
    for k in range(1, p // 2 + 1):
        B = np.stack([np.cos(2 * np.pi * k * c / p), np.sin(2 * np.pi * k * c / p)], 1)
        B /= np.linalg.norm(B, axis=0)
        pw.append(np.sum((B.T @ E) ** 2))
    return (np.argsort(pw)[::-1][:K] + 1).tolist()


out = [
    "# Key-frequency detection check (src/key_check.py)",
    "",
    "K = number of frequencies needed to stay within 0.01 of full clean-test accuracy.",
    "",
    "| run | ckpt | (A) W_L output axis K | (B) neuron-level K | (B) keys | key-only acc at K=5 | (C) embedding top-5 | overlap B5/C5 |",
    "|---|---|---|---|---|---|---|---|",
]
for d in [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]:
    if not os.path.exists(f"{d}/laser.npz"):  # Dec 3: skip runs analysed later without laser.py (no laser.npz); reproduces the original 12-run set
        continue
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    L = np.load(f"{d}/laser.npz")
    sp = np.load(f"{d}/split.npz")
    itr, ite = sp["idx_train"], sp["idx_test"]
    a_, b_ = np.divmod(np.arange(p * p), p)
    y = (a_ + b_) % p
    intr = np.zeros(p * p, bool)
    intr[itr] = True
    clean = np.array([i for i in ite if not intr[(i % p) * p + i // p]])
    model = make_model_from_config(cfg, p).eval()
    ck = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda f: int(re.findall(r"ckpt_(\d+)", f)[0]))
    ref = f"{d}/ckpt_{int(L['ref_step'])}.pt"
    for tag, f in (("ref", ref), ("final", ck[-1])):
        model.load_state_dict(torch.load(f, map_location="cpu"))
        K, keys, acc_full, acc5, order = check(model, p, clean, y)
        stp = re.findall(r"ckpt_(\d+)", f)[0]
        e5 = emb_keys(model, p)
        kA = int(L["kstar"]) // 2 if tag == "ref" else "-"
        ov = len(set(order[:5]) & set(e5))
        row = (
            f"| {os.path.basename(d)} | {tag} {stp} | {kA} | {K} | {sorted(keys)} | "
            f"{acc5:.3f} (full {acc_full:.3f}) | {sorted(e5)} | {ov}/5 |"
        )
        out.append(row)
        print(row, flush=True)
os.makedirs("notes", exist_ok=True)
open(KEY_MD, "w").write("\n".join(out) + "\n")
