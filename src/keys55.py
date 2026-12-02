"""Rule 55c (Dec 2; POST HOC, analysis of saved checkpoints; needs torch, run on the Mac): key frequencies of the composite-
modulus base runs.    python src/keys55.py   # -> notes/keys55.md
For zp111_f03_tf_s0-2 (n = 111 = 3 x 37) and zp115_f03_tf_s0-2 (n = 115 = 5 x 23), at the last checkpoint: the neuron-level
definition-B key set as in rules 43 / 47b (MLP neurons' 2-D Fourier power ranks the frequencies; K = smallest K whose
key-only ablation keeps clean accuracy within 0.01 of the full model; uses clean test pairs: hindsight, analysis only).
Reported: the key set, which keys share a factor with n (gcd(k, n) > 1), and the share of ALL frequencies 1..(n-1)/2 that
share a factor (what a random key would do).
"""

import glob, json, math, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config

torch.set_default_dtype(torch.float64)


def mode_mask(p, keys):
    m = np.zeros((p, p), bool)
    m[0, 0] = True
    for k in keys:
        for s in (k, p - k):
            m[s, 0] = m[0, s] = True
            for t in (k, p - k):
                m[s, t] = True
    return m


@torch.no_grad()
def parts(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = model.blocks[0]
    r = model.embed(x) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    r = (r + a)[:, -1]
    return r, F.relu(blk.mlp_in(r))


@torch.no_grad()
def keys_B(model, p, xc, yc):
    r, n = parts(model, p)
    Fh = np.fft.fft2(n.numpy().reshape(p, p, -1), axes=(0, 1))
    P = (np.abs(Fh) ** 2).sum(2)
    pw = [P[mode_mask(p, [k]) & ~mode_mask(p, [])].sum() for k in range(1, p // 2 + 1)]
    order = (np.argsort(pw)[::-1] + 1).tolist()
    idx = (xc[:, 0] * p + xc[:, 1]).numpy()
    y = yc.numpy()
    out = lambda N: model.unembed(r + model.blocks[0].mlp_out(N)).numpy()
    full = float((out(n)[idx].argmax(1) == y).mean())
    for K in range(1, p // 2 + 1):
        N = np.real(np.fft.ifft2(Fh * mode_mask(p, order[:K])[:, :, None], axes=(0, 1))).reshape(p * p, -1)
        if float((out(torch.tensor(N))[idx].argmax(1) == y).mean()) >= full - 0.01:
            return order[:K], full
    return order, full


def clean(d, p):
    S = np.load(f"{d}/split.npz")
    itr, ite = S["idx_train"], S["idx_test"]
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    i = ite[~in_tr[(ite % p) * p + ite // p]]
    return torch.tensor(np.stack([i // p, i % p, np.full(len(i), p)], 1)), torch.tensor((i // p + i % p) % p)


out = [
    "# Rule 55c: key frequencies at composite moduli (POST HOC; src/keys55.py)",
    "",
    "| n | base | last ckpt | full clean acc | K | key frequencies (strongest first) | keys sharing a factor with n | share of all frequencies sharing a factor |",
    "|---|---|---|---|---|---|---|---|",
]
tot = sh = 0
for n in (111, 115):
    base_rate = sum(math.gcd(k, n) > 1 for k in range(1, n // 2 + 1)) / (n // 2)
    for s in (0, 1, 2):
        b = f"zp{n}_f03_tf_s{s}"
        d = f"runs/{b}"
        if not os.path.exists(f"{d}/metrics.npz"):
            out.append(f"| {n} | {b} | missing ||||||")
            continue
        cfg = json.load(open(f"{d}/config.json"))
        model = make_model_from_config(cfg, n).double().eval()
        last = max(int(re.findall(r"ckpt_(\d+)", q)[0]) for q in glob.glob(f"{d}/ckpt_*.pt"))
        model.load_state_dict({k: v.double() for k, v in torch.load(f"{d}/ckpt_{last}.pt", map_location="cpu").items()})
        xc, yc = clean(d, n)
        keys, full = keys_B(model, n, xc, yc)
        shared = [k for k in keys if math.gcd(k, n) > 1]
        tot += len(keys)
        sh += len(shared)
        out.append(
            f"| {n} | {b} | {last} | {full:.3f} | {len(keys)} | {keys} | {shared if shared else 'none'} | {base_rate:.3f} |"
        )
        print(out[-1], flush=True)
out += ["", f"All six runs together: {sh} of {tot} key frequencies share a factor with n."]
open("notes/keys55.md", "w").write("\n".join(out) + "\n")
print(out[-1])
