"""Shared helpers for rule 57 (Dec 4). Functions copied unchanged from src/bezier51.py (rule 51) so that rule 57A can
re-fit the rule-51 curves exactly; plus the token-axis Fourier basis used by 57B, 57C and 57E. torch, CPU, float64."""
import glob, os, re
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

torch.set_default_dtype(torch.float64)
BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
if os.environ.get("R57_BASES"):  # only for code tests on small fake runs
    BASES = os.environ["R57_BASES"].split()
STARTS, CONDS, STEPS, TS = (0.25, 0.5, 0.8), ("we_four", "restart"), int(os.environ.get("R57_STEPS", 1000)), np.linspace(0, 1, 21)


def ckpts(d):
    return {int(re.findall(r"ckpt_(\d+)", s)[0]): s for s in glob.glob(f"{d}/ckpt_*.pt")}


def data(d, p):
    S = np.load(f"{d}/split.npz")
    itr, ite = S["idx_train"], S["idx_test"]
    mk = lambda i: (torch.tensor(np.stack([i // p, i % p, np.full(len(i), p)], 1)), torch.tensor((i // p + i % p) % p))
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    return mk(itr), mk(ite[~in_tr[(ite % p) * p + ite // p]])


def sd(path):
    return {k: v.double() for k, v in torch.load(path, map_location="cpu").items()}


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
def ranking(model, p):
    r, n = parts(model, p)
    Fh = np.fft.fft2(n.numpy().reshape(p, p, -1), axes=(0, 1))
    P = (np.abs(Fh) ** 2).sum(2)
    pw = [P[mode_mask(p, [k]) & ~mode_mask(p, [])].sum() for k in range(1, p // 2 + 1)]
    return (np.argsort(pw)[::-1] + 1).tolist(), r, Fh


@torch.no_grad()
def def_b_K(model, p, xc, yc):
    order, r, Fh = ranking(model, p)
    idx = (xc[:, 0] * p + xc[:, 1]).numpy()
    y = yc.numpy()
    out = lambda N: model.unembed(r + model.blocks[0].mlp_out(N)).numpy()
    full = float((out(parts(model, p)[1])[idx].argmax(1) == y).mean())
    for K in range(1, p // 2 + 1):
        N = np.real(np.fft.ifft2(Fh * mode_mask(p, order[:K])[:, :, None], axes=(0, 1))).reshape(p * p, -1)
        if float((out(torch.tensor(N))[idx].argmax(1) == y).mean()) >= full - 0.01:
            return K
    return p // 2


def first(M, key, thr, t0=0):
    i = np.where((M["step"] >= t0) & (M[key] >= thr))[0]
    return None if not len(i) else int(M["step"][i[0]])


def curve_params(s0, c, s1, t):
    return {k: (1 - t) ** 2 * s0[k] + 2 * t * (1 - t) * c[k] + t**2 * s1[k] for k in s0}


def bezier(model, s0, s1, x, y, seed):
    c = {k: ((s0[k] + s1[k]) / 2).clone().requires_grad_(True) for k in s0}
    opt = torch.optim.Adam(list(c.values()), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        t = float(torch.rand(1, generator=g))
        loss = F.cross_entropy(functional_call(model, curve_params(s0, c, s1, t), (x,)), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach() for k, v in c.items()}


barrier = lambda L: float(L[:, 1].max() - 0.5 * (L[0, 1] + L[-1, 1]))


# ---- rule 57 additions -------------------------------------------------------------------------------------------
def keys_b(model, p, xc, yc):
    """Definition-B key set: the top-K neuron frequencies, K = def_b_K."""
    K = def_b_K(model, p, xc, yc)
    return ranking(model, p)[0][:K]


def token_basis(p, keys, const=True):
    """Orthonormal p x m basis over the token index: (constant), cos and sin of each key frequency."""
    c = np.arange(p)
    cols = [np.ones(p) / np.sqrt(p)] if const else []
    for k in keys:
        for v in (np.cos(2 * np.pi * k * c / p), np.sin(2 * np.pi * k * c / p)):
            cols.append(v / np.linalg.norm(v))
    return torch.tensor(np.stack(cols, 1))


def share_in(B, W):
    """Share of W's squared norm (rows = tokens) inside span(B)."""
    return float((B @ (B.T @ W)).pow(2).sum() / max(float(W.pow(2).sum()), 1e-300))


def four_we(W, p):
    """open_search four/w_e: share of W's non-constant Fourier energy in its 5 strongest frequencies."""
    P = (np.abs(np.fft.fft(np.asarray(W), axis=0)) ** 2).sum(1)
    per = np.array([P[k] + P[p - k] for k in range(1, (p - 1) // 2 + 1)])
    return float(np.sort(per)[::-1][:5].sum() / max(per.sum(), 1e-30))


@torch.no_grad()
def neuron_key_share(model, p, keys):
    """Share of the MLP neurons' activation energy (over the p x p input grid) in the key 2-D Fourier modes (rule-15 split)."""
    _, n = parts(model, p)
    Fh = np.fft.fft2(n.numpy().reshape(p, p, -1), axes=(0, 1))
    P = (np.abs(Fh) ** 2).sum(2)
    return float(P[mode_mask(p, keys)].sum() / max(P.sum(), 1e-300))


@torch.no_grad()
def evaluate(model, P, x, y, xc, yc):
    return (float(F.cross_entropy(functional_call(model, P, (x,)), y)),
            float((functional_call(model, P, (xc,)).argmax(-1) == yc).double().mean()))
