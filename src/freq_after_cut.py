"""EXPLORATORY (Nov 19): after the W_E Fourier cut, does the model keep the base run's key frequencies, or switch?
Prompted by wd3_s2 (rest share rises to 0.88 at the grok); run on ALL six we_four continuations at start 0.5, plus
their rand0 and restart controls, so wd3_s2 is not singled out.

    python src/freq_after_cut.py        # runs/ct15b_*_f0.5_* -> notes/freq_after_cut.md

At the clean grok checkpoint and the last checkpoint of each continuation:
  own keys     neuron-level key set found the same way as src/key_check.py (B): rank frequencies by MLP-neuron power in
               modes (+-k,0), (0,+-k), (+-k,+-k); smallest K whose key-only clean accuracy is within 0.01 of full.
  overlap      how many of the base run's keys (notes/key_check.md) are in the own key set.
  s(base keys) rest share with the base run's key set (as src/rest_after_cut.py)
  s(own keys)  rest share with the continuation's own key set at that checkpoint.
Reading (no pass mark): if s(own keys) is low where s(base keys) is high, the high rest share comes from a frequency
switch, not from a model that generalizes without cleanup.
"""

import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from groups import make_group
from data import make_dataset

RUN_GLOB = os.environ.get("RUN_GLOB", "runs/ct15b_*_f0.5_*")
KEYS = {}
for line in open(os.environ.get("KEY_MD", "notes/key_check.md")):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]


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
def internals(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = model.blocks[0]
    r = model.embed(x) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    r = (r + a)[:, -1]
    return r, F.relu(blk.mlp_in(r))


@torch.no_grad()
def acc_with(model, r, n, idx, y):
    return float((model.unembed(r + model.blocks[0].mlp_out(n)).numpy()[idx].argmax(1) == y[idx]).mean())


def own_keys(model, p, idx, y):
    r, n = internals(model, p)
    full = acc_with(model, r, n, idx, y)
    Fh = np.fft.fft2(n.numpy().reshape(p, p, -1), axes=(0, 1))
    P = (np.abs(Fh) ** 2).sum(2)
    power = np.array([P[mode_mask(p, [k]) & ~mode_mask(p, [])].sum() for k in range(1, p // 2 + 1)])
    order = (np.argsort(power)[::-1] + 1).tolist()
    for K in range(1, p // 2 + 1):
        nk = np.real(np.fft.ifft2(Fh * mode_mask(p, order[:K])[:, :, None], axes=(0, 1))).reshape(p * p, -1)
        if acc_with(model, r, torch.tensor(nk, dtype=n.dtype), idx, y) >= full - 0.01:
            return order[:K], n
    return order, n


def rest_share(sd, N, p, keys):
    N = N.numpy().astype(np.float64)
    Fh = np.fft.fft2(N.reshape(p, p, -1), axes=(0, 1))
    Nk = np.real(np.fft.ifft2(Fh * mode_mask(p, keys)[:, :, None], axes=(0, 1))).reshape(p * p, -1)
    Nr = N - Nk
    WL = sd["unembed.weight"].numpy().astype(np.float64) @ sd["blocks.0.mlp_out.weight"].numpy().astype(np.float64)
    W = WL - WL.mean(0, keepdims=True)
    ek, er = np.linalg.norm(Nk @ W.T), np.linalg.norm(Nr @ W.T)
    return er**2 / max(ek**2 + er**2, 1e-30)


rows = []
for d in sorted(glob.glob(RUN_GLOB)):
    nm = os.path.basename(d)
    m = re.match(r"ct\w*?_(zp\S+?)_f([\d.]+)_(\w+)$", nm)
    if not m or not os.path.exists(f"{d}/metrics.npz"):
        continue
    base, f, cond = m.groups()
    if base not in KEYS:
        continue
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).eval()
    G = make_group(cfg.get("group", "zp"), p)
    D = make_dataset(G, cfg["train_frac"], cfg["seed"])
    itr, ite = D["idx_train"].numpy(), D["idx_test"].numpy()
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    idx = ite[~in_tr[(ite % p) * p + ite // p]]
    y = ((np.arange(p * p) // p) + (np.arange(p * p) % p)) % p
    cks = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda q: int(re.findall(r"ckpt_(\d+)", q)[0]))
    steps = np.array([int(re.findall(r"ckpt_(\d+)", q)[0]) for q in cks])
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    if not (a >= 0.95).any():
        continue
    gk = float(M["step"][np.argmax(a >= 0.95)])
    bk = KEYS[base]
    for lab, i in (("grok", int(np.argmin(abs(steps - gk)))), ("last", len(steps) - 1)):
        sd = torch.load(cks[i], map_location="cpu")
        model.load_state_dict(sd)
        ok, N = own_keys(model, p, idx, y)
        rows.append(
            (
                base,
                cond,
                lab,
                int(steps[i] - steps[0]),
                bk,
                sorted(ok),
                len(set(ok) & set(bk)),
                rest_share(sd, N, p, bk),
                rest_share(sd, N, p, ok),
            )
        )
        print(nm, lab, "base", bk, "own", sorted(ok), f"s(base) {rows[-1][7]:.3f} s(own) {rows[-1][8]:.3f}", flush=True)

out = [
    "# Key frequencies after the cut (EXPLORATORY; src/freq_after_cut.py)",
    "",
    "Start 0.5. Definitions and reading in the script docstring.",
    "",
    "| base run | condition | checkpoint | steps after cut | base keys | own keys | overlap | s(base keys) | s(own keys) |",
    "|---|---|---|---|---|---|---|---|---|",
]
out += [
    f"| {b} | {c} | {l} | {t} | {bk} | {ok} | {ov}/{len(bk)} | {s1:.3f} | {s2:.3f} |"
    for b, c, l, t, bk, ok, ov, s1, s2 in rows
]
open("notes/freq_after_cut.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
