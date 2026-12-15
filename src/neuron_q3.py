"""Rule 15: Q3 at the NEURON level (replaces the withdrawn output-axis Q3).

    python src/neuron_q3.py         # runs with a valid reference checkpoint; writes runs/<r>/neuron_q3.npz, notes/neuron_q3.md

At each checkpoint t, the MLP neurons at '=' are functions of (a, b). Split them by 2-D Fourier modes over (a, b):
    N = N_key + N_rest     (key = modes (0,0),(+-k,0),(0,+-k),(+-k,+-k) for the run's neuron-level key frequencies,
                            from notes/key_check.md; same split as an earlier project's ablate_leftover.py)
Their contributions to the (output-centered) logits through W_L = W_U W_out:
    L_key = N_key Wc^T,  L_rest = N_rest Wc^T.
N_key and N_rest are orthogonal over the input pairs, so ||L||^2 = ||L_key||^2 + ||L_rest||^2 exactly.
Primary number:  rest share  s = ||L_rest||^2 / ||L||^2  (fraction of the MLP's logit signal carried by non-circuit
neurons; an earlier project's: before grokking this part IS the memorization).
  uncut at t        : s(t)
  rank-k cut of W_L : s_cut(t) with Wc -> Wc^(k), for k = 2K (neuron-level) and the validation-chosen fine-grid rank
  training t -> ref : s(ref)
Also: cut keeps ||L_key,cut||/||L_key|| (always <= 1) and removes 1 - ||L_rest,cut||/||L_rest||; training's ratios
||L_key(ref)||/||L_key(t)|| and ||L_rest(ref)||/||L_rest(t)|| (can exceed 1: reported as growth, not as shares).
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
OUT_MD = os.environ.get("OUT_MD", "notes/neuron_q3.md")

KEYS = {}
for line in open(KEY_MD):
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
def neurons(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = model.blocks[0]
    r = model.embed(x) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    return F.relu(blk.mlp_in((r + a)[:, -1])).numpy().astype(np.float64)


def trunc(W, k):
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return (U[:, :k] * S[:k]) @ Vt[:k]


FR = [0.5, 0.8, 0.9, 0.95]
out = [
    "# Neuron-level Q3 (src/neuron_q3.py, rule 15)",
    "",
    "Rest share = fraction of the MLP's logit signal carried by non-circuit neurons (squared norm).",
    "",
    "| run | at | uncut | cut k=2K | cut k=val | end of training (ref) | cut 2K: keeps key / removes rest | training: key x / rest x |",
    "|---|---|---|---|---|---|---|---|",
]
for d in [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]:
    if not os.path.exists(f"{d}/laser.npz"):  # Dec 3: skip runs analysed later without laser.py (no laser.npz); reproduces the original 12-run set
        continue
    name = os.path.basename(d)
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    L = np.load(f"{d}/laser.npz")
    M = np.load(f"{d}/metrics.npz")
    st = L["step"]
    ref = int(L["ref_step"])
    tg = float(M["step"][np.argmax(M["test_acc"] >= 0.95)])
    if ref <= tg or name not in KEYS:
        out.append(f"| {name} | excluded (reference checkpoint precedes the grok) |||||||")
        continue
    key = KEYS[name]
    K = len(key)
    mk = mode_mask(p, key)[:, :, None]
    model = make_model_from_config(cfg, p).eval()

    def parts(step):
        sd = torch.load(f"{d}/ckpt_{step}.pt", map_location="cpu")
        model.load_state_dict(sd)
        N = neurons(model, p)
        Fh = np.fft.fft2(N.reshape(p, p, -1), axes=(0, 1))
        Nk = np.real(np.fft.ifft2(Fh * mk, axes=(0, 1))).reshape(p * p, -1)
        Nr = N - Nk
        WL = sd["unembed.weight"].numpy().astype(np.float64) @ sd["blocks.0.mlp_out.weight"].numpy().astype(np.float64)
        return Nk, Nr, WL - WL.mean(0, keepdims=True)

    nk = lambda Nk, Nr, W: (np.linalg.norm(Nk @ W.T), np.linalg.norm(Nr @ W.T))
    Nk, Nr, Wc = parts(ref)
    ek, er = nk(Nk, Nr, Wc)
    s_ref = er**2 / (ek**2 + er**2)
    rec = {k: [] for k in ["step", "s", "s_cut2K", "s_cutval", "keep2K", "rem2K", "train_key", "train_rest"]}
    for i, s in enumerate(st):
        Nk, Nr, Wc = parts(int(s))
        k_, r_ = nk(Nk, Nr, Wc)
        kv = int(L["fine/sel_k/w_l"][i])
        W2, Wv = trunc(Wc, 2 * K), (trunc(Wc, kv) if kv > 0 else Wc)
        k2, r2 = nk(Nk, Nr, W2)
        kvv, rvv = nk(Nk, Nr, Wv)
        rec["step"].append(int(s))
        rec["s"].append(r_**2 / (k_**2 + r_**2))
        rec["s_cut2K"].append(r2**2 / max(k2**2 + r2**2, 1e-30))
        rec["s_cutval"].append(rvv**2 / max(kvv**2 + rvv**2, 1e-30))
        rec["keep2K"].append(k2 / max(k_, 1e-30))
        rec["rem2K"].append(1 - r2 / max(r_, 1e-30))
        rec["train_key"].append(ek / max(k_, 1e-30))
        rec["train_rest"].append(er / max(r_, 1e-30))
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["s_ref"] = s_ref
    np.savez(f"{d}/neuron_q3.npz", key=np.array(key), **rec)
    for f in FR:
        i = int(np.argmin(abs(st - f * tg)))
        row = (
            f"| {name} | {f} t_gen (step {st[i]}) | {rec['s'][i]:.3f} | {rec['s_cut2K'][i]:.3f} | {rec['s_cutval'][i]:.3f} "
            f"(k={int(L['fine/sel_k/w_l'][i])}) | {s_ref:.3f} | {rec['keep2K'][i]:.2f} / {rec['rem2K'][i]:.2f} | "
            f"{rec['train_key'][i]:.2f} / {rec['train_rest'][i]:.2f} |"
        )
        out.append(row)
        print(row, flush=True)
open(OUT_MD, "w").write("\n".join(out) + "\n")
