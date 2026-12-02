"""Layer explorer export (Nov 24): one JSON with every saved checkpoint of the base run, for the 3-D layer viewer.
Needs torch (run on the Mac). Reads only saved files of runs/zp113_f03_tf_s0; trains nothing.

    python src/export_layers.py                 # -> explore/layers_zp113_f03_tf_s0.json
    python src/export_layers.py zp113_f03_wd3_s0   # any base run with open_search.npz, barlow_r.npz, laser_timing.npz

Four layers, each in FIXED coordinates (the same 3 axes at every step, so movement is real movement, not a rotating camera):
  W_E   token rows (p points)            axes = cos(w1 t), sin(w1 t), cos(w2 t) directions of the FINAL W_E
  MLP   neuron activations at '=' for 400 sampled (a, b) pairs; axes = least-squares directions in neuron space that best
        carry cos(w1 s), sin(w1 s), cos(w2 s) with s = a + b, fitted on the FINAL checkpoint
  W_L   the model's logits for the same 400 pairs, read along cos(w1 c), sin(w1 c), cos(w2 c) over the answer c
        (fixed by construction; nothing fitted)
  W_U   output-token rows (p points)     axes = as for W_E, from the FINAL W_U
w1, w2 = the two frequencies with the most power in the final model's logits over c. Each layer also reports the share of
its (centred) variance that its 3 axes hold at that step ("how much of the layer the picture shows").
Side panels, per checkpoint, from files the project already has: train / clean test accuracy (open_search.npz), train /
test loss (metrics.npz), four/w_e and erank/w_l (open_search.npz), SVD-circuit overlap of W_E and W_U (laser_timing.npz),
neuron redundancy R (barlow_r.npz), and the share of alive neurons whose dominant 2-D Fourier mode is a key frequency
(computed here, as in src/postcut_trace.py).
"""

import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from open_search import mode_mask

RUN = sys.argv[1] if len(sys.argv) > 1 else "zp113_f03_tf_s0"
d = f"runs/{RUN}"
cfg = json.load(open(f"{d}/config.json"))
p = cfg["p"]
model = make_model_from_config(cfg, p).eval()
KEYS = {}
for line in open("notes/key_check.md"):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]
cks = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda q: int(re.findall(r"ckpt_(\d+)", q)[0]))
steps = [int(re.findall(r"ckpt_(\d+)", q)[0]) for q in cks]
split = np.load(f"{d}/split.npz")
in_tr = np.zeros(p * p, bool)
in_tr[split["idx_train"]] = True
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(p * p, 400, replace=False))
A, B = idx // p, idx % p
S = (A + B) % p
x_all = torch.tensor(np.stack([np.repeat(np.arange(p), p), np.tile(np.arange(p), p), np.full(p * p, p)], 1))


@torch.no_grad()
def forward(sd):
    model.load_state_dict(sd)
    blk = model.blocks[0]
    r = model.embed(x_all) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    h = (r + a)[:, -1]
    N = F.relu(blk.mlp_in(h))
    logits = model.unembed(h + blk.mlp_out(N))
    return N.double().numpy(), logits.double().numpy()


def wave(k, v, fn):
    return fn(2 * np.pi * k * v / p)


sd_f = torch.load(cks[-1], map_location="cpu")
N_f, L_f = forward(sd_f)
c = np.arange(p)
Lc = L_f - L_f.mean(1, keepdims=True)
pw = [np.sum((Lc @ wave(k, c, np.cos)) ** 2 + (Lc @ wave(k, c, np.sin)) ** 2) for k in range(1, (p - 1) // 2 + 1)]
w1, w2 = [int(k) + 1 for k in np.argsort(pw)[::-1][:2]]
OUT_AX = np.stack([wave(w1, c, np.cos), wave(w1, c, np.sin), wave(w2, c, np.cos)], 1)
OUT_AX /= np.linalg.norm(OUT_AX, axis=0)


def row_axes(W):  # p x d -> d x 3 orthonormal directions carrying cos/sin(w1 t), cos(w2 t)
    t = np.arange(W.shape[0])
    V = np.stack([wave(w1, t, np.cos) @ W, wave(w1, t, np.sin) @ W, wave(w2, t, np.cos) @ W], 1)
    return np.linalg.qr(V)[0]


AX_E = row_axes(sd_f["embed.weight"].double().numpy()[:p])
AX_U = row_axes(sd_f["unembed.weight"].double().numpy()[:p])
tgt = np.stack([wave(w1, S, np.cos), wave(w1, S, np.sin), wave(w2, S, np.cos)], 1)
Nf = N_f[idx] - N_f[idx].mean(0)
AX_N = np.linalg.qr(np.linalg.lstsq(Nf, tgt, rcond=None)[0])[0]


def coords(X, ax):
    Xc = X - X.mean(0, keepdims=True)
    Y = Xc @ ax
    share = float((Y**2).sum() / max((Xc**2).sum(), 1e-30))
    return np.round(Y, 4).tolist(), round(share, 4)


km = mode_mask(p, KEYS[RUN])
km[0, 0] = False
Z = np.load(f"{d}/open_search.npz")
BR = np.load(f"{d}/barlow_r.npz")
LT = np.load(f"{d}/laser_timing.npz")
M = np.load(f"{d}/metrics.npz")


def at(arr_steps, arr, s):
    i = int(np.argmin(abs(np.asarray(arr_steps, float) - s)))
    return float(arr[i]) if abs(arr_steps[i] - s) <= 1 else None


frames = []
for q, s in zip(cks, steps):
    sd = torch.load(q, map_location="cpu")
    N, L = forward(sd)
    e, se = coords(sd["embed.weight"].double().numpy()[:p], AX_E)
    u, su = coords(sd["unembed.weight"].double().numpy()[:p], AX_U)
    n, sn = coords(N[idx], AX_N)
    l, sl = coords(L[idx] - L[idx].mean(1, keepdims=True), OUT_AX)
    P = np.abs(np.fft.fft2(N.reshape(p, p, -1), axes=(0, 1))) ** 2
    P[0, 0, :] = 0
    alive = N.max(0) > 0
    dom = P.reshape(p * p, -1).argmax(0)
    nk = float(km.ravel()[dom][alive].mean()) if alive.any() else None
    frames.append(
        dict(
            step=s,
            layers=dict(w_e=e, mlp=n, w_l=l, w_u=u),
            share=dict(w_e=se, mlp=sn, w_l=sl, w_u=su),
            side={
                "acc_train": at(Z["step"], Z["acc/train"], s),
                "acc_clean": at(Z["step"], Z["acc/clean"], s),
                "loss_train": at(M["step"], M["train_loss"], s),
                "loss_test": at(M["step"], M["test_loss"], s),
                "four_w_e": at(Z["step"], Z["four/w_e"], s),
                "erank_w_l": at(Z["step"], Z["erank/w_l"], s),
                "svd_overlap_w_e": at(LT["step"], LT["w_e"], s),
                "svd_overlap_w_u": at(LT["step"], LT["w_u"], s),
                "redundancy_R": at(BR["step"], BR["R"], s),
                "neur_key_share": nk,
            },
        )
    )
    print(f"step {s}", flush=True)
tg = float(Z["step"][np.argmax(Z["acc/clean"] >= 0.95)])
tm = float(Z["step"][np.argmax(Z["acc/train"] >= 0.99)])
os.makedirs("explore", exist_ok=True)
json.dump(
    dict(
        run=RUN,
        p=p,
        w1=w1,
        w2=w2,
        keys=KEYS[RUN],
        t_mem=tm,
        t_gen=tg,
        pairs=dict(a=A.tolist(), b=B.tolist(), s=S.tolist(), train=in_tr[idx].tolist()),
        frames=frames,
    ),
    open(f"explore/layers_{RUN}.json", "w"),
    separators=(",", ":"),
)
print(
    f"wrote explore/layers_{RUN}.json: {len(frames)} frames, {os.path.getsize(f'explore/layers_{RUN}.json') / 1e6:.1f} MB"
)
