"""EXPLORATORY (Nov 18): does the W_E Fourier projection SKIP cleanup or make it happen fast? "rest share" at every
saved checkpoint of a continuation (the ct15b_ rerun saves one every 100 steps), with the same definition as
src/neuron_q3.py (rule 15): neurons split by 2-D Fourier modes over (a, b) with the base run's key set, through the
output-centered W_L; rest share s = ||L_rest||^2 / (||L_key||^2 + ||L_rest||^2).

    python src/rest_after_cut.py                         # runs/ct15b_*_f0.5_* -> notes/rest_after_cut.md
    RUN_GLOB="runs/ct15b_*" python src/rest_after_cut.py

Reported per continuation: s right after the cut (step 0 of the continuation), at the clean grok (first evaluation
>= 0.95), and at the last checkpoint; and the base run's end-of-training value s(ref) from neuron_q3.npz, for scale.
"""

import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config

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
def rest_share(model, sd, p, mk):
    model.load_state_dict(sd)
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = model.blocks[0]
    r = model.embed(x) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    N = F.relu(blk.mlp_in((r + a)[:, -1])).numpy().astype(np.float64)
    Fh = np.fft.fft2(N.reshape(p, p, -1), axes=(0, 1))
    Nk = np.real(np.fft.ifft2(Fh * mk[:, :, None], axes=(0, 1))).reshape(p * p, -1)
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
    mk = mode_mask(p, KEYS[base])
    cks = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda q: int(re.findall(r"ckpt_(\d+)", q)[0]))
    steps = np.array([int(re.findall(r"ckpt_(\d+)", q)[0]) for q in cks])
    s = np.array([rest_share(model, torch.load(q, map_location="cpu"), p, mk) for q in cks])
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    gk = float(M["step"][np.argmax(a >= 0.95)]) if (a >= 0.95).any() else np.nan
    ig = int(np.argmin(abs(steps - gk))) if np.isfinite(gk) else -1
    Q = np.load(f"runs/{base}/neuron_q3.npz")
    s_ref = float(Q["s_ref"])
    np.savez(f"{d}/rest_after_cut.npz", step=steps, s=s)
    rows.append(
        (
            base,
            f,
            cond,
            steps[0],
            s[0],
            gk - steps[0],
            s[ig] if ig >= 0 else np.nan,
            steps[-1] - steps[0],
            s[-1],
            s_ref,
            len(steps),
        )
    )
    print(nm, f"s: cut {s[0]:.3f}  grok {rows[-1][6]:.3f}  last {s[-1]:.3f}  base end {s_ref:.3f}", flush=True)

out = [
    "# Rest share after the cut (EXPLORATORY; src/rest_after_cut.py)",
    "",
    "| base run | start | condition | steps to grok | rest share right after cut | at the grok | at last checkpoint (steps after cut) | base run end of training | checkpoints |",
    "|---|---|---|---|---|---|---|---|---|",
]
out += [
    f"| {b} | {f} | {c} | {g:.0f} | {s0:.3f} | {sg:.3f} | {sl:.3f} (+{dl}) | {sr:.3f} | {n} |"
    for b, f, c, t0, s0, g, sg, dl, sl, sr, n in rows
]
open("notes/rest_after_cut.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
