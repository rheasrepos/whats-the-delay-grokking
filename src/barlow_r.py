"""Rule 26 (Nov 22): Barlow-style neuron redundancy R across training.

    python src/barlow_r.py            # all 12 base runs -> runs/<r>/barlow_r.npz, notes/barlow_r.md, figures/barlow_r.png

R at a checkpoint = mean squared Pearson correlation between distinct MLP neurons, the neurons taken as functions of the
input pair (a, b) over all p^2 pairs (activations at the '=' position, after ReLU). Dead neurons (zero variance) are
left out; the number kept is saved. This is the quantity Barlow Twins' off-diagonal term drives to zero (Zbontar et al.
2021); it needs no key frequencies and no hindsight.

    R = 1 / (n (n-1)) * sum_{i != j} C_ij^2,   C = corr(N),  N: p^2 x n_alive

Test (Rhea's prediction: R FALLS at the grok), written before computing, hold-out protocol as the open search:
  direction  R at the reference checkpoint is below R at t_mem;
  timing     the largest post-memorisation spike of |dR/dt| / range(R) (local maximum >= 3 x the median rate, spikes
             after 1.5 x t_mem only, as the hold-out rule's POST_MEM variant) lands within NCK = 2 checkpoints of the grok.
  PASS: both hold in >= 4 of the 6 HELD-OUT runs (wd 0.3 and wd 3 at p = 113). The 6 explore runs are reported alongside.
"""

import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config

EXPLORE = [
    "zp113_f03_tf_s0",
    "zp113_f03_tf_s1",
    "zp113_f03_tf_s2",
    "zp97_f03_tf_s0",
    "zp97_f03_tf_s1",
    "zp97_f03_tf_s2",
]
HOLD = [
    "zp113_f03_wd0.3_s0",
    "zp113_f03_wd0.3_s1",
    "zp113_f03_wd0.3_s2",
    "zp113_f03_wd3_s0",
    "zp113_f03_wd3_s1",
    "zp113_f03_wd3_s2",
]
NCK = 2


@torch.no_grad()
def neurons(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = model.blocks[0]
    r = model.embed(x) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    return F.relu(blk.mlp_in((r + a)[:, -1])).double().numpy()


def R_of(N):
    sd = N.std(0)
    alive = sd > 1e-8
    N = N[:, alive]
    n = N.shape[1]
    if n < 2:
        return np.nan, int(n)
    C = np.corrcoef(N, rowvar=False)
    off = C[~np.eye(n, dtype=bool)]
    return float(np.mean(off**2)), int(n)


def run(name):
    d = f"runs/{name}"
    out = f"{d}/barlow_r.npz"
    if os.path.exists(out):
        return dict(np.load(out))
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).eval()
    cks = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda q: int(re.findall(r"ckpt_(\d+)", q)[0]))
    steps, R, alive = [], [], []
    for q in cks:
        model.load_state_dict(torch.load(q, map_location="cpu"))
        r, n = R_of(neurons(model, p))
        steps.append(int(re.findall(r"ckpt_(\d+)", q)[0]))
        R.append(r)
        alive.append(n)
    Z = np.load(f"{d}/open_search.npz")
    st = Z["step"].astype(float)
    tg = float(st[np.argmax(Z["acc/clean"] >= 0.95)])
    tm = float(st[np.argmax(Z["acc/train"] >= 0.99)])
    ref = float(Z["ref_step"])
    res = dict(step=np.array(steps, float), R=np.array(R), alive=np.array(alive), t_gen=tg, t_mem=tm, ref_step=ref)
    np.savez(out, **res)
    print(f"{name}: {len(steps)} checkpoints", flush=True)
    return res


def judge(res):
    st, R, tg, tm, ref = res["step"], res["R"], float(res["t_gen"]), float(res["t_mem"]), float(res["ref_step"])
    im, ir, ig = (int(np.argmin(abs(st - t))) for t in (tm, ref, tg))
    down = R[ir] < R[im]
    rate = np.abs(np.diff(R)) / np.diff(st) / max(R.max() - R.min(), 1e-12)
    t = st[1:]
    keep = t > 1.5 * tm
    med = np.median(rate[keep]) if keep.any() else np.nan
    peaks = [
        i
        for i in range(1, len(rate) - 1)
        if keep[i] and rate[i] >= rate[i - 1] and rate[i] >= rate[i + 1] and rate[i] >= 3 * med
    ]
    if not peaks:
        return down, False, np.nan, R[im], R[ig], R[ir]
    big = max(peaks, key=lambda i: rate[i])
    ib = big + 1  # index into st of the spike
    near = abs(ib - ig) <= NCK
    return down, near, st[ib] / tg, R[im], R[ig], R[ir]


rows, allres = [], {}
for grp, names in (("EXPLORE", EXPLORE), ("HELD-OUT", HOLD)):
    ok = 0
    for b in names:
        res = run(b)
        allres[b] = res
        down, near, tspike, rm, rg, rr = judge(res)
        ok += down and near
        rows.append(
            f"| {grp} | {b} | {rm:.4f} | {rg:.4f} | {rr:.4f} | {'down' if down else 'UP'} | {tspike:.2f} | {'yes' if near else 'no'} | {'yes' if down and near else 'no'} |"
        )
    if grp == "HELD-OUT":
        verdict = "PASS" if ok >= 4 else "FAIL"
        n_ok = ok
out = [
    "# Rule 26: Barlow-style neuron redundancy R across training (src/barlow_r.py)",
    "",
    "R = mean squared Pearson correlation between alive MLP neurons over all (a, b). Prediction (Rhea): R FALLS at the grok.",
    f"Pass: direction down AND largest post-memorisation spike within {NCK} checkpoints of the grok, in >= 4 of 6 held-out runs.",
    "",
    f"Held-out: {n_ok}/6 -> **{verdict}**",
    "",
    "| set | run | R at t_mem | R at grok | R at reference | direction | largest spike (t / t_gen) | within 2 ckpts? | pass |",
    "|---|---|---|---|---|---|---|---|---|",
] + rows
open("notes/barlow_r.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (grp, names) in zip(axs, (("explore", EXPLORE), ("held-out", HOLD))):
    for b in names:
        r = allres[b]
        ax.plot(r["step"] / float(r["t_gen"]), r["R"], label=b)
    ax.axvline(1, color="k", lw=0.8, ls="--")
    ax.set_xlim(0, 1.6)
    ax.set_xlabel("training step / clean grok step (1 = the grok, dashed)")
    ax.set_title(f"{grp} runs", fontsize=10)
    ax.legend(fontsize=6)
axs[0].set_ylabel("neuron redundancy R (mean squared correlation between MLP neurons)")
header(fig, "Neuron redundancy R vs training time, explore and held-out base runs",
       "One line per run; R = mean squared correlation between MLP neuron activations over the input grid. Pre-registered (rule 26): R was predicted to fall at the grok.")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/barlow_r.png", dpi=160, bbox_inches="tight")
print("wrote figure")
