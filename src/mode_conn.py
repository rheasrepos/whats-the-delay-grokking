"""Rule 43 (Nov 25): does the straight-line loss barrier follow the key-frequency overlap? Replication on the fresh seeds
3-5. Saved checkpoints only; nothing is trained. Needs torch (run on the Mac).

    python src/mode_conn.py            # -> notes/mode_conn.md, figures/mode_conn.png

Lines (Rhea: all 3 starts): for each fresh base zp113_f03_{tf,wd3}_s3-5 and each rule-32 continuation ct32_<base>_f<s>_<c>,
s in 0.25 / 0.5 / 0.8: from the base run's checkpoint nearest (its own all-pairs grok + the continuation's post-grok
offset) to the continuation's last checkpoint. c = we_four gives the 18 EDITED lines that are tested. ct32 has no rand0
runs; the restart lines (uncut base continuing) are a sanity check only.
Along each line (1 - a) W_base + a W_cont, a = 0, 0.05, ..., 1, all parameters: train loss and clean test accuracy.
  barrier = max train loss on the line - mean of the two end losses (as in rule 42)
  keys    = MLP-neuron Fourier ranking (key_check.py definition B). K = definition-B count at the base endpoint (smallest
            K whose key-only ablation keeps clean accuracy within 0.01 of the full model); both ends use their own top-K.
            seeds 3-5 are not in notes/key_check.md, so K is computed here. overlap = |shared| / K.
PRE-REGISTERED (Rhea): a line FOLLOWS the prediction if (overlap <= 2/3 and barrier > 0.5) or (overlap > 2/3 and
barrier <= 0.5). PASS if >= 80% of the edited lines follow it AND there are >= 3 low-overlap (<= 2/3) edited lines;
fewer than 3 low-overlap lines -> INCONCLUSIVE; otherwise FAIL.
EXPLORATORY (Rhea): weight-norm ratio ||W_cont|| / ||W_base|| per line, and its Spearman correlation with the barrier,
next to the correlation of key overlap with the barrier.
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
from matplotlib.lines import Line2D
from model import make_model_from_config

torch.set_default_dtype(torch.float64)
BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
STARTS, CONDS = (0.25, 0.5, 0.8), ("we_four", "restart")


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


@torch.no_grad()
def line(model, s0, s1, x, y, xc, yc):
    out = []
    for a in np.linspace(0, 1, 21):
        model.load_state_dict({k: (1 - a) * s0[k] + a * s1[k] for k in s0})
        out.append((a, float(F.cross_entropy(model(x), y)), float((model(xc).argmax(-1) == yc).double().mean())))
    return np.array(out)


def first(M, key, thr, t0=0):
    i = np.where((M["step"] >= t0) & (M[key] >= thr))[0]
    return None if not len(i) else int(M["step"][i[0]])


def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (np.asarray(a), np.asarray(b)))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else np.nan


rows, rec, lines_ = [], [], {}
for b in BASES:
    cfg = json.load(open(f"runs/{b}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).double().eval()
    (x, y), (xc, yc) = data(f"runs/{b}", p)
    MB = np.load(f"runs/{b}/metrics.npz")
    bck = ckpts(f"runs/{b}")
    gb = first(MB, "test_acc", 0.99)
    for f in STARTS:
        for c in CONDS:
            d = f"runs/ct32_{b}_f{f}_{c}"
            if not os.path.exists(f"{d}/metrics.npz") or gb is None:
                continue
            M = np.load(f"{d}/metrics.npz")
            t0 = json.load(open(f"{d}/config.json"))["start_step"]
            ck = ckpts(d)
            last = max(ck)
            ga = first(M, "test_acc", 0.99, t0)
            off = last - (ga if ga is not None else last)
            sb = min(bck, key=lambda q: abs(q - (gb + off)))
            s0, s1 = sd(bck[sb]), sd(ck[last])
            model.load_state_dict(s0)
            K = def_b_K(model, p, xc, yc)
            k0 = set(ranking(model, p)[0][:K])
            model.load_state_dict(s1)
            k1 = set(ranking(model, p)[0][:K])
            L = line(model, s0, s1, x, y, xc, yc)
            bar = float(L[:, 1].max() - 0.5 * (L[0, 1] + L[-1, 1]))
            ov = len(k0 & k1) / K
            nr = float(
                torch.sqrt(sum((v**2).sum() for v in s1.values())) / torch.sqrt(sum((v**2).sum() for v in s0.values()))
            )
            follows = (ov <= 2 / 3 and bar > 0.5) or (ov > 2 / 3 and bar <= 0.5)
            rec.append(dict(b=b, f=f, c=c, bar=bar, ov=ov, nr=nr, follows=follows))
            lines_[(b, f, c)] = L
            rows.append(
                f"| {b} | {f} | {c} | {sb} | {last} | {K} | {sorted(k0)} | {sorted(k1)} | {ov:.2f} | {bar:.4f} | "
                f"{L[:, 2].min():.3f} | {nr:.3f} | {'yes' if follows else 'no'} |"
            )
            print(rows[-1], flush=True)

E = [r for r in rec if r["c"] == "we_four"]
nlow = sum(r["ov"] <= 2 / 3 for r in E)
nf = sum(r["follows"] for r in E)
v = "INCONCLUSIVE (fewer than 3 low-overlap lines)" if nlow < 3 else ("PASS" if nf >= 0.8 * len(E) else "FAIL")
out = [
    "# Rule 43: straight-line barrier vs key-frequency overlap, fresh seeds 3-5 (src/mode_conn.py)",
    "",
    "Definitions and the pre-registered test are in the script docstring.",
    "",
    f"## Pre-registered test: {nf}/{len(E)} edited (we_four) lines follow the prediction; low-overlap lines: {nlow} -> **{v}**",
    "",
    "| base | start | condition | base ckpt | cont ckpt | K | base keys | cont keys | overlap | barrier | min clean acc | norm ratio | follows |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
] + rows
out += [
    "",
    "## EXPLORATORY: what tracks the barrier across the edited lines (Spearman)",
    "",
    f"- key overlap vs barrier: {spearman([r['ov'] for r in E], [r['bar'] for r in E]):+.2f}",
    f"- norm ratio vs barrier: {spearman([r['nr'] for r in E], [r['bar'] for r in E]):+.2f}",
    f"- key overlap vs norm ratio: {spearman([r['ov'] for r in E], [r['nr'] for r in E]):+.2f}",
    f"- restart lines (sanity check, same uncut trajectory): max barrier {max([r['bar'] for r in rec if r['c'] == 'restart'], default=np.nan):.4f}",
]
open("notes/mode_conn.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[:6] + out[-6:]))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
for r in E:
    axs[0].scatter(r["ov"], r["bar"], color="#ff8c42" if r["follows"] else "#333333", s=22)
axs[0].axhline(0.5, color="gray", ls=":")
axs[0].axvline(2 / 3, color="gray", ls=":")
axs[0].set_yscale("symlog", linthresh=0.01)
axs[0].set(
    xlabel="key-frequency overlap of the two ends (share of the base's keys kept; dotted = 2/3)",
    ylabel="loss barrier on the straight line (symlog scale; dotted = 0.5)",
    title="straight-line loss barrier vs key overlap, edited lines (orange = follows the prediction)",
)
for (b, f, c), L in lines_.items():
    axs[1].plot(L[:, 0], L[:, 1], color="#ff8c42" if c == "we_four" else "#333333", alpha=0.5, lw=1)
axs[1].set(
    xlabel="position on the straight line (0 = base run's end, 1 = continuation's end)",
    ylabel="training loss (symlog scale)",
    yscale="symlog",
    title="training loss vs position on the line, all lines",
)
axs[1].legend(handles=[Line2D([], [], color="#ff8c42", lw=1), Line2D([], [], color="#333333", lw=1)],
              labels=["W_E Fourier edit continuation", "no edit (restart) continuation"], fontsize=8, frameon=False)  # legend proxies, not drawn
header(fig, "Straight-line mode connectivity: loss barrier vs key-frequency overlap, and loss along each line (fresh seeds, three starts)",
       "Pre-registered (rule 43): a high barrier was predicted when the two ends share few key frequencies.")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/mode_conn.png", dpi=160, bbox_inches="tight")
print("wrote notes/mode_conn.md and figure")
