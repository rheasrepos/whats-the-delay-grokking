"""Rule 51 (Dec 1; DESCRIPTIVE): curved mode connectivity (Garipov et al. 2018) on the rule-43 lines. Saved checkpoints
only; the only optimisation is of the curve's middle point. Needs torch (run on the Mac).

    python src/bezier51.py            # -> notes/bezier51.md, figures/bezier51.png

Lines: as src/mode_conn.py (rule 43): for each fresh base zp113_f03_{tf,wd3}_s3-5 and each ct32_<base>_f<s>_<c>,
s in 0.25 / 0.5 / 0.8, c in we_four (18 edited lines) and restart (18 sanity lines): from the base checkpoint nearest
(its own all-pairs grok + the continuation's post-grok offset) to the continuation's last checkpoint.
Curve: theta(t) = (1-t)^2 theta_0 + 2 t (1-t) theta_c + t^2 theta_1 over all parameters; theta_c starts at the midpoint
and is trained with Adam (lr 1e-3, 1000 steps, one t ~ U(0, 1) per step, full-batch training loss, no weight decay).
Evaluated at t = 0, 0.05, ..., 1: train loss and clean test accuracy.
  barrier = max train loss along the path - mean of the two end losses (straight line recomputed here with the same code)
  overlap = rule-43 key-frequency overlap (definition-B K at the base end), recomputed here.
"""

import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header
from matplotlib.lines import Line2D
from model import make_model_from_config

torch.set_default_dtype(torch.float64)
BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
STARTS, CONDS, STEPS, TS = (0.25, 0.5, 0.8), ("we_four", "restart"), 1000, np.linspace(0, 1, 21)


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


@torch.no_grad()
def evaluate(model, path_fn, x, y, xc, yc):
    out = []
    for t in TS:
        P = path_fn(float(t))
        out.append(
            (
                t,
                float(F.cross_entropy(functional_call(model, P, (x,)), y)),
                float((functional_call(model, P, (xc,)).argmax(-1) == yc).double().mean()),
            )
        )
    return np.array(out)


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
rows, rec, curves = [], [], {}
for bi, b in enumerate(BASES):
    if not os.path.exists(f"runs/{b}/config.json"):
        continue
    cfg = json.load(open(f"runs/{b}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).double().eval()
    (x, y), (xc, yc) = data(f"runs/{b}", p)
    MB = np.load(f"runs/{b}/metrics.npz")
    bck = ckpts(f"runs/{b}")
    gb = first(MB, "test_acc", 0.99)
    for fi, f in enumerate(STARTS):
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
            ov = len(k0 & k1) / K
            Ls = evaluate(model, lambda t: {k: (1 - t) * s0[k] + t * s1[k] for k in s0}, x, y, xc, yc)
            cm = bezier(model, s0, s1, x, y, seed=100 * bi + 10 * fi + (c == "restart"))
            Lc = evaluate(model, lambda t: curve_params(s0, cm, s1, t), x, y, xc, yc)
            rec.append(dict(b=b, f=f, c=c, ov=ov, bs=barrier(Ls), bc=barrier(Lc)))
            curves[(b, f, c)] = (Ls, Lc)
            rows.append(
                f"| {b} | {f} | {c} | {ov:.2f} | {barrier(Ls):.4f} | {barrier(Lc):.4f} | {Ls[:, 2].min():.3f} | {Lc[:, 2].min():.3f} |"
            )
            print(rows[-1], flush=True)
E = [r for r in rec if r["c"] == "we_four"]
R = [r for r in rec if r["c"] == "restart"]
lo, hi = [r for r in E if r["ov"] <= 2 / 3], [r for r in E if r["ov"] > 2 / 3]
med = lambda v: float(np.median(v)) if v else float("nan")
out = [
    "# Rule 51: curved (quadratic Bezier) vs straight-line barriers, rule-43 lines (DESCRIPTIVE; src/bezier51.py)",
    "",
    "| base | start | condition | key overlap | straight barrier | curve barrier | min clean acc straight | min clean acc curve |",
    "|---|---|---|---|---|---|---|---|",
] + rows
out += [
    "",
    "## Medians (descriptive)",
    "",
    f"- edited lines, low overlap (<= 2/3; n = {len(lo)}): straight {med([r['bs'] for r in lo]):.4f}, curve {med([r['bc'] for r in lo]):.4f}",
    f"- edited lines, high overlap (n = {len(hi)}): straight {med([r['bs'] for r in hi]):.4f}, curve {med([r['bc'] for r in hi]):.4f}",
    f"- restart lines (n = {len(R)}): straight {med([r['bs'] for r in R]):.4f}, curve {med([r['bc'] for r in R]):.4f}",
    f"- curve barrier <= 0.1: edited {sum(r['bc'] <= 0.1 for r in E)}/{len(E)} (low overlap {sum(r['bc'] <= 0.1 for r in lo)}/{len(lo)}), restart {sum(r['bc'] <= 0.1 for r in R)}/{len(R)}",
]
os.makedirs("notes", exist_ok=True)
open("notes/bezier51.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[-5:]))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
for (b, f, c), (Ls, Lc) in curves.items():
    if c != "we_four":
        continue
    lowv = [r for r in rec if (r["b"], r["f"], r["c"]) == (b, f, c)][0]["ov"] <= 2 / 3
    axs[0 if lowv else 1].plot(Ls[:, 0], Ls[:, 1], color="#bbbbbb", lw=1)
    axs[0 if lowv else 1].plot(Lc[:, 0], Lc[:, 1], color="#e8711c", lw=1.2)
for a, ttl in zip(axs, ("edited lines, low key overlap", "edited lines, high key overlap")):
    a.set(
        xlabel="position along the path (0 = base run's end, 1 = edited continuation's end)",
        ylabel="training loss (symlog scale)",
        yscale="symlog",
        title="training loss vs position: " + ttl,
    )
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if abs(v) >= 1 or v == 0 else f"{v:.2f}"))  # Dec 14 cosmetic: no 6.10419e-1 style end labels
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.legend(handles=[Line2D([], [], color="#bbbbbb", lw=1), Line2D([], [], color="#e8711c", lw=1.2)],
             labels=["straight line", "fitted quadratic Bezier curve"], fontsize=8, frameon=False)  # legend proxies, not drawn
header(fig, "Training loss along the straight line and along a fitted low-loss curve between a base run's end and its edited continuation's end",
       "One pair of paths per edited line (fresh seeds, three starts). Left: ends share <= 2/3 of their key frequencies; right: more. Descriptive (rule 51).")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/bezier51.png", dpi=160, bbox_inches="tight")
print("wrote notes/bezier51.md and figure")
