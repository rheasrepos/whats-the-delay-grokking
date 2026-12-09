"""Rule 48 (Nov 30; EXPLORATORY, descriptive; saved checkpoints only, no training): a J-lens lead in the 2-layer models.
    python src/jlens48.py      # -> notes/jlens48.md, figures/jlens48.png, runs/<run>/jlens48.npz   (torch; run on the Mac)

h = residual stream at the '=' position after block 0 (the input to block 1). J-lens vector for answer c:
    v_c = mean over inputs x of d logit_c(x) / d h(x)      (only h at '=' is perturbed)
Inputs: a fixed random 3000 of the p^2 pairs (seed 0). V = [v_c], centred over c. J-span(r) = top-r right singular
directions of V. Simplification: Gurnee et al. 2026 use sparse non-negative combinations of J-lens vectors (a union of
cones); this uses a linear span.
(a) share(r) = variance of centred h inside J-span(r) / total variance, vs the mean of 5 random r-dim subspaces.
(b) removal at the last checkpoint: mean-ablate h along J-span(r), h -> h - P (h - mean h); clean test accuracy, vs
    the mean over 5 random r-dim subspaces.
r = 2K (K by rule 22's s* share rule on W_E at the run's last checkpoint) and r in {2, 4, 8, 16, 32}.
Runs: the 6 two-layer bases (every saved checkpoint) and the rule-27 continuations (first and last checkpoint).
"""

import glob, json, os, re, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from recipe_plan import share_curve, load_calib

torch.set_default_dtype(torch.float64)
BASES = [f"zp113_f03_L2_{w}_s{s}" for w in ("tf", "wd3") for s in (0, 1, 2)]
CONT = [(t, c) for t in ("tmem", "four") for c in ("recipe", "restart")]
RS = [2, 4, 8, 16, 32]
NRAND, NIN = 5, 3000


def ckpts(d):
    return sorted((int(re.findall(r"ckpt_(\d+)", q)[0]), q) for q in glob.glob(f"{d}/ckpt_*.pt"))


def load(model, path):
    model.load_state_dict({k: v.double() for k, v in torch.load(path, map_location="cpu").items()})


@torch.no_grad()
def block0(model, x):
    h = model.embed(x) + model.pos[: x.shape[1]]
    mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool), 1)
    h, _ = model.blocks[0](h, mask)
    return h, mask


def tail(model, h, mask, he):
    h2 = torch.cat([h[:, :-1], he[:, None]], 1)
    for blk in model.blocks[1:]:
        h2, _ = blk(h2, mask)
    return model.unembed(h2[:, -1])


def jspan(model, x):
    h, mask = block0(model, x)
    he = h[:, -1].clone().requires_grad_(True)
    L = tail(model, h, mask, he)
    V = torch.zeros(L.shape[1], he.shape[1])
    for c in range(L.shape[1]):
        (g,) = torch.autograd.grad(L[:, c].sum(), he, retain_graph=True)
        V[c] = g.mean(0)
    V = V - V.mean(0, keepdim=True)
    _, _, Vt = torch.linalg.svd(V, full_matrices=False)
    return Vt.T.detach(), h[:, -1].detach()  # columns = J-lens directions, most important first


def rand_basis(d, r, i):
    g = torch.Generator().manual_seed(1000 * r + i)
    Q, _ = torch.linalg.qr(torch.randn(d, r, generator=g))
    return Q


def share(H, B):
    Hc = H - H.mean(0, keepdim=True)
    return float((Hc @ B).pow(2).sum() / Hc.pow(2).sum())


@torch.no_grad()
def removal_acc(model, xc, yc, B, mu):
    h, mask = block0(model, xc)
    he = h[:, -1]
    he = he - (he - mu) @ B @ B.T
    return float((tail(model, h, mask, he).argmax(1) == yc).double().mean())


def clean(d, p):
    S = np.load(f"{d}/split.npz")
    itr, ite = S["idx_train"], S["idx_test"]
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    i = ite[~in_tr[(ite % p) * p + ite // p]]
    return torch.tensor(np.stack([i // p, i % p, np.full(len(i), p)], 1)), torch.tensor((i // p + i % p) % p)


def first(M, key, thr, t0=0):
    i = np.where((M["step"] >= t0) & (M[key] >= thr))[0]
    return None if not len(i) else int(M["step"][i[0]])


_, _, s_star = load_calib()
rng = np.random.default_rng(0)
out = [
    "# Rule 48: J-lens lead in the 2-layer models (EXPLORATORY, descriptive; src/jlens48.py)",
    "",
    "share(r) = variance of the block-1 input at '=' inside the top-r J-lens span (random r-dim subspace mean in brackets).",
    "Removal = clean test accuracy after mean-ablating that span at the last checkpoint (random in brackets).",
    "",
    "## Base runs",
    "",
    "| base | K | clean grok | first step share(2K) > 2x random (/ grok) | share(2K) at grok | share(2K) last | full acc last | removal acc 2K | removal acc r = 2/4/8/16/32 |",
    "|---|---|---|---|---|---|---|---|---|",
]
curves = {}
for b in BASES:
    d = f"runs/{b}"
    if not os.path.exists(f"{d}/metrics.npz"):
        out.append(f"| {b} | missing ||||||||")
        continue
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).double().eval()
    M = np.load(f"{d}/metrics.npz")
    tg = first(M, "test_acc_clean", 0.95)
    idx = rng.choice(p * p, NIN, replace=False)
    x = torch.tensor(np.stack([idx // p, idx % p, np.full(NIN, p)], 1))
    xc, yc = clean(d, p)
    CK = ckpts(d)
    load(model, CK[-1][1])
    W = model.embed.weight.detach().numpy()[:p]
    K = int(np.argmax(share_curve(W, p) >= s_star) + 1)
    rr = sorted(set([2 * K] + RS))
    steps, S, R = [], {r: [] for r in rr}, {r: [] for r in rr}
    for st, q in CK:
        load(model, q)
        B, H = jspan(model, x)
        dd = B.shape[0]
        steps.append(st)
        for r in rr:
            S[r].append(share(H, B[:, :r]))
            R[r].append(np.mean([share(H, rand_basis(dd, r, i)) for i in range(NRAND)]))
    load(model, CK[-1][1])
    B, H = jspan(model, x)
    mu = H.mean(0)
    full = removal_acc(model, xc, yc, torch.zeros(B.shape[0], 0), mu)
    rem = {
        r: (
            removal_acc(model, xc, yc, B[:, :r], mu),
            np.mean([removal_acc(model, xc, yc, rand_basis(B.shape[0], r, i), mu) for i in range(NRAND)]),
        )
        for r in rr
    }
    steps = np.array(steps)
    s2, r2 = np.array(S[2 * K]), np.array(R[2 * K])
    on = np.where(s2 > 2 * r2)[0]
    onset = int(steps[on[0]]) if len(on) else None
    ig = int(np.argmin(abs(steps - tg))) if tg is not None else -1
    np.savez(
        f"{d}/jlens48.npz",
        step=steps,
        **{f"share_r{r}": np.array(S[r]) for r in RS},
        **{f"rand_r{r}": np.array(R[r]) for r in RS},
        share_2K=s2,
        rand_2K=r2,
        K=K,
    )
    curves[b] = (steps / (tg or 1), s2 / np.maximum(r2, 1e-12))
    f = lambda v: "never" if v is None else str(v)
    out.append(
        f"| {b} | {K} | {f(tg)} | {f(onset)}"
        + (f" ({onset / tg:.2f})" if onset is not None and tg else "")
        + f" | {s2[ig]:.3f} ({r2[ig]:.3f}) | {s2[-1]:.3f} ({r2[-1]:.3f}) | {full:.3f} | {rem[2 * K][0]:.3f} ({rem[2 * K][1]:.3f}) | "
        + " / ".join(f"{rem[r][0]:.2f} ({rem[r][1]:.2f})" for r in RS)
        + " |"
    )
    print(out[-1], flush=True)
out += [
    "",
    "## Rule-27 continuations (first checkpoint = right after the edit for recipe; r = 2K of the continuation's last checkpoint)",
    "",
    "| run | first ckpt share(2K) | last ckpt share(2K) | full acc last | removal acc 2K last |",
    "|---|---|---|---|---|",
]
for b in BASES:
    for t, c in CONT:
        n = f"ct27_{b}_{t}_{c}"
        d = f"runs/{n}"
        if not os.path.exists(f"{d}/metrics.npz"):
            out.append(f"| {n} | missing |||| ")
            continue
        cfg = json.load(open(f"{d}/config.json"))
        p = cfg["p"]
        model = make_model_from_config(cfg, p).double().eval()
        idx = np.random.default_rng(0).choice(p * p, NIN, replace=False)
        x = torch.tensor(np.stack([idx // p, idx % p, np.full(NIN, p)], 1))
        xc, yc = clean(d, p)
        CK = ckpts(d)
        load(model, CK[-1][1])
        W = model.embed.weight.detach().numpy()[:p]
        r = 2 * int(np.argmax(share_curve(W, p) >= s_star) + 1)
        vals = []
        for st, q in (CK[0], CK[-1]):
            load(model, q)
            B, H = jspan(model, x)
            dd = B.shape[0]
            vals.append((share(H, B[:, :r]), np.mean([share(H, rand_basis(dd, r, i)) for i in range(NRAND)])))
        mu = H.mean(0)
        full = removal_acc(model, xc, yc, torch.zeros(dd, 0), mu)
        ra = removal_acc(model, xc, yc, B[:, :r], mu)
        rr_ = np.mean([removal_acc(model, xc, yc, rand_basis(dd, r, i), mu) for i in range(NRAND)])
        out.append(
            f"| {n} (r = {r}) | {vals[0][0]:.3f} ({vals[0][1]:.3f}) | {vals[1][0]:.3f} ({vals[1][1]:.3f}) | {full:.3f} | {ra:.3f} ({rr_:.3f}) |"
        )
        print(out[-1], flush=True)
os.makedirs("notes", exist_ok=True)
open("notes/jlens48.md", "w").write("\n".join(out) + "\n")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

fig, ax = plt.subplots(figsize=(6.5, 4))
for b, (xs, ys) in curves.items():
    ax.plot(xs, ys, label=b.replace("zp113_f03_L2_", ""), lw=1.2)
ax.axvline(1, color="gray", ls=":")
ax.axhline(1, color="gray", lw=0.6)
ax.set(
    xlabel="training step / clean grok step (1 = the grok, dotted)",
    ylabel="share of block-1 input variance in the J-lens span,\nrelative to a random span of the same size (log scale)",
    yscale="log",
)
ax.legend(fontsize=7)
header(fig, "J-lens span share of the block-1 input, relative to random, vs training time (2-layer base runs)",
       "One line per 2-layer base run; 1 = no more than a random subspace of the same size. Exploratory (rule 48).")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/jlens48.png", dpi=160, bbox_inches="tight")
print("wrote notes/jlens48.md and figures/jlens48.png")
