"""Rule 42 (Nov 25): sharpness after the W_E edit, and straight-line mode connectivity. Saved checkpoints only; nothing
is trained. Needs torch + scipy (run on the Mac; CPU, float64).

    python src/sharpness.py            # -> notes/sharpness.md, figures/sharpness.png, runs/<r>/sharpness.npz (cache)
    python src/sharpness.py --smoke    # one base, 2 checkpoints per run, few iterations: checks the code runs

Curvature of the TRAINING cross-entropy (the loss AdamW differentiates; decoupled weight decay is not part of it),
full batch, float64, all parameters:
  lam_max  top eigenvalue of the Hessian H. Hessian-vector products (Pearlmutter 1994) + Lanczos (scipy eigsh,
           which='LA', tol 1e-3), as in PyHessian (Yao et al. 2020). Exact up to convergence; the full H (~227k x 227k)
           is never formed.
  trace    Hutchinson estimate tr(H) ~ mean_i z_i^T H z_i, z Rademacher, 30 probes; standard error saved.
  The Adam-preconditioned sharpness (Cohen et al. 2022) is NOT computed: checkpoints hold the model state_dict only
  (no optimizer state; ckpt size = parameter count x 4 bytes). Rhea's choice "also Adam-preconditioned" falls back to
  lam_max + trace, as stated in the Q&A option.

Runs: the 6 old bases (tf_s0-2, wd3_s0-2) and their ct15b continuations at start 0.5: we_four, we_four_rand0, restart
(checkpoints every 100 steps).
('restart' = the UNCUT base continuing from the same checkpoint; it is not a fresh initialisation.)
Events per continuation (first checkpoint at or after the event step; metrics.npz):
  E1  first checkpoint after the cut with train loss <= 0.01 ("re-memorised", matched on loss); we_four and rand0 only
  E2  clean test acc >= 0.95 ("the grok"); all three
PRE-REGISTERED TEST (Rhea: mechanism; revised Nov 25 after the smoke test, see pipeline.md). Per base: PASS if
lam_max(we_four) < lam_max(we_four_rand0) at E1 AND at E2, AND lam_max(we_four) < lam_max(restart) at E2. A base where a
needed run never reaches an event does not pass. Overall PASS if >= 4 of 6 bases pass (the project's usual 4/6; Claude's
default, set before running).
EXPLORATORY (labelled so in the notes): trace at the events; lam_max/trace every 200 steps up to +1000 after the cut;
lam_max at ~30 log-spaced checkpoints of each base run (does sharpness fall before the natural grok? Power et al. A.5).
Mode connectivity (EXPLORATORY, descriptive): straight line (1 - a) W_base + a W_cond, a = 0, 0.05, ..., 1, all
parameters, from the base run's checkpoint nearest (its own all-pairs grok + the continuation's post-grok offset) to the
continuation's last checkpoint. Reported: train loss and clean acc along the line; barrier = max loss on the line minus the
mean of the two end losses. Key-frequency overlap of the two ends: top-K frequencies by MLP-neuron Fourier power
(key_check.py definition B ranking), K = the base's key count; overlap = |shared| / K. restart is not branched from the
base trajectory, so its line is a reference for unrelated solutions (permutation symmetry is not corrected).
"""

import argparse, glob, json, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse.linalg import LinearOperator, eigsh
from torch.nn.attention import sdpa_kernel, SDPBackend  # math kernel: the fused CPU/MPS kernels have no double backward

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
CONDS = ["we_four", "we_four_rand0", "restart"]
if A.smoke:
    BASES = BASES[:1]
NPROBE, TOL, MAXIT = (3, 1e-2, 20) if A.smoke else (30, 1e-3, 300)
KEYS = {}
for line in open("notes/key_check.md"):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]


def ckpts(d):
    q = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda s: int(re.findall(r"ckpt_(\d+)", s)[0]))
    return {int(re.findall(r"ckpt_(\d+)", s)[0]): s for s in q}


def data(d, p):
    S = np.load(f"{d}/split.npz")
    itr, ite = S["idx_train"], S["idx_test"]
    mk = lambda i: (torch.tensor(np.stack([i // p, i % p, np.full(len(i), p)], 1)), torch.tensor((i // p + i % p) % p))
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    cl = ite[~in_tr[(ite % p) * p + ite // p]]
    return mk(itr), mk(cl)


def load(model, path):
    model.load_state_dict({k: v.double() for k, v in torch.load(path, map_location="cpu").items()})


def curvature(model, x, y):
    ps = [q for q in model.parameters()]
    n = sum(q.numel() for q in ps)
    loss = F.cross_entropy(model(x), y)
    g = torch.autograd.grad(loss, ps, create_graph=True)
    gflat = torch.cat([t.reshape(-1) for t in g])
    calls = [0]

    def hvp(v):
        calls[0] += 1
        v = torch.as_tensor(np.asarray(v).reshape(-1), dtype=torch.float64)
        h = torch.autograd.grad(gflat @ v, ps, retain_graph=True)
        return torch.cat([t.reshape(-1) for t in h]).numpy()

    lam = float(
        eigsh(
            LinearOperator((n, n), matvec=hvp, dtype=np.float64),
            k=1,
            which="LA",
            tol=TOL,
            maxiter=MAXIT,
            return_eigenvectors=False,
        )[0]
    )
    it = calls[0]
    zs = []
    for _ in range(NPROBE):
        z = torch.randint(0, 2, (n,), dtype=torch.float64) * 2 - 1
        zs.append(float(z.numpy() @ hvp(z.numpy())))
    return dict(
        lam_max=lam,
        trace=float(np.mean(zs)),
        trace_se=float(np.std(zs, ddof=1) / np.sqrt(len(zs))),
        lanczos_hvps=it,
        loss=loss.item(),
    )


CACHE = {}


def curv_at(run, step, path, model, x, y):
    key = (run, step)
    if key in CACHE:
        return CACHE[key]
    f = f"runs/{run}/sharpness.npz"
    if not A.smoke and os.path.exists(f):
        Z = np.load(f, allow_pickle=True)["rows"].item()
        if step in Z:
            CACHE[key] = Z[step]
            return Z[step]
    load(model, path)
    t = time.time()
    with sdpa_kernel(SDPBackend.MATH):
        r = curvature(model, x, y)
        r["secs"] = time.time() - t
        CACHE[key] = r
    if not A.smoke:
        Z = np.load(f, allow_pickle=True)["rows"].item() if os.path.exists(f) else {}
        Z[step] = r
        np.savez(f, rows=np.array(Z, dtype=object))
    print(
        f"{run} {step}: lam_max {r['lam_max']:.3f} trace {r['trace']:.1f} loss {r['loss']:.4f} ({r['secs']:.0f}s)",
        flush=True,
    )
    return r


@torch.no_grad()
def keyset(model, p, K):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    _, H = model(x, return_hidden=True)
    P = (np.abs(np.fft.fft2(H["neurons"].numpy().reshape(p, p, -1), axes=(0, 1))) ** 2).sum(2)
    pw = []
    for k in range(1, p // 2 + 1):
        m = np.zeros((p, p), bool)
        for s in (k, p - k):
            m[s, 0] = m[0, s] = True
            for t in (k, p - k):
                m[s, t] = True
        pw.append(P[m].sum())
    return set((np.argsort(pw)[::-1][:K] + 1).tolist())


@torch.no_grad()
def line(model, sd0, sd1, x, y, xc, yc):
    out = []
    for a in np.linspace(0, 1, 6 if A.smoke else 21):
        model.load_state_dict({k: (1 - a) * sd0[k] + a * sd1[k] for k in sd0})
        out.append((a, float(F.cross_entropy(model(x), y)), float((model(xc).argmax(-1) == yc).double().mean())))
    return np.array(out)


def ev(M, key, thr, t0):
    a = M[key]
    i = np.where(a >= thr)[0]
    return None if not len(i) else int(M["step"][i[0]])


res, rows_ev, rows_mc, traces, base_tr = {}, [], [], {}, {}
for b in BASES:
    cfg = json.load(open(f"runs/{b}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).double().eval()
    (x, y), (xc, yc) = data(f"runs/{b}", p)
    K = len(KEYS[b])
    MB = np.load(f"runs/{b}/metrics.npz")
    bck = ckpts(f"runs/{b}")
    # base trace (exploratory): ~30 log-spaced checkpoints
    st = np.array(sorted(bck))
    pick = sorted(set(st[np.unique(np.geomspace(1, len(st), 2 if A.smoke else 30).astype(int) - 1)]))
    base_tr[b] = [(s, curv_at(b, s, bck[s], model, x, y)) for s in pick]
    for c in CONDS:
        r = f"ct15b_{b}_f0.5_{c}"
        d = f"runs/{r}"
        if not os.path.exists(f"{d}/metrics.npz"):
            res[(b, c)] = None
            continue
        M = np.load(f"{d}/metrics.npz")
        t0 = json.load(open(f"{d}/config.json"))["start_step"]
        ck = ckpts(d)
        rel = M["step"] >= t0
        Mr = {k: M[k][rel] for k in M.files}
        i1 = np.where((Mr["step"] > t0) & (Mr["train_loss"] <= 0.01))[0]
        e = {
            "E1": (int(Mr["step"][i1[0]]) if len(i1) else None) if c != "restart" else "skip",
            "E2": ev(Mr, "test_acc_clean", 0.95, t0),
        }
        out = {}
        for nm, s in e.items():
            if s is None or s == "skip":
                out[nm] = s
                continue
            sc = min([q for q in ck if q >= s], default=None)
            if A.smoke:
                sc = min(ck)
            out[nm] = None if sc is None else dict(step=sc - t0, **curv_at(r, sc, ck[sc], model, x, y))
        res[(b, c)] = out
        tr_steps = [q for q in ck if (q - t0) % 200 == 0 and q - t0 <= 1000][: 2 if A.smoke else None]
        traces[(b, c)] = [(q - t0, curv_at(r, q, ck[q], model, x, y)) for q in tr_steps]
        for nm in ("E1", "E2"):
            o = out[nm]
            if o == "skip":
                continue
            rows_ev.append(
                f"| {b} | {c} | {nm} | "
                + (
                    "never | | | |"
                    if o is None
                    else f"{o['step']} | {o['loss']:.4f} | {o['lam_max']:.3f} | {o['trace']:.1f} ± {o['trace_se']:.1f} |"
                )
            )
        # mode connectivity
        ga = ev(Mr, "test_acc", 0.99, t0)
        last = max(ck)
        off = last - (ga if ga is not None else last)
        gb = ev(MB, "test_acc", 0.99, 0)
        if gb is None:
            continue
        sb = min(bck, key=lambda q: abs(q - (gb + off)))
        sd0 = {k: v.double() for k, v in torch.load(bck[sb], map_location="cpu").items()}
        sd1 = {k: v.double() for k, v in torch.load(ck[last], map_location="cpu").items()}
        L = line(model, sd0, sd1, x, y, xc, yc)
        model.load_state_dict(sd0)
        k0 = keyset(model, p, K)
        model.load_state_dict(sd1)
        k1 = keyset(model, p, K)
        bar = float(L[:, 1].max() - 0.5 * (L[0, 1] + L[-1, 1]))
        rows_mc.append(
            f"| {b} | {c} | {sb} | {last} | {bar:.4f} | {L[:, 2].min():.3f} | {sorted(k0)} | {sorted(k1)} | {len(k0 & k1) / K:.2f} |"
        )
        traces[(b, c, "line")] = L

out = [
    "# Rule 42: sharpness after the W_E edit + straight-line mode connectivity (src/sharpness.py)",
    "",
    "Definitions and the pre-registered test are in the script docstring. Curvature = Hessian of the training cross-entropy.",
    "",
]
npass = 0
ver = []
for b in BASES:
    R = [res.get((b, c)) for c in CONDS]
    g = lambda i, nm: None if (R[i] is None or R[i][nm] is None) else R[i][nm]["lam_max"]
    v = [g(0, "E1"), g(1, "E1"), g(0, "E2"), g(1, "E2"), g(2, "E2")]
    ok = None not in v and v[0] < v[1] and v[2] < v[3] and v[2] < v[4]
    npass += ok
    ver.append(f"- {b}: {'pass' if ok else 'no'}")
out += [
    f"## Pre-registered test (mechanism): {npass}/{len(BASES)} bases pass -> **{'PASS' if npass >= 4 else 'FAIL'}**",
    "",
] + ver
out += [
    "",
    "## Event checkpoints (lam_max is the tested number; trace is EXPLORATORY)",
    "",
    "| base | condition | event | steps after cut | train loss | lam_max | trace ± SE |",
    "|---|---|---|---|---|---|---|",
] + rows_ev
out += [
    "",
    "## EXPLORATORY: straight-line mode connectivity (base endpoint vs continuation's last checkpoint)",
    "",
    "| base | condition | base ckpt | cond ckpt | loss barrier | min clean acc on line | base keys | cond keys | key overlap |",
    "|---|---|---|---|---|---|---|---|---|",
] + rows_mc
out += ["", "## EXPLORATORY: lam_max along each base run (step: lam_max, train loss)", ""]
for b, T in base_tr.items():
    out.append(f"- {b}: " + "; ".join(f"{s}: {r['lam_max']:.2f}, {r['loss']:.3g}" for s, r in T))
md = "notes/sharpness_smoke.md" if A.smoke else "notes/sharpness.md"
open(md, "w").write("\n".join(out) + "\n")
print("\n".join(out[:12]))
print("wrote", md)
if not A.smoke:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figstyle import header

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    col = {"we_four": "#ff8c42", "we_four_rand0": "#3498db", "restart": "#333333"}
    nice = {"we_four": "W_E Fourier projection", "we_four_rand0": "random token projection (same size, norm)", "restart": "no edit (restart)"}
    for k, T in traces.items():
        if len(k) == 2 and T:
            axs[0].plot(
                [s for s, _ in T],
                [r["lam_max"] for _, r in T],
                "o-",
                color=col[k[1]],
                alpha=0.6,
                lw=1,
                label=nice[k[1]] if k[0] == BASES[0] else None,
            )
        if len(k) == 3:
            axs[2].plot(T[:, 0], T[:, 1], color=col[k[1]], alpha=0.6, lw=1, label=nice[k[1]] if k[0] == BASES[0] else None)
    for b, T in base_tr.items():
        MB = np.load(f"runs/{b}/metrics.npz")
        g = ev(MB, "test_acc", 0.99, 0) or 1
        axs[1].plot([s / g for s, _ in T], [r["lam_max"] for _, r in T], lw=1, alpha=0.7, label=b)
    axs[0].set(yscale="log", xlabel="training steps after the edit", ylabel="top Hessian eigenvalue of the training loss (log scale)",
               title="sharpness vs steps after the edit (exploratory trace)")
    axs[1].set(yscale="log", xlabel="training step / all-pairs grok step (1 = the grok, dashed)", ylabel="top Hessian eigenvalue (log scale)",
               title="sharpness vs training time along the base runs (exploratory)")
    axs[1].axvline(1, color="k", ls="--", lw=0.8)
    axs[2].set(
        xlabel="position on the straight line (0 = base run's end, 1 = continuation's end)",
        ylabel="training loss",
        title="training loss vs position on the straight line between the two ends",
    )
    for ax in axs:
        ax.legend(fontsize=6)
    header(fig, "Sharpness (top Hessian eigenvalue of the training loss) after the W_E edit and along training, and the straight-line loss between ends",
           "Old seeds 0-2, start 0.5. The pre-registered sharpness test (rule 42) is read at matched events in notes/sharpness.md; these traces are exploratory.")
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/sharpness.png", dpi=160, bbox_inches="tight")
    print("wrote figure")
