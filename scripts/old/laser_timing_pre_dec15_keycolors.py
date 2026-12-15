"""Rule 33c (Nov 23): when does LASER's premise hold? At every saved checkpoint of the 12 base runs, how much of the
top singular subspace of W_E (token rows) and of W_U (output-token rows) lies inside the run's circuit subspace?

    python src/laser_timing.py        # -> notes/laser_timing.md, figures/laser_timing.png, runs/<r>/laser_timing.npz

Circuit subspace (over the p token positions): constant + cos/sin of the run's final key frequencies (notes/key_check.md),
dimension 2K+1. LASER subspace: the top 2K+1 left singular vectors of the matrix (p x d_model rows). Overlap =
||F^T U||_F^2 / (2K+1), 1 = identical, chance ~ (2K+1)/p. (Uses the finished run's keys: a hindsight reference, which is
the point - it asks when SVD's top directions become the circuit the run ends with.)
PREDICTION (Rhea): overlap < 0.5 at every checkpoint between t_mem and 0.9 t_gen, AND > 0.5 at every checkpoint from
1.1 t_gen to the end. PASS per matrix (W_E, W_U separately) if both hold in >= 4 of the 6 HELD-OUT runs (wd 0.3, wd 3).
"""

import glob, json, os, re, sys
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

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
KEYS = {}
for line in open("notes/key_check.md"):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]


def basis(p, keys):
    c = np.arange(p)
    cols = [np.ones(p) / np.sqrt(p)]
    for k in keys:
        for v in (np.cos(2 * np.pi * k * c / p), np.sin(2 * np.pi * k * c / p)):
            cols.append(v / np.linalg.norm(v))
    return np.stack(cols, 1)


def overlap(W, Fb):
    m = Fb.shape[1]
    U = np.linalg.svd(W, full_matrices=False)[0][:, :m]
    return float(((Fb.T @ U) ** 2).sum() / m)


def run(b):
    d = f"runs/{b}"
    out = f"{d}/laser_timing.npz"
    if os.path.exists(out):
        return dict(np.load(out))
    p = json.load(open(f"{d}/config.json"))["p"]
    Fb = basis(p, KEYS[b])
    cks = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda q: int(re.findall(r"ckpt_(\d+)", q)[0]))
    st, oe, ou = [], [], []
    for q in cks:
        sd = torch.load(q, map_location="cpu")
        st.append(int(re.findall(r"ckpt_(\d+)", q)[0]))
        oe.append(overlap(sd["embed.weight"].double().numpy()[:p], Fb))
        ou.append(overlap(sd["unembed.weight"].double().numpy()[:p], Fb))
    Z = np.load(f"{d}/open_search.npz")
    s = Z["step"].astype(float)
    res = dict(
        step=np.array(st, float),
        w_e=np.array(oe),
        w_u=np.array(ou),
        t_gen=float(s[np.argmax(Z["acc/clean"] >= 0.95)]),
        t_mem=float(s[np.argmax(Z["acc/train"] >= 0.99)]),
        chance=Fb.shape[1] / p,
    )
    np.savez(out, **res)
    print(b, "done", flush=True)
    return res


def judge(r, k):
    st, o, tg, tm = r["step"], r[k], float(r["t_gen"]), float(r["t_mem"])
    pre = (st >= tm) & (st <= 0.9 * tg)
    post = st >= 1.1 * tg
    a = bool(pre.any() and (o[pre] < 0.5).all())
    b = bool(post.any() and (o[post] > 0.5).all())
    return a, b, (o[pre].max() if pre.any() else np.nan), (o[post].min() if post.any() else np.nan)


res = {b: run(b) for b in EXPLORE + HOLD}
out = [
    "# Rule 33c: when does LASER's premise hold? SVD top-(2K+1) subspace vs the circuit subspace (src/laser_timing.py)",
    "",
    "Prediction (Rhea): overlap < 0.5 at every checkpoint from t_mem to 0.9 t_gen AND > 0.5 at every checkpoint from 1.1 t_gen on;",
    "pass per matrix in >= 4 of 6 held-out runs.",
    "",
]
for k in ("w_e", "w_u"):
    ok = sum(all(judge(res[b], k)[:2]) for b in HOLD)
    v = "PASS" if ok >= 4 else "FAIL"
    out.append(f"- {k.upper()}: held-out {ok}/6 -> **{v}**")
out += [
    "",
    "| set | run | chance | W_E max before 0.9 t_gen | W_E min after 1.1 t_gen | W_E both? | W_U max before | W_U min after | W_U both? |",
    "|---|---|---|---|---|---|---|---|---|",
]
for grp, names in (("explore", EXPLORE), ("held-out", HOLD)):
    for b in names:
        r = res[b]
        e = judge(r, "w_e")
        u = judge(r, "w_u")
        out.append(
            f"| {grp} | {b} | {float(r['chance']):.3f} | {e[2]:.2f} | {e[3]:.2f} | {'yes' if all(e[:2]) else 'no'} | "
            f"{u[2]:.2f} | {u[3]:.2f} | {'yes' if all(u[:2]) else 'no'} |"
        )
open("notes/laser_timing.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, k in zip(axs, ("w_e", "w_u")):
    for b, r in res.items():
        ax.plot(r["step"] / float(r["t_gen"]), r[k], lw=1, color="#45b7d1" if b in EXPLORE else "#ff6b6b", alpha=0.7)
    ax.axvline(1, color="k", ls="--", lw=0.8)
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.set_xlim(0, 2.2)
    ax.set_title(f"{k.upper()}: overlap of the SVD top-(2K+1) subspace with the circuit subspace vs training time", fontsize=9)
    ax.set_xlabel("training step / clean grok step (1 = the grok, dashed)")
axs[0].set_ylabel("subspace overlap (0-1; light blue = explore runs, coral = held-out runs)")
header(fig, "Overlap of each matrix's top singular subspace with the circuit's subspace vs training time, W_E and W_U",
       "One line per base run; dotted = 0.5, the pre-registered threshold (rule 33c: predicted below 0.5 before the grok and above it after).")
fig.savefig("figures/laser_timing.png", dpi=160, bbox_inches="tight")
print("wrote figure")
