"""Rule 31 (Nov 23): what happens in the first few hundred steps after the W_E Fourier cut? Saved checkpoints only
(the ct15b continuations at start 0.5 have one every 100 steps); nothing is trained.

    python src/postcut_trace.py        # -> notes/postcut_trace.md, figures/postcut_trace.png, runs/<ct>/postcut_trace.npz

Per checkpoint of we_four, we_four_rand0 and restart (steps after the cut 0, 100, 200, ... up to 1000 or the end):
  four/w_u     share of W_U's non-constant Fourier energy in its 5 strongest frequencies (open_search definition)
  erank/w_l    effective rank of the output-centred W_L = W_U W_out
  attn_ab      mean attention from '=' to the a and b positions
  neur/key     share of alive neurons whose strongest 2-D Fourier mode (over (a, b), excluding (0,0)) lies on one of the
               run's key frequencies (notes/key_check.md); 'alive' = max activation > 0
  acc/clean    clean test accuracy (from metrics.npz)
Loss along the cut direction (we_four only): training loss and clean accuracy of (1 - alpha) W_uncut + alpha W_cut for
alpha in 0, 0.1, ..., 1 (only W_E differs, so this is a straight line in W_E). A bump above both ends = a barrier.
Descriptive; no pass mark (Rhea's choice of traces, Nov 23).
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
from groups import make_group
from data import make_dataset
from open_search import svd_stats, freq_share_1d, mode_mask, forward_parts

BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
CONDS = ["we_four", "we_four_rand0", "restart"]
KEYS = {}
for line in open("notes/key_check.md"):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]
MAXAFTER = 1000


def measures(model, sd, p, keys):
    g = lambda k: sd[k].numpy().astype(np.float64)
    WU, WO = g("unembed.weight"), g("blocks.0.mlp_out.weight")
    WL = WU @ WO
    WL = WL - WL.mean(0, keepdims=True)
    N, attn = forward_parts(model, p)
    P = np.abs(np.fft.fft2(N.reshape(p, p, -1), axes=(0, 1))) ** 2
    P[0, 0, :] = 0
    alive = N.max(0) > 0
    km = mode_mask(p, keys)
    km[0, 0] = False
    flat = P.reshape(p * p, -1)
    dom = flat.argmax(0)
    onkey = km.ravel()[dom]
    return dict(
        **{
            "four/w_u": freq_share_1d(WU, p),
            "erank/w_l": svd_stats(WL)[1],
            "attn_ab": attn,
            "neur/key": float(onkey[alive].mean()) if alive.any() else np.nan,
        }
    )


@torch.no_grad()
def line_scan(model, sd0, sd1, p, xtr, ytr, xcl, ycl):
    out = []
    for al in np.linspace(0, 1, 11):
        sd = {k: v.clone() for k, v in sd0.items()}
        sd["embed.weight"] = (1 - al) * sd0["embed.weight"] + al * sd1["embed.weight"]
        model.load_state_dict(sd)
        out.append(
            (float(al), float(F.cross_entropy(model(xtr), ytr)), float((model(xcl).argmax(-1) == ycl).float().mean()))
        )
    return np.array(out)


rows, lines, traces = [], [], {}
for b in BASES:
    cfg = json.load(open(f"runs/{b}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).eval()
    G = make_group("zp", p)
    D = make_dataset(G, cfg["train_frac"], cfg["seed"])
    itr, ite = D["idx_train"].numpy(), D["idx_test"].numpy()
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    cl = ~in_tr[(ite % p) * p + ite // p]
    xcl, ycl = D["x_test"][cl], D["y_test"][cl]
    for c in CONDS:
        d = f"runs/ct15b_{b}_f0.5_{c}"
        if not os.path.exists(f"{d}/metrics.npz"):
            continue
        t0 = json.load(open(f"{d}/config.json"))["start_step"]
        cks = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda q: int(re.findall(r"ckpt_(\d+)", q)[0]))
        M = np.load(f"{d}/metrics.npz")
        acc = dict(zip(M["step"].astype(int), M["test_acc_clean"]))
        tr = {k: [] for k in ("step", "four/w_u", "erank/w_l", "attn_ab", "neur/key", "acc/clean")}
        for q in cks:
            st = int(re.findall(r"ckpt_(\d+)", q)[0])
            if st - t0 > MAXAFTER:
                break
            sd = torch.load(q, map_location="cpu")
            model.load_state_dict(sd)
            mm = measures(model, sd, p, KEYS[b])
            tr["step"].append(st - t0)
            tr["acc/clean"].append(acc.get(st, np.nan))
            for k, v in mm.items():
                tr[k].append(v)
        traces[(b, c)] = {k: np.array(v) for k, v in tr.items()}
        np.savez(f"{d}/postcut_trace.npz", **traces[(b, c)])
        T = traces[(b, c)]
        for i in range(len(T["step"])):
            rows.append(
                f"| {b} | {c} | {T['step'][i]} | {T['acc/clean'][i]:.3f} | {T['four/w_u'][i]:.3f} | {T['erank/w_l'][i]:.1f} | {T['attn_ab'][i]:.3f} | {T['neur/key'][i]:.3f} |"
            )
        print(b, c, "done", flush=True)
    # line scan for we_four: uncut = base checkpoint at the start step; cut = continuation's step-0 checkpoint
    d = f"runs/ct15b_{b}_f0.5_we_four"
    if os.path.exists(d):
        t0 = json.load(open(f"{d}/config.json"))["start_step"]
        sd0 = torch.load(f"runs/{b}/ckpt_{t0}.pt", map_location="cpu")
        sd1 = torch.load(f"{d}/ckpt_{t0}.pt", map_location="cpu")
        L = line_scan(model, sd0, sd1, p, D["x_train"], D["y_train"], xcl, ycl)
        traces[(b, "line")] = L
        for al, lo, ac in L:
            lines.append(f"| {b} | {al:.1f} | {lo:.4f} | {ac:.3f} |")

out = [
    "# Rule 31: the first 1000 steps after the cut (src/postcut_trace.py; ct15b checkpoints every 100 steps; descriptive)",
    "",
    "Definitions in the script docstring.",
    "",
    "| base | condition | steps after cut | clean acc | four/w_u | erank W_L | attn to a,b | neurons on key freqs |",
    "|---|---|---|---|---|---|---|---|",
] + rows
out += [
    "",
    "## Loss along the straight line in W_E from uncut (alpha 0) to the Fourier cut (alpha 1)",
    "",
    "| base | alpha | training loss | clean acc |",
    "|---|---|---|---|",
] + lines
open("notes/postcut_trace.md", "w").write("\n".join(out) + "\n")
NICE_K = {"acc/clean": "clean test accuracy", "four/w_u": "Fourier concentration of W_U", "erank/w_l": "effective rank of W_L",
          "attn_ab": "attention from '=' to the two operands", "neur/key": "key-frequency share of MLP neuron activations"}
NICE_C = {"we_four": "W_E Fourier projection", "we_four_rand0": "random token projection (same size, norm)", "restart": "no edit (restart)"}
fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
for ax, k in zip(axs.ravel()[:5], ("acc/clean", "four/w_u", "erank/w_l", "attn_ab", "neur/key")):
    for (b, c), T in traces.items():
        if c == "line":
            continue
        ax.plot(
            T["step"],
            T[k],
            color={"we_four": "#ff8c42", "we_four_rand0": "#3498db", "restart": "#333333"}[c],
            alpha=0.7,
            lw=1,
            label=c if b == BASES[0] else None,
        )
    ax.set_title(NICE_K.get(k, k) + " vs steps after the edit", fontsize=10)
    ax.set_xlabel("training steps after the edit")
    ax.set_ylabel(NICE_K.get(k, k))
h_, l_ = axs.ravel()[0].get_legend_handles_labels()
axs.ravel()[0].legend(h_, [NICE_C.get(l, l) for l in l_], fontsize=8)
ax = axs.ravel()[5]
for (b, c), L in traces.items():
    if c == "line":
        ax.plot(L[:, 0], L[:, 1], lw=1, label=b)
ax.set_title("training loss along the straight line from the uncut W_E to the edited W_E", fontsize=10)
ax.set_xlabel("position on the line (0 = uncut W_E, 1 = edited W_E)")
ax.set_ylabel("training loss")
ax.legend(fontsize=6)
header(fig, "Five measures vs training steps after the W_E edit, and the loss along the edit line (first 1000 steps, checkpoints every 100)",
       "One line per base run and condition. Descriptive (rule 31).")
fig.savefig("figures/postcut_trace.png", dpi=160)
print("wrote notes/postcut_trace.md and figures/postcut_trace.png")
