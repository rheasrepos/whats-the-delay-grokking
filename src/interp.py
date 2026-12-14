"""Q4 (geometry): does a LASER cut land in the same basin that training reaches from the same checkpoint?

    python src/interp.py runs/<name> [--fracs 0.5,0.8,0.9,0.95] [--alphas 21]

For checkpoints at a few fractions of the way to the grok (t = frac * t_gen), take
    theta_A = the checkpoint with ONE matrix cut to rank k* (W_out or W_U — real weight-space cuts;
              the product cut W_L is not a weight setting, so it is not interpolated)
    theta_B = the same run's late clean reference checkpoint (what training from t actually reaches;
              full-batch training is deterministic, so this IS the trained-onward copy)
and evaluate theta(a) = (1-a) theta_A + a theta_B on a grid of a in [0, 1].
Baseline: the same line starting from the UNCUT checkpoint.

Error barrier (Frankle et al. 2020):  max_a E(theta(a)) - [(1-a) E(theta_A) + a E(theta_B)],
on clean test pairs (swap not in train). Error, not loss: no LayerNorm, so weight scale acts like a softmax
temperature and distorts loss along the path.

Outputs runs/<name>/interp.npz and figures/<name>_interp.png.
"""

import argparse, glob, json, os, re, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from model import make_model_from_config
from laser import trunc, sorted_ckpts


def clean_test_idx(p, itr, ite):
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    in_train = np.zeros(p * p, bool)
    in_train[itr] = True
    swap = (bb * p + aa).ravel()
    return np.array([i for i in ite if not in_train[swap[i]]])


@torch.no_grad()
def error(model, sd, x, y):
    model.load_state_dict(sd)
    return float((model(x).argmax(1).numpy() != y).mean())


def lerp(a, b, t):
    return {k: (1 - t) * a[k] + t * b[k] for k in a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--fracs", default="0.5,0.8,0.9,0.95")
    ap.add_argument("--alphas", type=int, default=21)
    ap.add_argument(
        "--k",
        type=int,
        default=0,
        help="rank of the cut; 0 = laser.npz kstar (the OLD output-axis k*, "
        "kept as the default so earlier results reproduce). v13 passes the neuron-level 2K (correction 14).",
    )
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run_dir, "config.json")))
    p = cfg["p"]
    L = np.load(os.path.join(a.run_dir, "laser.npz"))
    M = np.load(os.path.join(a.run_dir, "metrics.npz"))
    kstar, ref_step = (a.k or int(L["kstar"])), int(L["ref_step"])
    t_gen = float(M["step"][np.argmax(M["test_acc"] >= 0.95)])
    split = np.load(os.path.join(a.run_dir, "split.npz"))
    ite = clean_test_idx(p, split["idx_train"], split["idx_test"])
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([aa.ravel(), bb.ravel(), np.full(p * p, p)], 1), dtype=torch.long)[ite]
    y = ((aa + bb) % p).ravel()[ite]

    ck = sorted_ckpts(a.run_dir)
    steps = np.array([int(re.findall(r"ckpt_(\d+)", f)[0]) for f in ck])
    model = make_model_from_config(cfg, p)
    model.eval()
    sdB = torch.load(ck[int(np.where(steps == ref_step)[0][0])], map_location="cpu")
    alphas = np.linspace(0, 1, a.alphas)
    names = {"none": None, "w_out": "blocks.0.mlp_out.weight", "w_u": "unembed.weight"}
    out = {"alphas": alphas, "kstar": kstar, "ref_step": ref_step, "t_gen": t_gen}
    print(
        f"{os.path.basename(a.run_dir)}: k*={kstar}, end point = ckpt_{ref_step}, t_gen={t_gen:.0f}, "
        f"clean test pairs={len(ite)}"
    )
    for frac in [float(f) for f in a.fracs.split(",")]:
        i = int(np.argmin(abs(steps - frac * t_gen)))
        sdt = torch.load(ck[i], map_location="cpu")
        for cut, key in names.items():
            sdA = {k: v.clone() for k, v in sdt.items()}
            if key is not None:
                sdA[key] = torch.tensor(trunc(sdA[key].numpy(), kstar), dtype=sdA[key].dtype)
            errs = np.array([error(model, lerp(sdA, sdB, t), x, y) for t in alphas])
            barrier = float(np.max(errs - ((1 - alphas) * errs[0] + alphas * errs[-1])))
            out[f"err/{frac}/{cut}"] = errs
            out[f"barrier/{frac}/{cut}"] = barrier
            out[f"step/{frac}"] = steps[i]
            print(
                f"  t={steps[i]:6d} ({frac:.2f} t_gen)  start={cut:5s}  clean err: start {errs[0]:.3f} "
                f"end {errs[-1]:.3f}  barrier {barrier:.3f}"
            )
    # v6: perturb the END point itself (Prof. Sharma's suggestion): cut the late reference checkpoint to rank k* and
    # walk the straight line back to the uncut one. No barrier = the cut model sits in the grokked solution's basin.
    for cut, key in names.items():
        if key is None:
            continue
        sdA = {k: v.clone() for k, v in sdB.items()}
        sdA[key] = torch.tensor(trunc(sdA[key].numpy(), kstar), dtype=sdA[key].dtype)
        errs = np.array([error(model, lerp(sdA, sdB, t), x, y) for t in alphas])
        barrier = float(np.max(errs - ((1 - alphas) * errs[0] + alphas * errs[-1])))
        out[f"err/final/{cut}"] = errs
        out[f"barrier/final/{cut}"] = barrier
        print(
            f"  FINAL ckpt {ref_step} cut {cut:5s} -> uncut: clean err start {errs[0]:.3f} max {errs.max():.3f} "
            f"end {errs[-1]:.3f}  barrier {barrier:.3f}"
        )
    np.savez(os.path.join(a.run_dir, "interp.npz"), **out)
    plot(a.run_dir, out, [float(f) for f in a.fracs.split(",")])


def plot(run_dir, m, fracs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import palette as PALM  # Dec 13 raddotcom colors

    colors = {"none": "#333333", "w_out": "#3498db", "w_u": "#4ecdc4"}
    labels = {
        "none": "uncut checkpoint",
        "w_out": f"W_out cut to rank {m['kstar']}",
        "w_u": f"W_U cut to rank {m['kstar']}",
    }
    fig, axes = plt.subplots(1, len(fracs), figsize=(3.8 * len(fracs), 3.3), sharey=True)
    for ax, f in zip(axes, fracs):
        for cut in colors:
            ax.plot(m["alphas"], m[f"err/{f}/{cut}"], c=colors[cut], lw=2, label=labels[cut])
        ax.set_title(f"start: step {int(m[f'step/{f}'])} ({f:.0%} to grok)", fontsize=9)
        ax.set_xlabel("α  (0 = start, 1 = late checkpoint)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("clean test error")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{os.path.basename(run_dir)}: straight-line paths to where training ends up", x=0.01, ha="left")
    fig.tight_layout()
    figd = os.path.join(os.path.dirname(__file__), "..", "figures")
    os.makedirs(figd, exist_ok=True)
    fig.savefig(os.path.join(figd, os.path.basename(run_dir) + "_interp.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
