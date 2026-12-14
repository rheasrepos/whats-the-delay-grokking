"""Weight movement from initialization (POST HOC, DESCRIPTIVE; notes/pipeline.md, Dec 12 night). Needs torch (Mac).

    python src/weight_movement.py            # the 12 base runs -> runs/<r>/weight_movement.npz,
                                             #   notes/weight_movement.md, figures/weight_movement.png
    python src/weight_movement.py runs/X     # named runs only (notes and figure still written)

Per matrix and checkpoint: r = ||W_t - W_0||_F / ||W_0||_F and n = ||W_t||_F / ||W_0||_F (ckpt_0 = initialization).
Weight decay alone drives r toward 1 as W_t shrinks to 0, so read r together with n. A new measure after results:
appendix only, no claim.
"""
import glob, os, re, sys
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS12 = [f"runs/zp113_f03_{w}_s{s}" for w in ("tf", "wd0.3", "wd3") for s in (0, 1, 2)] + [
    f"runs/zp97_f03_tf_s{s}" for s in (0, 1, 2)]
NAMES = ["pos", "W_E", "W_Q", "W_K", "W_V", "W_O", "W_in", "W_out", "W_U", "all"]


def mats(sd):
    q, k, v = sd["blocks.0.attn.in_proj_weight"].double().chunk(3, 0)
    m = {"pos": sd["pos"], "W_E": sd["embed.weight"], "W_Q": q, "W_K": k, "W_V": v,
         "W_O": sd["blocks.0.attn.out_proj.weight"], "W_in": sd["blocks.0.mlp_in.weight"],
         "W_out": sd["blocks.0.mlp_out.weight"], "W_U": sd["unembed.weight"]}
    return {a: b.double() for a, b in m.items()}


def one(run):
    files = glob.glob(os.path.join(run, "ckpt_*.pt"))
    steps = sorted(int(re.search(r"ckpt_(\d+)\.pt$", f).group(1)) for f in files)
    assert steps and steps[0] == 0, f"{run}: no ckpt_0.pt"
    W0 = mats(torch.load(os.path.join(run, "ckpt_0.pt"), map_location="cpu"))
    n0 = {a: float(b.norm()) for a, b in W0.items()}
    n0["all"] = float(np.sqrt(sum(v ** 2 for v in n0.values())))
    r = {a: [] for a in NAMES}
    n = {a: [] for a in NAMES}
    for s in steps:
        W = mats(torch.load(os.path.join(run, f"ckpt_{s}.pt"), map_location="cpu"))
        d2 = t2 = 0.0
        for a in NAMES[:-1]:
            d = float((W[a] - W0[a]).norm())
            t = float(W[a].norm())
            r[a].append(d / n0[a])
            n[a].append(t / n0[a])
            d2 += d * d
            t2 += t * t
        r["all"].append(np.sqrt(d2) / n0["all"])
        n["all"].append(np.sqrt(t2) / n0["all"])
    L = np.load(os.path.join(run, "laser.npz"))
    M = np.load(os.path.join(run, "metrics.npz"))
    grok = float(L["step"][np.argmax(L["base_acc/tc"] >= 0.95)])
    tmem = float(M["step"][np.argmax(M["train_acc"] >= 0.99)])
    out = dict(step=np.array(steps), grok=grok, tmem=tmem,
               **{f"r/{a}": np.array(r[a]) for a in NAMES}, **{f"n/{a}": np.array(n[a]) for a in NAMES})
    np.savez(os.path.join(run, "weight_movement.npz"), **out)
    return os.path.basename(run), out


def at(d, key, t):
    return float(d[key][np.argmin(np.abs(d["step"] - t))])


def main(runs):
    res = [one(os.path.join(ROOT, r) if not os.path.isabs(r) else r) for r in runs]
    marks = [("t_mem", None), ("0.25", 0.25), ("0.5", 0.5), ("0.8", 0.8), ("1.0", 1.0), ("end", "end")]

    def t_of(d, m):
        return d["tmem"] if m is None else (d["step"][-1] if m == "end" else m * d["grok"])

    L = ["# Weight movement from initialization (POST HOC, DESCRIPTIVE; src/weight_movement.py)", "",
         "Registered in notes/pipeline.md (Dec 12 night) after all results were seen: appendix only, no claim.",
         "r = ||W_t - W_0||_F / ||W_0||_F; n = ||W_t||_F / ||W_0||_F (ckpt_0 = initialization). Weight decay alone pushes r",
         "toward 1 as W_t shrinks to 0, so read r with n. Times: checkpoint nearest t_mem, a fraction of the clean grok step, or the last.",
         "'all' pools every matrix's squared norms, so it is dominated by the matrix with the largest initial norm (W_E in these runs).", ""]
    for key, lab in (("r", "relative distance from init r"), ("n", "norm ratio n")):
        L += [f"## Median over {len(res)} runs: {lab}", "",
              "| matrix | " + " | ".join(m for m, _ in marks) + " |", "|---|" + "---|" * len(marks)]
        for a in NAMES:
            L.append(f"| {a} | " + " | ".join(
                f"{np.median([at(d, f'{key}/{a}', t_of(d, m)) for _, d in res]):.3f}" for _, m in marks) + " |")
        L.append("")
    L += ["## Per run: r for all matrices together", "",
          "| run | clean grok step | t_mem step | " + " | ".join(m for m, _ in marks) + " |",
          "|---|---|---|" + "---|" * len(marks)]
    for name, d in res:
        L.append(f"| {name} | {d['grok']:.0f} | {d['tmem']:.0f} | " + " | ".join(
            f"{at(d, 'r/all', t_of(d, m)):.3f}" for _, m in marks) + " |")
    open(os.path.join(ROOT, "notes", "weight_movement.md"), "w").write("\n".join(L) + "\n")

    fig, axes = plt.subplots(2, 5, figsize=(16, 6.4), sharex=True)
    for ax, a in zip(axes.flat, NAMES):
        grid = np.linspace(0, 1.5, 151)
        ys = []
        for _, d in res:
            x = d["step"] / d["grok"]
            ax.plot(x, d[f"r/{a}"], color="#9aa5b1", lw=0.7)
            ys.append(np.interp(grid, x, d[f"r/{a}"], right=np.nan))
        ax.plot(grid, np.nanmedian(np.array(ys), 0), color="#333333", lw=2)
        ax.axvline(1.0, color="#333333", ls="--", lw=0.8)
        ax.set_title(a, fontsize=10)
        ax.set_xlim(0, 1.5)
    for ax in axes[1]:
        ax.set_xlabel("training step / clean grok step (1 = the grok)")
    for ax in axes[:, 0]:
        ax.set_ylabel("||W_t - W_0|| / ||W_0||")
    header(fig, "Relative distance of each weight matrix from its initialization vs training time, 12 base runs",
           "Grey = one run, black = median; dashed = the clean grok. POST HOC and descriptive (registered Dec 12 after all results; "
           "appendix only). Weight decay alone pushes this toward 1 as weights shrink to 0: see the norm ratio in notes/weight_movement.md.")
    fig.savefig(os.path.join(ROOT, "figures", "weight_movement.png"), dpi=160)
    print("wrote notes/weight_movement.md, figures/weight_movement.png and", len(res), "runs/<r>/weight_movement.npz")


if __name__ == "__main__":
    main(sys.argv[1:] or RUNS12)
