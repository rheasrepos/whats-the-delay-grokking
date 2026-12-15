"""TA item 3: singular-value spectra of W_L = W_U W_out and W_out across training.

    python src/spectra.py                      # all runs/zp113_f03_*
    python src/spectra.py runs/<a> runs/<b>    # specific runs

Prediction (TA): weight decay acts like a nuclear-norm penalty, so effective rank should fall BEFORE the
test-accuracy jump. W_L is centered across output tokens (the constant-per-column part is softmax-invariant,
same convention as laser.py); W_out is not centered.

Per checkpoint and matrix:
    s_1 >= s_2 >= ...              singular values
    effective rank  exp(H(s / sum s))       (Roy & Vetterli 2007)
    stable rank     ||W||_F^2 / ||W||_2^2
"Onset" (headline) = first checkpoint after 0.25 t_gen where effective rank is 10% below its plateau value.
"Half-drop" = first checkpoint where effective rank has fallen halfway from its plateau value (median over
checkpoints in [0.25, 0.5] t_gen) to its final value. Lead = t_gen - drop time.

Outputs runs/<name>/spectra.npz, figures/<name>_spectra.png, figures/spectra_all.png, and a printed table.
"""

import glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header
import numpy as np
import torch

np.seterr(all="ignore")  # macOS BLAS emits spurious matmul warnings; values are checked finite below

NTOP = 40
MATNAME = {
    "embed.weight": "w_e",
    "unembed.weight": "w_u",
    "blocks.0.mlp_in.weight": "w_in",
    "blocks.0.attn.out_proj.weight": "attn_o",
    "pos": "pos",
}
ALLMATS = ["w_e", "attn_q", "attn_k", "attn_v", "attn_o", "w_in", "w_out", "w_u", "w_l"]


def ckpts(run_dir):
    ck = glob.glob(os.path.join(run_dir, "ckpt_*.pt"))
    return sorted(ck, key=lambda f: int(re.findall(r"ckpt_(\d+)", f)[0]))


def stats(W):
    s = np.linalg.svd(W, compute_uv=False)
    q = s / s.sum()
    return s, float(np.exp(-(q * np.log(q + 1e-30)).sum())), float((s**2).sum() / s[0] ** 2)


def run(run_dir):
    M = np.load(os.path.join(run_dir, "metrics.npz"))
    t_gen = float(M["step"][np.argmax(M["test_acc"] >= 0.95)]) if (M["test_acc"] >= 0.95).any() else np.nan
    out = {k: [] for k in ["step", "s/w_l", "s/w_out", "erank/w_l", "erank/w_out", "srank/w_l", "srank/w_out"]}
    for f in ckpts(run_dir):
        sd = torch.load(f, map_location="cpu")
        W_out = sd["blocks.0.mlp_out.weight"].numpy().astype(np.float64)
        W_L = sd["unembed.weight"].numpy().astype(np.float64) @ W_out
        W_L = W_L - W_L.mean(0, keepdims=True)
        out["step"].append(int(re.findall(r"ckpt_(\d+)", f)[0]))
        for name, W in [("w_l", W_L), ("w_out", W_out)]:
            s, er, sr = stats(W)
            out[f"s/{name}"].append(s[:NTOP])
            out[f"erank/{name}"].append(er)
            out[f"srank/{name}"].append(sr)
        # v6: every other 2-D weight matrix (attention in_proj split into Q, K, V), effective rank only
        for key, W in sd.items():
            if W.ndim != 2 or key == "blocks.0.mlp_out.weight":
                continue
            W = W.numpy().astype(np.float64)
            parts = (
                dict(zip(["attn_q", "attn_k", "attn_v"], np.split(W, 3, 0)))
                if "in_proj_weight" in key
                else {MATNAME.get(key, key): W}
            )
            for nm, Wp in parts.items():
                out.setdefault(f"erank/{nm}", []).append(stats(Wp)[1])
    out = {k: np.array(v) for k, v in out.items()}
    assert all(np.isfinite(out[k]).all() for k in out if k != "step"), f"non-finite spectra in {run_dir}"
    out["t_gen"] = t_gen
    t_mem = float(M["step"][np.argmax(M["train_acc"] >= 0.99)]) if (M["train_acc"] >= 0.99).any() else np.nan
    out["t_mem"] = t_mem
    st = out["step"]
    for name in ALLMATS:
        er = out[f"erank/{name}"]
        plat = (st >= 0.25 * t_gen) & (st <= 0.5 * t_gen)
        e0 = np.median(er[plat]) if plat.any() else er[0]
        half = e0 - 0.5 * (e0 - er[-1])
        after = np.where((st >= 0.25 * t_gen) & (er <= half))[0]
        out[f"drop/{name}"] = float(st[after[0]]) if len(after) else np.nan
        on = np.where((st >= 0.25 * t_gen) & (er <= 0.9 * e0))[0]  # onset: first 10% drop below plateau
        out[f"onset/{name}"] = float(st[on[0]]) if len(on) else np.nan
        # online version (no hindsight): baseline = effective rank at t_mem (train acc first >= 0.99)
        im = int(np.searchsorted(st, t_mem))
        im = min(im, len(st) - 1)
        on2 = np.where((st > st[im]) & (er <= 0.9 * er[im]))[0]
        out[f"onset_online/{name}"] = float(st[on2[0]]) if len(on2) else np.nan
        out[f"erank_mem/{name}"] = float(er[im])
        out[f"erank0/{name}"] = float(e0)
    np.savez(os.path.join(run_dir, "spectra.npz"), **out)
    return out, M


def plot_run(name, m, M, figd):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = np.maximum(m["step"], 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, key, title in [(axes[0], "w_l", "W_L = W_U W_out (centered)"), (axes[1], "w_out", "W_out")]:
        S = m[f"s/{key}"]
        S = np.log10(S / S[:, :1])
        pc = ax.pcolormesh(st, np.arange(1, S.shape[1] + 1), S.T, shading="nearest", cmap=__import__("palette").SEQ.reversed(), vmin=-3, vmax=0)
        ax.set_xscale("log")
        ax.set_ylabel("singular value index i")
        ax.set_xlabel("training step (log scale)")
        ax.axvline(m["t_gen"], c="w", ls="--", lw=1)
        ax.set_title(f"{title}: singular values relative to the largest, log10(s_i / s_1), vs training step", fontsize=9)
        fig.colorbar(pc, ax=ax, fraction=0.04)
    ax = axes[2]
    ax.plot(st, m["erank/w_l"], c="#4caf3f", lw=2, label="effective rank of W_L")
    ax.plot(st, m["erank/w_out"], c="#3498db", lw=2, label="effective rank of W_out")
    for key, c in [("w_l", "#4caf3f"), ("w_out", "#3498db")]:
        if np.isfinite(m[f"onset/{key}"]):
            ax.axvline(m[f"onset/{key}"], c=c, ls=":", lw=1.5)
    ax.axvline(m["t_gen"], c="k", ls="--", lw=1, label="the grok (test accuracy 0.95)")
    ax.set_xscale("log")
    ax.set_xlabel("training step (log scale)")
    ax.set_ylabel("effective rank (exp of spectral entropy)")
    ax.set_title("effective rank vs training step", fontsize=9)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(np.maximum(M["step"], 1), M["test_acc"], c="#39ff14", lw=1.5, alpha=0.8)
    ax2.set_ylabel("test accuracy (neon green)")
    ax2.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left")
    header(fig, f"Singular-value spectra of W_L and W_out, and their effective rank, vs training step: run {name}",
           "Dashed = the grok; dotted = onset, where the effective rank first falls 10% below its plateau value. Descriptive (rules 3, 7).")
    fig.savefig(os.path.join(figd, f"{name}_spectra.png"), dpi=160)
    plt.close(fig)
    # v6: rank over time for every matrix (relative to its own plateau value)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    cm = __import__("palette").CAT
    for i, k in enumerate(ALLMATS):
        ax.plot(
            m["step"] / m["t_gen"], m[f"erank/{k}"] / m[f"erank0/{k}"], c=cm(i), lw=2.4 if k == "w_l" else 1.4, label=k
        )
    ax.axvline(1, c="k", ls="--", lw=1)
    ax.set_xlim(0, 1.5)
    ax.grid(alpha=0.3)
    ax.set_xlabel("training step / grok step t_gen (1 = the grok, dashed)")
    ax.set_ylabel("effective rank relative to its plateau value")
    ax.legend(fontsize=7, ncol=3)
    header(fig, f"Effective rank of every weight matrix, relative to its plateau value, vs training time: run {name}",
           "One line per matrix (thick = W_L). Descriptive (rules 3, 7).")
    fig.savefig(os.path.join(figd, f"{name}_rank_all.png"), dpi=160)
    plt.close(fig)


def plot_all(res, figd):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"0.3": "#45b7d1", "1": "#9b59b6", "3": "#ff6b6b"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for name, m in res.items():
        wd = re.findall(r"_wd([\d.]+)_", name)
        wd = wd[0] if wd else "1"
        if not np.isfinite(m["t_gen"]):
            continue
        x = m["step"] / m["t_gen"]
        for ax, key in zip(axes, ["w_l", "w_out"]):
            ax.plot(x, m[f"erank/{key}"] / m[f"erank0/{key}"], c=col.get(wd, "k"), lw=1.5, alpha=0.85)
    for ax, t in zip(axes, ["W_L (centered)", "W_out"]):
        ax.axvline(1, c="k", ls="--", lw=1)
        ax.set_xlim(0, 1.5)
        ax.grid(alpha=0.3)
        ax.set_xlabel("training step / grok step t_gen (1 = the grok, dashed)")
        ax.set_title(f"effective rank of {t} relative to its plateau value vs training time", fontsize=9)
    axes[0].set_ylabel("effective rank / plateau effective rank")
    for wd, c in col.items():
        axes[1].plot([], [], c=c, label=f"weight decay {wd}")
    axes[1].legend(fontsize=8)
    header(fig, "Effective rank of W_L and W_out, relative to their plateau values, vs training time, all 12 base runs",
           "One line per run, colored by weight decay. Descriptive (rules 3, 7).")
    fig.savefig(os.path.join(figd, "spectra_all.png"), dpi=160)
    plt.close(fig)


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    dirs = sys.argv[1:] or sorted(glob.glob(os.path.join(root, "runs", "zp113_f03_*")))
    dirs = [d for d in dirs if os.path.isdir(d) and os.path.exists(os.path.join(d, "metrics.npz"))]
    figd = os.path.join(root, "figures")
    os.makedirs(figd, exist_ok=True)
    res = {}
    print(
        f"{'run':24s} {'t_gen':>7s} |   W_L: plateau -> final, onset lead (frac of t_gen), half-drop lead |"
        f"   W_out: same"
    )
    for d in dirs:
        name = os.path.basename(os.path.normpath(d))
        m, M = run(d)
        res[name] = m
        plot_run(name, m, M, figd)
        row = f"{name:24s} {m['t_gen']:7.0f} |"
        for key in ["w_l", "w_out"]:
            row += (
                f" {m[f'erank0/{key}']:5.1f} -> {m[f'erank/{key}'][-1]:5.1f}, "
                f"{m['t_gen'] - m[f'onset/{key}']:6.0f} ({1 - m[f'onset/{key}'] / m['t_gen']:.2f}), "
                f"{m['t_gen'] - m[f'drop/{key}']:6.0f} |"
            )
        print(row, flush=True)
        print(
            "    onset lead / t_gen, every matrix: "
            + "  ".join(f"{k} {1 - m[f'onset/{k}'] / m['t_gen']:.2f}" for k in ALLMATS),
            flush=True,
        )
        print(
            "    ONLINE onset lead / t_gen (baseline at t_mem): "
            + "  ".join(f"{k} {1 - m[f'onset_online/{k}'] / m['t_gen']:.2f}" for k in ALLMATS),
            flush=True,
        )
    plot_all(res, figd)
    print("figures:", ", ".join(f"{n}_spectra.png" for n in res), "+ spectra_all.png")


if __name__ == "__main__":
    main()
