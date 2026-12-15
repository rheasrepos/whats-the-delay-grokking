"""Training-dynamics lenses, computed on every checkpoint of a run (Z_p only for now).

    python src/measures.py runs/<name>            -> runs/<name>/measures.npz + figures/<name>_lenses.png

Lenses (all evaluated on the same checkpoints, so they can be compared step for step):
  behaviour    train/test loss and accuracy (copied from metrics.npz)
  defect       rule defect  mean_{g,h} ||A(g)A(h) - A(g+h)||_F^2 / mean ||A||_F^2, where A(g) is the best linear map on
               the embedding's top-2K principal coordinates with A(g) e_h ≈ e_{g+h}  (defect.linear_action_defect);
               fit_residual says how well such a map exists at all.  (The degenerate Fourier-projected defect was
               removed on Nov 17; see defect.py.)
  fourier      fraction of embedding norm in the key frequencies  (Nanda et al. 2023, Fig. "embedding is sparse in Fourier basis")
  restricted   loss when the logits are restricted to the key-frequency  cos/sin(w(a+b))  modes (Nanda et al. 2023)
  excluded     loss when exactly those modes are removed from the logits  (Nanda et al. 2023)
  spectral     per weight matrix: effective rank, stable rank, top-singular-value mass, and overlap of the top-k
               singular subspace with the previous checkpoint  (Yunis et al. 2024)

Key frequencies are picked from the FINAL checkpoint's embedding and held fixed across checkpoints.
"""

import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from model import make_model_from_config
from defect import fourier_basis, key_frequencies, embedding_matrix, key_fraction, linear_action_defect

TOPK = 5


def sorted_ckpts(run_dir):
    ck = glob.glob(os.path.join(run_dir, "ckpt_*.pt"))
    return sorted(ck, key=lambda f: int(re.findall(r"ckpt_(\d+)", f)[0]))


@torch.no_grad()
def all_logits(model, p, dev):
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([a.ravel(), b.ravel(), np.full(p * p, p)], 1), dtype=torch.long, device=dev)
    return model(x).reshape(p, p, p).cpu().numpy()  # [a, b, c]


def key_modes(p, key):
    """2-D Fourier modes used by the trig identity: wave vectors (k, k) and (-k, -k) for key k, plus DC."""
    modes = [(0, 0)]
    for k in key:
        modes += [(k, k), ((-k) % p, (-k) % p)]
    return modes


def restricted_excluded(logits, modes, idx_train, idx_test, y):
    """logits (p,p,p). Returns dict of CE losses for restricted and excluded logits on train/test indices."""
    p = logits.shape[0]
    Lhat = np.fft.fft2(logits, axes=(0, 1))
    mask = np.zeros((p, p), dtype=bool)
    for u, v in modes:
        mask[u, v] = True
    restricted = np.real(np.fft.ifft2(Lhat * mask[:, :, None], axes=(0, 1)))
    excluded = np.real(np.fft.ifft2(Lhat * (~mask)[:, :, None], axes=(0, 1)))
    out = {}
    for name, L in [("restricted", restricted), ("excluded", excluded)]:
        flat = torch.tensor(L.reshape(p * p, p), dtype=torch.float32)
        for split, idx in [("train", idx_train), ("test", idx_test)]:
            out[f"{name}_{split}"] = F.cross_entropy(flat[idx], torch.tensor(y[idx])).item()
    # how much of the logit variance (DC removed) lives in the key modes
    power = np.abs(Lhat) ** 2
    power[0, 0] = 0
    out["logit_key_frac"] = float(power[mask].sum() / max(power.sum(), 1e-12))
    return out


def weight_matrices(model):
    """Named 2-D weight matrices. Attention in_proj is split into Q, K, V."""
    mats = {}
    for name, par in model.named_parameters():
        if par.ndim != 2 or name.endswith("pos"):
            continue
        W = par.detach().cpu().numpy()
        if "in_proj_weight" in name:
            d = W.shape[0] // 3
            for i, q in enumerate("QKV"):
                mats[name.replace("in_proj_weight", q)] = W[i * d : (i + 1) * d]
        else:
            mats[name] = W
    return mats


def spectral_stats(W, prev_U=None, k=TOPK):
    U, s, _ = np.linalg.svd(W, full_matrices=False)
    s2 = s**2
    pm = s2 / s2.sum()
    eff_rank = float(np.exp(-(pm * np.log(pm + 1e-12)).sum()))
    stable_rank = float(s2.sum() / s2[0])
    top_mass = float(pm[:k].sum())
    overlap = np.nan
    if prev_U is not None:
        # mean squared cosine between the current and previous top-k left singular subspaces (1 = unchanged)
        M = prev_U[:, :k].T @ U[:, :k]
        overlap = float((M**2).sum() / k)
    return (
        dict(
            eff_rank=eff_rank,
            stable_rank=stable_rank,
            top_mass=top_mass,
            overlap=overlap,
            fro=float(np.sqrt(s2.sum())),
            s1=float(s[0]),
        ),
        U,
    )


def main(run_dir, K=TOPK):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    assert cfg["group"] == "zp", "measures v0 handles Z_p only"
    p = cfg["p"]
    dev = "cpu"
    split = np.load(os.path.join(run_dir, "split.npz"))
    idx_tr, idx_te = split["idx_train"], split["idx_test"]
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    y = ((a + b) % p).ravel()
    ck = sorted_ckpts(run_dir)
    model = make_model_from_config(cfg, p).to(dev)
    model.load_state_dict(torch.load(ck[-1], map_location=dev))
    basis = fourier_basis(p)
    key, _ = key_frequencies(embedding_matrix(model, p), basis, K)
    modes = key_modes(p, key)
    print(f"{os.path.basename(run_dir)}: key frequencies (final ckpt) = {key}")

    rows, spec, prev = [], {}, {}
    for f in ck:
        step = int(re.findall(r"ckpt_(\d+)", f)[0])
        model.load_state_dict(torch.load(f, map_location=dev))
        model.eval()
        E = embedding_matrix(model, p)
        d, fit_res, pca_expl = linear_action_defect(E, m=min(2 * K, p - 1))
        unexpl = 1 - key_fraction(E, basis, key)
        L = all_logits(model, p, dev)
        re_ = restricted_excluded(L, modes, idx_tr, idx_te, y)
        full_tr = F.cross_entropy(torch.tensor(L.reshape(-1, p)[idx_tr]), torch.tensor(y[idx_tr])).item()
        full_te = F.cross_entropy(torch.tensor(L.reshape(-1, p)[idx_te]), torch.tensor(y[idx_te])).item()
        acc_te = float((L.reshape(-1, p)[idx_te].argmax(1) == y[idx_te]).mean())
        acc_tr = float((L.reshape(-1, p)[idx_tr].argmax(1) == y[idx_tr]).mean())
        row = dict(
            step=step,
            defect=d,
            fit_residual=fit_res,
            pca_explained=pca_expl,
            fourier_key_frac=1 - unexpl,
            train_loss=full_tr,
            test_loss=full_te,
            train_acc=acc_tr,
            test_acc=acc_te,
            **re_,
        )
        for name, W in weight_matrices(model).items():
            st, U = spectral_stats(W, prev.get(name))
            prev[name] = U
            for k_, v in st.items():
                spec.setdefault(f"spec/{name}/{k_}", []).append(v)
        rows.append(row)
        print(
            f"step {step:6d} test_acc {acc_te:.3f} defect {d:.4f} fit_res {fit_res:.3f} key_frac {1-unexpl:.3f} "
            f"restr_te {re_['restricted_test']:.3f} excl_tr {re_['excluded_train']:.3f}"
        )

    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out.update({k: np.array(v) for k, v in spec.items()})
    # convenience: mean effective rank / overlap across all matrices
    for stat in ["eff_rank", "stable_rank", "top_mass", "overlap"]:
        cols = np.array([v for k, v in spec.items() if k.endswith("/" + stat)], dtype=float)
        with np.errstate(all="ignore"):
            out[f"spec_mean_{stat}"] = np.nanmean(cols, 0)
    out["key_freqs"] = np.array(key)
    np.savez(os.path.join(run_dir, "measures.npz"), **out)
    plot(run_dir, out)
    return out


def plot(run_dir, m):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import palette as PALM  # Dec 13 raddotcom colors

    s = m["step"]
    s = np.where(s == 0, 1, s)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    ax = axes[0, 0]
    ax.plot(s, m["train_acc"], label="train acc")
    ax.plot(s, m["test_acc"], label="test acc")
    ax.set_ylabel("accuracy")
    ax.legend()
    ax.set_title("behaviour")
    ax = axes[0, 1]
    ax.plot(s, m["defect"], c="#3498db", label="defect")
    ax.plot(s, m["fit_residual"], c="#f39c12", label="fit residual")
    ax.set_yscale("log")
    ax.set_ylabel("defect")
    ax2 = ax.twinx()
    ax2.plot(s, m["fourier_key_frac"], c="#ff8c42", ls="--", label="embed key-freq frac")
    ax2.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax2.legend(loc="lower left")
    ax.set_title("rule defect / Fourier concentration")
    ax = axes[1, 0]
    for k, c in [("train_loss", "#999999"), ("test_loss", "#e74c3c"), ("restricted_test", "#9b59b6"), ("excluded_train", "#45b7d1")]:
        ax.plot(s, m[k], c=c, label=k)
    ax.set_yscale("log")
    ax.set_ylabel("loss")
    ax.legend()
    ax.set_title("restricted / excluded loss (Nanda)")
    ax = axes[1, 1]
    ax.plot(s, m["spec_mean_eff_rank"], c="#4caf3f", label="mean effective rank")
    ax2 = ax.twinx()
    ax2.plot(s, m["spec_mean_overlap"], c="#666666", ls="--", label="top-k subspace overlap w/ prev ckpt")
    ax.legend(loc="upper left")
    ax2.legend(loc="lower left")
    ax.set_title("spectral dynamics (Yunis)")
    for a in axes.ravel():
        a.set_xscale("log")
        a.grid(alpha=0.3)
    for a in axes[1]:
        a.set_xlabel("step")
    fig.suptitle(os.path.basename(run_dir))
    fig.tight_layout()
    figd = os.path.join(os.path.dirname(__file__), "..", "figures")
    os.makedirs(figd, exist_ok=True)
    fig.savefig(os.path.join(figd, os.path.basename(run_dir) + "_lenses.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for rd in sys.argv[1:]:
        main(rd)
