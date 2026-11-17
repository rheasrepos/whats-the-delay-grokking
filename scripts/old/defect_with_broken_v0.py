"""Defect v0 (Z_p only): how badly the network's per-element 'rotations' violate R(g)R(h) = R(g+h).

Extraction, for each checkpoint:
  1. Take the token embedding E in R^{p x d}  (row a = embedding of element a).
  2. Fourier-analyse E along the element axis; keep the K frequencies with most power ("key freqs",
     as in Nanda et al.). For each key freq k, the ideal representation is the 2-D rotation
     v_k(a) = (cos 2πka/p, sin 2πka/p).
  3. Project E onto the span of {cos_k, sin_k} to get the network's own 2-D coordinates
     V_k in R^{p x 2}; 'unexplained' = fraction of ||E||^2 outside all key-freq subspaces.
  4. For each g, fit R_k(g) in R^{2x2} by least squares so that R_k(g) V_k[h] ≈ V_k[g+h] for all h.
     (If the network is exactly implementing the k-th rotation, R_k(g) is the rotation by 2πkg/p and fit error is 0.)
  5. defect_k = mean_{g,h} ||R_k(g) R_k(h) - R_k(g+h)||_F^2 / mean_{g} ||R_k(g)||_F^2 ; defect = mean over key k.

Writes runs/<name>/defect.npz with step, defect, fit_residual, unexplained, key_freqs, and plots figures/<name>_defect.png.
TODO: S5 (and general groups) via irreps — extract d_rho x d_rho matrices per element as in Chughtai et al. / Wu et al.
TODO: use the residual stream at the '=' position instead of E (closer to the mechanism).
"""
import glob, json, os, re, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from model import make_model_from_config


def fourier_basis(p):
    a = np.arange(p)
    basis = []
    for k in range(1, p // 2 + 1):
        c, s = np.cos(2 * np.pi * k * a / p), np.sin(2 * np.pi * k * a / p)
        basis.append(np.stack([c, s], 1) / np.linalg.norm(c))   # (p, 2), orthonormal columns
    return basis  # index k-1 -> freq k


def key_frequencies(E, basis, K):
    power = np.array([np.sum((B.T @ E) ** 2) for B in basis])
    return (np.argsort(power)[::-1][:K] + 1).tolist(), power


def fit_rotations(V, p):
    """V: (p, 2) coordinates. Returns R: (p, 2, 2) with R[g] V[h] ≈ V[(g+h)%p], and the mean fit residual."""
    R = np.zeros((p, 2, 2)); res = 0.0
    idx = np.arange(p)
    for g in range(p):
        X, Y = V, V[(idx + g) % p]                      # want Y ≈ X @ R[g].T
        M, *_ = np.linalg.lstsq(X, Y, rcond=None)      # (2,2)
        R[g] = M.T
        res += np.mean(np.sum((X @ M - Y) ** 2, 1)) / max(np.mean(np.sum(Y ** 2, 1)), 1e-12)
    return R, res / p


def defect_of(R, p):
    idx = np.arange(p)
    RR = np.einsum("gij,hjk->ghik", R, R)               # R[g] R[h]
    target = R[(idx[:, None] + idx[None, :]) % p]        # R[g+h]
    num = np.mean(np.sum((RR - target) ** 2, axis=(2, 3)))
    den = np.mean(np.sum(R ** 2, axis=(1, 2)))
    return num / max(den, 1e-12)


def embedding_matrix(model, p):
    E = model.embed.weight if hasattr(model, "embed") else model.embed_a.weight
    return E.detach().cpu().numpy()[:p]


def defect_from_embedding(E, basis, key):
    """Returns (defect, fit_residual, unexplained) for one embedding matrix E (p, d) and fixed key frequencies."""
    p = E.shape[0]; d, r, explained = [], [], 0.0
    for k in key:
        B = basis[k - 1]
        # E (p, d): rows are elements. Project E onto the freq-k subspace along the element axis,
        # then take the top-2 left singular vectors as the network's own 2-D coordinates per element.
        P_ = B @ (B.T @ E)                            # (p, d) component of E in freq-k subspace
        explained += np.sum(P_ ** 2)
        U, S, _ = np.linalg.svd(P_, full_matrices=False)
        Vk = U[:, :2] * S[:2]                         # (p, 2) coordinates
        R, res = fit_rotations(Vk, p)
        d.append(defect_of(R, p)); r.append(res)
    return float(np.mean(d)), float(np.mean(r)), float(1 - explained / np.sum(E ** 2))


def linear_action_defect(E, m):
    """Non-degenerate defect. Project E (p, d) onto its own top-m principal components (the network's coordinates),
    then for every g fit the best linear map A(g) (m x m) with  A(g) e_h ≈ e_{g+h}  by least squares over h.
    Returns (defect, fit_residual, pca_explained):
        defect       = mean_{g,h} ||A(g)A(h) - A(g+h)||_F^2 / mean_g ||A(g)||_F^2
        fit_residual = relative residual of the least-squares fits (0 = E carries an exact linear group action)
        pca_explained= fraction of ||E||^2 in the m-dim subspace.
    Needs m < p so the fit is overdetermined. (The Fourier-projected version in defect_from_embedding is degenerate:
    projecting onto one frequency forces a perfect rotation, so its defect is ~0 even for a random embedding.)"""
    p = E.shape[0]; Ec = E - E.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Ec, full_matrices=False)
    Z = U[:, :m] * S[:m]                                   # (p, m) coordinates
    pca_explained = float(np.sum(S[:m] ** 2) / np.sum(S ** 2))
    idx = np.arange(p); A = np.zeros((p, m, m)); res = 0.0
    for g in range(p):
        Y = Z[(idx + g) % p]
        M, *_ = np.linalg.lstsq(Z, Y, rcond=None)         # Z @ M ≈ Y  ->  A(g) = M.T
        A[g] = M.T
        res += np.sum((Z @ M - Y) ** 2) / np.sum(Y ** 2)
    return defect_of(A, p), res / p, pca_explained


def main(run_dir, K=5):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    assert cfg["group"] == "zp", "defect v0 handles Z_p only"
    p = cfg["p"]; basis = fourier_basis(p)
    ck = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")), key=lambda f: int(re.findall(r"ckpt_(\d+)", f)[0]))
    model = make_model_from_config(cfg, p)
    # key freqs are chosen from the FINAL checkpoint and held fixed, so early-training numbers are comparable
    model.load_state_dict(torch.load(ck[-1], map_location="cpu")); E_final = embedding_matrix(model, p)
    key, _ = key_frequencies(E_final, basis, K)
    print("key frequencies (from final ckpt):", key)

    steps, defects, residuals, unexpl = [], [], [], []
    for f in ck:
        model.load_state_dict(torch.load(f, map_location="cpu")); E = embedding_matrix(model, p)
        dd, rr, uu = defect_from_embedding(E, basis, key)
        steps.append(int(re.findall(r"ckpt_(\d+)", f)[0])); defects.append(dd); residuals.append(rr); unexpl.append(uu)
        print(f"step {steps[-1]:6d}  defect {defects[-1]:.4f}  fit_residual {residuals[-1]:.4f}  unexplained {unexpl[-1]:.3f}")

    np.savez(os.path.join(run_dir, "defect.npz"), step=np.array(steps), defect=np.array(defects),
             fit_residual=np.array(residuals), unexplained=np.array(unexpl), key_freqs=np.array(key))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    m = np.load(os.path.join(run_dir, "metrics.npz"))
    fig, ax = plt.subplots(figsize=(7, 4)); ax2 = ax.twinx()
    ax.plot(m["step"], m["train_acc"], label="train acc", c="C0"); ax.plot(m["step"], m["test_acc"], label="test acc", c="C1")
    ax2.plot(steps, defects, label="defect", c="C3"); ax2.plot(steps, unexpl, label="unexplained", c="C2", ls="--")
    ax.set_xscale("log"); ax.set_xlabel("step"); ax.set_ylabel("accuracy"); ax2.set_ylabel("defect / unexplained")
    ax.legend(loc="center left"); ax2.legend(loc="center right"); ax.set_title(os.path.basename(run_dir))
    figd = os.path.join(os.path.dirname(__file__), "..", "figures"); os.makedirs(figd, exist_ok=True)
    fig.tight_layout(); fig.savefig(os.path.join(figd, os.path.basename(run_dir) + "_defect.png"), dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
