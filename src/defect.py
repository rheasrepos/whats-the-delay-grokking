"""Helpers kept from the first pipeline: Fourier basis, key frequencies of an embedding, and the linear-action defect.

Removed Nov 17: the v0 Fourier-projected defect (defect_from_embedding, fit_rotations, and this file's main()).
It projected the embedding onto ONE frequency and fitted 2x2 rotations to the result; a single-frequency component
is exactly a circle, so that defect was ~0 by construction (notes/pipeline.md, Oct 22). The old file is kept as
scripts/old/defect_with_broken_v0.py. laser.py uses fourier_basis and key_frequencies; measures.py uses the rest.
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


def key_fraction(E, basis, key):
    """Fraction of ||E||^2 that lies in the key-frequency subspaces (basis[k - 1] spans frequency k)."""
    explained = sum(float(np.sum((basis[k - 1] @ (basis[k - 1].T @ E)) ** 2)) for k in key)
    return explained / float(np.sum(E ** 2))


def linear_action_defect(E, m):
    """Non-degenerate defect. Project E (p, d) onto its own top-m principal components (the network's coordinates),
    then for every g fit the best linear map A(g) (m x m) with  A(g) e_h ≈ e_{g+h}  by least squares over h.
    Returns (defect, fit_residual, pca_explained):
        defect       = mean_{g,h} ||A(g)A(h) - A(g+h)||_F^2 / mean_g ||A(g)||_F^2
        fit_residual = relative residual of the least-squares fits (0 = E carries an exact linear group action)
        pca_explained= fraction of ||E||^2 in the m-dim subspace.
    Needs m < p so the fit is overdetermined. (The removed Fourier-projected version was degenerate:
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
