"""Invariant tests for the weight edits in src/train.py (apply_cuts) and for the clean-pair definition.

    python tests/test_edits.py        # plain asserts, prints one line per test; also runs under pytest

Each test checks that an edit does what its rule in notes/pipeline.md says, on a small random model (p = 31). The tests
do not train anything and do not touch runs/. They check the code's mechanics, not any result.
"""
import contextlib, io, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import train  # noqa: E402
from data import make_dataset  # noqa: E402
from groups import make_group  # noqa: E402
from model import make_model_from_config  # noqa: E402

P, D, K = 31, 32, 3
CFG = dict(model="transformer", p=P, d_model=D, d_mlp=64, n_layers=1, n_heads=4)


def fresh():
    torch.manual_seed(0)
    return make_model_from_config(CFG, P)


def cut(spec, model=None):
    """Apply one edit to a fresh model; return (weights before, weights after) as float64 state dicts."""
    model = model or fresh()
    before = {k: v.clone().double() for k, v in model.state_dict().items()}
    with contextlib.redirect_stdout(io.StringIO()):
        train.apply_cuts(model, spec, D)
    return before, {k: v.clone().double() for k, v in model.state_dict().items()}


def rank(M):
    """Numerical rank; weights are stored in float32, so singular values below 1e-5 of the largest count as zero."""
    return int(torch.linalg.matrix_rank(M, rtol=1e-5))


def freq_power(T):
    """Power of the token rows T (p x d) at each frequency 1..(p-1)/2, and at the constant."""
    F = (torch.fft.fft(T, dim=0).abs() ** 2).sum(1)
    return torch.stack([F[k] + F[P - k] for k in range(1, (P - 1) // 2 + 1)]), F[0]


def top_k(T, k=K):
    return set((torch.argsort(freq_power(T)[0], descending=True)[:k] + 1).tolist())


def kept(T, tol=1e-9):
    pw, _ = freq_power(T)
    return {i + 1 for i, v in enumerate(pw) if v > tol * pw.max()}


def only_changed(before, after, name):
    return all(torch.equal(before[k], after[k]) for k in before if k != name)


def test_fourier_keeps_only_top_frequencies():
    b, a = cut(f"w_e:{K}:fourier")
    assert kept(a["embed.weight"][:P]) == top_k(b["embed.weight"][:P])
    assert rank(a["embed.weight"][:P]) <= 2 * K + 1
    assert torch.equal(a["embed.weight"][P], b["embed.weight"][P]), "'=' row must be untouched"
    assert only_changed(b, a, "embed.weight")


def test_fourier_is_a_projection():
    m = fresh()
    _, a1 = cut(f"w_e:{K}:fourier", m)
    _, a2 = cut(f"w_e:{K}:fourier", m)  # projecting twice changes nothing
    assert torch.allclose(a1["embed.weight"], a2["embed.weight"], atol=1e-6)


def test_random_projection_matches_fourier_norm_and_rank():
    _, f = cut(f"w_e:{K}:fourier")
    b, r0 = cut(f"w_e:{K}:rtok:0")
    _, r1 = cut(f"w_e:{K}:rtok:1")
    assert torch.allclose(r0["embed.weight"][:P].norm(), f["embed.weight"][:P].norm(), rtol=1e-5)
    assert rank(r0["embed.weight"][:P]) <= 2 * K + 1
    assert not torch.allclose(r0["embed.weight"], r1["embed.weight"]), "different seeds must give different subspaces"
    assert torch.equal(r0["embed.weight"][P], b["embed.weight"][P]) and only_changed(b, r0, "embed.weight")
    assert len(kept(r0["embed.weight"][:P])) > K, "a random token subspace is not a K-frequency Fourier subspace"


def test_wrong_frequencies_are_disjoint_and_norm_matched():
    _, f = cut(f"w_e:{K}:fourier")
    for seed in (0, 1, 2):
        b, w = cut(f"w_e:{K}:fwrong:{seed}")
        wrong = kept(w["embed.weight"][:P])
        assert len(wrong) == K and not (wrong & top_k(b["embed.weight"][:P]))
        assert torch.allclose(w["embed.weight"][:P].norm(), f["embed.weight"][:P].norm(), rtol=1e-5)
        assert torch.equal(w["embed.weight"][P], b["embed.weight"][P])


def test_shrink_control_keeps_direction_and_matches_norm():
    _, f = cut(f"w_e:{K}:fourier")
    b, s = cut(f"w_e:{K}:fscale")
    T0, T1 = b["embed.weight"][:P], s["embed.weight"][:P]
    assert torch.allclose(T1.norm(), f["embed.weight"][:P].norm(), rtol=1e-5)
    assert torch.allclose(T1 / T1.norm(), T0 / T0.norm(), atol=1e-6), "full-rank shrink must not change direction"


def test_rescaled_edits_restore_the_original_norm():
    _, f = cut(f"w_e:{K}:fourier")
    b, n = cut(f"w_e:{K}:fouriernorm")
    T0, Tf, Tn = b["embed.weight"][:P], f["embed.weight"][:P], n["embed.weight"][:P]
    assert torch.allclose(Tn.norm(), T0.norm(), rtol=1e-5)
    assert torch.allclose(Tn / Tn.norm(), Tf / Tf.norm(), atol=1e-6)
    b, c = cut("w_u:4:cutnorm")
    assert torch.allclose(c["unembed.weight"].norm(), b["unembed.weight"].norm(), rtol=1e-5)
    assert rank(c["unembed.weight"]) == 4 and only_changed(b, c, "unembed.weight")


def test_svd_cut_is_the_best_rank_k_approximation():
    b, c = cut("w_u:4")
    W = b["unembed.weight"]
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    assert torch.allclose(c["unembed.weight"], (U[:, :4] * S[:4]) @ Vh[:4], atol=1e-6)
    assert only_changed(b, c, "unembed.weight")


def test_norm_controls_for_w_u_match_the_cut_norm():
    _, c = cut("w_u:4")
    b, s = cut("w_u:4:scale")
    _, r = cut("w_u:4:rand:0")
    target = c["unembed.weight"].norm()
    assert torch.allclose(s["unembed.weight"].norm(), target, rtol=1e-5)
    assert torch.allclose(r["unembed.weight"].norm(), target, rtol=1e-5)
    assert rank(r["unembed.weight"]) <= 4
    assert torch.allclose(s["unembed.weight"] / s["unembed.weight"].norm(), b["unembed.weight"] / b["unembed.weight"].norm(), atol=1e-6)


def test_edits_are_deterministic():
    for spec in (f"w_e:{K}:fourier", f"w_e:{K}:rtok:0", f"w_e:{K}:fwrong:1", "w_u:4:rand:0"):
        _, a1 = cut(spec)
        _, a2 = cut(spec)
        assert all(torch.equal(a1[k], a2[k]) for k in a1), spec


def test_clean_pairs_have_no_swap_in_training():
    G = make_group("zp", P)
    Dset = make_dataset(G, 0.3, 0)
    itr, ite = Dset["idx_train"].numpy(), Dset["idx_test"].numpy()
    x = Dset["x_test"].numpy()
    assert (x[:, 0] == ite // P).all() and (x[:, 1] == ite % P).all(), "index layout: idx = a * p + b"
    assert (Dset["y_test"].numpy() == (ite // P + ite % P) % P).all()
    in_tr = np.zeros(P * P, bool)
    in_tr[itr] = True
    clean = ~in_tr[(ite % P) * P + ite // P]  # the formula used in train.py and the analysis scripts
    train_pairs = {(i // P, i % P) for i in itr}
    for i, c in zip(ite, clean):
        assert c == ((i % P, i // P) not in train_pairs)
    assert not (set(itr) & set(ite)) and 0 < clean.sum() < len(ite)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
