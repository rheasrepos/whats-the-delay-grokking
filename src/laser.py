"""LASER cuts on grokking checkpoints (the SDL experiment).

    python src/laser.py runs/<name> [--ks 1,2,4,...] [--K 5]

For every checkpoint and every rank k, replace ONE matrix with its rank-k truncation (no retraining)
and evaluate train/test accuracy and loss. Cuts:
    w_out   MLP output matrix alone (standard LASER target in this model)
    w_u     unembedding alone (touches attention + skip too, since W_U reads the whole residual stream)
    w_l     the product W_L = W_U W_out, replacing only the MLP-to-logits path:
            logits_cut = logits_full - (W_L - W_L^(k)) @ neurons        (identity: exact)
            W_L is centered across output tokens before the SVD; the removed constant-per-column part
            adds the same value to every logit for a given input, so the softmax is unchanged.
    w_in    MLP input matrix (LASER's best target in the paper, Table 3)
    w_e     token embedding (TA suggestion: memorization may live upstream of W_L)
Controls (at every checkpoint, product path only): random rank-k subspace with matched norm, bottom-k.

Also records, per checkpoint:
    Q2  best rank k per cut (argmax test acc over k) vs the predicted k* = 2K
    Q3  for the rank-k* product cut at t vs. training from t to the final checkpoint, on the split W_L = C + M:
        fraction of the circuit C kept and fraction of the remainder M removed
    overlap(k=2K)  = (1/2K) ||F_K^T U_2K||_F^2   with F_K from the FINAL checkpoint's key frequencies
    s_2K(C) and ||M||_2  for the split W_L = C + M, C = F_K F_K^T W_L  (timing prediction)

Outputs runs/<name>/laser.npz and figures/<name>_laser.png (+ _curves.png).

Later versions (Dec 3 note; the text above is the v5 design, kept as written):
  v6  rank chosen on the VALIDATION half of the clean test pairs, accuracy reported on the other half (q1v/*, rules 1-2);
      prediction agreement of the rank-k* W_L cut with the F_K restriction (agree/*); overlap at every k.
  v7  K uncapped; attention cuts W_Q/W_K/W_V/W_O (rule 10); fine grid k = 4..24 for w_out/w_u/w_l (fine/*, rule 11);
      LASER's greedy composition (greedy/*, rule 12).
  K, key_freqs and kstar stored here use the W_L OUTPUT-AXIS definition, superseded by the neuron-level K of
  correction 14 (src/key_check.py, src/recompute_k.py). Q2 here is argmax on test labels (legacy); the reported
  best rank is the validation-chosen one in src/recompute_k.py.
"""

import argparse, glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from model import make_model_from_config
from defect import fourier_basis, key_frequencies
from measures import restricted_excluded, key_modes

CUTS = ["w_out", "w_u", "w_l", "w_in", "w_e"]  # plotted cuts (v5 set)
ATTN = ["attn_q", "attn_k", "attn_v", "attn_o"]  # v7: attention matrices
ALL_CUTS = CUTS + ATTN
GREEDY_MATS = ["w_e", "attn_q", "attn_k", "attn_v", "attn_o", "w_in", "w_out", "w_u"]  # real weight matrices only
GREEDY_FRACS = [0.5, 0.8, 0.9, 0.95]


def svd3(W):
    return np.linalg.svd(W, full_matrices=False)


def tk(usv, k):
    """rank-k truncation from a precomputed SVD"""
    U, S, Vt = usv
    return (U[:, :k] * S[:k]) @ Vt[:k]


def bk(usv, k):
    U, S, Vt = usv
    return (U[:, -k:] * S[-k:]) @ Vt[-k:]


def mat_access(model, d):
    """name -> (parameter, row slice): where each cuttable weight matrix lives"""
    ip = model.blocks[0].attn.in_proj_weight
    return {
        "w_out": (model.blocks[0].mlp_out.weight, slice(None)),
        "w_u": (model.unembed.weight, slice(None)),
        "w_in": (model.blocks[0].mlp_in.weight, slice(None)),
        "w_e": (model.embed.weight, slice(None)),
        "attn_q": (ip, slice(0, d)),
        "attn_k": (ip, slice(d, 2 * d)),
        "attn_v": (ip, slice(2 * d, 3 * d)),
        "attn_o": (model.blocks[0].attn.out_proj.weight, slice(None)),
    }


@torch.no_grad()
def set_mat(acc, name, W):
    par, sl = acc[name]
    par.data[sl] = torch.as_tensor(W, dtype=par.dtype)


def sorted_ckpts(run_dir):
    ck = glob.glob(os.path.join(run_dir, "ckpt_*.pt"))
    return sorted(ck, key=lambda f: int(re.findall(r"ckpt_(\d+)", f)[0]))


def trunc(W, k):
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k]


def bottom_trunc(W, k):
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return U[:, -k:] @ np.diag(S[-k:]) @ Vt[-k:]


def random_rank_k(shape, norm, k, rng):
    A = rng.standard_normal((shape[0], k))
    B = rng.standard_normal((k, shape[1]))
    W = A @ B
    return W * (norm / max(np.linalg.norm(W), 1e-12))


def fourier_F(p, key):
    """(p, 2K) orthonormal: cos(w_k c), sin(w_k c) per key frequency."""
    c = np.arange(p)
    cols = []
    for k in key:
        w = 2 * np.pi * k / p
        for f in (np.cos(w * c), np.sin(w * c)):
            cols.append(f / np.linalg.norm(f))
    return np.stack(cols, 1)


@torch.no_grad()
def forward_parts(model, x):
    logits, hid = model(x, return_hidden=True)
    return logits.numpy(), hid["neurons"].numpy()


def acc_loss(logits, y):
    t = torch.tensor(logits)
    return float((t.argmax(1).numpy() == y).mean()), float(F.cross_entropy(t, torch.tensor(y)).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ks", default="1,2,4,6,8,10,12,14,16,20,24,32,48,64,96")
    ap.add_argument(
        "--K",
        type=int,
        default=0,
        help="number of key frequencies; 0 = choose per run from the final W_L's Fourier power (default)",
    )
    ap.add_argument(
        "--tol",
        type=float,
        default=0.01,
        help="with --K 0: allowed drop in final test accuracy when keeping only the top-K frequencies",
    )
    a = ap.parse_args()
    ks = [int(k) for k in a.ks.split(",")]
    cfg = json.load(open(os.path.join(a.run_dir, "config.json")))
    p = cfg["p"]
    split = np.load(os.path.join(a.run_dir, "split.npz"))
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x_all = torch.tensor(np.stack([aa.ravel(), bb.ravel(), np.full(p * p, p)], 1), dtype=torch.long)
    y_all = ((aa + bb) % p).ravel()
    itr, ite = split["idx_train"], split["idx_test"]
    # Addition is commutative: if (a,b) is a training pair, its swap (b,a) in the test set can be answered by
    # memorization alone. "te_clean" = test pairs whose swap is not in the training set (a == b pairs are their own
    # swap and count as clean).
    in_train = np.zeros(p * p, bool)
    in_train[itr] = True
    swap = (bb * p + aa).ravel()
    ite_clean = np.array([i for i in ite if not in_train[swap[i]]])
    print(f"test pairs: {len(ite)}, clean (swap not in train): {len(ite_clean)}")
    # v6: LASER's rank selection uses a held-out validation set. Split the clean test pairs in half BY UNORDERED PAIR
    # (so (a,b) and (b,a) land on the same side): "va" picks the rank, "rp" reports accuracy. Fixed seed.
    a_c, b_c = ite_clean // p, ite_clean % p
    pair_id = np.minimum(a_c, b_c) * p + np.maximum(a_c, b_c)
    uniq = np.unique(pair_id)
    to_val = np.zeros(p * p, bool)
    to_val[np.random.default_rng(12345).permutation(uniq)[: len(uniq) // 2]] = True
    ite_va, ite_rp = ite_clean[to_val[pair_id]], ite_clean[~to_val[pair_id]]
    print(f"clean test split: {len(ite_va)} validation (rank selection) / {len(ite_rp)} report")

    ck = sorted_ckpts(a.run_dir)
    model = make_model_from_config(cfg, p)
    # Reference checkpoint for choosing key frequencies: the lowest-train-loss checkpoint in the last quarter of
    # training, not blindly the last one (Adam "slingshot" spikes can leave the final checkpoint mid-excursion).
    ref = ck[-1]
    mpath = os.path.join(a.run_dir, "metrics.npz")
    if os.path.exists(mpath):
        mt = np.load(mpath)
        last = mt["step"] >= 0.75 * mt["step"][-1]
        best_step = int(mt["step"][last][np.argmin(mt["train_loss"][last])])
        cand = [f for f in ck if int(re.findall(r"ckpt_(\d+)", f)[0]) == best_step]
        ref = cand[0] if cand else ref
    print(f"reference checkpoint for key frequencies: {os.path.basename(ref)}")
    ref_step = int(re.findall(r"ckpt_(\d+)", ref)[0])
    model.load_state_dict(torch.load(ref, map_location="cpu"))
    basis = fourier_basis(p)
    # Key frequencies are read off the FINAL checkpoint's neuron-logit map W_L (output-token axis), the object
    # the cuts act on. (v1 read them off the embedding, which picked the wrong set in some seeds.)
    W_L_final = model.unembed.weight.detach().numpy() @ model.blocks[0].mlp_out.weight.detach().numpy()
    Wc_final = W_L_final - W_L_final.mean(0, keepdims=True)
    power = np.array([np.sum((fourier_F(p, [k]).T @ Wc_final) ** 2) for k in range(1, p // 2 + 1)])
    order = np.argsort(power)[::-1]
    if a.K > 0:
        K = a.K
    else:
        # Functional definition (as in Nanda et al.): the smallest K such that keeping only the top-K frequencies
        # of the final W_L (Fourier projection, no SVD) preserves the final model's test accuracy.
        lg, nr = forward_parts(model, x_all)
        full_acc = acc_loss(lg[ite], y_all[ite])[0]
        K = p // 2
        k_curve = []
        for Kc in range(1, p // 2 + 1):  # v7: no cap (was 10)
            Fc = fourier_F(p, (order[:Kc] + 1).tolist())
            Wk = Fc @ (Fc.T @ Wc_final) + W_L_final.mean(0, keepdims=True)
            acc_k = acc_loss((lg - nr @ (W_L_final - Wk).T)[ite], y_all[ite])[0]
            k_curve.append(acc_k)
            if acc_k >= full_acc - a.tol:
                K = Kc
                break
        print(f"K chosen functionally: top-{K} frequencies keep test acc {acc_k:.3f} (full model {full_acc:.3f})")
    else_curve = np.array(k_curve) if a.K <= 0 else np.array([])
    key = (order[:K] + 1).tolist()
    kstar = 2 * K
    if kstar not in ks:
        ks = sorted(set(ks) | {kstar})
    FK = fourier_F(p, key)  # (p, 2K)
    print(f"W_L Fourier power captured by these {K} freqs: {power[order[:K]].sum() / power.sum():.3f}")
    print(f"{os.path.basename(a.run_dir)}: key freqs (final ckpt) = {key}, predicted k* = {kstar}")

    rng = np.random.default_rng(0)
    y_t = torch.tensor(y_all)
    SPLITS = {"te": ite, "tc": ite_clean, "tr": itr, "va": ite_va, "rp": ite_rp}

    def split_stats(lg):
        """(accuracy, mean loss) on every split from ONE pass over the logits (same values as acc_loss per split)"""
        t = torch.from_numpy(np.ascontiguousarray(lg))
        ok = (t.argmax(1) == y_t).numpy()
        lv = F.cross_entropy(t, y_t, reduction="none").numpy()
        return {sp: (float(ok[i].mean()), float(lv[i].mean())) for sp, i in SPLITS.items()}

    d_model = cfg.get("d_model", 128)
    acc_map = mat_access(model, d_model)
    ck_steps = np.array([int(re.findall(r"ckpt_(\d+)", f)[0]) for f in ck])
    t_gen = float(mt["step"][np.argmax(mt["test_acc"] >= 0.95)]) if (mt["test_acc"] >= 0.95).any() else np.nan
    greedy_at = (
        {int(ck_steps[np.argmin(abs(ck_steps - fr * t_gen))]): str(fr) for fr in GREEDY_FRACS}
        if np.isfinite(t_gen)
        else {}
    )
    greedy_at[ref_step] = "ref"
    idx_vr = np.concatenate([ite_va, ite_rp])
    x_vr = x_all[idx_vr]
    y_vr = y_all[idx_vr]
    nva = len(ite_va)
    greedy = {}
    # v7 fine rank grid (every k from 4 to 24) for the three output-side cuts only; other cuts keep the coarse grid
    FINE_CUTS = ["w_out", "w_u", "w_l"]
    ks_extra = sorted(set(range(4, 25)) - set(ks))
    rows_fine = []
    steps, rows, over, s_c, m_2 = [], [], [], [], []
    C_norm, M_norm, PC_norm, PM_norm = [], [], [], []
    over_k, fk_rows, agree = [], [], {"wl_fk": [], "wl_base": [], "fk_base": []}
    # uncut accuracy/loss per split; restricted/excluded loss (Nanda) with this run's key set
    base_rows, rex = (
        {},
        {},
    )
    for f in ck:
        step = int(re.findall(r"ckpt_(\d+)", f)[0])
        model.load_state_dict(torch.load(f, map_location="cpu"))
        model.eval()
        W_out = model.blocks[0].mlp_out.weight.detach().numpy().copy()
        W_in = model.blocks[0].mlp_in.weight.detach().numpy().copy()
        W_U = model.unembed.weight.detach().numpy().copy()
        W_E = model.embed.weight.detach().numpy().copy()
        orig = {n: acc_map[n][0].detach().numpy()[acc_map[n][1]].copy() for n in GREEDY_MATS}
        usv = {n: svd3(orig[n]) for n in GREEDY_MATS}
        W_L = W_U @ W_out
        mean = W_L.mean(0, keepdims=True)
        Wc = W_L - mean
        logits_all, neurons_all = forward_parts(model, x_all)

        # spectrum / overlap bookkeeping
        C = FK @ (FK.T @ Wc)
        M = Wc - C
        sC = np.linalg.svd(C, compute_uv=False)
        s_c.append(float(sC[kstar - 1]))
        m_2.append(float(np.linalg.norm(M, 2)))
        usv_l = svd3(Wc)
        Uk = usv_l[0][:, :kstar]
        over.append(float(np.sum((FK.T @ Uk) ** 2) / kstar))
        # v6: share of the Fourier circuit subspace F_K captured by the top-k singular directions, for every k
        U_all = usv_l[0]
        cap = np.cumsum(np.sum((FK.T @ U_all) ** 2, axis=0)) / kstar
        over_k.append([float(cap[min(k, len(cap)) - 1]) for k in ks])
        # v6: Nanda-style restriction of W_L (keep only F_K) vs the rank-k* SVD cut: same answers on the same inputs?
        lg_fk = logits_all - neurons_all @ (W_L - (C + mean)).T
        lg_wl = logits_all - neurons_all @ (W_L - (tk(usv_l, kstar) + mean)).T
        pf, pw, pb = (z[ite_clean].argmax(1) for z in (lg_fk, lg_wl, logits_all))
        agree["wl_fk"].append(float((pw == pf).mean()))
        agree["wl_base"].append(float((pw == pb).mean()))
        agree["fk_base"].append(float((pf == pb).mean()))
        fk_rows.append(
            {
                sp: acc_loss(lg_fk[idx], y_all[idx])
                for sp, idx in [("te", ite), ("tc", ite_clean), ("va", ite_va), ("rp", ite_rp), ("tr", itr)]
            }
        )
        # Q3: what the rank-k* cut keeps of the circuit C and of the remainder M (Pi_SVD = U_k U_k^T)
        C_norm.append(float(np.linalg.norm(C)))
        M_norm.append(float(np.linalg.norm(M)))
        PC_norm.append(float(np.linalg.norm(Uk @ (Uk.T @ C))))
        PM_norm.append(float(np.linalg.norm(Uk @ (Uk.T @ M))))

        res = {}
        for k in ks:
            # product cut (+ controls), via the exact identity on the logits
            for name, Wk in [
                ("w_l", tk(usv_l, k) + mean),
                ("rand", random_rank_k(Wc.shape, float(np.sqrt(np.sum(usv_l[1][:k] ** 2))), k, rng) + mean),
                ("bottom", bk(usv_l, k) + mean),
            ]:
                delta = W_L - Wk  # (p, d_mlp)
                lc = logits_all - neurons_all @ delta.T
                for sp, v in split_stats(lc).items():
                    res[(name, k, sp)] = v
            # single-matrix cuts: swap the weight, re-run the model
            for name in GREEDY_MATS:
                set_mat(acc_map, name, tk(usv[name], k))
                lc, _ = forward_parts(model, x_all)
                for sp, v in split_stats(lc).items():
                    res[(name, k, sp)] = v
                set_mat(acc_map, name, orig[name])  # restore
        resf = {}
        for k in ks_extra:
            resf[("w_l", k)] = split_stats(logits_all - neurons_all @ (W_L - (tk(usv_l, k) + mean)).T)
            for name in ("w_out", "w_u"):
                set_mat(acc_map, name, tk(usv[name], k))
                resf[(name, k)] = split_stats(forward_parts(model, x_all)[0])
                set_mat(acc_map, name, orig[name])
        rows_fine.append(resf)
        for sp, idx in [("te", ite), ("tc", ite_clean), ("tr", itr), ("va", ite_va), ("rp", ite_rp)]:
            base_rows.setdefault(sp, []).append(acc_loss(logits_all[idx], y_all[idx]))
        rx = restricted_excluded(logits_all.reshape(p, p, p), key_modes(p, key), itr, ite, y_all)
        for kk, v in rx.items():
            rex.setdefault(kk, []).append(v)
        steps.append(step)
        rows.append(res)
        if step in greedy_at:
            # v7: LASER's greedy composition. Select on validation, report on the other half.
            def va_rp():
                lg = forward_parts(model, x_vr)[0]
                pr = lg.argmax(1) == y_vr
                return float(pr[:nva].mean()), float(pr[nva:].mean())

            cur_va, cur_rp = va_rp()
            path = [("none", 0, cur_va, cur_rp)]
            left = list(GREEDY_MATS)
            while left:
                best = None
                for n in left:
                    for k in ks:
                        if k >= min(orig[n].shape):
                            continue
                        set_mat(acc_map, n, tk(usv[n], k))
                        v, r_ = va_rp()
                        if best is None or v > best[2] + 1e-12:
                            best = (n, k, v, r_)
                    set_mat(acc_map, n, orig[n])
                if best is None or best[2] <= cur_va + 1e-12:
                    break
                set_mat(acc_map, best[0], tk(usv[best[0]], best[1]))
                left.remove(best[0])
                cur_va = best[2]
                path.append(best)
            for n in GREEDY_MATS:
                set_mat(acc_map, n, orig[n])
            greedy[greedy_at[step]] = (step, path)
            print(
                f"  greedy @ {greedy_at[step]} (step {step}): "
                + " -> ".join(f"{n}:{k} va {v:.3f} rp {r_:.3f}" for n, k, v, r_ in path)
            )
        base_te = acc_loss(logits_all[ite], y_all[ite])
        best = max(ALL_CUTS, key=lambda n: res[(n, kstar, "te")][0])
        print(
            f"step {step:6d}  base te {base_te[0]:.3f}  @k={kstar}: "
            + " ".join(f"{n} {res[(n, kstar, 'te')][0]:.3f}" for n in CUTS + ["rand", "bottom"])
            + f"  overlap {over[-1]:.3f}  s{kstar}(C) {s_c[-1]:.2f} ‖M‖ {m_2[-1]:.2f}"
        )

    out = dict(
        step=np.array(steps),
        ks=np.array(ks),
        key_freqs=np.array(key),
        kstar=kstar,
        overlap=np.array(over),
        s_kstar_C=np.array(s_c),
        M_2=np.array(m_2),
    )
    # Q3: cut at t vs. training from t to the final checkpoint t', scored on the same components
    Cn, Mn, PCn, PMn = map(np.array, (C_norm, M_norm, PC_norm, PM_norm))
    out["q3/cut_circuit_kept"] = PCn / np.maximum(Cn, 1e-12)
    out["q3/cut_remainder_removed"] = 1 - PMn / np.maximum(Mn, 1e-12)
    iref = steps.index(ref_step)  # "end of training" = the clean reference checkpoint
    out["q3/train_circuit_kept"] = Cn[iref] / np.maximum(Cn, 1e-12)
    out["q3/train_remainder_removed"] = 1 - Mn[iref] / np.maximum(Mn, 1e-12)
    out["ref_step"] = ref_step
    for sp, v in base_rows.items():
        out[f"base_acc/{sp}"] = np.array([a_ for a_, _ in v])
        out[f"base_loss/{sp}"] = np.array([l_ for _, l_ in v])
    for kk, v in rex.items():
        out[f"nanda/{kk}"] = np.array(v)
    out["q3/C_norm"], out["q3/M_norm"] = Cn, Mn
    for name in ALL_CUTS + ["rand", "bottom"]:
        for sp in ["te", "tc", "tr", "va", "rp"]:
            out[f"acc/{name}/{sp}"] = np.array([[r[(name, k, sp)][0] for k in ks] for r in rows])
            out[f"loss/{name}/{sp}"] = np.array([[r[(name, k, sp)][1] for k in ks] for r in rows])
    # Q2: best rank per checkpoint, per cut (argmax test acc over k; ties -> smallest k)
    for name in ALL_CUTS:
        A = out[f"acc/{name}/te"]
        out[f"q2/best_k/{name}"] = np.array(ks)[np.argmax(A >= A.max(1, keepdims=True) - 1e-9, axis=1)]
        out[f"q2/best_acc/{name}"] = A.max(1)
    # v6 -------------------------------------------------------------------------------------------------------
    # Q1 with LASER's own procedure: per checkpoint and cut, pick the rank on the validation half (candidates: every
    # k AND "no cut"; ties -> no cut, then smallest k), report accuracy on the other half. sel_k = 0 means "no cut".
    for name in ALL_CUTS + ["rand", "bottom"]:
        Av = np.concatenate([out["base_acc/va"][:, None], out[f"acc/{name}/va"]], 1)
        Ar = np.concatenate([out["base_acc/rp"][:, None], out[f"acc/{name}/rp"]], 1)
        j = np.argmax(Av >= Av.max(1, keepdims=True) - 1e-9, axis=1)
        out[f"q1v/sel_k/{name}"] = np.concatenate([[0], ks])[j]
        out[f"q1v/sel_acc/{name}"] = Ar[np.arange(len(j)), j]
    out["overlap_k"] = np.array(over_k)  # (checkpoints, ranks)
    for kk, v in agree.items():
        out[f"agree/{kk}"] = np.array(v)  # on clean test pairs, rank-k* W_L cut vs F_K restriction
    for sp in ["te", "tc", "va", "rp", "tr"]:
        out[f"acc/fk/{sp}"] = np.array([r[sp][0] for r in fk_rows])
        out[f"loss/fk/{sp}"] = np.array([r[sp][1] for r in fk_rows])
    ks_fine = sorted(set(ks) | set(ks_extra))
    out["fine/ks"] = np.array(ks_fine)
    for name in FINE_CUTS:
        for sp in ["te", "tc", "tr", "va", "rp"]:
            for j, nm in enumerate(["acc", "loss"]):
                out[f"fine/{nm}/{name}/{sp}"] = np.array(
                    [
                        [(r[(name, k, sp)] if k in ks else rf[(name, k)][sp])[j] for k in ks_fine]
                        for r, rf in zip(rows, rows_fine)
                    ]
                )
        Av = np.concatenate([out["base_acc/va"][:, None], out[f"fine/acc/{name}/va"]], 1)
        Ar = np.concatenate([out["base_acc/rp"][:, None], out[f"fine/acc/{name}/rp"]], 1)
        j = np.argmax(Av >= Av.max(1, keepdims=True) - 1e-9, axis=1)
        out[f"fine/sel_k/{name}"] = np.concatenate([[0], ks_fine])[j]
        out[f"fine/sel_acc/{name}"] = Ar[np.arange(len(j)), j]
    out["K_curve"] = else_curve  # test acc keeping the top-1..K frequencies (ref ckpt)
    for tag, (gstep, path) in greedy.items():  # greedy composed cuts
        out[f"greedy/{tag}/step"] = gstep
        out[f"greedy/{tag}/mats"] = np.array([n for n, _, _, _ in path])
        out[f"greedy/{tag}/ks"] = np.array([k for _, k, _, _ in path])
        out[f"greedy/{tag}/va"] = np.array([v for _, _, v, _ in path])
        out[f"greedy/{tag}/rp"] = np.array([r_ for _, _, _, r_ in path])
    out["version"] = 7
    np.savez(os.path.join(a.run_dir, "laser.npz"), **out)
    plot(a.run_dir, out, kstar)


def plot(run_dir, m, kstar):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import palette as PALM  # Dec 13 raddotcom colors

    name = os.path.basename(run_dir)
    figd = os.path.join(os.path.dirname(__file__), "..", "figures")
    os.makedirs(figd, exist_ok=True)
    steps = np.where(m["step"] == 0, 1, m["step"])
    ks = m["ks"]
    fig, axes = plt.subplots(1, len(CUTS), figsize=(4.5 * len(CUTS), 3.8), sharey=True)
    for ax, cut in zip(axes, CUTS):
        im = ax.pcolormesh(steps, ks, m[f"acc/{cut}/te"].T, vmin=0, vmax=1, cmap=PALM.SEQ, shading="nearest")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(kstar, c="#e74c3c", ls="--", lw=1)
        ax.set_title(f"test acc after {cut} cut")
        ax.set_xlabel("checkpoint step")
    axes[0].set_ylabel("kept rank k")
    fig.colorbar(im, ax=axes, shrink=0.85)
    fig.suptitle(f"{name}: LASER cut grids (red line = predicted k*={kstar})")
    fig.savefig(os.path.join(figd, f"{name}_laser.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    ik = int(np.where(ks == kstar)[0][0])
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes = axes.ravel()
    ax = axes[0]
    for cut in CUTS + ["rand", "bottom"]:
        ax.plot(steps, m[f"acc/{cut}/te"][:, ik], label=cut)
    ax.set_title(f"test acc after rank-{kstar} cut")
    ax.legend(fontsize=8)
    ax = axes[1]
    for cut in CUTS:
        ax.plot(steps, m[f"q2/best_k/{cut}"], label=cut, alpha=0.8)
    ax.axhline(kstar, c="k", ls="--", lw=1, label=f"predicted k*={kstar}")
    ax.set_yscale("log")
    ax.set_title("Q2: best rank per checkpoint")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(steps, m["overlap"], c="#45b7d1")
    ax.set_ylim(0, 1)
    ax.set_title(f"Q2: overlap(top-{kstar} SVD, Fourier F_K)")
    ax = axes[3]
    ax.plot(steps, m["q3/cut_circuit_kept"], c="#4caf3f", label="cut: circuit kept")
    ax.plot(steps, m["q3/cut_remainder_removed"], c="#4caf3f", ls="--", label="cut: remainder removed")
    ax.plot(steps, m["q3/train_circuit_kept"], c="#333333", label="training→end: circuit kept")
    ax.plot(steps, m["q3/train_remainder_removed"], c="#333333", ls="--", label="training→end: remainder removed")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_title("Q3: what the cut vs training removes")
    ax.legend(fontsize=7)
    ax = axes[4]
    ax.plot(steps, m["s_kstar_C"], label=f"s_{kstar}(C)")
    ax.plot(steps, m["M_2"], label="‖M‖₂")
    ax.set_yscale("log")
    ax.set_title("timing: circuit vs remainder")
    ax.legend()
    ax = axes[5]
    ax.plot(steps, m["loss/w_l/te"][:, ik], c="#4caf3f", label=f"test loss after rank-{kstar} W_L cut")
    ax.plot(steps, m["nanda/restricted_test"], c="#9b59b6", label="restricted loss (hindsight)")
    ax.plot(steps, m["nanda/excluded_train"], c="#45b7d1", label="excluded loss")
    ax.plot(steps, m["base_loss/te"], c="#e74c3c", label="test loss")
    ax.plot(steps, m["base_loss/tr"], c="#999999", label="train loss")
    ax.set_yscale("log")
    ax.set_title("progress measure")
    ax.legend(fontsize=7)
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(alpha=0.3)
        ax.set_xlabel("checkpoint step")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(os.path.join(figd, f"{name}_laser_curves.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
