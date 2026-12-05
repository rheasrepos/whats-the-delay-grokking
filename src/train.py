"""Train on a group-operation task with weight decay; save checkpoints and per-example trajectories.

Full-batch AdamW with weight decay, as in Nanda et al. 2023. Size knobs (--d_model, --d_mlp, --n_layers) drive
the model-size sweep; --p, --train_frac, --wd drive the other sweeps. See sweeps.py for the configs.

Outputs in runs/<name>/:
    config.json
    ckpt_<step>.pt            model state_dict at each checkpoint
    metrics.npz               step, train_loss, test_loss, train_acc, test_acc
    trajectories.npz          per-example loss and margin at every checkpoint:
                              loss_train (T, n_train), margin_train, loss_test, margin_test
                              -> used for Toneva-style 'first learned / forgotten' analysis
"""

import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from groups import make_group
from data import make_dataset
from model import make_model_from_config


def checkpoint_steps(total, dense_until=2000):
    """Dense early (every 50), then log-spaced, so the transition is well sampled wherever it lands."""
    early = list(range(0, min(dense_until, total) + 1, 50))
    late = np.unique(np.geomspace(dense_until, total, 150).astype(int)).tolist()
    return sorted(set(early + late + [total]))


@torch.no_grad()
def per_example(model, x, y):
    logits = model(x)
    loss = F.cross_entropy(logits, y, reduction="none")
    correct = logits.gather(1, y[:, None]).squeeze(1)
    other = logits.clone()
    other.scatter_(1, y[:, None], -1e9)
    margin = correct - other.max(1).values
    acc = (margin > 0).float().mean().item()
    return loss.cpu().numpy(), margin.cpu().numpy(), loss.mean().item(), acc


@torch.no_grad()
def fourier_overlap(T, U, p, Kf):
    """EXPLORATORY (rules 20, 23): share of the orthonormal token-space directions U (p x m) inside the constant + top-Kf
    frequency subspace of T's own spectrum. 1 = identical subspace, chance ~ m / p."""
    c = torch.arange(p, dtype=torch.float64)
    P = (torch.fft.fft(T, dim=0).abs() ** 2).sum(1)
    per = torch.stack([P[j] + P[p - j] for j in range(1, (p - 1) // 2 + 1)])
    top = (torch.argsort(per, descending=True)[:Kf] + 1).tolist()
    cols = [torch.ones(p, dtype=torch.float64) / p**0.5]
    for fr in top:
        for v in (torch.cos(2 * torch.pi * fr * c / p), torch.sin(2 * torch.pi * fr * c / p)):
            cols.append(v / v.norm())
    Fb = torch.stack(cols, 1)
    m = U.shape[1]
    return float((Fb.T @ U).pow(2).sum() / m), top, m


def perm_gen(P):
    """Smallest primitive root of the prime P."""
    for g in range(2, P):
        if len({pow(g, e, P) for e in range(1, P)}) == P - 1:
            return g


def log_order(P):
    """Rule 35: token indices (token i = element i+1 of Z_P^*) in discrete-log order: out[l] = index of g^l."""
    g = perm_gen(P)
    return torch.tensor([pow(g, l, P) - 1 for l in range(P - 1)])


def auto_rank(S, share):
    """Rule 23: smallest k whose top-k singular values hold >= share of the squared spectrum (rule 22's s* rule)."""
    c = torch.cumsum(S**2, 0) / (S**2).sum()
    return int(torch.nonzero(c >= share)[0]) + 1


def apply_cuts(model, spec, d, data=None):
    """Replace each named weight matrix by its rank-k SVD truncation (same as laser.py), in place.
    data = (x_train, y_train) is needed by the rule-23 modes 'learn' and 'grad' (training data only; never test)."""
    blk = model.blocks[0]
    ip = blk.attn.in_proj_weight
    where = {
        "w_out": (blk.mlp_out.weight, slice(None)),
        "w_u": (model.unembed.weight, slice(None)),
        "w_in": (blk.mlp_in.weight, slice(None)),
        "w_e": (model.embed.weight, slice(None)),
        "attn_q": (ip, slice(0, d)),
        "attn_k": (ip, slice(d, 2 * d)),
        "attn_v": (ip, slice(2 * d, 3 * d)),
        "attn_o": (blk.attn.out_proj.weight, slice(None)),
    }
    for item in spec.split(","):
        f = item.split(":")
        name, k = f[0], int(f[1])
        mode = f[2] if len(f) > 2 else "cut"
        par, sl = where[name]
        W = par.data[sl].cpu().double()  # MPS has no float64
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        kept = float((S[:k] ** 2).sum() / (S**2).sum())
        if mode == "cut":
            new = (U[:, :k] * S[:k]) @ Vh[:k]
        elif mode == "cutnorm":  # rule 53 (Omnigrok check): rank-k SVD cut rescaled back to the ORIGINAL Frobenius norm
            new = (U[:, :k] * S[:k]) @ Vh[:k]
            new = new * (W.norm() / new.norm())
        elif mode == "scale":  # rule 18 (a): full rank, Frobenius norm of the rank-k truncation
            new = W * kept**0.5
        elif mode == "rand":  # rule 18 (b): random k-dim input subspace, rescaled to the same norm
            g = torch.Generator().manual_seed(int(f[3]) if len(f) > 3 else 0)
            Q, _ = torch.linalg.qr(torch.randn(W.shape[1], k, generator=g, dtype=torch.float64))
            new = W @ Q @ Q.T
            new = new * (kept**0.5 * W.norm() / new.norm())
        elif mode == "fourout":  # rule 40 (v40): REMOVE the top-k frequencies of W_E's token rows (constant kept)
            p = W.shape[0] - 1
            T = W[:p]
            c = torch.arange(p, dtype=torch.float64)
            P = (torch.fft.fft(T, dim=0).abs() ** 2).sum(1)
            per = torch.stack([P[j] + P[p - j] for j in range(1, (p - 1) // 2 + 1)])
            top = (torch.argsort(per, descending=True)[:k] + 1).tolist()
            cols = []
            for fr in top:
                for v in (torch.cos(2 * torch.pi * fr * c / p), torch.sin(2 * torch.pi * fr * c / p)):
                    cols.append(v / v.norm())
            Fb = torch.stack(cols, 1)
            Tn = T - Fb @ (Fb.T @ T)
            kept = float(Tn.norm() ** 2 / T.norm() ** 2)
            new = W.clone()
            new[:p] = Tn
            print(f"fourout w_e: removed frequencies {top} (strongest at this checkpoint)")
        elif mode in (
            "fourier",
            "rtok",
            "fscale",
            "fwrong",
            "fouriernorm",
        ):  # rule 46: fwrong = K random NON-top frequencies; rule 19: W_E token rows onto constant + k frequencies (or 2k random dirs); rule 30: fscale = full rank, shrunk to the projection's norm
            assert name == "w_e", "fourier/rtok/fscale modes are for w_e only"
            p = W.shape[0] - 1
            T = W[:p]
            c = torch.arange(p, dtype=torch.float64)
            P = (torch.fft.fft(T, dim=0).abs() ** 2).sum(1)
            per = torch.stack([P[j] + P[p - j] for j in range(1, (p - 1) // 2 + 1)])
            top = (torch.argsort(per, descending=True)[:k] + 1).tolist()
            cols = [torch.ones(p, dtype=torch.float64) / p**0.5]
            for fr in top:
                for v in (torch.cos(2 * torch.pi * fr * c / p), torch.sin(2 * torch.pi * fr * c / p)):
                    cols.append(v / v.norm())
            Fb = torch.stack(cols, 1)
            Tf = Fb @ (Fb.T @ T)
            if mode == "fourier":
                Tn = Tf
                if len(f) > 3:  # rule 37 (v37): partial projection, W_E' = (1 - alpha) W_E + alpha P W_E
                    al = float(f[3])
                    Tn = (1 - al) * T + al * Tf
                    print(f"fourier partial: alpha {al}")
            elif mode == "fscale":
                Tn = T * (Tf.norm() / T.norm())
            elif mode == "fouriernorm":  # rule 53: Fourier projection rescaled back to the token rows' ORIGINAL norm
                Tn = Tf * (T.norm() / Tf.norm())
            elif (
                mode == "fwrong"
            ):  # rule 46 (v46): constant + K frequencies drawn at random from those NOT in the top K, norm-matched to the real projection
                g = torch.Generator().manual_seed(int(f[3]) if len(f) > 3 else 0)
                pool = [j for j in range(1, (p - 1) // 2 + 1) if j not in top]
                wrong = [pool[i] for i in torch.randperm(len(pool), generator=g)[:k].tolist()]
                cw = [cols[0]]
                for fr in wrong:
                    for v in (torch.cos(2 * torch.pi * fr * c / p), torch.sin(2 * torch.pi * fr * c / p)):
                        cw.append(v / v.norm())
                Bw = torch.stack(cw, 1)
                Tn = Bw @ (Bw.T @ T)
                Tn = Tn * (Tf.norm() / Tn.norm())
                print(
                    f"fwrong w_e: kept WRONG frequencies {sorted(wrong)} (draw seed {int(f[3]) if len(f) > 3 else 0}); top-K was {top}"
                )
            else:
                g = torch.Generator().manual_seed(int(f[3]) if len(f) > 3 else 0)
                R = torch.randn(p, 2 * k, generator=g, dtype=torch.float64)
                R = R - cols[0][:, None] * (cols[0] @ R)
                Q, _ = torch.linalg.qr(R)
                B = torch.cat([cols[0][:, None], Q], 1)
                Tn = B @ (B.T @ T)
                Tn = Tn * (Tf.norm() / Tn.norm())
            kept = float(Tf.norm() ** 2 / T.norm() ** 2)
            new = W.clone()
            new[:p] = Tn
            print(f"{mode} w_e: frequencies {top} (strongest at this checkpoint)")
        elif mode in (
            "logfourier",
            "logrtok",
        ):  # rule 35 (v35): multiplication Z_P^*; Fourier over the DISCRETE LOG of the token
            assert name == "w_e", "logfourier/logrtok modes are for w_e only"
            n = W.shape[0] - 1
            P = n + 1
            T = W[:n]
            perm = log_order(P)  # perm[l] = token index of g^l
            Tl = T[perm]
            Pw = (torch.fft.fft(Tl, dim=0).abs() ** 2).sum(1)
            per = torch.stack([Pw[j] + Pw[n - j] for j in range(1, (n - 1) // 2 + 1)])
            top = (torch.argsort(per, descending=True)[:k] + 1).tolist()
            c = torch.arange(n, dtype=torch.float64)
            cols = [torch.ones(n, dtype=torch.float64) / n**0.5]
            for fr in top:
                for v in (torch.cos(2 * torch.pi * fr * c / n), torch.sin(2 * torch.pi * fr * c / n)):
                    cols.append(v / v.norm())
            Bl = torch.stack(cols, 1)
            B = torch.empty_like(Bl)
            B[perm] = Bl  # back to token order
            Tf = B @ (B.T @ T)
            if mode == "logfourier":
                Tn = Tf
            else:
                g = torch.Generator().manual_seed(int(f[3]) if len(f) > 3 else 0)
                R = torch.randn(n, 2 * k, generator=g, dtype=torch.float64)
                R = R - cols[0][:, None] * (cols[0] @ R)
                Q, _ = torch.linalg.qr(R)
                Bq = torch.cat([cols[0][:, None], Q], 1)
                Tn = Bq @ (Bq.T @ T)
                Tn = Tn * (Tf.norm() / Tn.norm())
            kept = float(Tf.norm() ** 2 / T.norm() ** 2)
            new = W.clone()
            new[:n] = Tn
            print(f"{mode} w_e: log-frequencies {top} (strongest at this checkpoint; generator {int(perm_gen(P))})")
        elif mode in ("learn", "grad"):  # rule 23 (v19): basis-free token-space projections of W_E, training data only
            assert name == "w_e" and data is not None, "learn/grad modes are for w_e and need training data"
            p = W.shape[0] - 1
            T = W[:p]
            xtr, ytr = data
            dev = par.device
            share = float(f[3]) if len(f) > 3 else None
            if mode == "grad":
                model.zero_grad()
                F.cross_entropy(model(xtr), ytr).backward()
                G = par.grad[:p].detach().cpu().double()
                model.zero_grad()
                Ug, Sg, _ = torch.linalg.svd(G, full_matrices=False)
                if k == 0:
                    k = auto_rank(Sg, share)
                Uk = Ug[:, :k]
            else:
                Ut, St, _ = torch.linalg.svd(T, full_matrices=False)
                if k == 0:
                    k = auto_rank(St, share)
                Q = (
                    Ut[:, :k].float().clone().requires_grad_(True)
                )  # init = W_E's own top-k SVD directions (CPU: MPS has no QR)
                T32 = T.float().to(dev)
                rest = par.data[p:].detach().clone()
                opt = torch.optim.Adam([Q], lr=1e-2)
                for it in range(300):
                    Qo = torch.linalg.qr(Q)[0].to(dev)
                    E = torch.cat([Qo @ (Qo.T @ T32), rest], 0)
                    loss = F.cross_entropy(torch.func.functional_call(model, {"embed.weight": E}, (xtr,)), ytr)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if it % 100 == 0 or it == 299:
                        print(f"learn w_e: iter {it} training loss {float(loss):.4f}")
                Uk, _ = torch.linalg.qr(Q.detach().cpu().double())
            Tn = Uk @ (Uk.T @ T)
            new = W.clone()
            new[:p] = Tn
            kept = float(Tn.norm() ** 2 / T.norm() ** 2)
            ov, top, m = fourier_overlap(T, Uk, p, (k - 1) // 2)
            print(
                f"{mode} w_e: rank {k}{' (auto, share ' + str(share) + ')' if share else ''}; overlap of the {m} kept directions "
                f"with constant + top-{(k - 1) // 2} frequencies {top}: {ov:.3f} (chance ~{m / p:.3f})"
            )
        elif mode == "svdtok":  # rule 20 (v16): W_E token rows cut to rank k by SVD ('=' row untouched)
            assert name == "w_e", "svdtok mode is for w_e only"
            p = W.shape[0] - 1
            T = W[:p]
            Ut, St, Vt = torch.linalg.svd(T, full_matrices=False)
            Tn = (Ut[:, :k] * St[:k]) @ Vt[:k]
            kept = float((St[:k] ** 2).sum() / (St**2).sum())
            new = W.clone()
            new[:p] = Tn
            Kf = (k - 1) // 2
            c = torch.arange(p, dtype=torch.float64)  # EXPLORATORY overlap with constant + top-Kf freqs
            P = (torch.fft.fft(T, dim=0).abs() ** 2).sum(1)
            per = torch.stack([P[j] + P[p - j] for j in range(1, (p - 1) // 2 + 1)])
            top = (torch.argsort(per, descending=True)[:Kf] + 1).tolist()
            cols = [torch.ones(p, dtype=torch.float64) / p**0.5]
            for fr in top:
                for v in (torch.cos(2 * torch.pi * fr * c / p), torch.sin(2 * torch.pi * fr * c / p)):
                    cols.append(v / v.norm())
            Fb = torch.stack(cols, 1)
            m = min(k, 2 * Kf + 1)
            if (
                len(f) > 3 and f[3] == "nm"
            ):  # rule 20 addendum (v29): rescale the SVD cut to the Fourier projection's norm
                Tf = Fb @ (Fb.T @ T)
                Tn = Tn * (Tf.norm() / Tn.norm())
                new[:p] = Tn
                kept = float(Tn.norm() ** 2 / T.norm() ** 2)
            ov = float((Fb.T @ Ut[:, :m]).pow(2).sum() / m)
            print(
                f"svdtok w_e: overlap of top-{m} SVD directions with constant + top-{Kf} frequencies {top}: {ov:.3f} "
                f"(chance ~{m / p:.3f})"
            )
        else:
            raise SystemExit(f"unknown cut mode {mode!r} in {item!r}")
        par.data[sl] = new.to(par.dtype).to(par.device)
        print(
            f"{mode} {name} k={k}: rank-{k} truncation keeps {kept:.3f} of squared norm; "
            f"norm {float(W.norm()):.4f} -> {float(new.norm()):.4f}, rank {int(torch.linalg.matrix_rank(new))}"
        )


def perturb(model, spec):
    """Rule 18 (d): add Gaussian noise, std = sigma x the tensor's RMS, to every trainable tensor. spec 'sigma:seed'."""
    sigma, seed = spec.split(":")
    g = torch.Generator().manual_seed(int(seed))
    for q in model.parameters():
        if q.requires_grad:
            rms = float(q.data.pow(2).mean().sqrt())
            q.data += (float(sigma) * rms * torch.randn(q.shape, generator=g)).to(q.dtype).to(q.device)
    print(f"perturbed trainable tensors: sigma {sigma} x RMS, seed {seed}")


def nanda_setup(model, d_model, reinit=True):
    """--nanda_init: match Nanda's TransformerLens Grokking_Demo. (1) every weight ~ N(0, 0.8/sqrt(d_model)),
    TransformerLens' default initializer_range, instead of PyTorch's per-layer defaults; (2) every bias set to zero
    and frozen (Nanda freezes all b_* params); the loss is computed in float64 in main()."""
    std = 0.8 / d_model**0.5
    with torch.no_grad():
        for name, par in model.named_parameters():
            if name.endswith("bias"):
                par.zero_()
                par.requires_grad_(False)
            elif reinit:
                par.normal_(0.0, std)
    print(f"nanda_init: weights N(0, {std:.4f})" + ("" if reinit else " skipped (init_from)") + "; biases zero, frozen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="zp")
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--model", default="transformer", choices=["transformer", "mlp"])
    ap.add_argument("--train_frac", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    # model-size sweep knobs
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--d_mlp", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=1)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument(
        "--stop_after_grok",
        type=int,
        default=0,
        help="if >0, stop this many steps after test acc first reaches 0.99 (saves compute in sweeps)",
    )
    ap.add_argument("--no_trajectories", action="store_true", help="skip per-example trajectories (smaller runs/)")
    # v8: cut-then-train. Start from a saved checkpoint, optionally apply rank cuts, keep training.
    ap.add_argument("--init_from", default="", help="state_dict to start from (e.g. runs/<run>/ckpt_9000.pt)")
    ap.add_argument(
        "--start_step", type=int, default=0, help="step number of --init_from (only shifts the logged step)"
    )
    ap.add_argument(
        "--cut",
        default="",
        help="rank cuts applied once at the start, e.g. 'w_u:16,w_out:12'; rule 18 controls 'w_u:8:scale', 'w_u:8:rand:0' "
        "(matrices: w_e attn_q attn_k attn_v attn_o w_in w_out w_u)",
    )
    ap.add_argument(
        "--perturb", default="", help="rule 18: 'sigma:seed', Gaussian noise of sigma x RMS on every trainable tensor"
    )
    ap.add_argument(
        "--reinit_except",
        default="",
        help="rule 24: after --init_from and --cut, re-initialise EVERY weight "
        "except the named ones (e.g. 'w_e' = embed.weight) from a fresh init with seed+1000",
    )
    ap.add_argument(
        "--cut_every",
        type=int,
        default=0,
        help="rule 25: re-apply --cut every N training steps (after the "
        "update; optimizer state untouched). 0 = once at the start only",
    )
    ap.add_argument("--reinit_seed", type=int, default=-1, help="seed for --reinit_except (default seed+1000)")
    ap.add_argument(
        "--lr_scale",
        default="",
        help="rule 29: 'w_e:10' or 'w_u:0' etc. Multiply that matrix's learning rate by "
        "the factor (0 = frozen). Its weight decay is divided by the same factor so the per-step decay lr*wd is unchanged",
    )
    ap.add_argument(
        "--train_only",
        default="",
        help="rule 36: comma list of parameter names to train; all others frozen "
        "(e.g. 'unembed.weight,blocks.0.mlp_out.weight,blocks.0.mlp_out.bias')",
    )
    ap.add_argument(
        "--uniform_attn",
        action="store_true",
        help="rule 36: attention weights fixed to a uniform average over "
        "the causally visible positions (values and output projection still trained)",
    )
    ap.add_argument(
        "--we_from",
        default="",
        help="rule 39: after --init_from, replace W_E (embed.weight) by the one in this checkpoint",
    )
    ap.add_argument(
        "--wd_mats",
        default="",
        help="rule 50: comma list of matrices (w_u, w_out, w_e, w_in) for per-matrix weight decay, used with --wd_mode",
    )
    ap.add_argument(
        "--wd_mode",
        default="only",
        choices=["only", "except"],
        help="rule 50: 'only' = weight decay --wd on the --wd_mats weights and 0 on every other "
        "parameter; 'except' = weight decay on every parameter except the --wd_mats weights",
    )
    ap.add_argument("--eval_every", type=int, default=0, help="if >0: evaluate every N steps (no checkpoint saved)")
    ap.add_argument("--save_ckpts", default="all", choices=["all", "ends"], help="'ends': save only first and last")
    # v9 robustness check (not part of rules 1-16): match Nanda's setup. Off by default.
    ap.add_argument(
        "--nanda_init",
        action="store_true",
        help="TransformerLens-style init, biases zero and frozen, float64 loss (see nanda_setup)",
    )
    ap.add_argument(
        "--hold_we",
        default="",
        help="rule 57E: hold W_E's token-row component in a subspace fixed at its starting value after every step: "
        "'key:<k1,k2,...>' (cos/sin of those frequencies over the token index, no constant) or 'rand:<dim>:<seed>'",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(os.path.dirname(__file__), "..", "runs", args.name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=2)

    G = make_group(args.group, args.p)
    D = make_dataset(G, args.train_frac, args.seed)
    xtr, ytr, xte, yte = (D[k].to(dev) for k in ["x_train", "y_train", "x_test", "y_test"])
    np.savez(os.path.join(out, "split.npz"), idx_train=D["idx_train"].numpy(), idx_test=D["idx_test"].numpy())

    model = make_model_from_config(vars(args), G.n).to(dev)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=dev))
    if args.we_from:  # rule 39 (v39): swap the embedding in from another checkpoint of the same run
        with torch.no_grad():
            model.embed.weight.copy_(torch.load(args.we_from, map_location=dev)["embed.weight"])
        print(f"we_from: W_E replaced by the one in {args.we_from}")
    if args.nanda_init:
        nanda_setup(model, args.d_model, reinit=not args.init_from)
    if args.perturb:
        perturb(model, args.perturb)
    if args.cut:
        apply_cuts(model, args.cut, args.d_model, data=(xtr, ytr))
    if args.reinit_except:  # rule 24 (v20)
        keep = {"w_e": "embed.weight"}
        names = [keep.get(k, k) for k in args.reinit_except.split(",")]
        torch.manual_seed(args.reinit_seed if args.reinit_seed >= 0 else args.seed + 1000)
        fresh = make_model_from_config(vars(args), G.n).to(dev).state_dict()
        sd = model.state_dict()
        n_re = 0
        for k in sd:
            if k not in names:
                sd[k] = fresh[k]
                n_re += 1
        model.load_state_dict(sd)
        torch.manual_seed(args.seed)
        print(f"reinit: {n_re} tensors re-initialised; kept {names}")
    # clean test pairs: swap (b, a) not in the training set (memorization cannot answer them)
    p_ = G.n
    itr_np, ite_np = D["idx_train"].numpy(), D["idx_test"].numpy()
    in_tr = np.zeros(p_ * p_, bool)
    in_tr[itr_np] = True
    clean = torch.tensor(~in_tr[(ite_np % p_) * p_ + ite_np // p_], device=dev)
    if args.train_only:  # rule 36 (v36)
        keep = set(args.train_only.split(","))
        for nm_, q in model.named_parameters():
            q.requires_grad_(nm_ in keep)
        print(f"train_only: {sorted(keep)}")
    if args.uniform_attn:  # rule 36 (v36): patch each block's attention forward; parameter names unchanged
        for blk_ in model.blocks:
            mha = blk_.attn
            dm = mha.embed_dim

            def uni(q, k, v, attn_mask=None, need_weights=False, _m=mha, _d=dm, **kw):
                V = v @ _m.in_proj_weight[2 * _d : 3 * _d].T
                n = V.shape[1]
                Wt = torch.tril(torch.ones(n, n, device=V.device))
                Wt = Wt / Wt.sum(1, keepdim=True)
                return _m.out_proj(Wt @ V), None

            mha.forward = uni
        print("uniform_attn: attention fixed to uniform causal averaging")
    params = [q for q in model.parameters() if q.requires_grad]
    if args.lr_scale:  # rule 29 (v29): per-matrix learning-rate scale
        nm, sc = args.lr_scale.split(":")
        sc = float(sc)
        target = {"w_e": model.embed.weight, "w_u": model.unembed.weight}[nm]
        rest = [q for q in params if q is not target]
        groups = [
            {"params": rest, "lr": args.lr, "weight_decay": args.wd},
            {"params": [target], "lr": args.lr * sc, "weight_decay": (args.wd / sc if sc > 0 else 0.0)},
        ]
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))
        print(f"lr_scale: {nm} lr x{sc:g} (decay per step unchanged)")
    elif args.wd_mats:  # rule 50 (v50): per-matrix weight decay
        blk0 = model.blocks[0]
        mats = {
            "w_u": model.unembed.weight,
            "w_out": blk0.mlp_out.weight,
            "w_e": model.embed.weight,
            "w_in": blk0.mlp_in.weight,
        }
        sel = [mats[m] for m in args.wd_mats.split(",")]
        ids = {id(q) for q in sel}
        dec = [q for q in params if (id(q) in ids) == (args.wd_mode == "only")]
        nodec = [q for q in params if (id(q) in ids) != (args.wd_mode == "only")]
        opt = torch.optim.AdamW(
            [{"params": dec, "weight_decay": args.wd}, {"params": nodec, "weight_decay": 0.0}],
            lr=args.lr,
            betas=(0.9, 0.98),
        )
        print(
            f"wd_mats: decay {args.wd:g} on {'ONLY' if args.wd_mode == 'only' else 'all EXCEPT'} {args.wd_mats}; "
            f"{sum(q.numel() for q in dec)} decayed / {sum(q.numel() for q in nodec)} undecayed parameters"
        )
    else:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    ckpts = set(checkpoint_steps(args.steps)) if not args.eval_every else set(range(0, args.steps + 1, args.eval_every))
    hold = None
    if args.hold_we:  # rule 57E (Dec 4): basis Hb (p x m, orthonormal over the token index); W_E[:p]'s part in it is held
        kind = args.hold_we.split(":")
        c_ = np.arange(G.n)
        if kind[0] == "key":
            cols = []
            for k_ in (int(v) for v in kind[1].split(",")):
                for v_ in (np.cos(2 * np.pi * k_ * c_ / G.n), np.sin(2 * np.pi * k_ * c_ / G.n)):
                    cols.append(v_ / np.linalg.norm(v_))
            Hb = np.stack(cols, 1)
        elif kind[0] == "rand":
            Hb, _ = np.linalg.qr(np.random.default_rng(int(kind[2])).standard_normal((G.n, int(kind[1]))))
        else:
            raise ValueError(args.hold_we)
        Hb = torch.tensor(Hb, dtype=model.embed.weight.dtype, device=dev)
        hold = (Hb, model.embed.weight.data[: G.n].clone())
        print(f"hold_we: {args.hold_we} ({Hb.shape[1]} directions of W_E's token rows held at their starting values)")

    ytr_cpu = ytr.cpu()
    rows, Ltr, Mtr, Lte, Mte, steps_logged = [], [], [], [], [], []
    t0 = time.time()
    grok_step = None
    last = args.steps
    for step in range(args.steps + 1):
        if step in ckpts or step == last:
            model.eval()
            ltr, mtr, tr_loss, tr_acc = per_example(model, xtr, ytr)
            lte, mte, te_loss, te_acc = per_example(model, xte, yte)
            te_clean = float((mte[clean.cpu().numpy()] > 0).mean())
            rows.append([step + args.start_step, tr_loss, te_loss, tr_acc, te_acc, te_clean])
            if not args.no_trajectories:
                Ltr.append(ltr)
                Mtr.append(mtr)
                Lte.append(lte)
                Mte.append(mte)
            steps_logged.append(step)
            if args.save_ckpts == "all" or step in (0, last):
                torch.save(model.state_dict(), os.path.join(out, f"ckpt_{step + args.start_step}.pt"))
            print(
                f"step {step + args.start_step:6d}  train {tr_loss:.4f}/{tr_acc:.3f}  test {te_loss:.4f}/{te_acc:.3f}"
                f"  clean {te_clean:.3f}  ({time.time()-t0:.0f}s)"
            )
            model.train()
            if args.stop_after_grok and grok_step is None and te_acc >= 0.99:
                grok_step = step
                last = min(args.steps, step + args.stop_after_grok)
                ckpts |= set(range(step, last + 1, max(1, args.stop_after_grok // 10)))
        if step == last:
            break
        # full-batch training (dataset is small), as in Nanda et al.
        if args.nanda_init:  # float64 loss as in Nanda (MPS has no float64, so on CPU; grads flow back)
            loss = F.cross_entropy(model(xtr).cpu().double(), ytr_cpu)
        else:
            loss = F.cross_entropy(model(xtr), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if hold is not None:  # rule 57E: undo the step's change inside the held subspace
            with torch.no_grad():
                Hb, W0 = hold
                Wt = model.embed.weight.data[: G.n]
                Wt -= Hb @ (Hb.T @ (Wt - W0))
        if args.cut_every and args.cut and (step + 1) % args.cut_every == 0:  # rule 25 (v21): repeated cuts
            with torch.no_grad():
                apply_cuts(model, args.cut, args.d_model, data=(xtr, ytr))

    if args.save_ckpts == "ends" and not os.path.exists(os.path.join(out, f"ckpt_{last + args.start_step}.pt")):
        torch.save(model.state_dict(), os.path.join(out, f"ckpt_{last + args.start_step}.pt"))
    np.savez(
        os.path.join(out, "metrics.npz"),
        **dict(zip(["step", "train_loss", "test_loss", "train_acc", "test_acc", "test_acc_clean"], np.array(rows).T)),
    )
    json.dump(
        dict(vars(args), last_step=last, grok_step=grok_step, wall_s=time.time() - t0, device=dev),
        open(os.path.join(out, "config.json"), "w"),
        indent=2,
    )
    if not args.no_trajectories:
        np.savez(
            os.path.join(out, "trajectories.npz"),
            step=np.array(steps_logged),
            loss_train=np.array(Ltr),
            margin_train=np.array(Mtr),
            loss_test=np.array(Lte),
            margin_test=np.array(Mte),
        )


if __name__ == "__main__":
    main()
