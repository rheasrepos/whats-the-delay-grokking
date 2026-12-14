"""Rule 57 A, B, D (Dec 4; DESCRIPTIVE; definitions fixed in notes/pipeline.md, Dec 4). Saved checkpoints only; the only
optimisation is of Bezier middle points (rule 51's procedure). torch, run on the Mac.

    python src/landscape57.py A     # Fourier labels along the rule-51 curves      -> notes/landscape57A.md, figures/landscape57A.png
    python src/landscape57.py B     # idealized trained models                      -> notes/landscape57B.md
    python src/landscape57.py D     # 2-D loss surface, tf_s3, edit at 0.5         -> notes/landscape57D.md, figures/landscape57D.png

A  re-fits every rule-51 curve with bezier51.py's code and seeds (helpers copied unchanged into src/r57_common.py) and
   checks the curve and straight-line barriers against notes/bezier51.md. At t = 0, 0.05, ..., 1 on the curve and on the
   straight line: train loss, clean accuracy, four/w_e, neuron-level K (definition B), and the overlap of the top-K0 / top-K1
   neuron frequencies at t with the definition-B key sets at t = 0 (K0 keys) and t = 1 (K1 keys).
B  for each fresh base's last checkpoint and each ct32 we_four continuation's last checkpoint: keys = definition B there;
   idealized = W_E token rows and W_U rows projected onto constant + cos/sin of the keys (token / answer index); all other
   weights unchanged. Clean accuracy and train loss (trained, idealized); share of W_E and W_U energy in that subspace;
   neuron key-mode share (measured); straight-line and Bezier (rule-51 settings) barrier and min clean accuracy between
   trained and idealized.
D  plane through the base checkpoint the 0.5 edit started from: d1 = base last - origin, d2 = edited start - origin
   (Gram-Schmidt over all parameters). 41 x 41 grid covering every projected point plus a 25% margin: train loss and
   clean test error. Projected points:
   base checkpoints from the origin on, the edited start, the we_four and restart continuations' last checkpoints, with
   each point's off-plane distance / its distance from the origin.
"""
import json, os, re, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from figstyle import header
from matplotlib.lines import Line2D
from r57_common import (BASES, STARTS, CONDS, TS, ckpts, data, sd, first, bezier, curve_params, barrier, ranking,
                        def_b_K, keys_b, token_basis, share_in, four_we, neuron_key_share, evaluate)


def lines():
    """The rule-51 lines, in bezier51.py's order, with its seeds and its choice of base end."""
    for bi, b in enumerate(BASES):
        if not os.path.exists(f"runs/{b}/config.json"):
            continue
        cfg = json.load(open(f"runs/{b}/config.json"))
        p = cfg["p"]
        MB = np.load(f"runs/{b}/metrics.npz")
        bck = ckpts(f"runs/{b}")
        gb = first(MB, "test_acc", 0.99)
        for fi, f in enumerate(STARTS):
            for c in CONDS:
                d = f"runs/ct32_{b}_f{f}_{c}"
                if not os.path.exists(f"{d}/metrics.npz") or gb is None:
                    continue
                M = np.load(f"{d}/metrics.npz")
                t0 = json.load(open(f"{d}/config.json"))["start_step"]
                ck = ckpts(d)
                last = max(ck)
                ga = first(M, "test_acc", 0.99, t0)
                off = last - (ga if ga is not None else last)
                sb = min(bck, key=lambda q: abs(q - (gb + off)))
                yield dict(b=b, f=f, c=c, cfg=cfg, p=p, d=d, s0=bck[sb], s1=ck[last], seed=100 * bi + 10 * fi + (c == "restart"))


def labels(model, P, p, xc, yc, keys0, keys1):
    model.load_state_dict(P)
    K = def_b_K(model, p, xc, yc)
    order = ranking(model, p)[0]
    return (four_we(P["embed.weight"][:p].numpy(), p), K,
            len(set(order[: len(keys0)]) & set(keys0)) / len(keys0), len(set(order[: len(keys1)]) & set(keys1)) / len(keys1))


def part_A():
    ref = {}
    if os.path.exists("notes/bezier51.md"):
        for line in open("notes/bezier51.md"):
            c = [x.strip() for x in line.split("|")]
            if len(c) > 7 and c[1].startswith("zp"):
                ref[(c[1], float(c[2]), c[3])] = (c[5], c[6])
    rows, plots, nmatch, nref = [], {}, 0, 0
    for L in lines():
        p = L["p"]
        model = make_model_from_config(L["cfg"], p).double().eval()
        (x, y), (xc, yc) = data(f"runs/{L['b']}", p)
        s0, s1 = sd(L["s0"]), sd(L["s1"])
        straight = lambda t: {k: (1 - t) * s0[k] + t * s1[k] for k in s0}
        cm = bezier(model, s0, s1, x, y, L["seed"])
        curve = lambda t: curve_params(s0, cm, s1, t)
        model.load_state_dict(s0)
        keys0 = sorted(ranking(model, p)[0][: def_b_K(model, p, xc, yc)])
        model.load_state_dict(s1)
        keys1 = sorted(ranking(model, p)[0][: def_b_K(model, p, xc, yc)])
        rec = {}
        for nm, path in (("straight", straight), ("curve", curve)):
            arr = []
            for t in TS:
                P = path(float(t))
                lo, ac = evaluate(model, P, x, y, xc, yc)
                arr.append((float(t), lo, ac) + labels(model, P, p, xc, yc, keys0, keys1))
            rec[nm] = np.array(arr)  # columns: t, train loss, clean acc, four/w_e, K, overlap with t=0 keys, with t=1 keys
        bs, bc = barrier(rec["straight"]), barrier(rec["curve"])
        key = (L["b"], L["f"], L["c"])
        chk = "-"
        if key in ref:
            nref += 1
            ok = (f"{bs:.4f}", f"{bc:.4f}") == ref[key]
            nmatch += ok
            chk = "same" if ok else f"DIFFERS (rule 51: {ref[key][0]} / {ref[key][1]})"
        np.savez(f"{L['d']}/landscape57A.npz", **rec, keys0=keys0, keys1=keys1)
        C, S = rec["curve"], rec["straight"]
        ends = min(C[0, 3], C[-1, 3])
        rows.append(f"| {L['b']} | {L['f']} | {L['c']} | {keys0} -> {keys1} | {bs:.4f} / {bc:.4f} ({chk}) | "
                    f"{ends:.3f} | {S[:, 3].min():.3f} | {C[:, 3].min():.3f} | {int(S[:, 4].max())} | {int(C[:, 4].max())} | "
                    f"{np.maximum(C[:, 5], C[:, 6]).min():.2f} |")
        plots[key] = rec
        print(rows[-1], flush=True)
    out = ["# Rule 57A: Fourier labels along the rule-51 paths (DESCRIPTIVE; src/landscape57.py A)", "",
           f"Re-fit check against notes/bezier51.md: {nmatch} of {nref} lines give the same straight and curve barriers (4 decimals).", "",
           "four/w_e = share of W_E's non-constant Fourier energy in its top 5 frequencies. K = neuron-level key count (definition B).",
           "Last column: at each t, the better of the two overlaps (top neuron frequencies at t vs the key set of the t=0 end, and vs",
           "the t=1 end); the column gives the lowest value of that along the curve (1 = the circuit matches one end's keys everywhere).", "",
           "| base | start | condition | keys t=0 -> t=1 | barrier straight / curve (check) | four/w_e lower end | min four/w_e straight | min four/w_e curve | max K straight | max K curve | min overlap on curve |",
           "|---|---|---|---|---|---|---|---|---|---|---|"] + rows
    open("notes/landscape57A.md", "w").write("\n".join(out) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for (b, f, c), rec in plots.items():
        col = "#ff8c42" if c == "we_four" else "#333333"
        for nm, ls in (("straight", ":"), ("curve", "-")):
            R = rec[nm]
            axs[0].plot(R[:, 0], R[:, 1], ls, color=col, lw=0.8, alpha=0.6)
            axs[1].plot(R[:, 0], R[:, 3], ls, color=col, lw=0.8, alpha=0.6)
            axs[2].plot(R[:, 0], R[:, 4], ls, color=col, lw=0.8, alpha=0.6)
    axs[0].set(yscale="symlog", ylabel="training loss (cross-entropy, symlog scale)", title="Training loss vs position on the path")
    axs[1].set(ylabel="Fourier concentration of W_E\n(share of non-constant energy in its top 5 frequencies)", title="Fourier concentration of W_E vs position on the path")
    axs[2].set(ylabel="neuron-level key count K (definition B)", title="Circuit size K vs position on the path")
    for a in axs:
        a.set_xlabel("position on the path (0 = base run's end, 1 = continuation's end)")
    axs[2].legend(handles=[Line2D([], [], ls=ls, color=c, lw=0.8) for c in ("#ff8c42", "#333333") for ls in ("-", ":")],
                  labels=["W_E Fourier edit continuation, fitted curve", "W_E Fourier edit continuation, straight line",
                          "no edit (restart), fitted curve", "no edit (restart), straight line"], fontsize=7, frameon=False)  # proxies, not drawn
    header(fig, "Training loss, Fourier concentration of W_E and circuit size K vs position on the path between a base run's end and a continuation's end",
           "36 paths (fresh seeds, three starts, edited and restart continuations); each drawn as the fitted low-loss curve (solid) and the straight line (dotted). "
           "Descriptive; the curve fits reproduce notes/bezier51.md.")
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/landscape57A.png", dpi=160, bbox_inches="tight")
    print("wrote notes/landscape57A.md, figures/landscape57A.png")


def idealize(P, p, keys):
    B = token_basis(p, keys)
    Q = {k: v.clone() for k, v in P.items()}
    Q["embed.weight"][:p] = B @ (B.T @ P["embed.weight"][:p])
    Q["unembed.weight"] = B @ (B.T @ P["unembed.weight"])
    return Q, B


def part_B():
    targets = []
    for bi, b in enumerate(BASES):
        if os.path.exists(f"runs/{b}/config.json"):
            targets.append((b, b, max(ckpts(f"runs/{b}").items())[1], 1000 + 10 * bi))
            for fi, f in enumerate(STARTS):
                d = f"runs/ct32_{b}_f{f}_we_four"
                if os.path.exists(f"{d}/metrics.npz"):
                    targets.append((b, os.path.basename(d), max(ckpts(d).items())[1], 1000 + 10 * bi + fi + 1))
    rows = []
    for b, name, path, seed in targets:
        cfg = json.load(open(f"runs/{b}/config.json"))
        p = cfg["p"]
        model = make_model_from_config(cfg, p).double().eval()
        (x, y), (xc, yc) = data(f"runs/{b}", p)
        P = sd(path)
        model.load_state_dict(P)
        keys = sorted(keys_b(model, p, xc, yc))
        nks = neuron_key_share(model, p, keys)
        Q, B = idealize(P, p, keys)
        lt, at = evaluate(model, P, x, y, xc, yc)
        li, ai = evaluate(model, Q, x, y, xc, yc)
        se, su = share_in(B, P["embed.weight"][:p]), share_in(B, P["unembed.weight"])
        S = np.array([(t,) + evaluate(model, {k: (1 - t) * P[k] + t * Q[k] for k in P}, x, y, xc, yc) for t in TS])
        cm = bezier(model, P, Q, x, y, seed)
        C = np.array([(t,) + evaluate(model, curve_params(P, cm, Q, float(t)), x, y, xc, yc) for t in TS])
        rows.append(f"| {name} | {keys} | {at:.3f} / {ai:.3f} | {lt:.4f} / {li:.4f} | {se:.3f} | {su:.3f} | {nks:.3f} | "
                    f"{barrier(S):.4f} / {barrier(C):.4f} | {S[:, 2].min():.3f} / {C[:, 2].min():.3f} |")
        print(rows[-1], flush=True)
    out = ["# Rule 57B: idealized trained models (DESCRIPTIVE; src/landscape57.py B)", "",
           "Idealized = W_E token rows and W_U rows projected onto constant + cos/sin of the run's own key frequencies (definition B",
           "at that checkpoint); every other weight unchanged. Shares = fraction of squared norm inside that subspace.",
           "Neuron key share = share of MLP activation energy over the input grid in the key 2-D Fourier modes (measured, not imposed).", "",
           "| run (last checkpoint) | keys | clean acc trained / idealized | train loss trained / idealized | W_E share | W_U share | neuron key share | barrier straight / curve | min clean acc straight / curve |",
           "|---|---|---|---|---|---|---|---|---|"] + rows
    open("notes/landscape57B.md", "w").write("\n".join(out) + "\n")
    print("wrote notes/landscape57B.md")


def part_D(b="zp113_f03_tf_s3", f=0.5, n=41):
    cfg = json.load(open(f"runs/{b}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).double().eval()
    (x, y), (xc, yc) = data(f"runs/{b}", p)
    ed, rs = f"runs/ct32_{b}_f{f}_we_four", f"runs/ct32_{b}_f{f}_restart"
    t0 = json.load(open(f"{ed}/config.json"))["start_step"]
    bck = ckpts(f"runs/{b}")
    O = sd(bck[t0])
    flat = lambda P: torch.cat([P[k].reshape(-1) for k in O])
    o = flat(O)
    e1 = flat(sd(max(bck.items())[1])) - o
    e2 = flat(sd(ckpts(ed)[t0])) - o
    u1 = e1 / e1.norm()
    v2 = e2 - (e2 @ u1) * u1
    u2 = v2 / v2.norm()
    sizes = [O[k].numel() for k in O]

    def unflat(v):
        out, i = {}, 0
        for k, s in zip(O, sizes):
            out[k] = v[i: i + s].reshape(O[k].shape)
            i += s
        return out

    sc1, sc2 = float(e1.norm()), float(e1.norm())  # both axes in units of |base last - origin| (keeps the geometry)

    def proj(P):
        v = flat(P) - o
        c1, c2 = float(v @ u1) / sc1, float(v @ u2) / sc2
        resid = v - (v @ u1) * u1 - (v @ u2) * u2
        return c1, c2, float(resid.norm() / max(float(v.norm()), 1e-300))

    traj = [(s,) + proj(sd(q)) for s, q in sorted(bck.items()) if s >= t0]
    pts = {"edited start": proj(sd(ckpts(ed)[t0])), "edited end": proj(sd(max(ckpts(ed).items())[1])),
           "restart end": proj(sd(max(ckpts(rs).items())[1])), "base end": proj(sd(max(bck.items())[1]))}
    allx = [t[1] for t in traj] + [v[0] for v in pts.values()] + [0.0]
    ally = [t[2] for t in traj] + [v[1] for v in pts.values()] + [0.0]
    pad = lambda v: (min(v) - 0.25 * (max(v) - min(v) + 1e-9), max(v) + 0.25 * (max(v) - min(v) + 1e-9))
    (xlo, xhi), (ylo, yhi) = pad(allx), pad(ally)  # grid covers every projected point with a 25% margin
    A, Bg = np.linspace(xlo, xhi, n), np.linspace(ylo, yhi, n)
    Lg, Eg = np.zeros((n, n)), np.zeros((n, n))
    for i, a in enumerate(A):
        for j, bb in enumerate(Bg):
            lt, ac = evaluate(model, unflat(o + a * sc1 * u1 + bb * sc2 * u2), x, y, xc, yc)
            Lg[j, i], Eg[j, i] = lt, 1 - ac
    np.savez(f"{ed}/landscape57D.npz", A=A, B=Bg, loss=Lg, err=Eg, traj=np.array(traj))
    out = ["# Rule 57D: loss surface on one plane (DESCRIPTIVE; src/landscape57.py D)", "",
           f"Base {b}; origin = its checkpoint at step {t0} (the 0.5 edit start). x = along (base last - origin); y = along the",
           "edit direction made orthogonal to x; both in units of |base last - origin|. Off-plane share = distance from the plane /",
           "distance from the origin (0 = exactly on the plane).", "",
           "| point | x | y | off-plane share |", "|---|---|---|---|"]
    out += [f"| {k} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} |" for k, v in pts.items()]
    offs = np.array([t[3] for t in traj])
    out += ["", f"Base trajectory: {len(traj)} checkpoints; off-plane share median {np.median(offs):.3f}, max {offs.max():.3f}."]
    open("notes/landscape57D.md", "w").write("\n".join(out) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, G, lab in ((axs[0], np.log10(Lg), "log10 training loss"), (axs[1], Eg, "clean test error (share of clean pairs wrong)")):
        im = ax.contourf(A, Bg, G, levels=30, cmap=__import__("palette").SEQ.reversed())
        fig.colorbar(im, ax=ax, label=lab)
        T = np.array(traj)
        ax.plot(T[:, 1], T[:, 2], ".-", color="orange", lw=1.2, ms=3, label="base run, from the edit step on (time runs from (0, 0))")
        for k, (c1, c2, _), m in zip(pts, pts.values(), ("r^", "rs", "cs", "ko")):
            ax.plot(c1, c2, m, ms=8, label=k)
        ax.annotate("", xy=pts["edited start"][:2], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="r"))
        ax.set_xlabel("x: along (base run's last checkpoint - edit-step checkpoint), in units of that distance")
        ax.set_ylabel("y: along the W_E-projection jump, orthogonalised to x")
    axs[0].set_title("Training loss (log10) vs position on the plane")
    axs[1].set_title("Clean test error vs position on the plane")
    axs[1].legend(fontsize=7, loc="upper right", framealpha=1)
    header(fig, "Training loss and clean test error vs position on one plane through the edit-step checkpoint, the base run's end and the edited start",
           f"Base run {b}, edit at step {t0}. Edited start = W_E token rows projected onto their top-K Fourier frequencies, nothing else changed. "
           "Points off the plane are shown at their projection; notes/landscape57D.md gives each point's off-plane share. Descriptive.")
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/landscape57D.png", dpi=160, bbox_inches="tight")
    print("\n".join(out))


if __name__ == "__main__":
    {"A": part_A, "B": part_B, "D": part_D}[sys.argv[1]]()
