"""Static 2-D figures from src/pathviews.py's output (POST HOC, DESCRIPTIVE; notes/pipeline.md, Dec 8). numpy + matplotlib only.

    python src/pathviews_figs.py      -> figures/pathplane_contour.png, figures/clean_loss_heatmap.png

pathplane_contour   two panels on the same plane (top-2 principal components of the training path): training loss (contours at
                    whole powers of ten) and clean test accuracy, each with the training path on top; teal = good in both. Path dots are equally
                    spaced in time, so bunched dots mean slow movement; arrows give the direction.
clean_loss_heatmap  distribution of the per-pair loss on the true answer vs training step, for training pairs (top row) and
                    clean test pairs (bottom row): color = share of those pairs at that loss at that checkpoint, median
                    and quartiles on top; the right column zooms on steps ZOOM_FROM..end. Replaces the Dec 8 ridgeline (presentation change made
                    after seeing it: ridge width was a count drawn along the time axis). Losses below the 1st percentile of
                    all pair-checkpoint values are drawn in the bottom row.
"""
import os, sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

BASE = os.environ.get("PATHVIEWS_BASE", "zp113_f03_tf_s3")
ZOOM_FROM = 25000  # start of the zoom panel (chosen Dec 8 after seeing the full-run panel; presentation only)
TEAL, ORANGE, INK, GREY = "#1fa89f", "#e8711c", "#333333", "#bbbbbb"
LOSSMAP = LinearSegmentedColormap.from_list("loss", ["#1fa89f", "#d9f4f2", "#ffffff", "#ffd2b3", "#e8711c"])
SHAREMAP = LinearSegmentedColormap.from_list("share", ["#ffffff", "#ffb380", "#e8711c", "#333333"])
BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)


def first(step, y, thr):
    ok = y >= thr
    return float(step[int(np.argmax(ok))]) if ok.any() else None


def pw(k):
    """Tick label for 10**k."""
    k = int(round(k))
    return {2: "100", 1: "10", 0: "1", -1: "0.1", -2: "0.01"}.get(k, f"1e{k}")


def draw_path(ax, C, st, i_mem, i_grok, full_labels):
    sub = np.unique(np.linspace(0, len(st) - 1, 31).round().astype(int))  # equally spaced in time
    ax.plot(C[:, 0], C[:, 1], "-", color=INK, lw=1.0)
    ax.scatter(C[sub, 0], C[sub, 1], s=16, facecolor="white", edgecolor=INK, lw=0.8, zorder=3)
    for a, b in zip(sub[2:-1:4], sub[3::4]):  # a few arrowheads for the direction of time
        if np.hypot(*(C[b] - C[a])) > 0.02:
            ax.annotate("", xy=C[b], xytext=C[a], arrowprops=dict(arrowstyle="-|>", color=INK, lw=0, mutation_scale=11), zorder=4)
    ax.scatter([C[-1, 0]], [C[-1, 1]], marker="*", s=220, color=INK, zorder=5)
    marks = [("step 0", "step 0", 0, GREY, (12, 6)),
             (f"memorized\n(step {int(st[i_mem]):,})", "memorized", i_mem, TEAL, (14, -4)),
             (f"grokked\n(step {int(st[i_grok]):,})", "grokked", i_grok, ORANGE, (6, -34))]
    for long, short, i, c, o in marks:
        ax.scatter([C[i, 0]], [C[i, 1]], s=60, color=c, edgecolor=INK, zorder=4)
        ax.annotate(long if full_labels else short, C[i], xytext=o if full_labels else (o[0], -14 if short == "grokked" else o[1]),
                    textcoords="offset points", fontsize=9, bbox=BOX)
    ax.annotate(f"end\n(step {int(st[-1]):,})" if full_labels else "end", C[-1], xytext=(-10, 20), textcoords="offset points", fontsize=9, bbox=BOX)
    if full_labels:
        mid = (i_mem + i_grok) // 2
        ax.annotate("plateau", C[mid], xytext=(45, -8), textcoords="offset points", fontsize=9, color="#555555",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8), bbox=BOX)
    for sp in ("right", "top"):
        ax.spines[sp].set_visible(False)


def main():
    D = np.load(f"runs/{BASE}/pathviews.npz")
    M = np.load(f"runs/{BASE}/metrics.npz")
    st = D["steps"]
    tm, T = first(M["step"], M["train_acc"], 0.99), first(M["step"], M["test_acc_clean"], 0.95)
    near = lambda s: int(np.argmin(np.abs(st - s)))
    os.makedirs("figures", exist_ok=True)

    # ------------------------------------------------------------------ path map: training loss and clean test error
    A, B, L, E, C, off = D["A"], D["B"], D["loss"], D["err"], D["traj"], D["off"]  # L[i, j], E[i, j] at (A[i], B[j])
    Z = np.log10(np.maximum(L, 1e-12)).T
    k0, k1 = int(np.floor(Z.min())), int(np.ceil(Z.max()))
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    ax = axs[0]
    cf = ax.contourf(A, B, Z, levels=np.linspace(k0, k1, 4 * (k1 - k0) + 1), cmap=LOSSMAP)
    cl = ax.contour(A, B, Z, levels=np.arange(k0, k1 + 1), colors="#777777", linewidths=0.7)
    ax.clabel(cl, fmt=lambda v: pw(v), fontsize=7, inline=True)
    cb = fig.colorbar(cf, ax=ax, ticks=np.arange(k0, k1 + 1), pad=0.02)
    cb.ax.set_yticklabels([pw(k) for k in np.arange(k0, k1 + 1)])
    cb.set_label("training loss (nats, log scale)")
    ax.set_title("training loss", loc="left", fontsize=10)
    draw_path(ax, C, st, near(tm), near(T), True)
    ax = axs[1]
    ACC = 1 - E.T  # pathviews.npz stores clean test error = 1 - clean test accuracy
    cf = ax.contourf(A, B, ACC, levels=np.linspace(0, 1, 11), cmap=LOSSMAP.reversed())
    ax.contour(A, B, ACC, levels=[0.5, 0.95], colors="#777777", linewidths=0.7)
    fig.colorbar(cf, ax=ax, ticks=np.linspace(0, 1, 6), pad=0.02).set_label("clean test accuracy (share of clean pairs right)")
    ax.set_title("clean test accuracy, same plane and path (lines at 0.5 and 0.95)", loc="left", fontsize=10)
    draw_path(ax, C, st, near(tm), near(T), False)
    axs[0].set_ylabel("PC 2 of the training path")
    for ax in axs:
        ax.set_xlabel("PC 1 of the training path (units of |step 0 - end|)")
    header(fig, "Training loss and clean test accuracy vs position on the training path's plane",
           f"{BASE}. Teal = good in both panels (low training loss, high clean accuracy). Line and dots: the weights over training (dots equally spaced in time, so bunched dots = slow movement; star = end). "
           f"Plane holds {float(D['var_share']):.0%} of the path's variance; checkpoints sit a median {np.median(off[:-1]):.2f} of their distance off it, "
           "so the color under a dot is not exactly its own value. One slice, not the whole landscape. POST HOC, descriptive.")
    fig.savefig("figures/pathplane_contour.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ per-pair loss distributions, time horizontal
    kind, tl = D["kind"], D["tloss"].astype(np.float64)
    floor = float(tl[tl > 0].min())  # float32 losses can underflow to exactly 0; those are counted at the floor
    sets = [("training pairs", np.log10(np.maximum(tl[:, kind == 0], floor))), ("clean test pairs", np.log10(np.maximum(tl[:, kind == 2], floor)))]
    lo = float(np.floor(min(np.percentile(v, 1) for _, v in sets)))  # y floor: lower of the two sets' 1st percentiles, rounded down
    hi = float(np.ceil(max(v.max() for _, v in sets)))
    edges = np.linspace(lo, hi, int(round((hi - lo) * 8)) + 1)
    xe = np.r_[st[0], (st[:-1] + st[1:]) / 2, st[-1]]
    hist = lambda lt: np.stack([np.histogram(np.clip(v, lo, hi), bins=edges)[0] for v in lt]) / lt.shape[1]
    Hs = [hist(v) for _, v in sets]
    vmax = max(h.max() for h in Hs)
    fig, axs = plt.subplots(2, 3, figsize=(13, 8), gridspec_kw=dict(width_ratios=[1.6, 1, 0.04]))
    for r, ((name, lt), H) in enumerate(zip(sets, Hs)):
        q = np.percentile(lt, [25, 50, 75], axis=1)
        axs[r, 1].sharey(axs[r, 0])
        for ax, x0 in ((axs[r, 0], st[0]), (axs[r, 1], ZOOM_FROM)):
            im = ax.pcolormesh(xe, edges, H.T, cmap=SHAREMAP, norm=PowerNorm(0.5, vmin=0, vmax=vmax), rasterized=True)
            ax.plot(st, np.clip(q[1], lo, hi), color=TEAL, lw=2, label="median pair")
            ax.plot(st, np.clip(q[0], lo, hi), color=TEAL, lw=0.9, ls="--", label="25th / 75th percentile")
            ax.plot(st, np.clip(q[2], lo, hi), color=TEAL, lw=0.9, ls="--")
            for s_, lab in ((tm, "memorized"), (T, "grokked")):
                if s_ >= x0:
                    ax.axvline(s_, color=INK, ls=":", lw=1)
                    if r == 0:
                        ax.text(s_, hi - 0.4, f" {lab}", va="top", fontsize=9, bbox=BOX)
            ax.set_xlim(x0, st[-1])
            ax.set_yticks(np.arange(lo, hi + 1, 2 if hi - lo > 8 else 1))
            ax.set_yticklabels([pw(k) for k in ax.get_yticks()])
            if r == 1:
                ax.set_xlabel("training step")
        plt.setp(axs[r, 1].get_yticklabels(), visible=False)
        axs[r, 0].set_ylabel("loss on the true answer\n(nats, log scale)")
        axs[r, 0].set_title(f"{name} ({lt.shape[1]:,}), whole run", loc="left", fontsize=10)
        axs[r, 1].set_title(f"{name}, zoom: steps {ZOOM_FROM:,} to {int(st[-1]):,}", loc="left", fontsize=10)
        fig.colorbar(im, cax=axs[r, 2]).set_label("share of those pairs at that loss")
    axs[1, 0].legend(loc="lower left", fontsize=8)
    below = [float((v < lo).mean()) for _, v in sets]
    header(fig, "Per-pair loss distribution vs training step: training pairs and clean test pairs",
           f"{BASE}. Each column is one checkpoint (every {int(st[1] - st[0])} steps): color = share of the pairs whose loss on the true answer falls at "
           f"that height. Same axes and color scale in both rows. Losses below {pw(lo)} are drawn in the bottom row ({below[0]:.1%} of training-pair values, "
           f"{below[1]:.1%} of clean-pair values). Clean pairs only: the logged 'test loss' elsewhere also includes swapped pairs. POST HOC, descriptive.")
    fig.savefig("figures/clean_loss_heatmap.png", dpi=150)
    plt.close(fig)
    print("wrote figures/pathplane_contour.png, figures/clean_loss_heatmap.png")


if __name__ == "__main__":
    main()
