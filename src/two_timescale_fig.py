"""Rule 33b (Nov 23, descriptive companion to rule 32): steps from the cut to the clean grok, against when the cut was
made, for the W_E Fourier cut, the random token projection and the plain restart.

    python src/two_timescale_fig.py     # -> figures/two_timescale.png, notes/two_timescale.md   (numpy + matplotlib only)

Seeds 0-2 (ct15 / ct14 / ct at starts 0.25, 0.5, 0.8; the pattern was first noticed here) and seeds 3-5 (ct32 at the
same starts; rule 32's fresh test). Each line is one base run. Also the remaining natural time (base t_gen - cut step)
for reference: the restart's T should track it, the Fourier cut's T should not.
"""

import json, os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import palette as PALM  # Dec 13 raddotcom colors

INF = float("inf")
OLD = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
NEW = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
STARTS = (0.25, 0.5, 0.8)
NICE = {"we_four": "W_E Fourier projection", "we_four_rand0": "random token projection (same size, norm)", "restart": "no edit (restart)"}


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None, None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return (float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF), t0


def tgen(b):
    M = np.load(f"runs/{b}/metrics.npz")
    if "test_acc_clean" in M.files:
        a, s = M["test_acc_clean"], M["step"]
    else:
        L = np.load(f"runs/{b}/laser.npz")
        a, s = L["base_acc/tc"], L["step"]
    return float(s[np.argmax(a >= 0.95)])


def get(b, f, c, new):
    for pre in ["ct32"] if new else ["ct15", "ct14", "ct"]:
        t, t0 = T(f"{pre}_{b}_f{f}_{c}")
        if t is not None:
            return t, t0
    return None, None


rows = []
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, (lab, bases, new) in zip(
    axs, (("seeds 0-2 (pattern noticed here)", OLD, False), ("seeds 3-5 (rule 32)", NEW, True))
):
    for b in bases:
        g = tgen(b)
        for c, col in (("we_four", "#ff8c42"), ("we_four_rand0", "#3498db"), ("restart", "#333333")):
            xs, ys = [], []
            for f in STARTS:
                t, t0 = get(b, f, c, new)
                if t is None:
                    continue
                xs.append(t0 / g)
                ys.append(t if t < INF else np.nan)
                rows.append(
                    f"| {lab} | {b} | {c} | {f} | {t0 / g:.2f} | {'never' if t == INF else f'{t:.0f}'} | {g - t0:.0f} |"
                )
            if xs:
                ax.plot(xs, ys, "o-", color=col, alpha=0.6, lw=1, label=NICE[c] if b == bases[0] else None)
    ax.set_yscale("log")
    ax.set_xlabel("when the edit was made: edit step / base run's clean grok step")
    ax.set_title(lab, fontsize=10)
    ax.legend(fontsize=8)
axs[0].set_ylabel("training steps from edit to clean acc. >= 0.95 (log scale)")
fig.suptitle("Steps from edit to clean grok vs when the edit was made (fraction of the base run's grok step)",
             x=0.01, y=1.0, ha="left", fontsize=11)
fig.text(0.01, 0.915, "One line per base run and condition. Rule 33b, descriptive; seeds 0-2 first showed the pattern, "
         "seeds 3-5 are rule 32's fresh test.", fontsize=8.5, color="0.35", ha="left")
fig.subplots_adjust(top=0.82)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/two_timescale.png", dpi=160, bbox_inches="tight")
out = [
    "# Rule 33b (descriptive): time from the cut to the grok vs when the cut was made (src/two_timescale_fig.py)",
    "",
    "| set | base | condition | start | cut / t_gen | T after cut | natural time remaining |",
    "|---|---|---|---|---|---|---|",
] + rows
open("notes/two_timescale.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[:12]))
print("wrote figure")
