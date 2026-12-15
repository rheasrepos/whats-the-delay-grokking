"""Reproduces every number in notes/pipeline.md that was first computed by a one-off command (Nov 19-24) rather than
by a saved script. numpy + matplotlib only (no torch); reads saved metrics.npz / config.json / logs / *_trace.npz.

    python src/posthoc_checks.py      # -> notes/posthoc_checks.md, figures/remem_then_generalize.png

Sections (each labelled with the pipeline.md entry it reproduces; all are EXPLORATORY / POST HOC as logged there):
  A  Nov 19  rule 21: pairwise U/O/I interactions with E OFF (log T), start 0.5, ct17 (100-step) and ct23 (10-step)
  B  Nov 22  frequencies kept by the W_E Fourier cut at 0.5 for tf_s2 / wd3_s2 (from the ct15b/ct15 logs)
  C  Nov 22  wd3_s0 re-init plateau follow-up (ct20x)
  D  Nov 23  rule 26 alternative-direction count (from runs/<r>/barlow_r.npz)
  E  Nov 23  T after the Fourier cut / random projection / restart at starts 0.25, 0.5, 0.8, seeds 0-2 (ct15/ct14/ct)
  F  Nov 24  rule 31 post-cut medians at +0/100/200/300/600/1000 steps (runs/ct15b_*/postcut_trace.npz)
  G  Nov 24  training dynamics: after each structure-guided cut, steps until train acc >= 0.95 and clean test >= 0.95
  H  Nov 24  K check table (ct35 vs ct36)
"""

import glob, json, os, re, time, itertools
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import header

INF = float("inf")
B6 = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
out = [
    "# Post hoc checks, reproduced from saved files (src/posthoc_checks.py)",
    "",
    "Every number below was first reported from a one-off command; this script regenerates it. Labels as in notes/pipeline.md.",
    "",
]


def load(d):
    for _ in range(5):
        try:
            return np.load(f"{d}/metrics.npz"), json.load(open(f"{d}/config.json"))
        except OSError:
            time.sleep(1)
    return None


def T(name, rel=True):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M, c = load(d)
    a = M["test_acc_clean"]
    t0 = c["start_step"] if rel else 0
    return float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF


fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")

# A
out += ["## A. Rule 21, U/O/I pairwise interactions with E off (log scale; < 0 = synergy), start 0.5", ""]
FAC = "EUOI"
for pre in ("ct17", "ct23"):
    neg = tot = 0
    lines = []
    for b in B6:
        vals = []
        for x, y in (("U", "O"), ("U", "I"), ("O", "I")):
            cell = {}
            for a_, b_ in itertools.product("01", repeat=2):
                c = ["0"] * 4
                c[FAC.index(x)], c[FAC.index(y)] = a_, b_
                t = T(f"{pre}_{b}_f0.5_fx_{''.join(c)}")
                cell[a_ + b_] = np.log(t) if t not in (None, INF) else np.nan
            v = cell["11"] - cell["10"] - cell["01"] + cell["00"]
            vals.append(v)
            tot += 1
            neg += v < 0
        lines.append(f"| {b} | " + " | ".join(f"{v:+.3f}" for v in vals) + " |")
    out += (
        [f"{pre}: negative (synergy) in {neg}/{tot}", "", "| base | UxO | UxI | OxI |", "|---|---|---|---|"]
        + lines
        + [""]
    )

# B
out += [
    "## B. Frequencies kept by the W_E Fourier cut at 0.5 (from logs) vs the base run's final keys (notes/key_check.md)",
    "",
]
keys = {}
for line in open("notes/key_check.md"):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        keys[m.group(1)] = m.group(3)
for b in ("zp113_f03_tf_s2", "zp113_f03_wd3_s2"):
    for pre in ("ct15b", "ct15"):
        p = f"logs/{pre}_{b}_f0.5_we_four.log"
        if os.path.exists(p):
            m = re.search(r"frequencies (\[[^\]]*\])", open(p).read())
            out.append(f"- {b}: kept {m.group(1) if m else '?'} ({pre}); final keys [{keys.get(b, '?')}]")
            break
out.append("")

# C
out += ["## C. wd3_s0 re-init plateau follow-up (ct20x)", "", "| run | T | max clean acc |", "|---|---|---|"]
for d in sorted(glob.glob("runs/ct20x_*")):
    M, c = load(d)
    out.append(f"| {os.path.basename(d)} | {fm(T(os.path.basename(d)))} | {M['test_acc_clean'].max():.3f} |")
out.append("")

# D
out += ["## D. Rule 26, had the prediction been 'R rises' (held-out runs)", ""]
HOLD = [
    "zp113_f03_wd0.3_s0",
    "zp113_f03_wd0.3_s1",
    "zp113_f03_wd0.3_s2",
    "zp113_f03_wd3_s0",
    "zp113_f03_wd3_s1",
    "zp113_f03_wd3_s2",
]
up = near = both = 0
for b in HOLD:
    r = dict(np.load(f"runs/{b}/barlow_r.npz"))
    st, R = r["step"], r["R"]
    tg, tm = float(r["t_gen"]), float(r["t_mem"])
    im, ig, ir = (int(np.argmin(abs(st - t))) for t in (tm, tg, float(r["ref_step"])))
    rate = np.abs(np.diff(R)) / np.diff(st) / max(R.max() - R.min(), 1e-12)
    keep = st[1:] > 1.5 * tm
    med = np.median(rate[keep])
    pk = [
        i
        for i in range(1, len(rate) - 1)
        if keep[i] and rate[i] >= rate[i - 1] and rate[i] >= rate[i + 1] and rate[i] >= 3 * med
    ]
    u = R[ir] > R[im]
    n_ = bool(pk) and abs(max(pk, key=lambda i: rate[i]) + 1 - ig) <= 2
    up += u
    near += n_
    both += u and n_
out += [f"- direction up {up}/6; largest spike within 2 checkpoints of the grok {near}/6; both {both}/6", ""]

# E
out += [
    "## E. T after cut at starts 0.25 / 0.5 / 0.8, seeds 0-2 (we_four / we_four_rand0 / restart)",
    "",
    "| base | 0.25 | 0.5 | 0.8 |",
    "|---|---|---|---|",
]


def first(b, f, c):
    for pre in ("ct15", "ct14", "ct"):
        t = T(f"{pre}_{b}_f{f}_{c}")
        if t is not None:
            return t


for b in B6:
    out.append(
        f"| {b} | "
        + " | ".join(
            "/".join(fm(first(b, f, c)) for c in ("we_four", "we_four_rand0", "restart"))
            for f in ("0.25", "0.5", "0.8")
        )
        + " |"
    )
out.append("")

# F
out += ["## F. Rule 31 medians over 6 bases at +0/100/200/300/600/1000 steps after the cut", ""]
for k in ("acc/clean", "four/w_u", "erank/w_l", "attn_ab", "neur/key"):
    out.append(f"- {k}:")
    for c in ("we_four", "we_four_rand0", "restart"):
        V = []
        for b in B6:
            f = f"runs/ct15b_{b}_f0.5_{c}/postcut_trace.npz"
            if not os.path.exists(f):
                continue
            Z = np.load(f)
            st, v = Z["step"], Z[k]
            V.append(
                [
                    v[np.argmin(abs(st - s))] if abs(st - s).min() <= 50 else np.nan
                    for s in (0, 100, 200, 300, 600, 1000)
                ]
            )
        if V:
            out.append(f"  - {c}: " + " ".join(f"{x:.3f}" for x in np.nanmedian(np.array(V, float), 0)))
out.append("")

# G
out += [
    "## G. After each structure-guided cut: steps until train acc >= 0.95 and until clean test acc >= 0.95",
    "",
    "| set | n | train acc at cut (median) | train >= 0.95 after: median (range) | clean >= 0.95 after: median (range) | train first |",
    "|---|---|---|---|---|---|",
]
SETS = [
    ("runs/ct32_*_we_four", "Fourier cut, seeds 3-5 (ct32)"),
    ("runs/ct27_*four_recipe", "2-layer recipe (ct27)"),
    ("runs/ct22_*four_recipe", "p = 97 recipe (ct22)"),
    ("runs/ct35_*_we_logfour", "multiplication, log-Fourier (ct35)"),
]
fig, ax = plt.subplots(figsize=(7, 4.2))
for i, (pat, lab) in enumerate(SETS):
    rows = []
    for d in sorted(glob.glob(pat)):
        r = load(d)
        if r is None:
            continue
        M, c = r
        st = M["step"] - c["start_step"]
        if not ((M["train_acc"] >= 0.95).any() and (M["test_acc_clean"] >= 0.95).any()):
            continue
        rows.append(
            (M["train_acc"][0], st[np.argmax(M["train_acc"] >= 0.95)], st[np.argmax(M["test_acc_clean"] >= 0.95)])
        )
    a = np.array(rows)
    out.append(
        f"| {lab} | {len(a)} | {np.median(a[:, 0]):.2f} | {np.median(a[:, 1]):.0f} ({a[:, 1].min():.0f}-{a[:, 1].max():.0f}) | "
        f"{np.median(a[:, 2]):.0f} ({a[:, 2].min():.0f}-{a[:, 2].max():.0f}) | {int((a[:, 1] < a[:, 2]).sum())}/{len(a)} |"
    )
    ax.scatter(a[:, 1], a[:, 2], s=18, label=lab, color=f"C{i}")
lim = [30, 10000]
ax.plot(lim, lim, "k--", lw=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("training steps from the edit until training accuracy >= 0.95 (log scale)")
ax.set_ylabel("training steps from the edit until clean test accuracy >= 0.95 (log scale)")
ax.legend(fontsize=7)
header(fig, "Steps to generalise vs steps to re-memorise after the W_E Fourier edit, per edited run",
       "One dot per edited run (sets in the legend); above the dashed line = training accuracy recovers before clean test accuracy. Post hoc check.")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/remem_then_generalize.png", dpi=160, bbox_inches="tight")
out.append("")

# H
out += ["## H. K check (ct35 vs ct36)", "", "| base | T rule 35 | forced K | T forced |", "|---|---|---|---|"]
for b, K in [
    ("zpmul113_f03_tf_s2", 4),
    ("zpmul113_f03_wd3_s2", 4),
    ("zpmul113_f03_tf_s0", 3),
    ("zpmul113_f03_tf_s1", 3),
    ("zpmul113_f03_wd3_s0", 3),
    ("zpmul113_f03_wd3_s1", 3),
]:
    out.append(f"| {b} | {fm(T(f'ct35_{b}_f0.5_we_logfour'))} | {K} | {fm(T(f'ct36_{b}_f0.5_logfourK{K}'))} |")
open("notes/posthoc_checks.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
