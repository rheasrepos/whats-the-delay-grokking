"""Rule 55a/55b (Dec 2; POST HOC robustness checks on saved metrics; numpy only; nothing trained).
    python src/robust55.py   # -> notes/robust55.md
55a  T(x) / T(restart) at the rule-32/46/47a checkpoints (seeds 3-5): own-frequency Fourier (ct32 we_four), wrong-frequency
     Fourier (ct46, mean of 3 draws), random subspace (ct47, mean of 3 draws).
55b  sustained T = first evaluation from which clean accuracy >= 0.95 at EVERY later evaluation of the run, vs first-crossing
     T. Per rule: runs where the two differ / never sustain; recipe-vs-control counts recomputed with sustained T.
T is measured from the run's start step. A draw that never groks makes a mean infinite.
"""

import glob, json, os
import numpy as np

INF = float("inf")


def load(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    if "test_acc_clean" not in M.files:
        return None
    return M["step"] - json.load(open(f"{d}/config.json"))["start_step"], M["test_acc_clean"]


def T_first(name):
    r = load(name)
    if r is None:
        return None
    st, a = r
    i = np.where(a >= 0.95)[0]
    return float(st[i[0]]) if len(i) else INF


def T_sust(name):
    r = load(name)
    if r is None:
        return None
    st, a = r
    bad = np.where(a < 0.95)[0]
    if not len(bad):
        return float(st[0])
    return float(st[bad[-1] + 1]) if bad[-1] + 1 < len(a) else INF


def mean3(fn, names):
    v = [fn(n) for n in names]
    return None if None in v else float(np.mean(v))


fm = lambda v: "missing" if v is None else ("never" if not np.isfinite(v) else f"{v:.0f}")
out = [
    "# Rule 55a/55b: post hoc robustness checks (src/robust55.py)",
    "",
    "## 55a: share of the restart's time, T(x) / T(restart), seeds 3-5",
    "",
    "| base | start | own Fourier | wrong Fourier (mean of 3) | random subspace (mean of 3) | T restart |",
    "|---|---|---|---|---|---|",
]
BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]
agg = {}
for f in (0.25, 0.5, 0.8):
    for b in BASES:
        tr = T_first(f"ct32_{b}_f{f}_restart")
        v = [
            T_first(f"ct32_{b}_f{f}_we_four"),
            mean3(T_first, [f"ct46_{b}_f{f}_we_fwrong{r}" for r in range(3)]),
            mean3(T_first, [f"ct47_{b}_f{f}_we_four_rand{r}" for r in range(3)]),
        ]
        if tr in (None, INF, 0) or None in v:
            out.append(f"| {b} | {f} | incomplete |||{fm(tr)} |")
            continue
        r = [x / tr for x in v]
        agg.setdefault(f, []).append(r)
        out.append(f"| {b} | {f} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} | {tr:.0f} |")
out.append("")
for f, rows in agg.items():
    a = np.array(rows)
    out.append(
        f"- start {f} (n = {len(rows)}): own Fourier {a[:, 0].min():.3f}-{a[:, 0].max():.3f} (median {np.median(a[:, 0]):.3f}); "
        f"wrong Fourier {a[:, 1].min():.3f}-{a[:, 1].max():.3f} (median {np.median(a[:, 1]):.3f}); "
        f"random {a[:, 2].min():.3f}-{a[:, 2].max():.3f} (median {np.median(a[:, 2]):.3f})"
    )

out += [
    "",
    "## 55b: first-crossing T vs sustained T (never below 0.95 again within the run)",
    "",
    "| runs | n | grok (first crossing) | sustained differs from first | never sustained | largest delay (steps) | examples |",
    "|---|---|---|---|---|---|---|",
]
GROUPS = [
    ("rule 22 (ct18)", "ct18_*"),
    ("p = 97 (ct22)", "ct22_*"),
    ("2 layers (ct27)", "ct27_*"),
    ("rule 32 (ct32)", "ct32_*"),
    ("widths (ct44)", "ct44_*"),
    ("wrong freq (ct46)", "ct46_*"),
    ("random (ct47)", "ct47_*"),
    ("composite (ct49)", "ct49_*"),
    ("rescaled (ct53)", "ct53_*"),
]
for lab, pat in GROUPS:
    names = sorted(os.path.basename(d) for d in glob.glob(f"runs/{pat}"))
    n = g = dif = nev = 0
    mx = 0
    ex = []
    NEV = globals().setdefault("NEV", [])
    CND = globals().setdefault("CND", {})
    for nm in names:
        a, s = T_first(nm), T_sust(nm)
        if a is None:
            continue
        n += 1
        if np.isfinite(a):
            g += 1
            if not np.isfinite(s):
                nev += 1
                ex.append(nm)
                NEV.append(nm)
            elif s != a:
                dif += 1
                mx = max(mx, s - a)
                ex.append(nm)
            c = nm.split("_")[-1].rstrip("0123456789")
            CND.setdefault(c, [0, 0])
            CND[c][0] += 1
            CND[c][1] += s != a
    out.append(
        f"| {lab} | {n} | {g} | {dif} | {nev} | {mx:.0f} | {', '.join(ex[:3]) + (' ...' if len(ex) > 3 else '') if ex else '-'} |"
    )

out += [
    "",
    "Runs that grok by first crossing but never stay >= 0.95 to the end of the run: " + (", ".join(NEV) or "none"),
    "",
    "Sustained differs from first crossing (or never sustains), by condition (all groups above): "
    + "; ".join(f"{c} {v[1]}/{v[0]}" for c, v in sorted(CND.items())),
]
out += [
    "",
    "## 55b: recipe sooner than its controls, first-crossing vs sustained T (cells = base x trigger)",
    "",
    "| setting | vs | first-crossing | sustained |",
    "|---|---|---|---|",
]
for lab, pat in (
    ("rule 22, seeds 3-5", "ct18_zp113_f03_"),
    ("p = 97", "ct22_zp97_f03_"),
    ("2 layers", "ct27_zp113_f03_L2_"),
    ("width 256", "ct44_zp113_f03_tf_d256_"),
    ("width 512", "ct44_zp113_f03_tf_d512_"),
    ("n = 111", "ct49_zp111_f03_"),
    ("n = 115", "ct49_zp115_f03_"),
):
    cells = sorted(os.path.basename(d)[: -len("_recipe")] for d in glob.glob(f"runs/{pat}*_recipe"))
    for vs in ("rand0", "restart"):
        res = []
        for fn in (T_first, T_sust):
            ok = tot = 0
            for c in cells:
                r, v = fn(f"{c}_recipe"), fn(f"{c}_{vs}")
                if r is None or v is None:
                    continue
                tot += 1
                ok += r < v
            res.append(f"{ok}/{tot}")
        out.append(f"| {lab} | {vs} | {res[0]} | {res[1]} |")
os.makedirs("notes", exist_ok=True)
open("notes/robust55.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
