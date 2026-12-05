"""Per-base random draws for the transfer settings (Dec 5, POST HOC, DESCRIPTIVE; notes/pipeline.md, Dec 5).

    python src/v_prand_summary.py      # -> notes/v_prand.md      (numpy only)

Settings: rule 22 (p = 97), 27 (2 layers), 44 (widths 256, 512), 49 (n = 111, 115); each base and trigger (tmem, four).
T = first evaluation with clean test accuracy >= 0.95 minus the start step (T and mean3 copied unchanged from
src/v47_summary.py); a draw that never groks makes the mean 'never'. Seed-0 random = the original rand0 run, one draw shared
by every base. Counts compare with 'never' as infinitely late, as rule 47a.
"""
import glob, json, os
import numpy as np

SETTINGS = [("p = 97", "ct22_zp97_f03_"), ("2 layers", "ct27_zp113_f03_L2_"), ("width 256", "ct44_zp113_f03_tf_d256_"),
            ("width 512", "ct44_zp113_f03_tf_d512_"), ("n = 111", "ct49_zp111_f03_"), ("n = 115", "ct49_zp115_f03_")]


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return "missing"
    M = np.load(f"{d}/metrics.npz")
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    i = np.where(M["test_acc_clean"] >= 0.95)[0]
    return None if not len(i) else int(M["step"][i[0]] - t0)


def mean3(names):
    v = [T(n) for n in names]
    if "missing" in v:
        return "missing", v
    return (float(np.mean(v)) if None not in v else None), v


fmt = lambda v: "never" if v is None else ("missing" if v == "missing" else f"{v:.0f}")
inf = lambda v: np.inf if v is None else v
out = ["# Per-base random draws for the transfer settings (POST HOC, Dec 5; src/v_prand_summary.py)", "",
       "T = steps from the edit to clean accuracy >= 0.95 (first crossing). Random (per base) = mean of 3 draws, a different",
       "subspace per base (seed 1000 j + 100 i + 10 s + r); a draw that never groks makes the mean 'never'. Seed-0 random = the",
       "original control, one draw shared by every base (shown for reference).", "",
       "| setting | run | T recipe | T no edit | T random, seed 0 (shared) | T random draws | T random, per base (mean of 3) |",
       "|---|---|---|---|---|---|---|"]
counts = []
for lab, pre in SETTINGS:
    c = dict(n=0, complete=0, rec_vs_new=0, new_vs_rest=0, rec_vs_old=0, old_vs_rest=0)
    for d in sorted(glob.glob(f"runs/{pre}*_rand0")):
        x = os.path.basename(d)[: -len("_rand0")]
        tr, tn, t0 = T(f"{x}_recipe"), T(f"{x}_restart"), T(f"{x}_rand0")
        m, v = mean3([f"{x}_prand{r}" for r in range(3)])
        out.append(f"| {lab} | {x.replace(pre, '')} | {fmt(tr)} | {fmt(tn)} | {fmt(t0)} | {', '.join(fmt(a) for a in v)} | {fmt(m)} |")
        c["n"] += 1
        if "missing" in (tr, tn, t0, m):
            continue
        c["complete"] += 1
        c["rec_vs_new"] += inf(tr) < inf(m)
        c["new_vs_rest"] += inf(m) < inf(tn)
        c["rec_vs_old"] += inf(tr) < inf(t0)
        c["old_vs_rest"] += inf(t0) < inf(tn)
    counts.append((lab, c))
out += ["", "## Counts per setting (descriptive; out of the runs with every condition present)", "",
        "| setting | runs complete | recipe sooner than random, per base (mean of 3) | random, per base, sooner than no edit | "
        "recipe sooner than random, seed 0 | random, seed 0, sooner than no edit |", "|---|---|---|---|---|---|"]
for lab, c in counts:
    k = c["complete"]
    out.append(f"| {lab} | {k} of {c['n']} | {c['rec_vs_new']}/{k} | {c['new_vs_rest']}/{k} | {c['rec_vs_old']}/{k} | {c['old_vs_rest']}/{k} |")
os.makedirs("notes", exist_ok=True)
open("notes/v_prand.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
