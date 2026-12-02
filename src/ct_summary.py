"""Rule 16 summary: clean-pair grok step after cut-then-train vs the restart control. Writes notes/cut_train.md."""

import glob, os, re
import numpy as np

rows = {}
# v10: env overrides; the default now globs ct_zp* (= every rule-16 run) so Nanda-match runs never enter cut_train.md.
CT_GLOB = os.environ.get("CT_GLOB", "runs/ct_zp*")
OUT_MD = os.environ.get("OUT_MD", "notes/cut_train.md")
for d in sorted(glob.glob(CT_GLOB)):
    if not os.path.exists(f"{d}/metrics.npz"):
        continue
    m = re.match(r"ct_(\S+)_f([\d.]+)_(\w+)$", os.path.basename(d))
    M = np.load(f"{d}/metrics.npz")
    g = M["step"][np.argmax(M["test_acc_clean"] >= 0.95)] if (M["test_acc_clean"] >= 0.95).any() else np.nan
    rows.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = (
        float(g),
        float(M["step"][0]),
        float(M["test_acc_clean"][0]),
    )
out = [
    "# Cut-then-train (src/ct_summary.py, rule 16)",
    "",
    "Clean-pair grok step (first eval with clean test acc >= 0.95).",
    "",
    "| base run | start | original run | restart | wu_val | wout_val | wu_2K | clean acc right after the cut (restart / wu_val / wout_val / wu_2K) |",
    "|---|---|---|---|---|---|---|---|",
]
diffs = {}
for (base, f), r in sorted(rows.items()):
    L = np.load(f"runs/{base}/laser.npz")
    st = L["step"]
    orig = float(st[np.argmax(L["base_acc/tc"] >= 0.95)])
    cells = []
    for c in ("restart", "wu_val", "wout_val", "wu_2K"):
        g = r.get(c, (np.nan,))[0]
        cells.append("-" if not np.isfinite(g) else f"{g:.0f}")
        if c != "restart" and c in r and "restart" in r:
            diffs.setdefault((f, c), []).append(r[c][0] - r["restart"][0])
    a0 = " / ".join(f"{r[c][2]:.3f}" if c in r else "-" for c in ("restart", "wu_val", "wout_val", "wu_2K"))
    out.append(
        f"| {base} | {f} t_gen (step {r.get('restart', (0, 0))[1]:.0f}) | {orig:.0f} | "
        + " | ".join(cells)
        + f" | {a0} |"
    )
out += [
    "",
    "## Cut minus restart (steps; negative = cut groks sooner)",
    "",
    "| start | cut | n | negative in | median | range |",
    "|---|---|---|---|---|---|",
]
for (f, c), v in sorted(diffs.items()):
    v = np.array(v)
    ok = np.isfinite(v)
    out.append(
        f"| {f} | {c} | {ok.sum()} | {(v[ok] < 0).sum()}/{ok.sum()} | {np.median(v[ok]) if ok.any() else np.nan:.0f} | "
        f"{np.min(v[ok]) if ok.any() else np.nan:.0f} to {np.max(v[ok]) if ok.any() else np.nan:.0f} |"
    )
open(OUT_MD, "w").write("\n".join(out) + "\n")
print("\n".join(out))
