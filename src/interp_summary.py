"""v13: barrier results at the neuron-level rank 2K, next to the earlier ones at the old output-axis k*.
    python src/interp_summary.py     # reads runs/<r>/interp.npz (new) and interp_oldk.npz (backup) -> notes/interp_2K.md
Barrier = max over alpha of [error(alpha) - ((1-alpha) error(start) + alpha error(end))] on clean test pairs
(Entezari et al. 2021 form), from a start checkpoint to the reference checkpoint. 'diff' = cut-start barrier minus
uncut-start barrier; a negative diff below -0.01 is counted as 'the cut start has a lower barrier'.
"""

import glob, os
import numpy as np

FR = ["0.5", "0.8", "0.9", "0.95"]
CUTS = ["w_out", "w_u"]
out = [
    "# Barriers at the neuron-level rank 2K (src/interp_summary.py, v13)",
    "",
    "Cut-start barrier minus uncut-start barrier (clean test error). Old = at the output-axis k* used before v13.",
    "",
    "| run | rank now (old) | frac | uncut barrier | W_out diff (old) | W_U diff (old) | start error: uncut / W_out / W_U |",
    "|---|---|---|---|---|---|---|",
]
D = {(f, c): [] for f in FR for c in CUTS}
n = 0
for d in sorted(glob.glob("runs/zp113_f03_*")) + sorted(glob.glob("runs/zp97_f03_*")):
    if not os.path.exists(f"{d}/interp.npz"):
        continue
    I = np.load(f"{d}/interp.npz")
    O = np.load(f"{d}/interp_oldk.npz") if os.path.exists(f"{d}/interp_oldk.npz") else None
    n += 1
    for f in FR:
        b0 = float(I[f"barrier/{f}/none"])
        cells = []
        for c in CUTS:
            dn = float(I[f"barrier/{f}/{c}"]) - b0
            D[(f, c)].append(dn)
            do = (float(O[f"barrier/{f}/{c}"]) - float(O[f"barrier/{f}/none"])) if O is not None else np.nan
            cells.append(f"{dn:+.3f} ({do:+.3f})")
        st = " / ".join(f"{float(I[f'err/{f}/{c}'][0]):.3f}" for c in ["none"] + CUTS)
        out.append(
            f"| {os.path.basename(d)} | {int(I['kstar'])} ({int(O['kstar']) if O is not None else '-'}) | {f} | {b0:.3f} | {cells[0]} | {cells[1]} | {st} |"
        )
out += [
    "",
    f"## Summary over {n} runs: cut-start barrier minus uncut-start barrier",
    "",
    "| frac | cut | lower by > 0.01 in | higher by > 0.01 in | median diff | range |",
    "|---|---|---|---|---|---|",
]
for (f, c), v in D.items():
    v = np.array(v)
    out.append(
        f"| {f} | {c} | {(v < -0.01).sum()}/{len(v)} | {(v > 0.01).sum()}/{len(v)} | {np.median(v):+.3f} | {v.min():+.3f} to {v.max():+.3f} |"
    )
open("notes/interp_2K.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
