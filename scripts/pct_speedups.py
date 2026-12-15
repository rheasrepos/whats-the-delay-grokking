"""Percent speedups re-expressed from saved notes tables (Dec 10, presentation units; see notes/pipeline.md).

    python scripts/pct_speedups.py   # -> notes/pct_speedups.md
"""
import re, statistics as st

def rows(path):
    out = []
    for line in open(path):
        if line.startswith("| zp"):
            out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out

def num(s):
    m = re.match(r"\s*(never|\d+)", s)
    return None if m is None or m.group(1) == "never" else int(m.group(1))

def rng(v):
    v = [x for x in v if x is not None]
    return f"{min(v):.0f} to {max(v):.0f} (median {st.median(v):.0f})" if v else "n/a"

L = ["# Percent speedups (POST HOC, presentation units; scripts/pct_speedups.py)", "",
     "Definitions: notes/pipeline.md, Dec 10. Re-expressed from the notes tables named in each section.", ""]

# 1. Edit vs restart, and controls (v47 has we_four, wrong mean, random mean, restart per base x start)
L += ["## W_E edit and controls vs restart (notes/v47_rule47a_rand.md)", "",
      "| start | own Fourier: % saved | own: fold faster | wrong Fourier: % saved | random subspace: % saved |", "|---|---|---|---|---|"]
v47 = [x for x in rows("notes/v47_rule47a_rand.md") if len(x) == 8 and x[1] in ("0.25", "0.5", "0.8")]
for s in ["0.25", "0.5", "0.8"]:
    r = [x for x in v47 if x[1] == s]
    own = [100 * (1 - num(x[2]) / num(x[7])) for x in r]
    fold = [num(x[7]) / num(x[2]) for x in r]
    wr = [100 * (1 - float(x[3]) / num(x[7])) for x in r]
    rd = [100 * (1 - float(x[5]) / num(x[7])) for x in r]
    L.append(f"| {s} | {rng(own)} | {min(fold):.1f}x to {max(fold):.1f}x (median {st.median(fold):.1f}x) | {rng(wr)} | {rng(rd)} |")
allown = [100 * (1 - num(x[2]) / num(x[7])) for x in v47]
L += ["", f"All 18 cells, own Fourier: {rng(allown)} percent of the restart's time saved.", ""]

# 2. Cut-then-train
L += ["## Cut-then-train vs restart (notes/cut_train.md)", "",
      "| start | cut | n | % of the restart's remaining time saved | slower in |", "|---|---|---|---|---|"]
ct = [x for x in rows("notes/cut_train.md") if "t_gen (step" in x[1]]
for s in ["0.5", "0.8"]:
    r = [x for x in ct if x[1].startswith(s)]
    for j, cut in [(4, "wu_val"), (5, "wout_val"), (6, "wu_2K")]:
        v = []
        for x in r:
            start = int(re.search(r"step (\d+)", x[1]).group(1))
            rest, c = int(x[3]), int(x[j])
            v.append(100 * (rest - c) / (rest - start))
        L.append(f"| {s} | {cut} | {len(v)} | {rng(v)} | {sum(1 for a in v if a < 0)}/{len(v)} |")
L.append("")

# 3. Hold / zero
L += ["## Hold and zero vs restart: percent longer (v57_rule57E, v57z_rule57F, v57z8_zero80)", "",
      "| condition | percent longer than the restart | never reached |", "|---|---|---|"]
z = [x for x in rows("notes/v57z_rule57F.md") if re.match(r"\d+ /", x[1])]
for j, name in [(2, "key part held from 0.25"), (3, "random part held from 0.25 (shared draw)"),
                (4, "key part zeroed from 0.25"), (5, "random part zeroed from 0.25 (shared draw)")]:
    v = [100 * (num(x[j]) / num(x[1]) - 1) if num(x[j]) is not None else None for x in z]
    L.append(f"| {name} | {rng(v)} | {sum(1 for a in v if a is None)}/{len(v)} |")
z8 = [x for x in rows("notes/v57z8_zero80.md") if re.match(r"\d+ /", x[2])]
v = [100 * (num(x[3]) / num(x[2]) - 1) for x in z8]
L.append(f"| key part zeroed from 0.8 | {rng(v)} | 0/{len(v)} |")
for k, j in enumerate([4, 5, 6]):
    v = [100 * (num(x[j]) / num(x[2]) - 1) for x in z8]
    L.append(f"| random part zeroed from 0.8, draw r{k} | {rng(v)} | 0/{len(v)} |")
L.append("")
open("notes/pct_speedups.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
