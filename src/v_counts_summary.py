"""Counts quoted in notes/project_status.md that no other script printed (Dec 4). numpy only; reads generated notes files.
    python src/v_counts_summary.py      # -> notes/v_counts.md

1. Best rank vs the predicted 2K (notes/recompute_k.md): a run counts as "above 2K" only if the validation-chosen best rank
   at the pre-grok peak is above 2K for all three output-side cuts (W_U, W_out, W_L), as fixed on Nov 16 (width rule (b)).
   Rows marked "excluded" are not counted.
2. Rest share at 0.8 of the grok (notes/neuron_q3.md): the rank-2K cut "reaches halfway" if its rest share is at most
   s(t) - 0.5 (s(t) - s(ref)), the Nov 13 criterion. Same count as the title of figures/checkin_rule15.png.
"""
import re

out = ["# Counts for the status table (src/v_counts_summary.py)", ""]
n = a = 0
for line in open("notes/recompute_k.md"):
    c = [x.strip() for x in line.split("|")]
    if len(c) > 5 and c[1].startswith("zp") and c[2].isdigit():
        k2, best = int(c[3]), [int(v) for v in re.findall(r"\d+", c[5])]
        n += 1
        a += all(b > k2 for b in best)
out.append(f"- Best rank above the predicted 2K for all three output-side cuts: {a} of {n} runs (notes/recompute_k.md).")
n = h = 0
for line in open("notes/neuron_q3.md"):
    c = [x.strip() for x in line.split("|")]
    if len(c) > 7 and c[2].startswith("0.8 t_gen"):
        s, cut, ref = float(c[3]), float(c[4]), float(c[6])
        n += 1
        h += cut <= s - 0.5 * (s - ref)
out.append(f"- Rank-2K cut reaches halfway from the uncut rest share to the end-of-training rest share at 0.8 of the grok: "
           f"{h} of {n} runs (notes/neuron_q3.md).")
open("notes/v_counts.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
