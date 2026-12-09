"""Exact one-sided sign tests with Holm correction for the counts listed in notes/cited_counts.md (Dec 7; Rhea's choice).
numpy-free, standard library only.

    python src/signtests.py      # -> notes/signtests.md

p = P(X >= k), X ~ Binomial(n, 1/2). Holm: sort the m p-values ascending, adjusted p_(i) = max over j <= i of
min(1, (m - j + 1) p_(j)). The list of counts is read from notes/cited_counts.md; nothing is chosen here.
"""
import math, re

rows = []
for line in open("notes/cited_counts.md"):
    m = re.match(r"\| (\w+) \| (.+?) \| (\d+) \| (\d+) \| (.+?) \|$", line.strip())
    if m and m.group(1) != "id":
        rows.append((m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5)))
p = {r[0]: sum(math.comb(r[3], i) for i in range(r[2], r[3] + 1)) / 2 ** r[3] for r in rows}
order = sorted(rows, key=lambda r: p[r[0]])
M, adj, run = len(rows), {}, 0.0
for i, r in enumerate(order):
    run = max(run, min(1.0, (M - i) * p[r[0]]))
    adj[r[0]] = run
out = ["# Sign tests for the cited counts (src/signtests.py; list fixed in notes/cited_counts.md)", "",
       f"{M} counts. p = P(X >= k), X ~ Binomial(n, 1/2), one-sided in the stated direction; Holm-adjusted across all {M}.",
       "Smallest possible p: 1/8 for n = 3, 1/64 for n = 6, 1/4096 for n = 12.", "",
       "| id | claim | k/n | p | Holm-adjusted p | source |", "|---|---|---|---|---|---|"]
out += [f"| {r[0]} | {r[1]} | {r[2]}/{r[3]} | {p[r[0]]:.4f} | {adj[r[0]]:.4f} | {r[4]} |" for r in rows]
out += ["", f"Holm-adjusted p < 0.05: {sum(v < 0.05 for v in adj.values())} of {M}."]
open("notes/signtests.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
