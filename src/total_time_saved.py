"""Dec 15 (Rhea's question): share of the base run's TOTAL steps to grok saved by the W_E Fourier edit.
Reads notes/two_timescale.md. t_gen = natural remaining / (1 - cut/t_gen); edited total = cut step + T after edit.
Saved share of total = 1 - (cut step + T_edit) / t_gen.  (cut/t_gen is read as printed, 2 decimals.)
    python src/total_time_saved.py  -> notes/total_time_saved.md"""
import collections
R = collections.defaultdict(list)
for l in open("notes/two_timescale.md"):
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) < 7 or c[2] != "we_four":
        continue
    try:
        f, T, N = float(c[4]), float(c[5]), float(c[6])
    except ValueError:
        continue
    tg = N / (1 - f); t0 = tg - N
    R[("seeds 0-2" if "noticed" in c[0] else "seeds 3-5", c[3])].append(1 - (t0 + T) / tg)
out = ["# Share of total steps to grok saved by the W_E Fourier edit (vs the base run's own grok step)", "",
       "| seeds | edit at | runs | min | median | max |", "|---|---|---|---|---|---|"]
for k in sorted(R):
    r = sorted(R[k]); n = len(r); med = (r[n // 2] + r[(n - 1) // 2]) / 2
    out.append(f"| {k[0]} | {k[1]} | {n} | {r[0]:.0%} | {med:.0%} | {r[-1]:.0%} |")
open("notes/total_time_saved.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
