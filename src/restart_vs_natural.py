"""Dec 15 (Rhea approved; reviewer's optimizer-reset question): restart T vs the base run's own remaining time.
Reads notes/two_timescale.md (written by src/two_timescale_fig.py). Ratio = restart T / (base clean grok step - edit step).
    python src/restart_vs_natural.py   -> notes/restart_vs_natural.md"""
import collections
R = collections.defaultdict(list)
for l in open("notes/two_timescale.md"):
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) < 7 or c[2] != "restart":
        continue
    try:
        T, N = float(c[5]), float(c[6])
    except ValueError:
        continue
    R[("seeds 0-2" if "noticed" in c[0] else "seeds 3-5", c[3])].append(T / N)
out = ["# Restart T / uninterrupted remaining steps (base clean grok step - edit step)", "",
       "| seeds | edit at | runs | min | median | max |", "|---|---|---|---|---|---|"]
for k in sorted(R):
    r = sorted(R[k]); n = len(r); med = (r[n // 2] + r[(n - 1) // 2]) / 2
    out.append(f"| {k[0]} | {k[1]} | {n} | {r[0]:.2f} | {med:.2f} | {r[-1]:.2f} |")
open("notes/restart_vs_natural.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
