"""Rule 46 summary (DESCRIPTIVE, no prediction): wrong-frequency projection vs the real Fourier cut (ct32 we_four) and
the restart (ct32 restart), same bases / starts / K.   python src/v46_summary.py -> notes/v46_rule46_wrongfreq.md
T = first evaluation with clean test accuracy >= 0.95 minus the start step; never within the budget -> 'never'.
Reported: T per draw, mean over the draws that grokked, how many draws grokked, T / T(we_four), and the frequencies kept
(read from each run's log). Counts use the mean over draws (never = slower than everything). No pass mark.
"""

import json, os, re
import numpy as np

BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return "missing"
    M = np.load(f"{d}/metrics.npz")
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    a = M["test_acc_clean"]
    i = np.where(a >= 0.95)[0]
    return None if not len(i) else int(M["step"][i[0]] - t0)


def freqs(name):
    try:
        m = re.search(r"kept WRONG frequencies (\[[^\]]*\]).*top-K was (\[[^\]]*\])", open(f"logs/{name}.log").read())
    except OSError:
        return "?", "?"
    return (m.group(1), m.group(2)) if m else ("?", "?")


fmt = lambda v: "never" if v is None else ("missing" if v == "missing" else str(v))
out = [
    "# Rule 46: wrong-frequency W_E projection (DESCRIPTIVE, no prediction; src/v46_summary.py)",
    "",
    "Comparisons are rule 32's runs (ct32 we_four, ct32 restart) at the same checkpoint and K.",
    "",
    "| base | start | top-K kept by the real cut | T we_four | wrong draws (freqs: T) | draws grokked | mean T wrong | mean / we_four | T restart |",
    "|---|---|---|---|---|---|---|---|---|",
]
cnt = {f: dict(n=0, within600=0, slower=0, faster_than_restart=0) for f in (0.25, 0.5, 0.8)}
for f in (0.25, 0.5, 0.8):
    for b in BASES:
        t4, tr = T(f"ct32_{b}_f{f}_we_four"), T(f"ct32_{b}_f{f}_restart")
        ws, cells, top = [], [], "?"
        for r in range(3):
            n = f"ct46_{b}_f{f}_we_fwrong{r}"
            v = T(n)
            wf, top = freqs(n)
            ws.append(v)
            cells.append(f"{wf}: {fmt(v)}")
        if "missing" in ws:
            out.append(f"| {b} | {f} | {top} | {fmt(t4)} | {'; '.join(cells)} | incomplete | | | {fmt(tr)} |")
            continue
        g = [v for v in ws if v is not None]
        mean = float(np.mean(g)) if len(g) == 3 else None
        c = cnt[f]
        c["n"] += 1
        if mean is not None and mean < 600:
            c["within600"] += 1
        if isinstance(t4, int) and (mean is None or mean > t4):
            c["slower"] += 1
        if isinstance(tr, int) and mean is not None and mean < tr:
            c["faster_than_restart"] += 1
        ratio = f"{mean / t4:.2f}" if (mean is not None and isinstance(t4, int) and t4 > 0) else "-"
        out.append(
            f"| {b} | {f} | {top} | {fmt(t4)} | {'; '.join(cells)} | {len(g)}/3 | {fmt(None if mean is None else round(mean))} | {ratio} | {fmt(tr)} |"
        )
out += ["", "## Counts (descriptive; mean over the 3 draws, a draw that never groks makes the mean 'never')", ""]
for f, c in cnt.items():
    out.append(
        f"- start {f}: of {c['n']} bases, wrong-frequency mean T < 600 in {c['within600']}; slower than the real "
        f"Fourier cut in {c['slower']}; sooner than the restart in {c['faster_than_restart']}"
    )
os.makedirs("notes", exist_ok=True)
open("notes/v46_rule46_wrongfreq.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
