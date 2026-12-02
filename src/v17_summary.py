"""Rule 21 summary (v17, factorial cuts E x U x O x I). Reads runs/ct17_*; noise band from the ct14/ct restarts.
    python src/v17_summary.py      # -> notes/v17_rule21.md
Definitions and pass mark: notes/pipeline.md rule 21 (fixed before any v17 run).
T = clean grok step - start step (steps after the cut). Log scale = natural log of T.
"""

import itertools, json, os
import numpy as np

INF = float("inf")
BASES = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
FAC = "EUOI"
CONDS = ["".join(b) for b in itertools.product("01", repeat=4)]


def T(name):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/metrics.npz"):
        return None
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    t0 = json.load(open(f"{d}/config.json"))["start_step"]
    return float(M["step"][np.argmax(a >= 0.95)] - t0) if (a >= 0.95).any() else INF


FPREFIX = os.environ.get("FX_PREFIX", "ct17")
STARTS = tuple(float(x) for x in os.environ.get("FX_STARTS", "0.5 0.8").split())
FOUT = os.environ.get("FX_OUT", "notes/v17_rule21.md")


def fx(base, f, c):
    return T(f"{FPREFIX}_{base}_f{f}_fx_{c}")


def band_log(base, f):
    rs = []
    for pre, c in (
        ("ct", "restart"),
        ("ct14", "restart_rep"),
        ("ct14", "restart_p1"),
        ("ct14", "restart_p2"),
        ("ct14", "restart_p3"),
    ):
        r = T(f"{pre}_{base}_f{f}_{c}")
        if r is None or r == INF:
            return None
        rs.append(r)
    return float(np.log(max(rs)) - np.log(min(rs)))


def interaction(base, f, x, y, log=True, others=None):
    """x by y interaction; others = dict of the remaining factors' levels (None = average over them)."""
    ix, iy = FAC.index(x), FAC.index(y)
    rest = [i for i in range(4) if i not in (ix, iy)]
    vals = []
    for lv in itertools.product("01", repeat=2):
        if others is not None and any(others[FAC[i]] != v for i, v in zip(rest, lv)):
            continue
        cell = {}
        for a, b in itertools.product("01", repeat=2):
            c = ["0"] * 4
            c[ix], c[iy] = a, b
            for i, v in zip(rest, lv):
                c[i] = v
            t = fx(base, f, "".join(c))
            if t is None or t == INF:
                return None
            cell[a + b] = np.log(t) if log else t
        vals.append(cell["11"] - cell["10"] - cell["01"] + cell["00"])
    return float(np.mean(vals))


def main_effect(base, f, x):
    ix = FAC.index(x)
    d = []
    for c in CONDS:
        if c[ix] == "1":
            t1, t0 = fx(base, f, c), fx(base, f, c[:ix] + "0" + c[ix + 1 :])
            if t1 is None or t0 is None or INF in (t1, t0):
                return None
            d.append(np.log(t1) - np.log(t0))
    return float(np.mean(d))


out = [
    "# Rule 21 (v17): factorial cuts, E (W_E Fourier) x U (W_U 2K) x O (W_out 2K) x I (W_in 2K)",
    "",
    "T = steps from the cut to the clean grok. Interaction > 0 = REDUNDANT (together they save less than the product",
    "of their separate savings on the log scale; less than the sum in raw steps). < 0 = synergy.",
    "",
]
off = {"O": "0", "I": "0"}
rows = []
ok = n = nf = 0
for b in BASES:
    il, ir, bl = interaction(b, 0.5, "E", "U", True, off), interaction(b, 0.5, "E", "U", False, off), band_log(b, 0.5)
    cells = [fx(b, 0.5, c) for c in ("0000", "1000", "0100", "1100")]
    if None in cells:
        continue
    n += 1
    if il is None:
        nf += 1
    elif il > 0:
        ok += 1
    rows.append((b, cells, il, ir, bl))
verdict = "PASS" if n == 6 and ok >= 4 else ("FAIL" if n == 6 else "incomplete")
out += [
    "## PRIMARY: E x U interaction at start 0.5 (O, I off), log scale > 0 (redundant) in >= 4 of 6",
    "",
    f"Redundant in {ok}/{n} (runs with a condition that never groks: {nf}, counted as not passing) -> **{verdict}**",
    "",
    "| base | T none | T E | T U | T E+U | I_EU log | I_EU raw steps | log noise band | beyond band? |",
    "|---|---|---|---|---|---|---|---|---|",
]
fm = lambda x: "-" if x is None else ("never" if x == INF else f"{x:.0f}")
for b, cells, il, ir, bl in rows:
    beyond = "-" if il is None or bl is None else ("yes" if abs(il) > bl else "no")
    out.append(
        f"| {b} | " + " | ".join(fm(c) for c in cells) + f" | {'-' if il is None else f'{il:+.3f}'} | "
        f"{'-' if ir is None else f'{ir:+.0f}'} | {'-' if bl is None else f'{bl:.3f}'} | {beyond} |"
    )
for f in STARTS:
    out += [
        "",
        f"## Secondary, start {f}: main effects (mean change in log T when the cut is on; negative = sooner)",
        "",
        "| base | " + " | ".join(FAC) + " |",
        "|---|---|---|---|---|",
    ]
    for b in BASES:
        out.append(
            f"| {b} | " + " | ".join("-" if (m := main_effect(b, f, x)) is None else f"{m:+.3f}" for x in FAC) + " |"
        )
    prs = list(itertools.combinations(FAC, 2))
    out += [
        "",
        f"Two-way interactions, log scale, averaged over the other two factors (> 0 redundant), start {f}:",
        "",
        "| base | " + " | ".join(x + "x" + y for x, y in prs) + " |",
        "|---|" + "---|" * len(prs),
    ]
    for b in BASES:
        out.append(
            f"| {b} | "
            + " | ".join("-" if (v := interaction(b, f, x, y)) is None else f"{v:+.3f}" for x, y in prs)
            + " |"
        )
out += [
    "",
    "## All T values (steps after the cut)",
    "",
    "| base | start | " + " | ".join(CONDS) + " |",
    "|---|---|" + "---|" * 16,
]
for f in STARTS:
    for b in BASES:
        out.append(f"| {b} | {f} | " + " | ".join(fm(fx(b, f, c)) for c in CONDS) + " |")
open(FOUT, "w").write("\n".join(out) + "\n")
print("\n".join(out[:20]))
