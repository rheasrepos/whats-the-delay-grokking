"""Figure provenance check (Dec 2, due diligence). Re-draws every figure in figures/ from the saved runs, in a
throw-away copy of the project, and compares each new PNG with the one in figures/ pixel by pixel.

    python scripts/check_figures.py            # numpy-only writers + torch writers that read caches (minutes)
    python scripts/check_figures.py --fast     # numpy-only writers (no torch)
    python scripts/check_figures.py --all      # also the slow ones: interp x12, laser x3 (nanda), bezier51, mode_conn
    python scripts/check_figures.py --recompute   # ignore the cached runs/<r>/*.npz results (recompute them too)

Nothing in the project is written except notes/check_figures.md. The copy lives in a temp folder:
  runs/<r>/ckpt_*.pt, config.json, metrics.npz, split.npz, trajectories.npz  -> links (written only by train.py)
  every other file in runs/<r>/ (cached analysis results)                     -> copied, so re-writes stay in the copy
  notes/, src/, scripts/, tools/ copied, figures/ empty, the rest of the project linked (only read by these scripts).
Verdicts: IDENTICAL = every pixel equal; CLOSE = same size, < 0.5% of pixels differ (usually text anti-aliasing);
DIFFERS = more than that, or a different size (a side-by-side PNG is written to the temp folder); NOT REDRAWN = the
writer did not produce it. DATED SNAPSHOT = kept on purpose (figures/README.md); its
_dec2 copy is checked against the redraw instead. Figures with no writer in this list are listed as NOT CHECKED, with the reason.
"""
import argparse, glob, os, shutil, subprocess, sys, tempfile, time
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RUNS12 = [f"runs/zp113_f03_{w}_s{s}" for w in ("tf", "wd0.3", "wd3") for s in (0, 1, 2)] + [
    f"runs/zp97_f03_tf_s{s}" for s in (0, 1, 2)
]
TRAIN_FILES = ("config.json", "metrics.npz", "split.npz", "trajectories.npz")
# (writer command, extra env, needs torch, slow)
JOBS = [
    (["src/aligned_fig.py"], {}, False, False),
    (["src/all_measures_fig.py"], {}, False, False),
    (["src/checkin_figs.py"], {}, False, False),
    (["src/dynamics_scan.py"], {}, False, False),
    (["src/figs_report.py"], {}, False, False),
    (["src/laser_run_fig.py"], {}, False, False),
    (["src/open_search_rsa.py"], {}, False, False),
    (["src/open_search_rsa.py"], {"HOLDOUT": "1"}, False, False),
    (["src/open_search_spikes.py"], {}, False, False),
    (["src/open_search_spikes.py"], {"POST_MEM": "1"}, False, False),
    (["src/open_search_spikes.py"], {"HOLDOUT": "1", "POST_MEM": "1"}, False, False),
    (["src/posthoc_checks.py"], {}, False, False),
    (["src/rule15_time_fig.py"], {}, False, False),
    (["src/transition_fig.py"], {}, False, False),
    (["src/two_timescale_fig.py"], {}, False, False),
    (["src/summary_figs.py"] + RUNS12[:3] + ["--exclude-k", "1"], {}, False, False),
    (["src/holdzero_fig.py"], {}, False, False),  # Dec 12: added (numpy writer, was not in JOBS)
    (["src/pathviews_figs.py"], {}, False, False),  # Dec 12: added (numpy writer, was not in JOBS)
    (["src/barlow_r.py"], {}, True, False),
    (["src/filmstrip_fig.py"], {}, True, False),
    (["src/jlens48.py"], {}, True, False),
    (["src/laser_timing.py"], {}, True, False),
    (["src/postcut_trace.py"], {}, True, False),
    (["src/sharpness.py"], {}, True, False),
    (["src/svdirs54.py"], {}, True, False),
    (["src/we_stat_vs_T.py"], {}, True, False),
    (["src/spectra.py"] + RUNS12, {}, True, False),  # as run_v11.sh: all 12 runs, so spectra_all.png keeps every run
    (["src/mode_conn.py"], {}, True, True),
    (["src/bezier51.py"], {}, True, True),
    (["src/grad57.py"], {}, True, False),  # Dec 4 figures
    (["src/landscape57.py", "D"], {}, True, False),  # A (1.5 h) and B (40 min) are not redrawn by the check
] + [(["src/laser.py", f"runs/nanda113_f03_s{s}"], {}, True, True) for s in (0, 1, 2)]
DATED = {  # kept on purpose as dated snapshots (figures/README.md); the redraw is checked against the _dec2 copy
    **{f"zp113_f03_wd{w}_s{s}_laser_2K.png": "Nov 17 blinded hold-out version" for w in ("0.3", "3") for s in (0, 1, 2)},
    "dynamics_scan.png": "Nov 24 snapshot (966 runs)",
    "open_search_spikes_explore.png": "Nov 17 06:56, before that day's code extension",
}
NOT_CHECKED = {"pythia_edit.png": "src/pythia_edit.py downloads Pythia checkpoints; re-run by hand if needed"}
CACHES = ("barlow_r.npz", "laser_timing.npz", "sharpness.npz", "postcut_trace.npz", "jlens48.npz", "spectra.npz")


def interp_jobs():
    """As run_v13_interp.sh: interp.py at rank 2K, K from notes/key_check.md."""
    out = []
    for line in open(os.path.join(ROOT, "notes/key_check.md")):
        c = [x.strip() for x in line.split("|")]
        if len(c) > 5 and (c[1].startswith("zp113") or c[1].startswith("zp97")) and c[2].startswith("ref "):
            out.append((["src/interp.py", f"runs/{c[1]}", "--k", str(2 * int(c[4]))], {}, True, True))
    return out


def sandbox(recompute):
    tmp = tempfile.mkdtemp(prefix="check_figures_")
    for e in os.listdir(ROOT):
        if e in ("runs", "notes", "figures", ".git", "src", "scripts", "tools"):
            continue
        os.symlink(os.path.join(ROOT, e), os.path.join(tmp, e))
    # copied, not linked: several writers locate the project from their own path (src/../figures), and a linked src/
    # would send those writes back into the real project
    for e in ("notes", "src", "scripts", "tools"):
        shutil.copytree(os.path.join(ROOT, e), os.path.join(tmp, e), ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(os.path.join(tmp, "figures"))
    for d in glob.glob(os.path.join(ROOT, "runs", "*")):
        nd = os.path.join(tmp, "runs", os.path.basename(d))
        os.makedirs(nd)
        for f in os.listdir(d):
            src = os.path.join(d, f)
            if f in TRAIN_FILES or f.startswith("ckpt_"):
                os.symlink(src, os.path.join(nd, f))
            elif recompute and f in CACHES:
                continue
            elif os.path.isdir(src):
                shutil.copytree(src, os.path.join(nd, f))
            else:
                shutil.copy2(src, os.path.join(nd, f))
    return tmp


def compare(a, b):
    A, B = np.asarray(Image.open(a).convert("RGB")), np.asarray(Image.open(b).convert("RGB"))
    if A.shape != B.shape:
        return "DIFFERS", f"size {A.shape[1]}x{A.shape[0]} vs {B.shape[1]}x{B.shape[0]}", None
    frac = float((A != B).any(2).mean())
    if frac == 0:
        return "IDENTICAL", "", None
    return ("CLOSE" if frac < 0.005 else "DIFFERS"), f"{100 * frac:.2f}% of pixels differ", np.concatenate([A, B], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    try:
        import torch  # noqa: F401

        has_torch = True
    except ImportError:
        has_torch = False
    jobs = JOBS + interp_jobs()
    jobs = [j for j in jobs if (not j[2] or (has_torch and not a.fast)) and (not j[3] or a.all)]
    tmp = sandbox(a.recompute)
    print(f"copy of the project: {tmp}", flush=True)
    log = []
    for cmd, env, _, _ in jobs:
        t0 = time.time()
        r = subprocess.run([sys.executable] + cmd, cwd=tmp, env=dict(os.environ, MPLBACKEND="Agg", **env),
                           capture_output=True, text=True)
        tag = " ".join(f"{k}={v}" for k, v in env.items()) + (" " if env else "") + " ".join(cmd)
        log.append(f"- `{tag}`: {'ok' if r.returncode == 0 else 'FAILED: ' + r.stderr.strip().splitlines()[-1][:150]} ({time.time() - t0:.0f}s)")
        print(log[-1], flush=True)
    rows, counts = [], {}
    os.makedirs(os.path.join(tmp, "diffs"))
    for f in sorted(glob.glob(os.path.join(ROOT, "figures", "*.png"))):
        b = os.path.basename(f)
        g = os.path.join(tmp, "figures", b.replace("_dec2.png", ".png"))
        if b in NOT_CHECKED:
            v, why = "NOT CHECKED", NOT_CHECKED[b]
        elif not os.path.exists(g):
            v, why = "NOT REDRAWN", "writer skipped (tier) or did not produce it"
        else:
            v, why, side = compare(f, g)
            if side is not None and v == "DIFFERS":
                Image.fromarray(side).save(os.path.join(tmp, "diffs", b))
                why += f" (saved {os.path.join(tmp, 'diffs', b)}: left = figures/, right = redrawn)"
        if b in DATED:
            v, why = "DATED SNAPSHOT", f"{DATED[b]}; differs from today's redraw by design ({why})"
        counts[v] = counts.get(v, 0) + 1
        rows.append(f"| {b} | {v} | {why} |")
    new = sorted(set(map(os.path.basename, glob.glob(os.path.join(tmp, "figures", "*.png"))))
                 - set(map(os.path.basename, glob.glob(os.path.join(ROOT, "figures", "*.png")))))
    out = ["# Figure provenance check (scripts/check_figures.py)", "",
           f"Tier: {'fast' if a.fast else 'all' if a.all else 'default'}; caches {'recomputed' if a.recompute else 'reused'}; torch {'yes' if has_torch else 'no'}.", "",
           "Summary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), "",
           "| figure | verdict | detail |", "|---|---|---|"] + rows
    out += ["", "Redrawn but not in figures/ (writers also re-make archived or never-kept figures): " + (", ".join(new) or "none"),
            "", "## Writers run", ""] + log
    open(os.path.join(ROOT, "notes/check_figures.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out[:6]))
    print(f"wrote notes/check_figures.md; the temp copy {tmp} can be deleted afterwards")


if __name__ == "__main__":
    main()
