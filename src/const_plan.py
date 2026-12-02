"""Rule 32 (v32): is the time from the W_E Fourier cut to the grok constant across cut times, on fresh seeds?
Prints "name | command" lines for run_v32.sh.    python src/const_plan.py

Bases: the rule-22 fresh seeds zp113_f03_{tf,wd3}_s3-5 (checkpoint every 100 steps). Starts: the checkpoint nearest
0.25, 0.5 and 0.8 of the base run's clean grok step. K: rule 22's spectrum-share rule (s* from notes/recipe_calib.md)
on W_E at that checkpoint. Conditions: we_four (w_e:K:fourier) and restart. Evaluation every 10 steps.
"""

import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recipe_plan import share_curve, w_e, load_calib

BASES = [(f"zp113_f03_tf_s{s}", 1.0, s) for s in (3, 4, 5)] + [(f"zp113_f03_wd3_s{s}", 3.0, s) for s in (3, 4, 5)]
_, _, s_star = load_calib()
for b, wd, seed in BASES:
    d = f"runs/{b}"
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    tg = float(M["step"][np.argmax(a >= 0.95)])
    cks = sorted(int(re.findall(r"ckpt_(\d+)", f)[0]) for f in glob.glob(f"{d}/ckpt_*.pt"))
    for f in (0.25, 0.5, 0.8):
        t = min(cks, key=lambda c: abs(c - f * tg))
        K = int(np.argmax(share_curve(w_e(f"{d}/ckpt_{t}.pt", p), p) >= s_star) + 1)
        for cond, cut in (("we_four", f"w_e:{K}:fourier"), ("restart", "")):
            name = f"ct32_{b}_f{f}_{cond}"
            cmd = (
                f"python src/train.py --group zp --p {p} --train_frac 0.3 --wd {wd:g} --seed {seed} --steps {int(cfg['steps']) - t} "
                f"--init_from {d}/ckpt_{t}.pt --start_step {t} --eval_every 10 --save_ckpts ends --stop_after_grok 1000 "
                f"--no_trajectories --name {name}" + (f" --cut {cut}" if cut else "")
            )
            print(name, "|", cmd)
