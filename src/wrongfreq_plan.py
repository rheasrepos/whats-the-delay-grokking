"""Rule 46 (v46, Nov 27; DESCRIPTIVE, no prediction - Rhea's choice): wrong-frequency Fourier projection of W_E.
Prints "name | command" lines for run_v46.sh.    python src/wrongfreq_plan.py

Same bases, starts, K, budget and evaluation as rule 32 (src/const_plan.py), so ct32 we_four and restart are the
comparisons: fresh seeds zp113_f03_{tf,wd3}_s3-5; checkpoint nearest 0.25 / 0.5 / 0.8 of the base run's clean grok;
K by rule 22's s* share rule on W_E at that checkpoint. Condition we_fwrong<r> (r = 0, 1, 2): W_E's token rows projected
onto the constant + cos/sin of K frequencies drawn at random (draw seed r) from those NOT among W_E's top K at the cut,
rescaled to the Frobenius norm of the real Fourier projection (train.py mode fwrong). 54 runs, evaluation every 10 steps.
"""

import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recipe_plan import share_curve, w_e, load_calib

BASES = [(f"zp113_f03_tf_s{s}", 1.0, s) for s in (3, 4, 5)] + [(f"zp113_f03_wd3_s{s}", 3.0, s) for s in (3, 4, 5)]
_, _, s_star = load_calib()
for f in (0.5, 0.25, 0.8):  # 0.5 first
    for b, wd, seed in BASES:
        d = f"runs/{b}"
        cfg = json.load(open(f"{d}/config.json"))
        p = cfg["p"]
        M = np.load(f"{d}/metrics.npz")
        a = M["test_acc_clean"]
        tg = float(M["step"][np.argmax(a >= 0.95)])
        cks = sorted(int(re.findall(r"ckpt_(\d+)", q)[0]) for q in glob.glob(f"{d}/ckpt_*.pt"))
        t = min(cks, key=lambda c: abs(c - f * tg))
        K = int(np.argmax(share_curve(w_e(f"{d}/ckpt_{t}.pt", p), p) >= s_star) + 1)
        for r in range(3):
            name = f"ct46_{b}_f{f}_we_fwrong{r}"
            cmd = (
                f"python src/train.py --group zp --p {p} --train_frac 0.3 --wd {wd:g} --seed {seed} --steps {int(cfg['steps']) - t} "
                f"--init_from {d}/ckpt_{t}.pt --start_step {t} --eval_every 10 --save_ckpts ends --stop_after_grok 1000 "
                f"--no_trajectories --name {name} --cut w_e:{K}:fwrong:{r}"
            )
            print(name, "|", cmd)
