"""Rule 47a (v47, Nov 27; DESCRIPTIVE, no prediction - Rhea's choice): norm-matched random token projection of W_E at the
rule-32 / rule-46 checkpoints, with a DIFFERENT random subspace per base and draw.
Prints "name | command" lines for run_v47.sh.    python src/rand47_plan.py

Bases, starts, K, budget and 10-step evaluation as rule 32 (src/const_plan.py). Condition we_four_rand<r>, r = 0, 1, 2:
train.py mode rtok (constant + 2K random token directions, rescaled to the Fourier projection's norm) with draw seed
100 * i + 10 * s + r, where i = 0 for wd 1 (tf) and 1 for wd 3 bases and s = base seed, so no two bases share a subspace
(the old rand0 used seed 0 everywhere). 54 runs, prefix ct47. 0.5 first.
"""

import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from method_plan import share_curve, w_e, load_calib

BASES = [(f"zp113_f03_tf_s{s}", 1.0, s, 0) for s in (3, 4, 5)] + [(f"zp113_f03_wd3_s{s}", 3.0, s, 1) for s in (3, 4, 5)]
_, _, s_star = load_calib()
for f in (0.5, 0.25, 0.8):
    for b, wd, seed, i in BASES:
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
            name = f"ct47_{b}_f{f}_we_four_rand{r}"
            cmd = (
                f"python src/train.py --group zp --p {p} --train_frac 0.3 --wd {wd:g} --seed {seed} --steps {int(cfg['steps']) - t} "
                f"--init_from {d}/ckpt_{t}.pt --start_step {t} --eval_every 10 --save_ckpts ends --stop_after_grok 1000 "
                f"--no_trajectories --name {name} --cut w_e:{K}:rtok:{100 * i + 10 * seed + r}"
            )
            print(name, "|", cmd)
