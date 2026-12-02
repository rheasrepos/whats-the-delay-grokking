"""Rule 35 (v35): multiplication Z_113^* with the RIGHT basis. Prints "name | command" lines for run_v34.sh.
    python src/mult_plan.py

Bases: zpmul113_f03_{tf,wd3}_s0-2 (rule 28; checkpoint every 100). Start: checkpoint nearest 0.5 of the base's clean grok.
K per basis by rule 22's spectrum-share rule (s* from notes/recipe_calib.md) on that basis's spectrum of W_E's token rows:
  we_logfour   W_E onto constant + top-K_log frequencies over the DISCRETE LOG of the token (generator 3)
  we_logrand0  constant + 2 K_log random directions, rescaled to we_logfour's norm (seed 0)
  we_four      the index-Fourier projection with K_idx (as rule 28's recipe)
Evaluation every 10 steps.
"""

import glob, json, re, sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recipe_plan import share_curve, w_e, load_calib

_, _, s_star = load_calib()
P = 113
g = 3
perm = np.array([pow(g, l, P) - 1 for l in range(P - 1)])
for b, wd, seed in [(f"zpmul113_f03_tf_s{s}", 1.0, s) for s in (0, 1, 2)] + [
    (f"zpmul113_f03_wd3_s{s}", 3.0, s) for s in (0, 1, 2)
]:
    d = f"runs/{b}"
    cfg = json.load(open(f"{d}/config.json"))
    M = np.load(f"{d}/metrics.npz")
    a = M["test_acc_clean"]
    tg = float(M["step"][np.argmax(a >= 0.95)])
    cks = sorted(int(re.findall(r"ckpt_(\d+)", f)[0]) for f in glob.glob(f"{d}/ckpt_*.pt"))
    t = min(cks, key=lambda c: abs(c - 0.5 * tg))
    W = w_e(f"{d}/ckpt_{t}.pt", P - 1)
    K_idx = int(np.argmax(share_curve(W, P - 1) >= s_star) + 1)
    K_log = int(np.argmax(share_curve(W[perm], P - 1) >= s_star) + 1)
    for cond, cut in (
        ("we_logfour", f"w_e:{K_log}:logfourier"),
        ("we_logrand0", f"w_e:{K_log}:logrtok:0"),
        ("we_four", f"w_e:{K_idx}:fourier"),
    ):
        name = f"ct35_{b}_f0.5_{cond}"
        print(
            name,
            "|",
            f"python src/train.py --group zpmul --p {P} --train_frac 0.3 --wd {wd:g} --seed {seed} --steps {int(cfg['steps']) - t} "
            f"--init_from {d}/ckpt_{t}.pt --start_step {t} --eval_every 10 --save_ckpts ends --stop_after_grok 1000 "
            f"--no_trajectories --name {name} --cut {cut}",
        )
