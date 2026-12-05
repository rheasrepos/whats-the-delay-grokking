"""Dec 5 (POST HOC; definition in notes/pipeline.md, Dec 5): random draws r = 1, 2 per base for the 57E hold and 57F
zeroing controls, rule 47a's seed scheme (zero57_common.draw_seed). Writes the zeroed starts and prints "name | command".

    python src/rand57_plan.py

Same start (asserted equal to the ct32 restart's), K (definition B at the base's last checkpoint), budget and settings as
src/hold57_plan.py and src/zero57_plan.py; only the random subspace's seed differs.
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, ckpts
from zero57_common import basis, hold_arg, zeroed, base_info, draw_seed

for b in BASES:
    d = f"runs/{b}"
    if not os.path.exists(f"{d}/config.json"):
        continue
    cfg, p, _, keys, _, _, cks = base_info(b)
    M = np.load(f"{d}/metrics.npz")
    tg = float(M["step"][np.argmax(M["test_acc_clean"] >= 0.95)])
    t = min(cks, key=lambda c: abs(c - 0.25 * tg))
    rf = f"runs/ct32_{b}_f0.25_restart/config.json"
    ref = json.load(open(rf)) if os.path.exists(rf) else None
    assert ref is None or ref["start_step"] == t, f"{b}: start {t} differs from ct32 restart {ref['start_step']}"
    raw = torch.load(ckpts(d)[t], map_location="cpu")
    common = (f"python src/train.py --group zp --p {p} --train_frac 0.3 --wd {cfg['wd']:g} --seed {cfg['seed']} "
              f"--steps {int(cfg['steps']) - t} --start_step {t} --eval_every 10 --save_ckpts ends --stop_after_grok 1000 "
              f"--no_trajectories")
    for r in (1, 2):
        sd_ = draw_seed(cfg, r)
        arg = hold_arg("rand", keys, sd_)
        name = f"ct57_{b}_f0.25_hold_rand_r{r}"
        print(name, "|", f"{common} --init_from {ckpts(d)[t]} --name {name} --hold_we {arg}")
        H = basis(p, "rand", keys, sd_)
        Z = zeroed(raw, p, H)
        left = float((torch.tensor(H).T @ Z["embed.weight"][:p].double()).norm() / Z["embed.weight"][:p].double().norm())
        assert left < 1e-5, f"{b} r{r}: component not zeroed ({left})"
        start = f"{d}/zero57_rand_r{r}_start.pt"
        torch.save(Z, start)
        name = f"ct57z_{b}_f0.25_zero_rand_r{r}"
        print(name, "|", f"{common} --init_from {start} --name {name} --hold_we {arg}")
