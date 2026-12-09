"""57F at the 0.8 start (Dec 7, POST HOC; definition in notes/pipeline.md, Dec 7): W_E's key part, or a random part of the
same size, set to 0 at 0.8 of the clean grok and kept at 0. Writes the zeroed starts and prints "name | command". torch.

    python src/zero80_plan.py

As src/zero57_plan.py and src/rand57_plan.py, with two changes only: the start is the ct32 f0.8 checkpoint (asserted equal
to ct32_<base>_f0.8_restart's start), and the random draws use rule 47a's seeds r = 0, 1, 2 (none shared across bases).
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, ckpts
from zero57_common import basis, hold_arg, zeroed, base_info, draw_seed

F = 0.8
for b in BASES:
    d = f"runs/{b}"
    if not os.path.exists(f"{d}/config.json"):
        continue
    cfg, p, _, keys, _, _, cks = base_info(b)
    M = np.load(f"{d}/metrics.npz")
    tg = float(M["step"][np.argmax(M["test_acc_clean"] >= 0.95)])
    t = min(cks, key=lambda c: abs(c - F * tg))
    rf = f"runs/ct32_{b}_f{F}_restart/config.json"
    ref = json.load(open(rf)) if os.path.exists(rf) else None
    assert ref is None or ref["start_step"] == t, f"{b}: start {t} differs from ct32 restart {ref['start_step']}"
    raw = torch.load(ckpts(d)[t], map_location="cpu")
    common = (f"python src/train.py --group zp --p {p} --train_frac 0.3 --wd {cfg['wd']:g} --seed {cfg['seed']} "
              f"--steps {int(cfg['steps']) - t} --start_step {t} --eval_every 10 --save_ckpts ends --stop_after_grok 1000 "
              f"--no_trajectories")
    conds = [("zero_key", "key", 0)] + [(f"zero_rand_r{r}", "rand", draw_seed(cfg, r)) for r in range(3)]
    for cond, kind, sd_ in conds:
        H = basis(p, kind, keys, sd_)
        Z = zeroed(raw, p, H)
        left = float((torch.tensor(H).T @ Z["embed.weight"][:p].double()).norm() / Z["embed.weight"][:p].double().norm())
        assert left < 1e-5, f"{b} {cond}: component not zeroed ({left})"
        start = f"{d}/zero80_{cond}_start.pt"
        torch.save(Z, start)
        name = f"ct57z8_{b}_f{F}_{cond}"
        print(name, "|", f"{common} --init_from {start} --name {name} --hold_we {hold_arg(kind, keys, sd_)}")
