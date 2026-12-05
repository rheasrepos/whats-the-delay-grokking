"""57F (Dec 4): plan the zero-and-hold continuations. Writes the zeroed start checkpoints and prints "name | command"
lines for run_v57z.sh. torch (keys).

    python src/zero57_plan.py

Start: the ct32 f0.25 start (asserted equal to the ct32 restart's start). Keys: definition B at the base's LAST checkpoint
(hindsight), as the 57E hold runs. The start checkpoint with W_E's component in the subspace set to 0 is saved as
runs/<base>/zero57_<key|rand>_start.pt; the run starts from it with --hold_we on the same basis, which keeps that component
at its starting value (0). Everything else as the ct32 restart / 57E hold runs.
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r57_common import BASES, ckpts
from zero57_common import basis, hold_arg, zeroed, base_info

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
    for kind in ("key", "rand"):
        H = basis(p, kind, keys)
        Z = zeroed(raw, p, H)
        left = float((torch.tensor(H).T @ Z["embed.weight"][:p].double()).norm() / Z["embed.weight"][:p].double().norm())
        assert left < 1e-5, f"{b} {kind}: component not zeroed ({left})"
        start = f"{d}/zero57_{kind}_start.pt"
        torch.save(Z, start)
        name = f"ct57z_{b}_f0.25_zero_{kind}"
        cmd = (f"python src/train.py --group zp --p {p} --train_frac 0.3 --wd {cfg['wd']:g} --seed {cfg['seed']} "
               f"--steps {int(cfg['steps']) - t} --init_from {start} --start_step {t} --eval_every 10 --save_ckpts ends "
               f"--stop_after_grok 1000 --no_trajectories --name {name} --hold_we {hold_arg(kind, keys)}")
        print(name, "|", cmd)
