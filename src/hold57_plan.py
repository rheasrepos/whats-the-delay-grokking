"""Rule 57E (Dec 4): plan the hold-subspace continuations. Prints "name | command" lines for run_v57.sh. torch (keys).

    python src/hold57_plan.py

Bases: the 6 fresh bases. Start: the ct32 f0.25 start (checkpoint nearest 0.25 of the base's clean grok, as
src/const_plan.py). Keys: definition B at the base's LAST checkpoint (hindsight). Conditions:
  hold_key   --hold_we key:<keys>        cos/sin of the keys over the token index (2K directions) held fixed
  hold_rand  --hold_we rand:<2K>:0       a random 2K-dim token-axis subspace held fixed
Everything else as the ct32 restart (same steps budget, 10-step evaluation, ends-only checkpoints, stop 1000 after grok).
The comparison run is the existing ct32_<base>_f0.25_restart.
"""
import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from r57_common import BASES, ckpts, data, sd, keys_b

WD = {"tf": 1.0, "wd3": 3.0}
for b in BASES:
    d = f"runs/{b}"
    if not os.path.exists(f"{d}/config.json"):
        continue
    cfg = json.load(open(f"{d}/config.json"))
    p, seed = cfg["p"], cfg["seed"]
    wd = cfg["wd"]
    M = np.load(f"{d}/metrics.npz")
    tg = float(M["step"][np.argmax(M["test_acc_clean"] >= 0.95)])
    cks = sorted(ckpts(d))
    t = min(cks, key=lambda c: abs(c - 0.25 * tg))
    ref = json.load(open(f"runs/ct32_{b}_f0.25_restart/config.json")) if os.path.exists(f"runs/ct32_{b}_f0.25_restart/config.json") else None
    assert ref is None or ref["start_step"] == t, f"{b}: start {t} differs from ct32 restart {ref['start_step']}"
    model = make_model_from_config(cfg, p).double().eval()
    _, (xc, yc) = data(d, p)
    model.load_state_dict(sd(ckpts(d)[cks[-1]]))
    keys = sorted(keys_b(model, p, xc, yc))
    for cond, hold in (("hold_key", "key:" + ",".join(map(str, keys))), ("hold_rand", f"rand:{2 * len(keys)}:0")):
        name = f"ct57_{b}_f0.25_{cond}"
        cmd = (f"python src/train.py --group zp --p {p} --train_frac 0.3 --wd {wd:g} --seed {seed} --steps {int(cfg['steps']) - t} "
               f"--init_from {d}/ckpt_{t}.pt --start_step {t} --eval_every 10 --save_ckpts ends --stop_after_grok 1000 "
               f"--no_trajectories --name {name} --hold_we {hold}")
        print(name, "|", cmd)
