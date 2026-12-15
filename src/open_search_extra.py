"""EXPLORATORY add-on to src/open_search.py (Nov 17, Rhea's request): training-objective markers at every saved
checkpoint of the 12 base runs. Recomputed from the saved weights; nothing is trained.

    python src/open_search_extra.py          # -> runs/<r>/open_search_extra.npz

Per checkpoint:
  grad/norm     norm of the gradient of the full-batch training loss (cross-entropy on the run's own training pairs,
                float32, as in training) over all trainable parameters: how hard the loss is pushing at that moment.
                AdamW's update also depends on its moment estimates, which were not saved, so this is the raw gradient.
  bias/b_in     norm of the MLP input bias          bias/b_out   norm of the MLP output bias
  wd/sqnorm     sum of squared trainable parameters, the quantity weight decay shrinks (the decay term of the
                objective is proportional to it)
"""

import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from groups import make_group
from data import make_dataset

RUN_GLOBS = os.environ.get("RUN_GLOBS", "runs/zp113_f03_* runs/zp97_f03_*").split()


def run(d):
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    G = make_group(cfg.get("group", "zp"), p)
    D = make_dataset(G, cfg["train_frac"], cfg["seed"])
    x, y = D["x_train"], D["y_train"]
    model = make_model_from_config(cfg, G.n)
    files = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda f: int(re.findall(r"ckpt_(\d+)", f)[0]))
    out = {k: [] for k in ["step", "grad/norm", "bias/b_in", "bias/b_out", "wd/sqnorm"]}
    for f in files:
        model.load_state_dict(torch.load(f, map_location="cpu"))
        model.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        ps = [q for q in model.parameters() if q.requires_grad]
        out["step"].append(int(re.findall(r"ckpt_(\d+)", f)[0]))
        out["grad/norm"].append(float(torch.sqrt(sum((q.grad**2).sum() for q in ps if q.grad is not None))))
        blk = model.blocks[0]
        out["bias/b_in"].append(float(blk.mlp_in.bias.norm()))
        out["bias/b_out"].append(float(blk.mlp_out.bias.norm()))
        out["wd/sqnorm"].append(float(sum((q.detach() ** 2).sum() for q in ps)))
    np.savez(f"{d}/open_search_extra.npz", **{k: np.array(v) for k, v in out.items()})
    print(f"{os.path.basename(d)}: {len(files)} checkpoints", flush=True)


if __name__ == "__main__":
    for d in [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]:
        if os.path.exists(f"{d}/open_search_extra.npz"):
            print(f"{os.path.basename(d)}: done already, skipped")
            continue
        run(d)
    print("ALL DONE")
