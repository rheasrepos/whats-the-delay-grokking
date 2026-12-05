"""Helpers for the W_E zeroing tests (internal labels 57F, 57G; Dec 4; definitions in notes/pipeline.md, Dec 4 night).
The subspace bases are built with exactly the code train.py --hold_we uses, so the zeroed component and the held one match."""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from r57_common import ckpts, data, sd, keys_b


def basis(p, kind, keys):
    """p x 2K orthonormal basis over the token index: 'key' = cos/sin of keys (no constant), 'rand' = rand:<2K>:0."""
    c_ = np.arange(p)
    if kind == "key":
        cols = []
        for k_ in keys:
            for v_ in (np.cos(2 * np.pi * k_ * c_ / p), np.sin(2 * np.pi * k_ * c_ / p)):
                cols.append(v_ / np.linalg.norm(v_))
        return np.stack(cols, 1)
    Hb, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((p, 2 * len(keys))))
    return Hb


def hold_arg(kind, keys):
    return "key:" + ",".join(map(str, keys)) if kind == "key" else f"rand:{2 * len(keys)}:0"


def zeroed(state, p, H):
    """Copy of a state_dict with W_E's token rows' component in span(H) set to 0 (computed in float64)."""
    out = {k: v.clone() for k, v in state.items()}
    W = out["embed.weight"]
    W64 = W[:p].double()
    Ht = torch.tensor(H, dtype=torch.float64)
    W[:p] = (W64 - Ht @ (Ht.T @ W64)).to(W.dtype)
    return out


def base_info(b):
    """(cfg, p, model in float64 at the base's last checkpoint, keys (def B, sorted), (x, y), (xc, yc), sorted ckpt steps)."""
    d = f"runs/{b}"
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    model = make_model_from_config(cfg, p).double().eval()
    (x, y), (xc, yc) = data(d, p)
    cks = sorted(ckpts(d))
    model.load_state_dict(sd(ckpts(d)[cks[-1]]))
    return cfg, p, model, sorted(keys_b(model, p, xc, yc)), (x, y), (xc, yc), cks
