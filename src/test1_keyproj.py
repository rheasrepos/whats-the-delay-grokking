"""Test 1 (EXPLORATORY, Nov 18): is "the best rank is above 2K" a subspace mismatch, or does the model need more
than the circuit ("insulation")?

    python src/test1_keyproj.py        # the 12 base runs -> notes/test1_keyproj.md

At the reference checkpoint and at the checkpoint nearest 0.8 of the clean grok step, W_U is replaced four ways and
clean test accuracy is measured (test pairs whose swap is not in training):
  uncut      W_U as trained
  svd_2K     top-2K singular directions of W_U (what laser.py does; the finished model misses ~1/3 of clean pairs)
  key_2K     W_U projected onto the cosine and sine directions of the run's K key frequencies over the OUTPUT tokens:
             W_U -> F_K F_K^T W_U  (an output-side version of Nanda et al.'s restriction; theirs also restricts over
             the inputs a, b)
  rnd_2K     the same projection onto K other frequencies drawn at random (seed 0), excluding the key ones
Reading (not a pass mark; this is exploratory): if key_2K keeps clean accuracy near uncut while svd_2K does not, the
extra rank is a subspace mismatch (SVD's top directions are not the circuit's). If key_2K also loses accuracy, the
model needs more than the key-frequency output directions, and "insulation" stays a live hypothesis.
"""

import glob, json, os, re, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from groups import make_group
from data import make_dataset
from versions import require_one_laser_version

RUN_GLOBS = os.environ.get("RUN_GLOBS", "runs/zp113_f03_* runs/zp97_f03_*").split()
KEYS = {}
for line in open(os.environ.get("KEY_MD", "notes/key_check.md")):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]


def fourier_basis(p, freqs):
    c = np.arange(p)
    cols = []
    for k in freqs:
        for v in (np.cos(2 * np.pi * k * c / p), np.sin(2 * np.pi * k * c / p)):
            cols.append(v / np.linalg.norm(v))
    return np.stack(cols, 1)


@torch.no_grad()
def clean_acc(model, x, y, clean):
    pred = model(x).argmax(-1)
    return float((pred[clean] == y[clean]).float().mean())


dirs = [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]
require_one_laser_version(dirs)
rows = []
for d in dirs:
    name = os.path.basename(d)
    if name not in KEYS:
        continue
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    key = KEYS[name]
    K = len(key)
    G = make_group(cfg.get("group", "zp"), p)
    D = make_dataset(G, cfg["train_frac"], cfg["seed"])
    itr, ite = D["idx_train"].numpy(), D["idx_test"].numpy()
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    clean = torch.tensor(~in_tr[(ite % p) * p + ite // p])
    x, y = D["x_test"], D["y_test"]
    L = np.load(f"{d}/laser.npz")
    st = L["step"]
    tg = float(st[np.argmax(L["base_acc/tc"] >= 0.95)])
    others = [k for k in range(1, (p - 1) // 2 + 1) if k not in key]
    rnd = list(np.random.default_rng(0).choice(others, K, replace=False))
    Fk, Fr = fourier_basis(p, key), fourier_basis(p, rnd)
    for label, t in (("0.8 t_gen", int(st[np.argmin(abs(st - 0.8 * tg))])), ("reference", int(L["ref_step"]))):
        sd = torch.load(f"{d}/ckpt_{t}.pt", map_location="cpu")
        model = make_model_from_config(cfg, G.n)
        model.load_state_dict(sd)
        model.eval()
        W = sd["unembed.weight"].double().numpy()
        res = {}
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        for nm, Wn in (
            ("uncut", W),
            ("svd_2K", (U[:, : 2 * K] * S[: 2 * K]) @ Vt[: 2 * K]),
            ("key_2K", Fk @ (Fk.T @ W)),
            ("rnd_2K", Fr @ (Fr.T @ W)),
        ):
            model.unembed.weight.data = torch.tensor(Wn, dtype=torch.float32)
            res[nm] = clean_acc(model, x, y, clean)
        rows.append((name, label, t, K, res))
        print(name, label, {k: round(v, 3) for k, v in res.items()}, flush=True)

out = [
    "# Test 1 (EXPLORATORY): key-frequency projection vs top-2K SVD of W_U (src/test1_keyproj.py)",
    "",
    "Clean test accuracy after replacing W_U. Definitions and reading in the script docstring.",
    "",
    "| run | checkpoint | step | K | uncut | svd_2K | key_2K | rnd_2K |",
    "|---|---|---|---|---|---|---|---|",
]
out += [
    f"| {n} | {lab} | {t} | {K} | " + " | ".join(f"{r[k]:.3f}" for k in ("uncut", "svd_2K", "key_2K", "rnd_2K")) + " |"
    for n, lab, t, K, r in rows
]
for lab in ("reference", "0.8 t_gen"):
    sel = [r for _, l, _, _, r in rows if l == lab]
    if sel:
        out.append(
            f"\nMedian at {lab}: "
            + ", ".join(f"{k} {np.median([r[k] for r in sel]):.3f}" for k in ("uncut", "svd_2K", "key_2K", "rnd_2K"))
        )
open("notes/test1_keyproj.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[-3:]))
