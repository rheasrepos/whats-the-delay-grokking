"""Rule 52 (Dec 1; DESCRIPTIVE): prediction agreement between a LASER-style cut of W_U and the key-frequency restriction.
    python src/agree52.py        # the 12 base runs -> notes/agree52.md   (torch; run on the Mac)

Same runs, checkpoints, K and key sets as Test 1 (src/test1_keyproj.py): at the checkpoint nearest 0.8 of the clean grok
and at the reference checkpoint, W_U is replaced by
  svd    its rank-2K SVD truncation (what laser.py does)
  key    its projection onto the cosine and sine directions of the run's K key frequencies over the output tokens
and predictions on the clean test pairs (swap not in training) are compared:
  agree(svd, key), agree(svd, uncut), agree(key, uncut) = share of clean pairs with the same predicted answer,
plus each model's clean accuracy. No pass mark.
"""

import glob, json, os, re, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from groups import make_group
from data import make_dataset

RUN_GLOBS = "runs/zp113_f03_* runs/zp97_f03_*".split()
KEYS = {}
for line in open("notes/key_check.md"):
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


rows = []
for d in [x for g in RUN_GLOBS for x in sorted(glob.glob(g))]:
    name = os.path.basename(d)
    if name not in KEYS or not os.path.exists(f"{d}/laser.npz"):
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
    x, y = D["x_test"][clean], D["y_test"][clean]
    L = np.load(f"{d}/laser.npz")
    st = L["step"]
    tg = float(st[np.argmax(L["base_acc/tc"] >= 0.95)])
    Fk = fourier_basis(p, key)
    for label, t in (("0.8 t_gen", int(st[np.argmin(abs(st - 0.8 * tg))])), ("reference", int(L["ref_step"]))):
        sd = torch.load(f"{d}/ckpt_{t}.pt", map_location="cpu")
        model = make_model_from_config(cfg, G.n)
        model.load_state_dict(sd)
        model.eval()
        W = sd["unembed.weight"].double().numpy()
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        pr = {}
        for nm, Wn in (("uncut", W), ("svd", (U[:, : 2 * K] * S[: 2 * K]) @ Vt[: 2 * K]), ("key", Fk @ (Fk.T @ W))):
            model.unembed.weight.data = torch.tensor(Wn, dtype=torch.float32)
            with torch.no_grad():
                pr[nm] = model(x).argmax(-1)
        ag = lambda a, b: float((pr[a] == pr[b]).float().mean())
        acc = lambda a: float((pr[a] == y).float().mean())
        rows.append(
            (
                name,
                label,
                t,
                K,
                ag("svd", "key"),
                ag("svd", "uncut"),
                ag("key", "uncut"),
                acc("uncut"),
                acc("svd"),
                acc("key"),
            )
        )
        print(rows[-1], flush=True)
out = [
    "# Rule 52: prediction agreement, rank-2K SVD cut of W_U vs key-frequency restriction (DESCRIPTIVE; src/agree52.py)",
    "",
    "Share of clean test pairs with the same predicted answer; accuracies on the same pairs.",
    "",
    "| run | checkpoint | step | K | agree svd-key | agree svd-uncut | agree key-uncut | acc uncut | acc svd | acc key |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
out += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | " + " | ".join(f"{v:.3f}" for v in r[4:]) + " |" for r in rows]
for lab in ("0.8 t_gen", "reference"):
    sel = [r for r in rows if r[1] == lab]
    if sel:
        out.append(
            f"\nMedian at {lab}: agree svd-key {np.median([r[4] for r in sel]):.3f}, svd-uncut {np.median([r[5] for r in sel]):.3f}, "
            f"key-uncut {np.median([r[6] for r in sel]):.3f}"
        )
open("notes/agree52.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[-3:]))
