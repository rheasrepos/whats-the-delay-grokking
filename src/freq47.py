"""Rule 47b (Nov 27; analysis of saved checkpoints, no training; DESCRIPTIVE): after a wrong-frequency edit (rule 46),
which frequencies does the finished circuit use?   python src/freq47.py -> notes/freq47.md   (needs torch; run on the Mac)

For every ct46 continuation, and for ct32 we_four at the same cells as a reference: at the continuation's LAST checkpoint
(1000 steps after its grok), the neuron-level key set as in rule 43 / key_check.py definition B: MLP neurons' 2-D Fourier
power per frequency gives a ranking; K_final = smallest K whose key-only ablation keeps clean accuracy within 0.01 of the
full model (uses clean test pairs: hindsight, analysis only). Compared with W (the wrong frequencies kept by the edit)
and O (W_E's original top K at the cut), both read from the run's log. Reported per run: K_final, keys, |keys & W| / K_final,
|keys & O| / K_final, share in neither. For we_four, W = O = the kept frequencies.
"""

import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config

torch.set_default_dtype(torch.float64)
BASES = [f"zp113_f03_tf_s{s}" for s in (3, 4, 5)] + [f"zp113_f03_wd3_s{s}" for s in (3, 4, 5)]


def mode_mask(p, keys):
    m = np.zeros((p, p), bool)
    m[0, 0] = True
    for k in keys:
        for s in (k, p - k):
            m[s, 0] = m[0, s] = True
            for t in (k, p - k):
                m[s, t] = True
    return m


@torch.no_grad()
def parts(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = model.blocks[0]
    r = model.embed(x) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = blk.attn(r, r, r, attn_mask=mask, need_weights=False)
    r = (r + a)[:, -1]
    return r, F.relu(blk.mlp_in(r))


@torch.no_grad()
def keys_B(model, p, xc, yc):
    r, n = parts(model, p)
    Fh = np.fft.fft2(n.numpy().reshape(p, p, -1), axes=(0, 1))
    P = (np.abs(Fh) ** 2).sum(2)
    pw = [P[mode_mask(p, [k]) & ~mode_mask(p, [])].sum() for k in range(1, p // 2 + 1)]
    order = (np.argsort(pw)[::-1] + 1).tolist()
    idx = (xc[:, 0] * p + xc[:, 1]).numpy()
    y = yc.numpy()
    out = lambda N: model.unembed(r + model.blocks[0].mlp_out(N)).numpy()
    full = float((out(n)[idx].argmax(1) == y).mean())
    for K in range(1, p // 2 + 1):
        N = np.real(np.fft.ifft2(Fh * mode_mask(p, order[:K])[:, :, None], axes=(0, 1))).reshape(p * p, -1)
        if float((out(torch.tensor(N))[idx].argmax(1) == y).mean()) >= full - 0.01:
            return sorted(order[:K])
    return sorted(order)


def clean(d, p):
    S = np.load(f"{d}/split.npz")
    itr, ite = S["idx_train"], S["idx_test"]
    in_tr = np.zeros(p * p, bool)
    in_tr[itr] = True
    i = ite[~in_tr[(ite % p) * p + ite // p]]
    return torch.tensor(np.stack([i // p, i % p, np.full(len(i), p)], 1)), torch.tensor((i // p + i % p) % p)


def logged(name):
    t = open(f"logs/{name}.log").read()
    m = re.search(r"kept WRONG frequencies (\[[^\]]*\]).*top-K was (\[[^\]]*\])", t)
    if m:
        return json.loads(m.group(1)), json.loads(m.group(2))
    m = re.search(r"fourier w_e: frequencies (\[[^\]]*\])", t)
    k = json.loads(m.group(1))
    return k, k


rows, agg = [], {}
for f in (0.25, 0.5, 0.8):
    for b in BASES:
        for cond in ["we_four"] + [f"we_fwrong{r}" for r in range(3)]:
            name = f"ct32_{b}_f{f}_we_four" if cond == "we_four" else f"ct46_{b}_f{f}_{cond}"
            d = f"runs/{name}"
            if not os.path.exists(f"{d}/metrics.npz"):
                rows.append(f"| {name} | missing |||||||")
                continue
            cfg = json.load(open(f"{d}/config.json"))
            p = cfg["p"]
            model = make_model_from_config(cfg, p).double().eval()
            last = max(int(re.findall(r"ckpt_(\d+)", q)[0]) for q in glob.glob(f"{d}/ckpt_*.pt"))
            model.load_state_dict(
                {k: v.double() for k, v in torch.load(f"{d}/ckpt_{last}.pt", map_location="cpu").items()}
            )
            W, O = logged(name)
            xc, yc = clean(d, p)
            keys = keys_B(model, p, xc, yc)
            K = len(keys)
            sw, so = len(set(keys) & set(W)) / K, len(set(keys) & set(O)) / K
            sn = len(set(keys) - set(W) - set(O)) / K
            agg.setdefault(("we_four" if cond == "we_four" else "wrong", f), []).append((sw, so, sn))
            rows.append(f"| {name} | {last} | {W} | {O} | {K} | {keys} | {sw:.2f} | {so:.2f} | {sn:.2f} |")
            print(rows[-1], flush=True)
out = [
    "# Rule 47b: which frequencies does the circuit use after the edit? (DESCRIPTIVE; src/freq47.py)",
    "",
    "Keys = neuron-level definition-B key set at the continuation's last checkpoint. W = frequencies kept by the edit,",
    "O = W_E's original top K at the cut (for we_four, W = O).",
    "",
    "| run | last ckpt | W (kept) | O (original top K) | K_final | keys | share in W | share in O | share in neither |",
    "|---|---|---|---|---|---|---|---|---|",
] + rows
out += ["", "## Medians per condition and start (share of final keys in W / in O / in neither)", ""]
for (c, f), v in sorted(agg.items()):
    a = np.array(v)
    out.append(
        f"- {c}, start {f}: {np.median(a[:, 0]):.2f} / {np.median(a[:, 1]):.2f} / {np.median(a[:, 2]):.2f} (n = {len(v)})"
    )
open("notes/freq47.md", "w").write("\n".join(out) + "\n")
print("\n".join(out[-8:]))
