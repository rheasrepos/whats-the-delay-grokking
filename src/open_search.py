"""EXPLORATORY open search (Nov 17, outside rules 1-18): many per-matrix and per-circuit measures at every saved
checkpoint of the 12 base runs. Nothing here is a test; it generates candidate patterns to be written down as a rule
and then checked on held-out runs (see src/open_search_summary.py).

    python src/open_search.py                    # all 12 base runs -> runs/<r>/open_search.npz
    RUN_GLOBS="runs/zp113_f03_tf_s0" python src/open_search.py

Reads saved checkpoints only (no training). Per checkpoint:
  For each matrix  w_e (token rows), pos, attn_q, attn_k, attn_v, attn_o, w_in, w_out, w_u, w_l (= W_U W_out,
  centered over outputs as in spectra.py):
      fro/<m>     Frobenius norm
      erank/<m>   effective rank, exp(entropy of s / sum s)  (Roy & Vetterli 2007)
      s1/<m>      top singular value
      srank/<m>   stable rank ||W||_F^2 / s1^2
  Fourier structure, computed from the CURRENT checkpoint only (no hindsight):
      four/w_e    share of the token embedding's non-constant energy in its 5 strongest frequencies
      four/w_u    same for the unembedding rows
      four/neur   share of the MLP neurons' non-constant 2-D Fourier energy over (a, b) in the 10 strongest modes
  HINDSIGHT (uses the end-of-training key set from notes/key_check.md; flagged with the hs/ prefix):
      hs/neur_key share of the neurons' non-constant 2-D Fourier energy in the key modes
  Behaviour:
      attn_ab     mean attention from '=' to the a and b positions (all heads, all p^2 inputs)
      dead        share of MLP neurons that are zero on every input
  Copied from saved files: clean test accuracy (laser.npz base_acc/tc), train accuracy (base_acc/tr), train and test
  loss (metrics.npz, all test pairs).
"""

import glob, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import make_model_from_config
from versions import require_one_laser_version

np.seterr(all="ignore")
RUN_GLOBS = os.environ.get("RUN_GLOBS", "runs/zp113_f03_* runs/zp97_f03_*").split()
KEY_MD = os.environ.get("KEY_MD", "notes/key_check.md")
MATS = ["w_e", "pos", "attn_q", "attn_k", "attn_v", "attn_o", "w_in", "w_out", "w_u", "w_l"]

KEYS = {}
if os.path.exists(KEY_MD):
    for line in open(KEY_MD):
        m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
        if m:
            KEYS[m.group(1)] = [int(v) for v in m.group(3).split(",")]


def svd_stats(W):
    s = np.linalg.svd(W, compute_uv=False)
    q = s / s.sum()
    return (
        float(np.sqrt((s**2).sum())),
        float(np.exp(-(q * np.log(q + 1e-30)).sum())),
        float(s[0]),
        float((s**2).sum() / s[0] ** 2),
    )


def freq_share_1d(W, p, top=5):
    """W: p x d, rows indexed by token. Share of non-constant energy in the `top` strongest frequencies (k and p-k pooled)."""
    P = (np.abs(np.fft.fft(W, axis=0)) ** 2).sum(1)
    per = np.array([P[k] + P[p - k] for k in range(1, (p - 1) // 2 + 1)])
    return float(np.sort(per)[::-1][:top].sum() / max(per.sum(), 1e-30))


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
def forward_parts(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    blk = model.blocks[0]
    r = model.embed(x) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, w = blk.attn(r, r, r, attn_mask=mask, need_weights=True, average_attn_weights=True)
    N = F.relu(blk.mlp_in((r + a)[:, -1])).numpy().astype(np.float64)
    return N, float(w[:, 2, :2].sum(-1).mean())


def run(d):
    import json

    name = os.path.basename(d)
    cfg = json.load(open(f"{d}/config.json"))
    p = cfg["p"]
    L = np.load(f"{d}/laser.npz")
    M = np.load(f"{d}/metrics.npz")
    files = sorted(glob.glob(f"{d}/ckpt_*.pt"), key=lambda f: int(re.findall(r"ckpt_(\d+)", f)[0]))
    model = make_model_from_config(cfg, p)
    model.eval()
    km = mode_mask(p, KEYS[name]) if name in KEYS else None
    out = {}
    steps = []

    def put(k, v):
        out.setdefault(k, []).append(v)

    for f in files:
        st = int(re.findall(r"ckpt_(\d+)", f)[0])
        steps.append(st)
        sd = torch.load(f, map_location="cpu")
        model.load_state_dict(sd)
        g = lambda k: sd[k].numpy().astype(np.float64)
        ip = g("blocks.0.attn.in_proj_weight")
        dm = ip.shape[1]
        W = {
            "w_e": g("embed.weight")[:p],
            "pos": g("pos"),
            "attn_q": ip[:dm],
            "attn_k": ip[dm : 2 * dm],
            "attn_v": ip[2 * dm :],
            "attn_o": g("blocks.0.attn.out_proj.weight"),
            "w_in": g("blocks.0.mlp_in.weight"),
            "w_out": g("blocks.0.mlp_out.weight"),
            "w_u": g("unembed.weight"),
        }
        WL = W["w_u"] @ W["w_out"]
        W["w_l"] = WL - WL.mean(0, keepdims=True)
        for m in MATS:
            fro, er, s1, sr = svd_stats(W[m])
            put(f"fro/{m}", fro)
            put(f"erank/{m}", er)
            put(f"s1/{m}", s1)
            put(f"srank/{m}", sr)
        put("four/w_e", freq_share_1d(W["w_e"], p))
        put("four/w_u", freq_share_1d(W["w_u"], p))
        N, attn = forward_parts(model, p)
        Pw = (np.abs(np.fft.fft2(N.reshape(p, p, -1), axes=(0, 1))) ** 2).sum(-1)  # p x p, summed over neurons
        tot = Pw.sum() - Pw[0, 0]
        flat = np.sort(np.delete(Pw.ravel(), 0))[::-1]
        put("four/neur", float(flat[:10].sum() / max(tot, 1e-30)))
        put("hs/neur_key", float((Pw[km].sum() - Pw[0, 0]) / max(tot, 1e-30)) if km is not None else np.nan)
        put("attn_ab", attn)
        put("dead", float((N.max(0) <= 0).mean()))
    out = {k: np.array(v) for k, v in out.items()}
    steps = np.array(steps)
    assert np.array_equal(steps, L["step"]), f"{name}: checkpoint steps differ from laser.npz"
    out["acc/clean"] = L["base_acc/tc"]
    out["acc/train"] = L["base_acc/tr"]
    out["loss/train"] = np.interp(steps, M["step"], M["train_loss"])
    out["loss/test"] = np.interp(steps, M["step"], M["test_loss"])
    out["step"] = steps
    out["ref_step"] = int(L["ref_step"])
    np.savez(f"{d}/open_search.npz", **out)
    print(f"{name}: {len(steps)} checkpoints, {len([k for k in out if '/' in k])} measures", flush=True)


if __name__ == "__main__":
    dirs = [x for gl in RUN_GLOBS for x in sorted(glob.glob(gl))]
    dirs = [x for x in dirs if os.path.exists(f"{x}/laser.npz")]  # Dec 3: skip runs analysed later without laser.py (no laser.npz); reproduces the original 12-run set
    require_one_laser_version(dirs)
    for d in dirs:
        if os.path.exists(f"{d}/open_search.npz"):
            print(f"{os.path.basename(d)}: done already, skipped")
            continue
        run(d)
    print("ALL DONE")
