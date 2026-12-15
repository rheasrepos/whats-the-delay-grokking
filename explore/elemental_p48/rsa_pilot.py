"""EXPLORATORY pilot for the Elemental open-problems paper, problem P48 (comparing latents across models).
Question: do independently trained modular-addition transformers that reach the same accuracy have the same
representational geometry, and does RSA see it?

Inputs: 12 base runs of Rhea's SDL project (p = 113, 30% train, 1 layer; wd 1.0 seeds 0-5 and wd 3.0 seeds 0-5),
5 checkpoints each: init, memorised (train acc ~1), mid-plateau, grok (test acc >= 0.95), final.
Nothing here was pre-registered; every number is descriptive.
"""
import json, os, itertools, sys
import numpy as np, torch
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Transformer

R = "/mnt/user-data/uploads/Projects--Science Of Deep Learning sharma/project-grokking-scaling/runs/"
P = 113
SEL = {"zp113_f03_tf_s0": [0, 650, 9218, 17897, 40000], "zp113_f03_tf_s1": [0, 700, 7539, 14346, 40000],
       "zp113_f03_tf_s2": [0, 700, 10611, 20602, 40000], "zp113_f03_tf_s3": [0, 600, 14100, 27600, 30000],
       "zp113_f03_tf_s4": [0, 800, 6000, 11200, 13400], "zp113_f03_tf_s5": [0, 800, 14900, 29100, 31600],
       "zp113_f03_wd3_s0": [0, 550, 3805, 7097, 40000], "zp113_f03_wd3_s1": [0, 600, 2211, 3805, 40000],
       "zp113_f03_wd3_s2": [0, 450, 4942, 9405, 40000], "zp113_f03_wd3_s3": [0, 600, 5000, 9400, 11500],
       "zp113_f03_wd3_s4": [0, 500, 2200, 3900, 6000], "zp113_f03_wd3_s5": [0, 500, 8800, 17200, 19300]}
STAGES = ["init", "memorised", "mid-plateau", "grok", "final"]
RUNS = list(SEL)
rng = np.random.default_rng(0)
A, B = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
GRID = torch.tensor(np.stack([A.ravel(), B.ravel(), np.full(P * P, P)], 1))  # (a, b, '=')
SUB = rng.choice(P * P, 1200, replace=False)  # same input pairs for every model
sa, sb = SUB // P, SUB % P


def load(run, step):
    m = Transformer(P)
    m.load_state_dict(torch.load(f"{R}{run}/ckpt_{step}.pt", map_location="cpu"))
    m.eval()
    with torch.no_grad():
        logits, h = m(GRID, return_hidden=True)
    acc = (logits.argmax(1).numpy() == (A.ravel() + B.ravel()) % P).mean()
    return dict(we=m.embed.weight[:P].detach().numpy().astype(np.float64),
                resid=h["resid_final"].numpy().astype(np.float64).reshape(P, P, -1),
                neur=h["neurons"].numpy().astype(np.float64).reshape(P, P, -1), acc=acc)


def rdm(X):  # correlation distance between rows, upper triangle
    X = X - X.mean(1, keepdims=True)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    D = 1 - X @ X.T
    return D[np.triu_indices(len(X), 1)]


def rsa(r1, r2):  # Spearman between two RDM vectors
    a, b = rankdata(r1), rankdata(r2)
    a -= a.mean(); b -= b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def cka(X, Y):  # linear CKA
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def key_freqs(we, thresh=0.05):
    F = np.fft.rfft(we, axis=0)[1:]  # frequencies 1..56
    pw = (np.abs(F) ** 2).sum(1)
    share = pw / pw.sum()
    return set((np.where(share > thresh)[0] + 1).tolist()), share


D = {r: [load(r, s) for s in SEL[r]] for r in RUNS}
out = {"runs": RUNS, "stages": STAGES, "acc": {r: [float(x["acc"]) for x in D[r]] for r in RUNS}}
keys = {r: key_freqs(D[r][-1]["we"])[0] for r in RUNS}
out["key_freqs_final"] = {r: sorted(keys[r]) for r in RUNS}
pairs = list(itertools.combinations(RUNS, 2))

# 1. naive RSA and CKA across runs, per stage and representation
def zrank(v):
    a = rankdata(v).astype(np.float32); a -= a.mean(); return a / np.linalg.norm(a)

def feat(r, t, rep, m=1, ia=sa, ib=sb):
    x = D[r][t][rep]
    if rep == "we":
        return x[(m * np.arange(P)) % P]
    return x[(m * ia) % P, (m * ib) % P]

res = {}
for rep in ["we", "resid", "neur"]:
    res[rep] = {}
    for t, st in enumerate(STAGES):
        Z = {r: zrank(rdm(feat(r, t, rep))) for r in RUNS}
        rs = [float(Z[a] @ Z[b]) for a, b in pairs]
        ck = [cka(feat(a, t, rep), feat(b, t, rep)) for a, b in pairs]
        res[rep][st] = dict(rsa=rs, cka=ck)
    print("done naive", rep, flush=True)
out["naive"] = res

# 2. at the final checkpoint: does RSA track key-frequency overlap?
jac = [len(keys[a] & keys[b]) / len(keys[a] | keys[b]) for a, b in pairs]
out["jaccard"] = jac
out["rsa_vs_jaccard"] = {rep: float(spearmanr(jac, res[rep]["final"]["rsa"])[0]) for rep in res}

# 3. symmetry-aware RSA: relabel run b's tokens by x -> m*x (mod p), take the best m. Control: same search at init.
S4 = SUB[:400]; s4a, s4b = S4 // P, S4 % P
MS = list(range(1, P // 2 + 1))  # m and -m give the same RDM
sym = {}
for rep in ["we", "resid"]:
    sym[rep] = {}
    for t in [0, 4]:
        Z = {r: np.stack([zrank(rdm(feat(r, t, rep, m, s4a, s4b))) for m in MS]) for r in RUNS}
        best, bestm, naive = [], [], []
        for a, b in pairs:
            vals = Z[b] @ Z[a][0]
            best.append(float(vals.max())); bestm.append(int(MS[int(vals.argmax())])); naive.append(float(vals[0]))
        sym[rep][STAGES[t]] = dict(naive=naive, best=best, best_m=bestm)
        print("done symmetry", rep, STAGES[t], flush=True)
out["symmetry"] = sym
out["pairs"] = [[a, b] for a, b in pairs]
json.dump(out, open("rsa_pilot.json", "w"))

print("accuracy on all pairs per stage:")
for r in RUNS: print(" ", r, [round(x, 3) for x in out["acc"][r]], "keys", sorted(keys[r]))
print("\nmean pairwise RSA (Spearman of RDMs) [min, max] and mean CKA over 66 run pairs")
for rep in res:
    for st in STAGES:
        rs, ck = np.array(res[rep][st]["rsa"]), np.array(res[rep][st]["cka"])
        print(f"  {rep:6s} {st:12s} RSA {rs.mean():.3f} [{rs.min():.3f}, {rs.max():.3f}]   CKA {ck.mean():.3f}")
print("\nSpearman(RSA at final, Jaccard overlap of key frequencies):", out["rsa_vs_jaccard"])
print("Jaccard: mean %.2f, pairs with identical key sets: %d of 66" % (np.mean(jac), sum(j == 1 for j in jac)))
for rep in sym:
    for st in sym[rep]:
        s = sym[rep][st]
        print(f"  symmetry {rep:6s} {st:6s} naive {np.mean(s['naive']):.3f}  best-over-m {np.mean(s['best']):.3f} "
              f"[{min(s['best']):.3f}, {max(s['best']):.3f}]  pairs where best m != 1: {sum(m != 1 for m in s['best_m'])}/66")
