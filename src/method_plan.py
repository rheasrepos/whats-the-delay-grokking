"""Rule 22 (v18): the no-hindsight recipe. Calibrates on the 6 EXISTING base runs, then plans continuations for the 6
NEW base runs (seeds 3-5) using only information available at or before the cut step.

    python src/method_plan.py calib     # existing runs -> notes/recipe_calib.md (m per wd, tau, s*)
    python src/method_plan.py plan      # new runs -> prints "name | command" lines (run_v18.sh executes them)

Calibration (existing runs zp113_f03_{tf,wd3}_s0-2 only; fixed by rule 22 before any new run exists):
  m[wd]  median over that wd's 3 runs of (0.5 x t_gen) / t_mem      t_mem = first step with train acc >= 0.99
  tau    median over all 6 runs of four/w_e at the checkpoint nearest 0.5 x t_gen (open_search.npz)
  s*     median over all 6 runs of the share of W_E's non-constant Fourier power (token rows) held by its top-K_key
         frequencies at that checkpoint, K_key = neuron-level key count (notes/key_check.md)
Recipe on a new run (needs only checkpoints up to the cut):
  trigger tmem: cut step = m[wd] x t_mem, rounded to the nearest saved checkpoint (every 100 steps)
  trigger four: cut step = first checkpoint after t_mem where four/w_e >= tau
  K: smallest K whose top-K frequencies hold >= s* of W_E's non-constant power at the cut checkpoint
  conditions at each trigger: recipe (w_e:K:fourier), rand0 (w_e:K:rtok:0, same size, rescaled), restart (no cut)
"""

import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OLD = [f"zp113_f03_tf_s{s}" for s in (0, 1, 2)] + [f"zp113_f03_wd3_s{s}" for s in (0, 1, 2)]
NEW = [(f"zp113_f03_tf_s{s}", 1.0, s) for s in (3, 4, 5)] + [(f"zp113_f03_wd3_s{s}", 3.0, s) for s in (3, 4, 5)]
if os.environ.get("RECIPE_NEW"):  # v22: "run:wd:seed ..." (p = 97 check); calibration stays the p = 113 one
    NEW = [(b, float(wd), int(sd)) for b, wd, sd in (x.split(":") for x in os.environ["RECIPE_NEW"].split())]
RPREFIX = os.environ.get("RECIPE_PREFIX", "ct18")
CALIB = "notes/recipe_calib.md"


def spectrum(W, p):
    P = (np.abs(np.fft.fft(W, axis=0)) ** 2).sum(1)
    return np.array([P[k] + P[p - k] for k in range(1, (p - 1) // 2 + 1)])


def share_curve(W, p):
    per = np.sort(spectrum(W, p))[::-1]
    return np.cumsum(per) / max(per.sum(), 1e-30)


def four_we(W, p):
    return float(share_curve(W, p)[4])  # = open_search four/w_e (top-5 share)


def w_e(ck, p):
    import torch

    return torch.load(ck, map_location="cpu")["embed.weight"].double().numpy()[:p]


def calib():
    keys = {}
    for line in open("notes/key_check.md"):
        mm = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
        if mm:
            keys[mm.group(1)] = len(mm.group(3).split(","))
    ratio = {1.0: [], 3.0: []}
    taus, shares, lines = [], [], []
    for b in OLD:
        d = f"runs/{b}"
        cfg = json.load(open(f"{d}/config.json"))
        p = cfg["p"]
        Z = np.load(f"{d}/open_search.npz")
        st = Z["step"].astype(float)
        tg = st[np.argmax(Z["acc/clean"] >= 0.95)]
        tm = st[np.argmax(Z["acc/train"] >= 0.99)]
        i = int(np.argmin(abs(st - 0.5 * tg)))
        ratio[float(cfg["wd"])].append(0.5 * tg / tm)
        taus.append(float(Z["four/w_e"][i]))
        sh = float(share_curve(w_e(f"{d}/ckpt_{int(st[i])}.pt", p), p)[keys[b] - 1])
        shares.append(sh)
        lines.append(
            f"| {b} | {cfg['wd']} | {tm:.0f} | {tg:.0f} | {0.5 * tg / tm:.2f} | {Z['four/w_e'][i]:.3f} | {keys[b]} | {sh:.3f} |"
        )
    m = {wd: float(np.median(v)) for wd, v in ratio.items()}
    tau = float(np.median(taus))
    s = float(np.median(shares))
    out = [
        "# Rule 22 calibration (existing runs only; src/method_plan.py calib)",
        "",
        "| run | wd | t_mem | t_gen | 0.5 t_gen / t_mem | four/w_e at 0.5 | K_key | top-K_key share |",
        "|---|---|---|---|---|---|---|---|",
    ]
    out += lines + ["", f"m[wd 1] = {m[1.0]:.3f}", f"m[wd 3] = {m[3.0]:.3f}", f"tau = {tau:.4f}", f"s* = {s:.4f}"]
    open(CALIB, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def load_calib():
    t = open(CALIB).read()
    g = lambda k: float(re.search(re.escape(k) + r" = ([\d.]+)", t).group(1))
    return {1.0: g("m[wd 1]"), 3.0: g("m[wd 3]")}, g("tau"), g("s*")


def plan():
    m, tau, s = load_calib()
    for b, wd, seed in NEW:
        d = f"runs/{b}"
        if not os.path.exists(f"{d}/metrics.npz"):
            print(f"# {b}: base run missing, skipped", file=sys.stderr)
            continue
        cfg = json.load(open(f"{d}/config.json"))
        p = cfg["p"]
        M = np.load(f"{d}/metrics.npz")
        grp = cfg.get("group", "zp")
        p = p - 1 if grp == "zpmul" else p  # number of TOKEN rows of W_E (n = p-1 for Z_p^*)
        extra = f" --group {grp} --p {cfg['p']} --n_layers {cfg.get('n_layers', 1)} --d_model {cfg.get('d_model', 128)} --d_mlp {cfg.get('d_mlp', 512)} --n_heads {cfg.get('n_heads', 4)}"
        st = M["step"]
        tm = float(st[np.argmax(M["train_acc"] >= 0.99)])
        cks = sorted((int(re.findall(r"ckpt_(\d+)", f)[0]) for f in glob.glob(f"{d}/ckpt_*.pt")))
        trig = {"tmem": min(cks, key=lambda c: abs(c - m[wd] * tm))}
        for c in cks:  # causal scan: stops at the first crossing after t_mem
            if c > tm and four_we(w_e(f"{d}/ckpt_{c}.pt", p), p) >= tau:
                trig["four"] = c
                break
        if os.environ.get("RECIPE_MID") and "four" in trig:  # rule 38: midpoint between the two triggers
            trig["mid"] = min(cks, key=lambda c: abs(c - 0.5 * (trig["tmem"] + trig["four"])))
        for tn, t in trig.items():
            K = int(np.argmax(share_curve(w_e(f"{d}/ckpt_{t}.pt", p), p) >= s) + 1)
            steps = int(cfg["steps"]) - t
            for cond, cut in (("recipe", f"w_e:{K}:fourier"), ("rand0", f"w_e:{K}:rtok:0"), ("restart", "")):
                name = f"{RPREFIX}_{b}_{tn}_{cond}"
                cmd = (
                    f"python src/train.py{extra} --train_frac {cfg.get('train_frac', 0.3)} --wd {wd:g} --seed {seed} --steps {steps} "
                    f"--init_from {d}/ckpt_{t}.pt --start_step {t} --eval_every 10 --save_ckpts ends "
                    f"--stop_after_grok 1000 --no_trajectories --name {name}" + (f" --cut {cut}" if cut else "")
                )
                print(name, "|", cmd)
        if "four" not in trig:
            print(f"# {b}: four/w_e never reached tau after t_mem (counts as not passing)", file=sys.stderr)


if __name__ == "__main__":
    {"calib": calib, "plan": plan}[sys.argv[1]]()
