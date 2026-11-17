"""Rule 16: cut-then-train. Prints one train.py command per condition (run_v8.sh executes them).

Base runs: p=113, wd 1 and wd 3, seeds 0-2. Starts: the checkpoints nearest 0.5 and 0.8 of the clean-pair grok step.
Conditions at each start (all restart AdamW from fresh state, so 'restart' is the control for that reset):
  restart   no cut
  wu_val    W_U cut to the validation-chosen rank at that checkpoint (laser.npz fine/sel_k/w_u)
  wout_val  W_out cut to the validation-chosen rank (fine/sel_k/w_out)
  wu_2K     W_U cut to 2K, K = neuron-level key count (notes/key_check.md)
If validation chose "no cut" (rank 0), the best nonzero rank on the validation half is used instead.
Training continues with the run's own wd for 1.5 x (t_gen - start) + 5000 steps, evaluated every 100 steps,
stopping 1000 steps after all-pairs test accuracy first reaches 0.99. Only first/last checkpoints are saved.
"""
import json, os, re
import numpy as np
KEYS = {}
# v10: env overrides for the Nanda-match rerun (defaults reproduce rule 16 exactly).
KEY_MD = os.environ.get("KEY_MD", "notes/key_check.md")
CT_EXTRA = os.environ.get("CT_EXTRA", "")          # extra train.py flags, e.g. --nanda_init
DEFAULT = [(f"zp113_f03_tf_s{s}" if wd == "1" else f"zp113_f03_wd3_s{s}", wd, s) for wd in ("1", "3") for s in (0, 1, 2)]
BASES = [(b, wd, int(s)) for b, wd, s in (x.split(":") for x in os.environ["CT_BASES"].split())] \
    if os.environ.get("CT_BASES") else DEFAULT     # "base:wd:seed base:wd:seed ..."
for line in open(KEY_MD):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m: KEYS[m.group(1)] = len(m.group(3).split(","))
for base, wd, s in BASES:
    if True:
        d = f"runs/{base}"
        L = np.load(f"{d}/laser.npz"); st = L["step"]; tc = L["base_acc/tc"]
        tg = float(st[np.argmax(tc >= 0.95)]); ks = L["fine/ks"]
        for f in (0.5, 0.8):
            i = int(np.argmin(abs(st - f * tg))); t = int(st[i]); steps = int(1.5 * (tg - t) + 5000)
            def rank(c):
                k = int(L[f"fine/sel_k/{c}"][i])
                if k > 0: return k
                return int(ks[int(np.argmax(L[f"fine/acc/{c}/va"][i]))])
            conds = {"restart": "", "wu_val": f"w_u:{rank('w_u')}", "wout_val": f"w_out:{rank('w_out')}",
                     "wu_2K": f"w_u:{2 * KEYS[base]}"}
            for cname, cut in conds.items():
                name = f"ct_{base}_f{f}_{cname}"
                cmd = (f"python src/train.py --group zp --p 113 --train_frac 0.3 --wd {wd} --seed {s} --steps {steps} "
                       f"--init_from {d}/ckpt_{t}.pt --start_step {t} --eval_every 100 --save_ckpts ends "
                       f"--stop_after_grok 1000 --no_trajectories --name {name}" + (f" --cut {cut}" if cut else "")
                       + (f" {CT_EXTRA}" if CT_EXTRA else ""))
                print(name, "|", cmd)
