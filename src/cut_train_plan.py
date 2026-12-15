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
PREFIX = os.environ.get("CT_PREFIX", "ct")  # v14 uses ct14 so rule-16 globs (runs/ct_zp*) never see its runs
CT_EXTRA = os.environ.get("CT_EXTRA", "")  # extra train.py flags, e.g. --nanda_init
DEFAULT = [
    (f"zp113_f03_tf_s{s}" if wd == "1" else f"zp113_f03_wd3_s{s}", wd, s) for wd in ("1", "3") for s in (0, 1, 2)
]
BASES = (
    [(b, wd, int(s)) for b, wd, s in (x.split(":") for x in os.environ["CT_BASES"].split())]
    if os.environ.get("CT_BASES")
    else DEFAULT
)  # "base:wd:seed base:wd:seed ..."
for line in open(KEY_MD):
    m = re.match(r"\| (\S+) \| ref \d+ \| \S+ \| (\d+) \| \[([\d, ]+)\]", line)
    if m:
        KEYS[m.group(1)] = len(m.group(3).split(","))
for base, wd, s in BASES:
    if True:
        d = f"runs/{base}"
        L = np.load(f"{d}/laser.npz")
        st = L["step"]
        tc = L["base_acc/tc"]
        tg = float(st[np.argmax(tc >= 0.95)])
        ks = L["fine/ks"]
        for f in [float(x) for x in os.environ.get("CT_STARTS", "0.5 0.8").split()]:  # v15: CT_STARTS
            i = int(np.argmin(abs(st - f * tg)))
            t = int(st[i])
            steps = int(1.5 * (tg - t) + 5000)
            steps = max(
                steps, int(float(os.environ.get("CT_MIN_TG", "0")) * tg)
            )  # rule 24: budget >= CT_MIN_TG x t_gen

            def rank(c):
                k = int(L[f"fine/sel_k/{c}"][i])
                if k > 0:
                    return k
                return int(ks[int(np.argmax(L[f"fine/acc/{c}/va"][i]))])

            conds = {
                "restart": "",
                "wu_val": f"w_u:{rank('w_u')}",
                "wout_val": f"w_out:{rank('w_out')}",
                "wu_2K": f"w_u:{2 * KEYS[base]}",
            }
            if os.environ.get("CT_CONDS"):  # rule 18 (v14): only the named conditions; default = rule 16 exactly
                k2 = 2 * KEYS[base]
                K = KEYS[base]
                extra = {
                    "wu_2K_scale": f"w_u:{k2}:scale",
                    "restart_rep": "",
                    # rule 19 (v15)
                    "wu_4K_rand0": f"w_u:{2 * k2}:rand:0",
                    "wu_r32_rand0": "w_u:32:rand:0",
                    "wu_r64_rand0": "w_u:64:rand:0",
                    "wout_2K_rand0": f"w_out:{k2}:rand:0",
                    "win_2K_rand0": f"w_in:{k2}:rand:0",
                    "we_2K_rand0": f"w_e:{k2}:rand:0",
                    "we_four": f"w_e:{K}:fourier",
                    "we_four_rand0": f"w_e:{K}:rtok:0",
                    # rule 21 (v17): factorial fx_EUOI
                    **{
                        f"fx_{e}{u}{o}{i}": ",".join(
                            x
                            for x, on in (
                                (f"w_e:{K}:fourier", e),
                                (f"w_u:{k2}", u),
                                (f"w_out:{k2}", o),
                                (f"w_in:{k2}", i),
                            )
                            if on == "1"
                        )
                        for e in "01"
                        for u in "01"
                        for o in "01"
                        for i in "01"
                    },
                    # rules 29-30 (v29/v30): per-matrix learning rate; W_E shrink control
                    "we_lr10": "LRSCALE w_e:10",
                    "we_lr3": "LRSCALE w_e:3",
                    "we_lr0": "LRSCALE w_e:0",
                    "wu_lr10": "LRSCALE w_u:10",
                    "we_scale": f"w_e:{K}:fscale",
                    "we_svd_nm": f"w_e:{2 * K + 1}:svdtok:nm",
                    "wu_lr0": "LRSCALE w_u:0",  # rule 34 (v34)
                    "wu_2K_onorm": f"w_u:{k2}:cutnorm",
                    "we_four_onorm": f"w_e:{K}:fouriernorm",  # rule 53 (v53)
                    # rule 36 (v36): strip the network after the cut
                    "we_four_freezeE": f"LRSCALE w_e:0 CUT w_e:{K}:fourier",
                    "we_four_readout": f"TRAINONLY unembed.weight,blocks.0.mlp_out.weight,blocks.0.mlp_out.bias CUT w_e:{K}:fourier",
                    "we_four_uniattn": f"UNIATTN CUT w_e:{K}:fourier",
                    # rules 39-41 (v39)
                    "we_from_late": "WEFROM 0.9",
                    "we_from_early": "WEFROM 0.25",
                    "we_fourout": f"w_e:{K}:fourout",
                    "we_four_winonly": f"TRAINONLY blocks.0.mlp_in.weight,blocks.0.mlp_in.bias CUT w_e:{K}:fourier",
                    # rule 37 (v37): strip the edit
                    "we_fpart25": f"w_e:{K}:fourier:0.25",
                    "we_fpart50": f"w_e:{K}:fourier:0.5",
                    "we_fpart75": f"w_e:{K}:fourier:0.75",
                    "we_four_K1": "w_e:1:fourier",
                    "we_four_K2": "w_e:2:fourier",
                    # rule 25 (v21): the same cut re-applied every N steps
                    "wu_2K_rep500": f"EVERY500 w_u:{k2}",
                    "we_four_rep50": f"EVERY50 w_e:{K}:fourier",
                    # rule 24 (v20): re-initialise everything except W_E
                    "we_four_reinit": f"REINIT w_e:{K}:fourier",
                    "reinit_only": "REINIT ",
                    # rule 23 (v19): basis-free W_E projections (training data only); 0 = auto rank via s* = 0.152
                    "we_learn": f"w_e:{2 * K + 1}:learn",
                    "we_learn_auto": "w_e:0:learn:0.152",
                    "we_grad": f"w_e:{2 * K + 1}:grad",
                    "we_grad_auto": "w_e:0:grad:0.152",
                    # rule 20 (v16)
                    "we_svd": f"w_e:{2 * K + 1}:svdtok",
                    "we_svd4K": f"w_e:{4 * K}:svdtok",
                    **{f"wu_2K_rand{j}": f"w_u:{k2}:rand:{j}" for j in (0, 1, 2)},
                    **{f"restart_p{j}": f"PERTURB 0.01:{j}" for j in (1, 2, 3)},
                }
                conds = {c: {**conds, **extra}[c] for c in os.environ["CT_CONDS"].split()}
            for cname, cut in conds.items():
                name = f"{PREFIX}_{base}_f{f}_{cname}"
                pert = ""
                if cut.startswith("PERTURB "):
                    pert, cut = f" --perturb {cut.split()[1]}", ""
                if cut.startswith("REINIT "):
                    pert, cut = " --reinit_except w_e", cut[7:].strip()
                if cut.startswith("WEFROM "):  # rule 39: W_E from the checkpoint nearest that fraction of t_gen
                    t_o = int(st[int(np.argmin(abs(st - float(cut.split()[1]) * tg)))])
                    pert, cut = f" --we_from {d}/ckpt_{t_o}.pt", ""
                if " CUT " in cut:
                    pre_, cut = cut.split(" CUT ")
                else:
                    pre_ = ""
                if pre_.startswith("LRSCALE "):
                    pert = f" --lr_scale {pre_.split()[1]}"
                if pre_.startswith("TRAINONLY "):
                    pert = f" --train_only {pre_.split()[1]}"
                if pre_ == "UNIATTN":
                    pert = " --uniform_attn"
                if cut.startswith("LRSCALE "):
                    pert, cut = f" --lr_scale {cut.split()[1]}", ""
                if cut.startswith("EVERY"):
                    n_, cut = cut.split(" ", 1)
                    pert = f" --cut_every {n_[5:]}"
                cmd = (
                    f"python src/train.py --group zp --p 113 --train_frac 0.3 --wd {wd} --seed {s} --steps {steps} "
                    f"--init_from {d}/ckpt_{t}.pt --start_step {t} --eval_every {os.environ.get('CT_EVAL', '100')} --save_ckpts ends "
                    f"--stop_after_grok 1000 --no_trajectories --name {name}"
                    + (f" --cut {cut}" if cut else "")
                    + pert
                    + (f" {CT_EXTRA}" if CT_EXTRA else "")
                )
                print(name, "|", cmd)
