#!/bin/bash
# Nov 22: v22 queue = (1) rule 22 recipe applied unchanged to p = 97 (prefix ct22), (2) EXPLORATORY wd3_s0 re-init plateau
# follow-ups (prefix ct20x), (3) rule 21 factorial rerun at 10-step evaluation, start 0.5 only (prefix ct23). Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v22.sh >> logs/v22.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
run() { name=$(echo $1); cmd=$2; [ -f runs/$name/metrics.npz ] && return; echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"; }
# (1) p = 97
export RECIPE_PREFIX=ct22 RECIPE_NEW="zp97_f03_tf_s0:1.0:0 zp97_f03_tf_s1:1.0:1 zp97_f03_tf_s2:1.0:2" RECIPE_OUT=notes/v22_rule22_p97.md
python src/recipe_plan.py plan 2>>logs/v22.log | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
python src/v18_summary.py > logs/v22_p97_summary.log 2>&1 || echo "p97 summary FAILED"
unset RECIPE_PREFIX RECIPE_NEW RECIPE_OUT
# (2) wd3_s0 plateau (EXPLORATORY): two other re-init seeds, and K = 4 instead of 3; budget 3 x t_gen
B="python src/train.py --group zp --p 113 --train_frac 0.3 --wd 3 --seed 0 --steps 21726 --init_from runs/zp113_f03_wd3_s0/ckpt_3655.pt --start_step 3655 --eval_every 10 --save_ckpts ends --stop_after_grok 1000 --no_trajectories --reinit_except w_e"
run ct20x_zp113_f03_wd3_s0_f0.5_we_four_reinit_r2000 "$B --reinit_seed 2000 --cut w_e:3:fourier --name ct20x_zp113_f03_wd3_s0_f0.5_we_four_reinit_r2000"
run ct20x_zp113_f03_wd3_s0_f0.5_we_four_reinit_r3000 "$B --reinit_seed 3000 --cut w_e:3:fourier --name ct20x_zp113_f03_wd3_s0_f0.5_we_four_reinit_r3000"
run ct20x_zp113_f03_wd3_s0_f0.5_we_four4_reinit "$B --cut w_e:4:fourier --name ct20x_zp113_f03_wd3_s0_f0.5_we_four4_reinit"
# (3) factorial at 10-step evaluation, start 0.5
export CT_PREFIX=ct23 CT_EVAL=10
C=$(for e in 0 1; do for u in 0 1; do for o in 0 1; do for i in 0 1; do echo -n "fx_$e$u$o$i "; done; done; done; done)
CT_STARTS="0.5" CT_CONDS="$C" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
FX_PREFIX=ct23 FX_STARTS=0.5 FX_OUT=notes/v23_rule21_fine.md python src/v17_summary.py > logs/v23_summary.log 2>&1 || echo "v23 summary FAILED"
echo "[$(date)] ALL DONE"
