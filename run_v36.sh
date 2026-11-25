#!/bin/bash
# Nov 24: rules 36-38. (1) 48 continuations at start 0.5 (rules 36-37); (2) 6 base runs at train fraction 0.2 / 0.15;
# (3) rule-22 recipe + midpoint on them (rule 38). Resumable.  Start ONCE:  nohup caffeinate -dims ./run_v36.sh >> logs/v36b.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
run() { name=$(echo $1); cmd=$2; [ -f runs/$name/metrics.npz ] && return; echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 < /dev/null || echo "$name FAILED"; }
CT_PREFIX=ct36 CT_EVAL=10 CT_STARTS="0.5" CT_CONDS="we_four_freezeE we_four_readout we_four_uniattn we_fpart25 we_fpart50 we_fpart75 we_four_K1 we_four_K2" \
  python src/cut_train_plan.py | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
python src/v36_summary.py > logs/v36_summary.log 2>&1 || echo "v36 summary FAILED"
for fr in 0.2 0.15; do for s in 0 1 2; do
  n=zp113_f$(echo $fr | tr -d .)_tf_s$s
  run $n "python src/train.py --group zp --p 113 --train_frac $fr --wd 1 --seed $s --steps 40000 --eval_every 100 --save_ckpts all --stop_after_grok 2000 --no_trajectories --name $n"
done; done
export RECIPE_PREFIX=ct38 RECIPE_MID=1 RECIPE_OUT=notes/v38_rule38_lowdata.md
export RECIPE_NEW="zp113_f02_tf_s0:1:0 zp113_f02_tf_s1:1:1 zp113_f02_tf_s2:1:2 zp113_f015_tf_s0:1:0 zp113_f015_tf_s1:1:1 zp113_f015_tf_s2:1:2"
python src/recipe_plan.py plan 2>>logs/v36b.log | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
python src/v18_summary.py > logs/v38_summary.log 2>&1 || echo "v38 summary FAILED"
echo "[$(date)] ALL DONE"
