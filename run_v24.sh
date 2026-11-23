#!/bin/bash
# Nov 22: v24 = rule 27 (2-layer transformer, rule 22 recipe unchanged) then rule 28 (multiplication Z_p^*, same recipe).
# 12 new base runs, then up to 72 continuations. Resumable.  Start ONCE after run_v22.sh is ALL DONE:
#   nohup caffeinate -dims ./run_v24.sh >> logs/v24.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
run() { name=$(echo $1); cmd=$2; [ -f runs/$name/metrics.npz ] && return; echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"; }
base() { # name group p wd seed extra
  run $1 "python src/train.py --group $2 --p $3 --train_frac 0.3 --wd $4 --seed $5 --steps 40000 --eval_every 100 --save_ckpts all --stop_after_grok 2000 --no_trajectories --name $1 $6"
}
# rule 27: 2-layer transformer, p = 113 addition
for wd in 1 3; do for s in 0 1 2; do
  n=$([ $wd = 1 ] && echo zp113_f03_L2_tf_s$s || echo zp113_f03_L2_wd3_s$s); base $n zp 113 $wd $s "--n_layers 2"
done; done
export RECIPE_PREFIX=ct27 RECIPE_OUT=notes/v27_rule27_2layer.md
export RECIPE_NEW="zp113_f03_L2_tf_s0:1:0 zp113_f03_L2_tf_s1:1:1 zp113_f03_L2_tf_s2:1:2 zp113_f03_L2_wd3_s0:3:0 zp113_f03_L2_wd3_s1:3:1 zp113_f03_L2_wd3_s2:3:2"
python src/recipe_plan.py plan 2>>logs/v24.log | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
python src/v18_summary.py > logs/v27_summary.log 2>&1 || echo "v27 summary FAILED"
# rule 28: multiplication Z_113^* (112 tokens), 1 layer
for wd in 1 3; do for s in 0 1 2; do
  n=$([ $wd = 1 ] && echo zpmul113_f03_tf_s$s || echo zpmul113_f03_wd3_s$s); base $n zpmul 113 $wd $s ""
done; done
export RECIPE_PREFIX=ct28 RECIPE_OUT=notes/v28_rule28_mult.md
export RECIPE_NEW="zpmul113_f03_tf_s0:1:0 zpmul113_f03_tf_s1:1:1 zpmul113_f03_tf_s2:1:2 zpmul113_f03_wd3_s0:3:0 zpmul113_f03_wd3_s1:3:1 zpmul113_f03_wd3_s2:3:2"
python src/recipe_plan.py plan 2>>logs/v24.log | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
python src/v18_summary.py > logs/v28_summary.log 2>&1 || echo "v28 summary FAILED"
echo "[$(date)] ALL DONE"
