#!/bin/bash
# Nov 30: v49 = rule 49 (composite modulus n = 111, 115) + rule 50 (per-matrix weight decay). Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v49.sh >> logs/v49.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
train() { n=$1; shift; [ -f runs/$n/metrics.npz ] && return; echo "[$(date)] $n"; python src/train.py "$@" --name $n > logs/$n.log 2>&1 || echo "$n FAILED"; }
# rule 49 bases (same settings as the rule-22/44 bases)
for p in 111 115; do for s in 0 1 2; do
  train zp${p}_f03_tf_s$s --group zp --p $p --train_frac 0.3 --wd 1 --seed $s --steps 40000 --eval_every 100 --save_ckpts all --stop_after_grok 2000 --no_trajectories
done; done
# rule 50: per-matrix weight decay, p = 113, wd 1, seeds 0-2, plus a fresh wd-everywhere reference with the same code
for s in 0 1 2; do
  train zp113_f03_wdall_s$s --group zp --p 113 --train_frac 0.3 --wd 1 --seed $s --steps 40000 --eval_every 100 --save_ckpts ends --stop_after_grok 2000 --no_trajectories
  train zp113_f03_wdUO_s$s  --group zp --p 113 --train_frac 0.3 --wd 1 --seed $s --steps 40000 --eval_every 100 --save_ckpts ends --stop_after_grok 2000 --no_trajectories --wd_mats w_u,w_out --wd_mode only
  train zp113_f03_wdxUO_s$s --group zp --p 113 --train_frac 0.3 --wd 1 --seed $s --steps 40000 --eval_every 100 --save_ckpts ends --stop_after_grok 2000 --no_trajectories --wd_mats w_u,w_out --wd_mode except
done
python src/v50_summary.py > logs/v50_summary.log 2>&1 || echo "v50 summary FAILED"
# rule 49 recipe, unchanged (rule 22), on the composite bases
export RECIPE_PREFIX=ct49 RECIPE_OUT=notes/v49_recipe_plan.md
export RECIPE_NEW="zp111_f03_tf_s0:1.0:0 zp111_f03_tf_s1:1.0:1 zp111_f03_tf_s2:1.0:2 zp115_f03_tf_s0:1.0:0 zp115_f03_tf_s1:1.0:1 zp115_f03_tf_s2:1.0:2"
python src/recipe_plan.py plan 2>>logs/v49.log | while IFS='|' read -r name cmd; do
  name=$(echo $name); [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v49_summary.py > logs/v49_summary.log 2>&1 || echo "v49 summary FAILED"
echo "[$(date)] ALL DONE"
