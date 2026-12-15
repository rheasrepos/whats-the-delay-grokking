#!/bin/bash
# Nov 26: v44 = rule 44 (notes/pipeline.md): the rule-22 recipe, UNCHANGED, at widths 256 and 512 (d_mlp = 4 x d_model),
# p = 113, wd 1, new seeds 6-8. 6 base runs, then up to 36 continuations (2 triggers x recipe / rand0 / restart). Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v44.sh >> logs/v44.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
for d in 256 512; do for s in 6 7 8; do
  n=zp113_f03_tf_d${d}_s$s
  [ -f runs/$n/metrics.npz ] && continue
  echo "[$(date)] base $n"
  python src/train.py --group zp --p 113 --train_frac 0.3 --wd 1 --seed $s --steps 40000 --eval_every 100 \
    --d_model $d --d_mlp $((4 * d)) --n_heads 4 \
    --save_ckpts all --stop_after_grok 2000 --no_trajectories --name $n > logs/$n.log 2>&1 || echo "$n FAILED"
done; done
export RECIPE_PREFIX=ct44 RECIPE_OUT=notes/v44_rule44_width.md
export RECIPE_NEW="zp113_f03_tf_d256_s6:1.0:6 zp113_f03_tf_d256_s7:1.0:7 zp113_f03_tf_d256_s8:1.0:8 zp113_f03_tf_d512_s6:1.0:6 zp113_f03_tf_d512_s7:1.0:7 zp113_f03_tf_d512_s8:1.0:8"
python src/recipe_plan.py plan 2>>logs/v44.log | while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"
  $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v44_summary.py > logs/v44_summary.log 2>&1 || echo "v44_summary FAILED"
echo "[$(date)] ALL DONE"
