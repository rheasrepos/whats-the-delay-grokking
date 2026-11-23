#!/bin/bash
# Nov 19: v18 = rule 22 (notes/pipeline.md). 6 new base runs (seeds 3-5), then up to 36 continuations. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v18.sh >> logs/v18.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
[ -f notes/recipe_calib.md ] || python src/recipe_plan.py calib > logs/recipe_calib.log 2>&1 || { echo "calib FAILED"; exit 1; }
for wd in 1 3; do for s in 3 4 5; do
  n=$([ $wd = 1 ] && echo zp113_f03_tf_s$s || echo zp113_f03_wd3_s$s)
  [ -f runs/$n/metrics.npz ] && continue
  echo "[$(date)] base $n"
  python src/train.py --group zp --p 113 --train_frac 0.3 --wd $wd --seed $s --steps 40000 --eval_every 100 \
    --save_ckpts all --stop_after_grok 2000 --no_trajectories --name $n > logs/$n.log 2>&1 || echo "$n FAILED"
done; done
python src/recipe_plan.py plan 2>>logs/v18.log | while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"
  $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v18_summary.py > logs/v18_summary.log 2>&1 || echo "v18_summary FAILED"
echo "[$(date)] ALL DONE"
