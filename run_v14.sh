#!/bin/bash
# Nov 16: v14 = rule 18 (notes/pipeline.md), norm-matched controls for the W_U rank-2K cut in cut-then-train.
# 96 short continuations on the 6 rule-16 base runs: wu_2K_scale, wu_2K_rand0-2, restart_rep, restart_p1-3 at
# starts 0.5 and 0.8. Run names start with ct14_ so no rule-16 summary or figure reads them. Resumable.
# Start ONCE:  nohup caffeinate -is ./run_v14.sh >> logs/v14.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export CT_PREFIX=ct14
export CT_CONDS="wu_2K_scale wu_2K_rand0 wu_2K_rand1 wu_2K_rand2 restart_rep restart_p1 restart_p2 restart_p3"
python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"
  $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v14_summary.py > logs/v14_summary.log 2>&1 || echo "v14_summary FAILED"
echo "[$(date)] ALL DONE"
