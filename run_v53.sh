#!/bin/bash
# Dec 1: v53 = rules 53-54 (notes/pipeline.md). Rule 54 analysis first (minutes), then 30 continuations. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v53.sh >> logs/v53.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
[ -f notes/svdirs54.md ] || { echo "[$(date)] svdirs54"; python src/svdirs54.py > logs/svdirs54.log 2>&1 || echo "svdirs54 FAILED"; }
run_plan() { python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name); [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"; done; }
CT_PREFIX=ct53 CT_EVAL=10 CT_STARTS="0.5" CT_CONDS="wu_2K_onorm we_four_onorm" run_plan
CT_PREFIX=ct53 CT_EVAL=10 CT_STARTS="0.8" CT_CONDS="wu_2K_onorm wu_2K restart" run_plan
python src/v53_summary.py > logs/v53_summary.log 2>&1 || echo "v53 summary FAILED"
echo "[$(date)] ALL DONE"
