#!/bin/bash
# Nov 21: v19 = rule 23 (notes/pipeline.md). 24 continuations at start 0.5. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v19.sh >> logs/v19.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export CT_PREFIX=ct19
CT_STARTS="0.5" CT_CONDS="we_learn we_learn_auto we_grad we_grad_auto" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"
  $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v19_summary.py > logs/v19_summary.log 2>&1 || echo "v19_summary FAILED"
echo "[$(date)] ALL DONE"
