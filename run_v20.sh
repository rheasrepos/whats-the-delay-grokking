#!/bin/bash
# Nov 21: v20 = rule 24 (notes/pipeline.md). 18 continuations at start 0.5, 10-step evaluation. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v20.sh >> logs/v20.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export CT_PREFIX=ct20 CT_EVAL=10 CT_MIN_TG=1.5
CT_STARTS="0.5" CT_CONDS="we_four we_four_reinit reinit_only" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"
  $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v20_summary.py > logs/v20_summary.log 2>&1 || echo "v20_summary FAILED"
echo "[$(date)] ALL DONE"
