#!/bin/bash
# Nov 22: v21 = rule 25 (notes/pipeline.md). 12 continuations at start 0.5. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v21.sh >> logs/v21.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export CT_PREFIX=ct21
CT_STARTS="0.5" CT_CONDS="wu_2K_rep500 we_four_rep50" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"
  $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v21_summary.py > logs/v21_summary.log 2>&1 || echo "v21_summary FAILED"
echo "[$(date)] ALL DONE"
