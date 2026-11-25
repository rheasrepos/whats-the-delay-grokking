#!/bin/bash
# Nov 23: v32 = rule 32 (36 continuations on the fresh seeds 3-5). Resumable.
# Start ONCE, after run_v29.sh is ALL DONE:  nohup caffeinate -dims ./run_v32.sh >> logs/v32.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
python src/const_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name); [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v32_summary.py > logs/v32_summary.log 2>&1 || echo "v32 summary FAILED"
echo "[$(date)] ALL DONE"
