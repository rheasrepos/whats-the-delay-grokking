#!/bin/bash
# Nov 27: v46 = rule 46 (notes/pipeline.md): wrong-frequency W_E projection, 54 continuations on fresh seeds 3-5. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v46.sh >> logs/v46.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
python src/wrongfreq_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name); [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v46_summary.py > logs/v46_summary.log 2>&1 || echo "v46 summary FAILED"
echo "[$(date)] ALL DONE"
