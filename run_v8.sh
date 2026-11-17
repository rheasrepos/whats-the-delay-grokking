#!/bin/bash
# Nov 13: (1) neuron-level Q3 (rule 15, minutes); (2) cut-then-train, 48 short runs (rule 16); (3) summaries.
# Resumable: finished runs (metrics.npz present) are skipped. Start ONCE:  nohup caffeinate -is ./run_v8.sh >> logs/v8.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
if [ ! -f notes/neuron_q3.md ]; then
  echo "[$(date)] neuron_q3"; python src/neuron_q3.py > logs/neuron_q3.log 2>&1 || echo "neuron_q3 FAILED"
fi
python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"
  $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/ct_summary.py > logs/ct_summary.log 2>&1 || echo "ct_summary FAILED"
echo "[$(date)] ALL DONE"
