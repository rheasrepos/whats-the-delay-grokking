#!/bin/bash
# Dec 5 (POST HOC): random draws r1, r2 per base for the hold and zeroing controls; 24 runs + the no-training check.
# Resumable. From the repo root:   nohup caffeinate -is ./run_v57r.sh > logs/v57r.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
echo "[$(date)] 57G draws"; python src/ablate57r.py > logs/ablate57r.log 2>&1 || echo "ablate57r FAILED"
python src/rand57_plan.py > logs/v57r_plan.txt || { echo "plan FAILED"; exit 1; }
while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && { echo "skip $name"; continue; }
  echo "[$(date)] $name"; eval "$cmd" > logs/$name.log 2>&1 || echo "$name FAILED"
done < logs/v57r_plan.txt
python src/v57r_summary.py > logs/v57r_summary.log 2>&1 || echo "v57r_summary FAILED"
echo "[$(date)] ALL DONE"
