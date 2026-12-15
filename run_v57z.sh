#!/bin/bash
# 57F/57G (Dec 4): zero W_E's key part. G = no training (6 bases); F = 12 new continuations. Resumable. Start it only after
# run_v57.sh has finished ("ALL DONE" in logs/v57.log). From the repo root:
#   nohup caffeinate -is ./run_v57z.sh > logs/v57z.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
echo "[$(date)] 57G"; python src/ablate57.py > logs/ablate57.log 2>&1 || echo "ablate57 FAILED"
python src/zero57_plan.py > logs/v57z_plan.txt || { echo "plan FAILED"; exit 1; }
while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && { echo "skip $name"; continue; }
  echo "[$(date)] $name"; eval "$cmd" > logs/$name.log 2>&1 || echo "$name FAILED"
done < logs/v57z_plan.txt
python src/v57z_summary.py > logs/v57z_summary.log 2>&1 || echo "v57z_summary FAILED"
echo "[$(date)] ALL DONE"
