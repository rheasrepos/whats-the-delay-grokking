#!/bin/bash
# Rule 57 (Dec 4): A-D analyses from saved checkpoints, E = 12 new continuations. Resumable. Run from the repo root:
#   nohup caffeinate -is ./run_v57.sh > logs/v57.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
python src/hold57_plan.py > logs/v57_plan.txt || { echo "plan FAILED"; exit 1; }
while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && { echo "skip $name"; continue; }
  echo "[$(date)] $name"; eval "$cmd" > logs/$name.log 2>&1 || echo "$name FAILED"
done < logs/v57_plan.txt
python src/v57_summary.py > logs/v57_summary.log 2>&1 || echo "v57_summary FAILED"
echo "[$(date)] 57C"; python src/grad57.py > logs/grad57.log 2>&1 || echo "grad57 FAILED"
echo "[$(date)] 57D"; python src/landscape57.py D > logs/landscape57D.log 2>&1 || echo "57D FAILED"
echo "[$(date)] 57B"; python src/landscape57.py B > logs/landscape57B.log 2>&1 || echo "57B FAILED"
echo "[$(date)] 57A"; python src/landscape57.py A > logs/landscape57A.log 2>&1 || echo "57A FAILED"
echo "[$(date)] ALL DONE"
