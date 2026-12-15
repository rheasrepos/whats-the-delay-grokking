#!/bin/bash
# Dec 5 (POST HOC): 3 per-base random draws for the 42 transfer-setting runs (126 runs). Resumable. Start it after
# run_v57r.sh has finished ("ALL DONE" in logs/v57r.log). From the repo root:
#   nohup caffeinate -is ./run_prand.sh > logs/prand.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
echo "[$(date)] replay check"
python scripts/replay_check.py ct22_zp97_f03_tf_s0_four_rand0 --tol 1e-3 > logs/prand_replay.log 2>&1 || { echo "replay FAILED"; exit 1; }
grep -q "TOLERANCE PASS" logs/prand_replay.log || { echo "replay outside tolerance: stopping, see logs/prand_replay.log"; exit 1; }
echo "replay within tolerance (Dec 7 gate: T equal, metrics within 1e-3)"
python src/prand_plan.py > logs/prand_plan.txt || { echo "plan FAILED"; exit 1; }
while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && { echo "skip $name"; continue; }
  echo "[$(date)] $name"; eval "$cmd" > logs/$name.log 2>&1 || echo "$name FAILED"
done < logs/prand_plan.txt
python src/v_prand_summary.py > logs/v_prand_summary.log 2>&1 || echo "v_prand_summary FAILED"
echo "[$(date)] ALL DONE"
