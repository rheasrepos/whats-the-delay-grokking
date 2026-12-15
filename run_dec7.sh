#!/bin/bash
# Dec 7 (POST HOC, registered in notes/pipeline.md Dec 7): norm-matched ablation controls (no training, minutes), zeroing at
# the 0.8 start (24 runs), their summary, the hold/zero figure, then the per-base random draws for Report Figure 2
# (run_prand.sh, 126 runs, several days). Resumable. Start after run_figcheck_mac.sh has finished. From the repo root:
#   nohup caffeinate -is ./run_dec7.sh > logs/dec7.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
echo "[$(date)] long replay (drift check, Dec 7)"
[ -f runs/_replay_ct32_zp113_f03_tf_s3_f0.25_restart/metrics.npz ] || python -u scripts/replay_check.py ct32_zp113_f03_tf_s3_f0.25_restart --tol 1e-3 > logs/replay_long.log 2>&1 || echo "long replay FAILED"
tail -3 logs/replay_long.log
echo "[$(date)] ablation controls"; python -u src/ablate57n.py > logs/ablate57n.log 2>&1 || echo "ablate57n FAILED"
python -u src/zero80_plan.py > logs/zero80_plan.txt || { echo "zero80 plan FAILED"; exit 1; }
while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && { echo "skip $name"; continue; }
  echo "[$(date)] $name"; eval "$cmd" > logs/$name.log 2>&1 || echo "$name FAILED"
done < logs/zero80_plan.txt
python -u src/v57z8_summary.py > logs/v57z8_summary.log 2>&1 || echo "v57z8_summary FAILED"
python -u src/holdzero_fig.py > logs/holdzero_fig.log 2>&1 || echo "holdzero_fig FAILED"
echo "[$(date)] zeroing at 0.8 DONE; starting run_prand.sh"
./run_prand.sh
echo "[$(date)] ALL DONE"
