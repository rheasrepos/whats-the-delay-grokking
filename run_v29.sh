#!/bin/bash
# Nov 23: v29 = rules 29-30 (30 continuations at start 0.5), then rule 31 (analysis only). Resumable.
# Start ONCE, after run_v22.sh is ALL DONE:  nohup caffeinate -dims ./run_v29.sh >> logs/v29.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export CT_PREFIX=ct29
CT_STARTS="0.5" CT_CONDS="we_lr10 we_lr3 we_lr0 wu_lr10 we_scale we_svd_nm" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name); [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v29_summary.py > logs/v29_summary.log 2>&1 || echo "v29 summary FAILED"
echo "[$(date)] rule 31 trace"; python src/postcut_trace.py > logs/postcut_trace.log 2>&1 || echo "postcut_trace FAILED"
echo "[$(date)] ALL DONE"
