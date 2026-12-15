#!/bin/bash
# Nov 24: v34 = rule 34 (freeze W_U, 6 runs) + rule 35 (multiplication, right basis, 18 runs) + 33a partial correlation. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v34.sh >> logs/v34.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
run() { name=$(echo $1); cmd=$2; [ -f runs/$name/metrics.npz ] && return; echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"; }
CT_PREFIX=ct34 CT_STARTS="0.5" CT_CONDS="wu_lr0" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
python src/mult_plan.py | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
python src/v34_summary.py > logs/v34_summary.log 2>&1 || echo "v34 summary FAILED"
python src/we_stat_vs_T.py > logs/we_stat_vs_T.log 2>&1 || echo "we_stat_vs_T FAILED"
echo "[$(date)] ALL DONE"
