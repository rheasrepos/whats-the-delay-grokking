#!/bin/bash
# Nov 25: rules 39-41 (42 continuations, 10-step evaluation). Resumable.  Start ONCE:  nohup caffeinate -dims ./run_v39.sh >> logs/v39.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
run() { name=$(echo $1); cmd=$2; [ -f runs/$name/metrics.npz ] && return; echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 < /dev/null || echo "$name FAILED"; }
export CT_PREFIX=ct39 CT_EVAL=10 CT_MIN_TG=1.5
for spec in "0.25|restart we_from_late" "0.9|restart we_from_early" "0.8|restart we_fourout" "0.5|we_four_winonly"; do
  CT_STARTS="${spec%%|*}" CT_CONDS="${spec#*|}" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do run "$name" "$cmd"; done
done
python src/v39_summary.py > logs/v39_summary.log 2>&1 || echo "v39 summary FAILED"
echo "[$(date)] ALL DONE"
