#!/bin/bash
# Nov 17: v15 = rule 19 (notes/pipeline.md). 156 continuations; PRIMARY cell first. Resumable.
# Start ONCE:  nohup caffeinate -is ./run_v15.sh >> logs/v15.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export CT_PREFIX=ct15
batch() {
  CT_STARTS="$1" CT_CONDS="$2" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
    name=$(echo $name)
    [ -f runs/$name/metrics.npz ] && continue
    echo "[$(date)] $name"
    $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
  done
  python src/v15_summary.py > logs/v15_summary.log 2>&1 || echo "v15_summary FAILED"
}
batch "0.5" "we_four we_four_rand0"
batch "0.8" "we_four we_four_rand0 wu_4K_rand0 wu_r32_rand0 wu_r64_rand0 wout_2K_rand0 win_2K_rand0 we_2K_rand0"
batch "0.25" "restart restart_rep restart_p1 restart_p2 restart_p3 we_four we_four_rand0 wu_2K wu_2K_rand0"
batch "0.1" "restart restart_rep restart_p1 restart_p2 restart_p3 wu_2K wu_2K_rand0"
echo "[$(date)] ALL DONE"
