#!/bin/bash
# Nov 19: v16 = rule 20 (notes/pipeline.md). 36 continuations; PRIMARY cell (start 0.5) first. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v16.sh >> logs/v16.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export CT_PREFIX=ct16
batch() {
  CT_STARTS="$1" CT_CONDS="$2" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
    name=$(echo $name)
    [ -f runs/$name/metrics.npz ] && continue
    echo "[$(date)] $name"
    $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
  done
}
batch "0.5" "we_svd we_svd4K"
batch "0.25" "we_svd we_svd4K"
batch "0.8" "we_svd we_svd4K"
echo "[$(date)] ALL DONE"
