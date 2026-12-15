#!/bin/bash
# Nov 19: v17 = rule 21 (notes/pipeline.md). 192 continuations; PRIMARY start 0.5 first. Resumable.
# Start ONCE:  nohup caffeinate -dims ./run_v17.sh >> logs/v17.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export CT_PREFIX=ct17
C=$(for e in 0 1; do for u in 0 1; do for o in 0 1; do for i in 0 1; do echo -n "fx_$e$u$o$i "; done; done; done; done)
batch() {
  CT_STARTS="$1" CT_CONDS="$C" python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
    name=$(echo $name)
    [ -f runs/$name/metrics.npz ] && continue
    echo "[$(date)] $name"
    $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
  done
  python src/v17_summary.py > logs/v17_summary.log 2>&1 || echo "v17_summary FAILED"
}
batch "0.5"
batch "0.8"
echo "[$(date)] ALL DONE"
