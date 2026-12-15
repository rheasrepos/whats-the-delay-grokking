#!/bin/bash
# Nov 27: v47 = rule 47 (notes/pipeline.md). (b) frequency check on saved ct46 checkpoints (no training), then
# (a) 54 random-subspace continuations on seeds 3-5. Resumable.  Start ONCE:  nohup caffeinate -dims ./run_v47.sh >> logs/v47.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
[ -f notes/freq47.md ] || { echo "[$(date)] freq47"; python src/freq47.py > logs/freq47.log 2>&1 || echo "freq47 FAILED"; }
python src/rand47_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name); [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"; $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
python src/v47_summary.py > logs/v47_summary.log 2>&1 || echo "v47 summary FAILED"
echo "[$(date)] ALL DONE"
