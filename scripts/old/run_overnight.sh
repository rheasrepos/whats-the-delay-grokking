#!/bin/bash
# Overnight mainline runs: Nanda et al.'s setup (p=113, 30% train, 40k full-batch epochs), 3 seeds,
# then lenses (measures.py) and the LASER cut grid (laser.py) on each. Safe to re-run: finished runs are skipped.
cd "$(dirname "$0")"
source .venv/bin/activate
for s in 0 1 2; do
  name=zp113_f03_tf_s$s
  if [ ! -f runs/$name/metrics.npz ]; then
    echo "[$(date)] training $name"
    python src/train.py --group zp --p 113 --train_frac 0.3 --steps 40000 --seed $s \
      --name $name --no_trajectories > logs/$name.train.log 2>&1 || { echo "train $name FAILED"; continue; }
  fi
  echo "[$(date)] measures + laser $name"
  python src/measures.py runs/$name > logs/$name.measures.log 2>&1 || echo "measures $name FAILED"
  python src/laser.py   runs/$name > logs/$name.laser.log 2>&1   || echo "laser $name FAILED"
done
echo "[$(date)] ALL DONE"
