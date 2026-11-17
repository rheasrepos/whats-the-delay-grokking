#!/bin/bash
# Re-run only the LASER analysis (no retraining) on the mainline seeds, with key frequencies now
# chosen functionally from each run's final W_L (laser.py v2). ~30 min per seed.
cd "$(dirname "$0")"
source .venv/bin/activate
for s in 0 1 2; do
  name=zp113_f03_tf_s$s
  echo "[$(date)] laser $name"
  python src/laser.py runs/$name > logs/$name.laser_v4.log 2>&1 || echo "laser $name FAILED"
done
echo "[$(date)] ALL DONE"
