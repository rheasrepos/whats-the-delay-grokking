#!/bin/bash
# Overnight (Nov 8): (1) weight-decay sweep lambda in {0.3, 3} x 3 seeds (lambda=1 already exists),
# (2) laser.py v5 (adds the embedding cut) on all 9 runs, (3) interp.py (Q4 geometry) on all 9.
# lambda=0.3 gets 80k steps in case it groks late. Safe to re-run: finished training is skipped.
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
for wd in 0.3 3; do
  steps=40000; [ "$wd" = "0.3" ] && steps=80000
  for s in 0 1 2; do
    name=zp113_f03_wd${wd}_s$s
    if [ ! -f runs/$name/metrics.npz ]; then
      echo "[$(date)] train $name ($steps steps)"
      python src/train.py --group zp --p 113 --train_frac 0.3 --wd $wd --steps $steps --seed $s \
        --name $name --no_trajectories > logs/$name.train.log 2>&1 || echo "train $name FAILED"
    fi
  done
done
for name in zp113_f03_tf_s0 zp113_f03_tf_s1 zp113_f03_tf_s2 \
            zp113_f03_wd0.3_s0 zp113_f03_wd0.3_s1 zp113_f03_wd0.3_s2 \
            zp113_f03_wd3_s0 zp113_f03_wd3_s1 zp113_f03_wd3_s2; do
  [ -f runs/$name/metrics.npz ] || continue
  echo "[$(date)] laser + interp $name"
  python src/laser.py  runs/$name > logs/$name.laser_v5.log 2>&1 || echo "laser $name FAILED"
  python src/interp.py runs/$name > logs/$name.interp.log 2>&1   || echo "interp $name FAILED"
done
echo "[$(date)] ALL DONE"
