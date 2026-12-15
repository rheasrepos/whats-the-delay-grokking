#!/bin/bash
# Nov 11: laser.py v7 on all 12 runs (K cap lifted, attention cuts, fine rank grid on the output-side cuts,
# greedy composed cuts), then interp.py again (k* changes where K was capped). No training.
# Resumable: each finished step is marked; v6 results are kept as laser_v6.npz.
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
RUNS="zp113_f03_tf_s0 zp113_f03_tf_s1 zp113_f03_tf_s2 zp113_f03_wd0.3_s0 zp113_f03_wd0.3_s1 zp113_f03_wd0.3_s2 zp113_f03_wd3_s0 zp113_f03_wd3_s1 zp113_f03_wd3_s2 zp97_f03_tf_s0 zp97_f03_tf_s1 zp97_f03_tf_s2"
for name in $RUNS; do
  [ -f runs/$name/metrics.npz ] || continue
  [ -f runs/$name/laser.npz ] && [ ! -f runs/$name/laser_v6.npz ] && cp runs/$name/laser.npz runs/$name/laser_v6.npz
  if [ ! -f runs/$name/.v7_laser_done ]; then
    echo "[$(date)] laser $name"
    python src/laser.py runs/$name > logs/$name.laser_v7.log 2>&1 && touch runs/$name/.v7_laser_done || echo "laser $name FAILED"
  fi
  if [ -f runs/$name/.v7_laser_done ] && [ ! -f runs/$name/.v7_interp_done ]; then
    echo "[$(date)] interp $name"
    python src/interp.py runs/$name > logs/$name.interp_v7.log 2>&1 && touch runs/$name/.v7_interp_done || echo "interp $name FAILED"
  fi
done
echo "[$(date)] ALL DONE"
