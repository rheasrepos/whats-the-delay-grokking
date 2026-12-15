#!/bin/bash
# Nov 10: close the proposal gaps. (1) second prime: p=97, 30% train, wd 1, 3 seeds (60k steps);
# (2) laser.py v6 (validation-split rank selection, F_K-restriction agreement, overlap at every k),
#     interp.py v6 (adds the final-checkpoint perturbation) on all 12 runs; (3) spectra.py v6 (every matrix).
# Safe to re-run: finished training is skipped; v5 laser results are kept as laser_v5.npz.
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
for s in 0 1 2; do
  name=zp97_f03_tf_s$s
  if [ ! -f runs/$name/metrics.npz ]; then
    echo "[$(date)] train $name (60000 steps)"
    python src/train.py --group zp --p 97 --train_frac 0.3 --wd 1 --steps 60000 --seed $s \
      --name $name --no_trajectories > logs/$name.train.log 2>&1 || echo "train $name FAILED"
  fi
done
RUNS="zp113_f03_tf_s0 zp113_f03_tf_s1 zp113_f03_tf_s2 zp113_f03_wd0.3_s0 zp113_f03_wd0.3_s1 zp113_f03_wd0.3_s2 zp113_f03_wd3_s0 zp113_f03_wd3_s1 zp113_f03_wd3_s2 zp97_f03_tf_s0 zp97_f03_tf_s1 zp97_f03_tf_s2"
for name in $RUNS; do
  [ -f runs/$name/metrics.npz ] || continue
  [ -f runs/$name/laser.npz ] && [ ! -f runs/$name/laser_v5.npz ] && cp runs/$name/laser.npz runs/$name/laser_v5.npz
  if [ ! -f runs/$name/.v6_laser_done ]; then
    echo "[$(date)] laser $name"
    python src/laser.py runs/$name > logs/$name.laser_v6.log 2>&1 && touch runs/$name/.v6_laser_done || echo "laser $name FAILED"
  fi
  if [ -f runs/$name/.v6_laser_done ] && [ ! -f runs/$name/.v6_interp_done ]; then
    echo "[$(date)] interp $name"
    python src/interp.py runs/$name > logs/$name.interp_v6.log 2>&1 && touch runs/$name/.v6_interp_done || echo "interp $name FAILED"
  fi
done
echo "[$(date)] spectra"
python src/spectra.py $(for n in $RUNS; do [ -f runs/$n/metrics.npz ] && echo runs/$n; done) > logs/spectra_v6.log 2>&1 || echo "spectra FAILED"
echo "[$(date)] ALL DONE"
