#!/bin/bash
# Nov 13: v9 Nanda-match robustness check (exploratory, outside rules 1-16).
# Trains nanda113_f03_s{0,1,2} = zp113_f03_tf_s{0,1,2} with --nanda_init (TL-style init, frozen zero biases,
# float64 loss), then the same analysis chain (laser -> key_check -> neuron_q3) into SEPARATE notes, then compares.
# The original runs are not retrained or touched. Resumable. Start ONCE:  nohup caffeinate -is ./run_v9.sh >> logs/v9.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
for s in 0 1 2; do
  name=nanda113_f03_s$s
  if [ ! -f runs/$name/metrics.npz ]; then
    echo "[$(date)] train $name"
    python src/train.py --group zp --p 113 --train_frac 0.3 --wd 1 --steps 40000 --seed $s \
      --name $name --no_trajectories --nanda_init > logs/$name.train.log 2>&1 || echo "train $name FAILED"
  fi
  if [ -f runs/$name/metrics.npz ] && [ ! -f runs/$name/.v9_laser_done ]; then
    echo "[$(date)] laser $name"
    python src/laser.py runs/$name > logs/$name.laser.log 2>&1 && touch runs/$name/.v9_laser_done || echo "laser $name FAILED"
  fi
done
export RUN_GLOBS="runs/nanda113_f03_*" KEY_MD=notes/v9_key_check.md OUT_MD=notes/v9_neuron_q3.md
echo "[$(date)] key_check (v9)"; python src/key_check.py > logs/v9_key_check.log 2>&1 || echo "key_check FAILED"
echo "[$(date)] neuron_q3 (v9)"; python src/neuron_q3.py > logs/v9_neuron_q3.log 2>&1 || echo "neuron_q3 FAILED"
unset RUN_GLOBS KEY_MD OUT_MD
echo "[$(date)] summary"; python src/v9_summary.py > logs/v9_summary.log 2>&1 || echo "v9_summary FAILED"
echo "[$(date)] ALL DONE"
