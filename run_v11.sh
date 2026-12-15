#!/bin/bash
# Nov 14: v11 = plan item "rerun wd 0.3 seed 2 for 120k steps, so all nine runs finish grokking".
# The 80k run only reached 95% at its last step, so its reference checkpoint precedes the grok (excluded from
# rule 15 and the K-dependent results). Same settings and seed, 120000 steps. The old run is MOVED (not deleted)
# to runs_archive/zp113_f03_wd0.3_s2_80k. Then the same analysis chain as v6/v7: laser -> interp on this run,
# spectra on all 12 runs (as in v6, so figures/spectra_all.png keeps every run), key_check + neuron_q3 on all runs.
# notes/key_check.md and notes/neuron_q3.md are backed up first to notes/archive/*_pre_v11.md.
# Resumable. Start ONCE:  nohup caffeinate -is ./run_v11.sh >> logs/v11.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs runs_archive notes/archive
name=zp113_f03_wd0.3_s2
if grep -q '"steps": 80000' runs/$name/config.json 2>/dev/null; then
  [ -e runs_archive/${name}_80k ] && { echo "runs_archive/${name}_80k exists; stopping"; exit 1; }
  echo "[$(date)] archive 80k run"; mv -n runs/$name runs_archive/${name}_80k
fi
[ -f notes/archive/key_check_pre_v11.md ] || cp -n notes/key_check.md notes/archive/key_check_pre_v11.md
[ -f notes/archive/neuron_q3_pre_v11.md ] || cp -n notes/neuron_q3.md notes/archive/neuron_q3_pre_v11.md
if [ ! -f runs/$name/metrics.npz ]; then
  echo "[$(date)] train $name (120000 steps)"
  python src/train.py --group zp --p 113 --train_frac 0.3 --wd 0.3 --steps 120000 --seed 2 \
    --name $name --no_trajectories > logs/$name.train_v11.log 2>&1 || { echo "train $name FAILED"; exit 1; }
fi
if [ ! -f runs/$name/.v11_laser_done ]; then
  echo "[$(date)] laser $name"
  python src/laser.py runs/$name > logs/$name.laser_v11.log 2>&1 && touch runs/$name/.v11_laser_done || { echo "laser FAILED"; exit 1; }
fi
if [ ! -f runs/$name/.v11_interp_done ]; then
  echo "[$(date)] interp $name"
  python src/interp.py runs/$name > logs/$name.interp_v11.log 2>&1 && touch runs/$name/.v11_interp_done || echo "interp FAILED"
fi
RUNS="zp113_f03_tf_s0 zp113_f03_tf_s1 zp113_f03_tf_s2 zp113_f03_wd0.3_s0 zp113_f03_wd0.3_s1 zp113_f03_wd0.3_s2 zp113_f03_wd3_s0 zp113_f03_wd3_s1 zp113_f03_wd3_s2 zp97_f03_tf_s0 zp97_f03_tf_s1 zp97_f03_tf_s2"
echo "[$(date)] spectra"; python src/spectra.py $(for n in $RUNS; do echo runs/$n; done) > logs/spectra_v11.log 2>&1 || echo "spectra FAILED"
echo "[$(date)] key_check"; python src/key_check.py > logs/key_check_v11.log 2>&1 || echo "key_check FAILED"
echo "[$(date)] neuron_q3"; python src/neuron_q3.py > logs/neuron_q3_v11.log 2>&1 || echo "neuron_q3 FAILED"
echo "[$(date)] ALL DONE"
