#!/bin/bash
#SBATCH --job-name=v12_laser
#SBATCH --array=0-29
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_%x_%A_%a.out
# Stage 2 (CPU only, no GPU hours): laser -> interp on one base run, as in run_v11.sh. Resumable via the .done marks.
source slurm/config.sh; v12_env; v12_decode $SLURM_ARRAY_TASK_ID
name=$V12_NAME
[ -f runs/$name/metrics.npz ] || { echo "$name was not trained; skipping"; exit 0; }
if [ ! -f runs/$name/.v12_laser_done ]; then
  echo "[$(date)] laser $name"
  python src/laser.py runs/$name > logs/$name.laser_v12.log 2>&1 && touch runs/$name/.v12_laser_done || { echo "laser $name FAILED"; exit 1; }
fi
if [ ! -f runs/$name/.v12_interp_done ]; then
  echo "[$(date)] interp $name"
  python src/interp.py runs/$name > logs/$name.interp_v12.log 2>&1 && touch runs/$name/.v12_interp_done || echo "interp $name FAILED"
fi
echo "[$(date)] done $name"
