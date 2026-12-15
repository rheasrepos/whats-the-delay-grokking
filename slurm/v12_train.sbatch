#!/bin/bash
#SBATCH --job-name=v12_train
#SBATCH --array=0-29
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm_%x_%A_%a.out
# Stage 1 (GPU): train one base run. Same command as run_v11.sh / run_sweep.sh, plus the two width flags.
source slurm/config.sh; v12_env; v12_decode $SLURM_ARRAY_TASK_ID
name=$V12_NAME
if [ ! -f runs/$name/metrics.npz ]; then
  echo "[$(date)] train $name ($V12_STEPS steps)"
  python src/train.py --group zp --p 113 --train_frac 0.3 --wd $V12_WD --steps $V12_STEPS --seed $V12_S \
    --d_model $V12_D --d_mlp $((4 * V12_D)) --name $name --no_trajectories > logs/$name.train.log 2>&1 \
    || { echo "train $name FAILED"; exit 1; }
fi
echo "[$(date)] done $name"
