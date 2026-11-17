#!/bin/bash
#SBATCH --job-name=v12_pilot
#SBATCH --array=0-4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm_%x_%A_%a.out
# TIMING PILOT ONLY (rule 17): p = 59, one seed per width, 2000 steps + laser. Not part of results; never analysed.
# Prints seconds per training step on the A100 and the laser wall time, to check the compute estimate.
source slurm/config.sh; v12_env
D=${V12_WIDTHS[$SLURM_ARRAY_TASK_ID]}; name=pilot59_w$D
nvidia-smi --query-gpu=name --format=csv,noheader
t0=$(date +%s)
python src/train.py --group zp --p 59 --train_frac 0.3 --wd 1 --seed 0 --steps 2000 --d_model $D --d_mlp $((4 * D)) \
  --no_trajectories --name $name > logs/$name.train.log 2>&1 || { echo "pilot train FAILED"; exit 1; }
t1=$(date +%s); echo "PILOT d_model=$D train: $((t1 - t0)) s for 2000 steps = $(python -c "print(($t1-$t0)/2000)") s/step"
python src/laser.py runs/$name > logs/$name.laser.log 2>&1 || echo "pilot laser FAILED"
t2=$(date +%s); echo "PILOT d_model=$D laser: $((t2 - t1)) s for $(ls runs/$name/ckpt_*.pt | wc -l) checkpoints (p = 59)"
