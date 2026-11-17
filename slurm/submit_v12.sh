#!/bin/bash
# v12 width sweep (rule 17). Run from the project folder on the cluster, AFTER the pilot and AFTER rule 17 is final:
#     bash slurm/submit_v12.sh pilot     # 5 short timing jobs (p = 59, not results)
#     bash slurm/submit_v12.sh sweep     # the whole chain, each stage waiting for the one before
# Stages wait with afterany, so one failed array task does not block the rest; every stage skips what is missing
# and is safe to resubmit (finished work is skipped).
set -e
cd "$(dirname "$0")/.."; source slurm/config.sh; mkdir -p logs
case "$V12_ACCOUNT$V12_GPU_CONSTRAINT" in *TODO*) echo "Fill in slurm/config.sh first."; exit 1;; esac
GPU="--account=$V12_ACCOUNT --gres=gpu:1"
[ -n "$V12_GPU_CONSTRAINT" ] && GPU="$GPU --constraint=$V12_GPU_CONSTRAINT"
CPU="--account=$V12_ACCOUNT"     # CPU-only stages: no GPU requested, no partition named
if [ "$1" = "pilot" ]; then
  sbatch $GPU slurm/v12_pilot.sbatch
elif [ "$1" = "sweep" ]; then
  grep -q "^17\. " notes/pipeline.md || { echo "Rule 17 is not in notes/pipeline.md; not submitting."; exit 1; }
  j1=$(sbatch --parsable $GPU slurm/v12_train.sbatch)
  j2=$(sbatch --parsable $CPU --dependency=afterany:$j1 slurm/v12_laser.sbatch)
  j3=$(sbatch --parsable $CPU --dependency=afterany:$j2 slurm/v12_notes.sbatch)
  j4=$(sbatch --parsable $GPU --dependency=afterok:$j3 slurm/v12_ct.sbatch)
  j5=$(sbatch --parsable $CPU --dependency=afterany:$j4 slurm/v12_summary.sbatch)
  echo "submitted: train $j1 -> laser $j2 -> notes $j3 -> cut-then-train $j4 -> summary $j5"
  echo "[$(date)] v12 submitted: $j1 $j2 $j3 $j4 $j5" >> logs/v12.log
else
  echo "usage: bash slurm/submit_v12.sh pilot|sweep"; exit 1
fi
