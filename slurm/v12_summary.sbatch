#!/bin/bash
#SBATCH --job-name=v12_summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm_%x_%j.out
# Stage 5 (CPU): one rule-16 table per width -> notes/v12_cut_train_w<d>.md (ct_summary.py unchanged).
source slurm/config.sh; v12_env
for D in "${V12_WIDTHS[@]}"; do
  CT_GLOB="runs/ct_w${D}_*" OUT_MD=notes/v12_cut_train_w$D.md python src/ct_summary.py > logs/v12_ct_summary_w$D.log 2>&1 || echo "ct_summary w$D FAILED"
done
echo "[$(date)] ALL DONE"
