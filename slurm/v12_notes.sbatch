#!/bin/bash
#SBATCH --job-name=v12_notes
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_%x_%j.out
# Stage 3 (CPU): the cross-run steps of run_v11.sh on the 30 sweep runs, written to notes/v12_*.md.
# The env overrides keep notes/key_check.md, neuron_q3.md and recompute_k.md (rules 14-15 on the 12 original runs) untouched.
source slurm/config.sh; v12_env
DONE=$(for d in runs/w*_wd*_s*; do [ -f $d/.v12_laser_done ] && echo $d; done)
echo "runs with laser done: $(echo $DONE | wc -w) of 30"
# spectra.py always writes figures/spectra_all.png; keep the 12-run original and store the sweep's as v12_spectra_all.png.
[ -f figures/spectra_all.png ] && mv -n figures/spectra_all.png figures/spectra_all_12runs.png
echo "[$(date)] spectra";   python src/spectra.py $DONE > logs/spectra_v12.log 2>&1 || echo "spectra FAILED"
[ -f figures/spectra_all.png ] && mv -n figures/spectra_all.png figures/v12_spectra_all.png
[ -f figures/spectra_all_12runs.png ] && mv -n figures/spectra_all_12runs.png figures/spectra_all.png
export RUN_GLOBS="$(echo $DONE)" KEY_MD=notes/v12_key_check.md
echo "[$(date)] key_check";   python src/key_check.py   > logs/key_check_v12.log 2>&1   || { echo "key_check FAILED"; exit 1; }
echo "[$(date)] neuron_q3";   OUT_MD=notes/v12_neuron_q3.md   python src/neuron_q3.py   > logs/neuron_q3_v12.log 2>&1   || echo "neuron_q3 FAILED"
echo "[$(date)] recompute_k"; OUT_MD=notes/v12_recompute_k.md python src/recompute_k.py > logs/recompute_k_v12.log 2>&1 || echo "recompute_k FAILED"
echo "[$(date)] ALL DONE"
