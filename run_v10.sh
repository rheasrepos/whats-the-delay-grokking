#!/bin/bash
# Nov 13: v10 cut-then-train on the Nanda-match runs (exploratory, outside rules 1-16).
# Same design as rule 16 (run_v8.sh) on nanda113_f03_s{0,1,2}: starts at 0.5 / 0.8 of the clean grok step,
# conditions restart / wu_val / wout_val / wu_2K, every continuation with --nanda_init (biases stay frozen at zero,
# float64 loss; weights are NOT reinitialized because --init_from is set). 24 short runs. Resumable.
# Start ONCE:  nohup caffeinate -is ./run_v10.sh >> logs/v10.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
export KEY_MD=notes/v9_key_check.md CT_EXTRA=--nanda_init
export CT_BASES="nanda113_f03_s0:1:0 nanda113_f03_s1:1:1 nanda113_f03_s2:1:2"
python src/cut_train_plan.py | while IFS='|' read -r name cmd; do
  name=$(echo $name)
  [ -f runs/$name/metrics.npz ] && continue
  echo "[$(date)] $name"
  $cmd > logs/$name.log 2>&1 || echo "$name FAILED"
done
CT_GLOB="runs/ct_nanda113_*" OUT_MD=notes/v10_cut_train.md python src/ct_summary.py > logs/v10_ct_summary.log 2>&1 || echo "ct_summary FAILED"
echo "[$(date)] ALL DONE"
