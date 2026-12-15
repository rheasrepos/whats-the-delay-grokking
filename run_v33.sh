#!/bin/bash
# Nov 23: v33 = rule 33 analyses (no training). Run ONCE after run_v32.sh is ALL DONE:  caffeinate -dims ./run_v33.sh 2>&1 | tee logs/v33.log
cd "$(dirname "$0")"
source .venv/bin/activate
python src/two_timescale_fig.py > logs/two_timescale.log 2>&1 || echo "two_timescale FAILED"
python src/we_stat_vs_T.py > logs/we_stat_vs_T.log 2>&1 || echo "we_stat_vs_T FAILED"
python src/laser_timing.py > logs/laser_timing.log 2>&1 || echo "laser_timing FAILED"
echo "[$(date)] ALL DONE"
