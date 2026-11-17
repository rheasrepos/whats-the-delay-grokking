#!/bin/bash
# Nov 17: v13 = redo the Q4 barrier analysis (src/interp.py) at the neuron-level rank 2K of correction 14.
# The earlier runs used laser.npz "kstar" (old output-axis k*). No training; about a minute per run on the Mac.
# Old outputs are kept: runs/<r>/interp_oldk.npz and figures/archive_stale/<r>_interp_oldk.png. Resumable.
# Start:  ./run_v13_interp.sh 2>&1 | tee logs/v13_interp.log
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs figures/archive_stale
python src/versions.py | tail -1
grep -E '^\| (zp113|zp97)\S+ \| ref ' notes/key_check.md | while IFS='|' read -r _ name _ _ K _; do
  name=$(echo $name); K=$(echo $K); k=$((2 * K))
  [ -f runs/$name/.v13_interp_done ] && continue
  [ -f runs/$name/interp.npz ] && cp -n runs/$name/interp.npz runs/$name/interp_oldk.npz
  [ -f figures/${name}_interp.png ] && cp -n figures/${name}_interp.png figures/archive_stale/${name}_interp_oldk.png
  echo "[$(date)] interp $name at rank $k"
  python src/interp.py runs/$name --k $k > logs/$name.interp_v13.log 2>&1 && touch runs/$name/.v13_interp_done || echo "interp $name FAILED"
done
python src/interp_summary.py > logs/interp_summary_v13.log 2>&1 || echo "interp_summary FAILED"
echo "[$(date)] ALL DONE"
