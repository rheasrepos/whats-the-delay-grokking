#!/bin/bash
# Dec 6 figure restyle, torch scripts: verify the plotted data is unchanged (fig_data_check: must print SAME for every
# script), then redraw the figures with the new labels. Run from the repo root in the .venv:
#   ./run_figcheck_mac.sh 2>&1 | tee logs/figcheck_dec6.log
# Slow ones (bezier51, mode_conn, sharpness, spectra x 12 runs) reuse their caches. landscape57 A/B are NOT re-run here
# (hours); their figure code passed scripts/text_only_check.py only.
cd "$(dirname "$0")"
source .venv/bin/activate
S="src/barlow_r.py src/jlens48.py src/laser_timing.py src/postcut_trace.py src/svdirs54.py src/we_stat_vs_T.py src/bezier51.py src/mode_conn.py src/sharpness.py src/grad57.py src/landscape57.py src/filmstrip_fig.py src/spectra.py"
python scripts/fig_data_check.py $S || { echo "STOP: a script changed its plotted data; do not redraw. Old versions: scripts/old/*_pre_dec6_style.py"; exit 1; }
python scripts/redraw_figs.py $S
echo "now: python scripts/check_figures.py --all   (provenance table -> notes/check_figures.md)"
