#!/bin/bash
# Dec 15: redraw the six blog figures that need torch, with the figure-text cleanup and the post's color key.
# Run from the repo root on the Mac (the conda env that has torch):   bash scripts/run_torch_figs.sh
# Notes files these scripts also write are backed up first and restored after, so only the figures change.
cd "$(dirname "$0")/.."
export PYTHONPATH=tools/figclean MPLBACKEND=Agg
B=$(mktemp -d); for n in bezier51 sharpness laser_timing svdirs54 weight_movement grad57; do cp notes/$n.md "$B/" 2>/dev/null; done
I=blog/assets/img/2026-12-15-rm7722-whats-the-delay
for s in ${@:-laser_timing svdirs54 sharpness bezier51 grad57 weight_movement}; do
  echo "=== $s"; python src/$s.py 2>&1 | grep -E "figclean|wrote|Error" | grep -v mathdefault
done
for n in bezier51 sharpness laser_timing svdirs54 weight_movement grad57; do [ -f "$B/$n.md" ] && cp "$B/$n.md" notes/$n.md; done
cp figures/laser_timing.png figures/svdirs54.png figures/sharpness.png figures/bezier51.png figures/weight_movement.png $I/
cp figures/grad57.png $I/grad_share_we.png
echo "done: copied 6 figures into $I"
