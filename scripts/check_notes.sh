#!/bin/bash
# Re-run every summary script (those needing torch are skipped where torch is missing) and check that notes/*.md come out byte-identical. Changes nothing if they do;
# if a file differs it is reported and the committed version is put back.   scripts/check_notes.sh
cd "$(dirname "$0")/.."
TMP=$(mktemp -d); cp notes/*.md "$TMP"/; n=0; bad=0
# Dec 4: also the notes-only scripts that read every run folder, and the p = 97 run of v18_summary.py (run_v22.sh's env).
# src/inventory.py is left out on purpose: it lists the files present, so it changes whenever runs are added.
for f in src/v*_summary.py src/robust55.py src/fixed_points.py src/interp_summary.py src/cut_mechanism.py p97; do
  if [ "$f" = p97 ]; then
    RECIPE_PREFIX=ct22 RECIPE_NEW="zp97_f03_tf_s0:1.0:0 zp97_f03_tf_s1:1.0:1 zp97_f03_tf_s2:1.0:2" RECIPE_OUT=notes/v22_rule22_p97.md \
      RECIPE_TITLE="p = 97 (zp97_f03_tf_s0-2)" python3 src/v18_summary.py > /dev/null 2> "$TMP/err.txt" && n=$((n+1)) || { echo "ERROR in p97 summary: $(tail -1 "$TMP/err.txt")"; bad=1; }
    continue
  fi
  if grep -qw "torch" "$f" && ! python3 -c "import torch" 2>/dev/null; then echo "skip (needs torch, not installed here): $f"; continue; fi
  python3 "$f" > /dev/null 2> "$TMP/err.txt" && n=$((n+1)) || { echo "ERROR in $f: $(tail -1 "$TMP/err.txt")"; bad=1; }
done
for f in notes/*.md; do
  if [ ! -e "$TMP/$(basename "$f")" ]; then echo "NEW (written by a summary script, nothing to compare with): $f"; continue; fi
  cmp -s "$f" "$TMP/$(basename "$f")" || { echo "DIFFERS: $f"; cp "$TMP/$(basename "$f")" "$f"; bad=1; }
done
[ $bad = 0 ] && echo "OK: $n summary scripts re-run, every notes file identical" || echo "CHECK FAILED"
