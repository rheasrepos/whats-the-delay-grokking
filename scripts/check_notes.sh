#!/bin/bash
# Re-run every summary script (those needing torch are skipped where torch is missing) and check that notes/*.md come out byte-identical. Changes nothing if they do;
# if a file differs it is reported and the committed version is put back.   scripts/check_notes.sh
cd "$(dirname "$0")/.."
TMP=$(mktemp -d); cp notes/*.md "$TMP"/; n=0; bad=0
for f in src/v*_summary.py src/robust55.py; do
  if grep -qw "torch" "$f" && ! python3 -c "import torch" 2>/dev/null; then echo "skip (needs torch, not installed here): $f"; continue; fi
  python3 "$f" > /dev/null 2> "$TMP/err.txt" && n=$((n+1)) || { echo "ERROR in $f: $(tail -1 "$TMP/err.txt")"; bad=1; }
done
for f in notes/*.md; do cmp -s "$f" "$TMP/$(basename "$f")" || { echo "DIFFERS: $f"; cp "$TMP/$(basename "$f")" "$f"; bad=1; }; done
[ $bad = 0 ] && echo "OK: $n summary scripts re-run, every notes file identical" || echo "CHECK FAILED"
