#!/bin/bash
# Move model checkpoints (runs/*/ckpt_*.pt) to an external drive, safely. Nothing else is moved: metrics, configs,
# splits, derived .npz, logs, notes and figures stay on the Mac, so every reported number can still be regenerated.
#
#   scripts/archive_ckpts.sh /Volumes/<DRIVE>            # 1. copy + checksum-verify + write markers (deletes NOTHING)
#   scripts/archive_ckpts.sh /Volumes/<DRIVE> --delete   # 2. re-verify every file on the drive, THEN delete local copies
#   scripts/archive_ckpts.sh /Volumes/<DRIVE> --restore  # copy them all back (any time)
#
# Records what moved where: notes/offline_storage.md (human-readable), notes/ckpt_archive.sha256 (one line per file),
# and runs/<run>/CHECKPOINTS_ON_EXTERNAL_DRIVE.txt in each affected run folder. Skips the rule-44 width runs
# (zp113_f03_tf_d*, ct44_*), which are still being written.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 /Volumes/<DRIVE> [--delete|--restore]"; exit 1; }
VOL="$1"; MODE="${2:-copy}"; cd "$(dirname "$0")/.."
DEST="$VOL/project-grokking-scaling-archive"; LIST=notes/ckpt_archive.list; SUMS=notes/ckpt_archive.sha256
[ -d "$VOL" ] || { echo "drive $VOL not found (is it plugged in?)"; exit 1; }

if [ "$MODE" = "--restore" ]; then
  rsync -a --progress "$DEST/runs/" runs/ && (shasum -a 256 -c "$SUMS" --quiet && echo "RESTORED and verified") ; exit
fi

if [ "$MODE" = "copy" ]; then
  find runs -name 'ckpt_*.pt' ! -path 'runs/zp113_f03_tf_d*' ! -path 'runs/ct44_*' | sort > "$LIST"
  N=$(wc -l < "$LIST" | tr -d ' '); NEED=$(tr '\n' '\0' < "$LIST" | xargs -0 du -ck | tail -1 | cut -f1)
  FREE=$(df -k "$VOL" | tail -1 | awk '{print $4}')
  echo "$N checkpoints, $((NEED / 1024)) MB; drive has $((FREE / 1024)) MB free"
  [ "$NEED" -lt "$FREE" ] || { echo "not enough space on the drive"; exit 1; }
  FS=$(diskutil info "$VOL" 2>/dev/null | awk -F: '/File System Personality/ {gsub(/^ +/,"",$2); print $2}')
  echo "drive file system: ${FS:-unknown} (exFAT or APFS are fine)"
  mkdir -p "$DEST"
  rsync -a --files-from="$LIST" ./ "$DEST/"
  echo "copied; computing checksums (a few minutes)..."
  tr '\n' '\0' < "$LIST" | xargs -0 shasum -a 256 > "$SUMS"
  (cd "$DEST" && shasum -a 256 -c "$OLDPWD/$SUMS" --quiet) || { echo "VERIFY FAILED: nothing deleted, re-run"; exit 1; }
  for d in $(sed 's|/ckpt_.*||' "$LIST" | sort -u); do
    echo "Checkpoints of this run were copied to an external drive on $(date +%F): $DEST/$d (volume '$(basename "$VOL")')." > "$d/CHECKPOINTS_ON_EXTERNAL_DRIVE.txt"
    echo "Restore all with: scripts/archive_ckpts.sh $VOL --restore   (checksums: $SUMS)" >> "$d/CHECKPOINTS_ON_EXTERNAL_DRIVE.txt"
  done
  cat > notes/offline_storage.md <<EOF
# Files kept on an external drive (scripts/archive_ckpts.sh)

- What: $N model checkpoints (runs/*/ckpt_*.pt), $((NEED / 1024)) MB, every run except the rule-44 width runs.
- Where: volume '$(basename "$VOL")', folder project-grokking-scaling-archive/ (same paths as in this repo: runs/<run>/ckpt_<step>.pt).
- When: copied and checksum-verified on $(date +%F). List: $LIST. SHA-256 per file: $SUMS.
- Still on the Mac: metrics.npz, config.json, split.npz and all derived .npz for every run; logs; notes; figures.
  Every reported number regenerates from these. Scripts that read checkpoints (sharpness.py, mode_conn.py,
  laser_timing.py, export_layers.py, postcut_trace.py, key_check.py, method_plan.py, cut_train_plan.py, new continuations)
  need them restored first: scripts/archive_ckpts.sh /Volumes/<DRIVE> --restore
- Each affected run folder has CHECKPOINTS_ON_EXTERNAL_DRIVE.txt saying the same.
- Local copies deleted: not yet (run with --delete after checking this file).
EOF
  echo "VERIFIED. Nothing deleted yet. Read notes/offline_storage.md, then run: $0 $VOL --delete"; exit
fi

if [ "$MODE" = "--delete" ]; then
  [ -f "$SUMS" ] || { echo "no $SUMS: run the copy step first"; exit 1; }
  echo "re-verifying every file on the drive before deleting..."
  (cd "$DEST" && shasum -a 256 -c "$OLDPWD/$SUMS" --quiet) || { echo "VERIFY FAILED on the drive: nothing deleted"; exit 1; }
  tr '\n' '\0' < "$LIST" | xargs -0 rm -f
  sed -i '' "s/^- Local copies deleted: .*/- Local copies deleted on $(date +%F), after re-verifying every checksum on the drive./" notes/offline_storage.md
  echo "deleted $(wc -l < "$LIST" | tr -d ' ') local checkpoints; df now:"; df -h . | tail -1
fi
