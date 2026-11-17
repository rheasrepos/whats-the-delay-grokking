#!/bin/bash
cd "$(dirname "$0")"; source .venv/bin/activate
python src/laser.py runs/zp113_f03_tf_s1 > logs/zp113_f03_tf_s1.laser_v3.log 2>&1 && echo "[$(date)] DONE" || echo "[$(date)] FAILED"
