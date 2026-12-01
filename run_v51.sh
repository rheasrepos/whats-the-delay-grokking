#!/bin/bash
# Dec 1: v51 = rules 51-52 (notes/pipeline.md): prediction agreement (minutes), then Bezier curves (1-3 h). Analysis only.
# Start ONCE:  nohup caffeinate -dims ./run_v51.sh >> logs/v51.log 2>&1 &
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p logs
echo "[$(date)] agree52"; python src/agree52.py > logs/agree52.log 2>&1 || echo "agree52 FAILED"
echo "[$(date)] bezier51"; python src/bezier51.py > logs/bezier51.log 2>&1 || echo "bezier51 FAILED"
echo "[$(date)] ALL DONE"
