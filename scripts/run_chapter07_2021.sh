#!/bin/bash
# Chapter 07 Experiments — LID-DS-2021 Baseline + Ablation
# Usage: nohup ./run_chapter07_2021.sh > chapter07_2021.log 2>&1 &

set -e
cd "$(dirname "$0")"

echo "=== START: $(date) ==="
echo "Host: $(hostname), CPUs: $(nproc), RAM: $(free -h | awk '/Mem:/{print $2}')"

# Baseline (270 runs) + Ablation (360 runs) in one process
# so ablation reuses baseline results for seed=None reference
PYTHONPATH=. python3 algorithms/2026_chapter07_experiments_2021.py /root/data --mode both --max-workers 15 --skip-ohe-large

echo ""
echo "=== DONE: $(date) ==="
