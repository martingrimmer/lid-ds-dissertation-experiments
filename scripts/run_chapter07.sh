#!/bin/bash
# Chapter 07 Experiments — Baseline + Ablation
# Usage: nohup ./run_chapter07.sh > chapter07.log 2>&1 &

set -e
cd "$(dirname "$0")"

echo "=== START: $(date) ==="
echo "Host: $(hostname), CPUs: $(nproc), RAM: $(free -h | awk '/Mem:/{print $2}')"

# Baseline (220 runs) + Ablation (750 runs) in one process
# so ablation reuses baseline results for seed=None reference
PYTHONPATH=. python3 algorithms/2026_chapter07_experiments.py /root/data --mode both

echo ""
echo "=== DONE: $(date) ==="
