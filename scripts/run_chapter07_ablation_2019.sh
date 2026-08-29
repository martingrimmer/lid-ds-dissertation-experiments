#!/bin/bash
# Chapter 07 Ablation Studies — LID-DS 2019 only
PYTHON=.venv/bin/python3

echo "=== START: $(date) ==="
echo "Host: $(hostname), CPUs: $(nproc), RAM: $(free -h | awk '/Mem:/{print $2}')"

PYTHONPATH=. $PYTHON algorithms/2026_chapter07_experiments.py /root/data \
    --mode ablation --skip-ocsvm --skip-ohe-ml --max-workers 8 2>&1 | tee -a chapter07_ablation_2019.log
