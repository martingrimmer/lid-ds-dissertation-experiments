#!/bin/bash
cd /path/to/LID-DS
source .venv/bin/activate
PYTHONPATH=. python3 algorithms/2026_chapter07_experiments.py /root/data \
    --mode ablation --max-workers 2 2>&1 | tee -a chapter07.log
