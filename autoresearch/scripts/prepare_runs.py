#!/usr/bin/env python3
"""Prepare run directories for parallel autoresearch experiments.

Creates autoresearch/runs/{a,b,c}/ and copies baseline.json + pareto_archive.json
into each. Idempotent: removes previous runs/ first.

Usage:
    python3 autoresearch/scripts/prepare_runs.py
"""
import os
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTORESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
RUNS_DIR = os.path.join(AUTORESEARCH_DIR, 'runs')

RUN_NAMES = ['a', 'b', 'c']
FILES_TO_COPY = ['baseline.json', 'pareto_archive.json']


def main():
    # Remove previous runs
    if os.path.exists(RUNS_DIR):
        shutil.rmtree(RUNS_DIR)
        print(f"Removed existing {RUNS_DIR}")

    # Create run dirs and copy files
    for name in RUN_NAMES:
        run_dir = os.path.join(RUNS_DIR, name)
        os.makedirs(run_dir)
        for fname in FILES_TO_COPY:
            src = os.path.join(AUTORESEARCH_DIR, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(run_dir, fname))
                print(f"  Copied {fname} -> runs/{name}/")
            else:
                print(f"  Skipped {fname} (not found)")
        print(f"Created runs/{name}/")

    print(f"\nDone. {len(RUN_NAMES)} run directories ready.")


if __name__ == '__main__':
    main()
