#!/usr/bin/env python3
"""Clean up temporary autoresearch files.

Removes runs/, config_{a,b,c}.py, and run_{a,b,c}.log.

Usage:
    python3 autoresearch/scripts/cleanup.py
"""
import os
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTORESEARCH_DIR = os.path.dirname(SCRIPT_DIR)

RUN_NAMES = ['a', 'b', 'c']


def main():
    removed = []

    # Remove runs/ directory
    runs_dir = os.path.join(AUTORESEARCH_DIR, 'runs')
    if os.path.exists(runs_dir):
        shutil.rmtree(runs_dir)
        removed.append('runs/')
        print(f"Removed runs/")

    # Remove config files and log files
    for name in RUN_NAMES:
        for pattern in [f'config_{name}.py', f'run_{name}.log']:
            path = os.path.join(AUTORESEARCH_DIR, pattern)
            if os.path.exists(path):
                os.remove(path)
                removed.append(pattern)
                print(f"Removed {pattern}")

    if removed:
        print(f"\nCleaned up {len(removed)} items.")
    else:
        print("Nothing to clean up.")


if __name__ == '__main__':
    main()
