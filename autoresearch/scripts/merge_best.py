#!/usr/bin/env python3
"""Merge the best run's results into the main autoresearch directory.

Copies config content to experiment_config.py, merges results.tsv rows,
and merges pareto_archive.json.

Usage:
    python3 autoresearch/scripts/merge_best.py --winner a
"""
import argparse
import json
import os
import shutil
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTORESEARCH_DIR = os.path.dirname(SCRIPT_DIR)


def merge_tsv(src_tsv, dst_tsv):
    """Append non-header lines from src to dst."""
    if not os.path.exists(src_tsv):
        print(f"  No results.tsv in winner dir, skipping TSV merge.")
        return 0

    with open(src_tsv) as f:
        src_lines = f.readlines()

    if not src_lines:
        return 0

    # Skip header (first line)
    data_lines = src_lines[1:] if src_lines[0].startswith('timestamp') else src_lines

    if not data_lines:
        return 0

    # Ensure dst exists with header
    if not os.path.exists(dst_tsv):
        with open(dst_tsv, 'w') as f:
            f.write(src_lines[0])  # write header

    with open(dst_tsv, 'a') as f:
        for line in data_lines:
            if line.strip():
                f.write(line if line.endswith('\n') else line + '\n')

    return len(data_lines)


def merge_pareto(src_pareto, dst_pareto):
    """Merge Pareto archives, keeping only Pareto-optimal points."""
    if not os.path.exists(src_pareto):
        print(f"  No pareto_archive.json in winner dir, skipping Pareto merge.")
        return

    with open(src_pareto) as f:
        src_points = json.load(f)

    dst_points = []
    if os.path.exists(dst_pareto):
        with open(dst_pareto) as f:
            dst_points = json.load(f)

    # Combine and re-filter to Pareto-optimal
    combined = dst_points + src_points

    # Deduplicate by (score, mean_DR, mean_CFP)
    seen = set()
    unique = []
    for p in combined:
        key = (round(p['score'], 6), round(p['mean_DR'], 6), round(p['mean_CFP'], 6))
        if key not in seen:
            seen.add(key)
            unique.append(p)

    # Filter to Pareto-optimal (maximize DR, minimize CFP)
    pareto = []
    for p in sorted(unique, key=lambda x: (-x['mean_DR'], x['mean_CFP'])):
        if not pareto or p['mean_CFP'] < pareto[-1]['mean_CFP']:
            pareto.append(p)

    with open(dst_pareto, 'w') as f:
        json.dump(pareto, f, indent=2)
        f.write('\n')

    print(f"  Pareto archive: {len(dst_points)} -> {len(pareto)} points")


def main():
    parser = argparse.ArgumentParser(description='Merge best run results')
    parser.add_argument('--winner', required=True, choices=['a', 'b', 'c'],
                        help='Which run to merge (a, b, or c)')
    args = parser.parse_args()

    winner = args.winner
    run_dir = os.path.join(AUTORESEARCH_DIR, 'runs', winner)
    config_src = os.path.join(AUTORESEARCH_DIR, f'config_{winner}.py')
    config_dst = os.path.join(AUTORESEARCH_DIR, 'experiment_config.py')

    if not os.path.isdir(run_dir):
        print(f"ERROR: {run_dir} not found")
        sys.exit(1)

    print(f"Merging run {winner} into main autoresearch directory...")

    # 1. Copy config to experiment_config.py
    if os.path.exists(config_src):
        shutil.copy2(config_src, config_dst)
        print(f"  Copied config_{winner}.py -> experiment_config.py")
    else:
        print(f"  WARNING: config_{winner}.py not found, skipping config copy")

    # 2. Merge results.tsv
    src_tsv = os.path.join(run_dir, 'results.tsv')
    dst_tsv = os.path.join(AUTORESEARCH_DIR, 'results.tsv')
    n_rows = merge_tsv(src_tsv, dst_tsv)
    print(f"  Appended {n_rows} rows to results.tsv")

    # 3. Merge pareto_archive.json
    src_pareto = os.path.join(run_dir, 'pareto_archive.json')
    dst_pareto = os.path.join(AUTORESEARCH_DIR, 'pareto_archive.json')
    merge_pareto(src_pareto, dst_pareto)

    print(f"\nDone. Winner: config_{winner}")


if __name__ == '__main__':
    main()
