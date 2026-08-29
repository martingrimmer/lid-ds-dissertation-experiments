#!/usr/bin/env python3
"""Parse results from parallel autoresearch runs.

Reads run_{a,b,c}.log files, extracts score/DR/CFP/status, and prints
a structured summary table. Identifies the best run.

Usage:
    python3 autoresearch/scripts/parse_results.py
"""
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTORESEARCH_DIR = os.path.dirname(SCRIPT_DIR)

RUN_NAMES = ['a', 'b', 'c']

# Patterns to match the grep-parseable output from autoresearch_runner.py
PATTERNS = {
    'score': re.compile(r'^score:\s+([\d.]+)'),
    'mean_DR': re.compile(r'^mean_DR:\s+([\d.]+)'),
    'mean_CFP': re.compile(r'^mean_CFP:\s+([\d.]+)'),
    'mean_F1': re.compile(r'^mean_F1:\s+([\d.]+)'),
    'worst_DR': re.compile(r'^worst_DR:\s+([\d.]+)'),
    'worst_CFP': re.compile(r'^worst_CFP:\s+([\d.]+)'),
    'runtime_seconds': re.compile(r'^runtime_seconds:\s+([\d.]+)'),
    'status': re.compile(r'^status:\s+(\S+)'),
}

ERROR_TAIL_LINES = 30


def parse_log(log_path):
    """Parse a single run log file. Returns dict with extracted values."""
    if not os.path.exists(log_path):
        return {'exists': False}

    with open(log_path) as f:
        lines = f.readlines()

    if not lines:
        return {'exists': True, 'empty': True}

    result = {'exists': True, 'empty': False}

    # Parse from the end (summary is at the bottom)
    for line in reversed(lines):
        line = line.strip()
        for key, pat in PATTERNS.items():
            if key not in result:
                m = pat.match(line)
                if m:
                    val = m.group(1)
                    result[key] = float(val) if key != 'status' else val

    # If status not found, check for errors
    if 'status' not in result:
        result['status'] = 'unknown'
        result['tail'] = ''.join(lines[-ERROR_TAIL_LINES:])

    return result


def main():
    results = {}
    for name in RUN_NAMES:
        log_path = os.path.join(AUTORESEARCH_DIR, f'run_{name}.log')
        results[name] = parse_log(log_path)

    # Print table
    print(f"{'Run':<6} {'Status':<10} {'Score':<10} {'mean_DR':<10} "
          f"{'mean_CFP':<10} {'mean_F1':<10} {'Runtime':<10}")
    print('-' * 76)

    best_name = None
    best_score = -1

    for name in RUN_NAMES:
        r = results[name]
        if not r.get('exists'):
            print(f"  {name:<4} {'no log':<10}")
            continue
        if r.get('empty'):
            print(f"  {name:<4} {'empty log':<10}")
            continue

        status = r.get('status', '?')
        score = r.get('score', 0)
        mean_dr = r.get('mean_DR', 0)
        mean_cfp = r.get('mean_CFP', 0)
        mean_f1 = r.get('mean_F1', 0)
        runtime = r.get('runtime_seconds', 0)

        print(f"  {name:<4} {status:<10} {score:<10.6f} {mean_dr:<10.6f} "
              f"{mean_cfp:<10.1f} {mean_f1:<10.6f} {runtime:<10.0f}s")

        if status == 'success' and score > best_score:
            best_score = score
            best_name = name

    print()

    # Show errors
    for name in RUN_NAMES:
        r = results[name]
        if r.get('status') in ('error', 'unknown') and 'tail' in r:
            print(f"=== Run {name} error (last {ERROR_TAIL_LINES} lines) ===")
            print(r['tail'])
            print()

    # Best result
    if best_name:
        r = results[best_name]
        print(f"BEST: config_{best_name} (score={r['score']:.6f}, "
              f"DR={r['mean_DR']:.6f}, CFP={r['mean_CFP']:.1f})")
    else:
        print("NO successful runs.")

    return best_name


if __name__ == '__main__':
    best = main()
    sys.exit(0 if best else 1)
