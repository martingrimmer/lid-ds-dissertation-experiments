"""
Run the current best config on all 10 LID-DS-2019 scenarios.

Usage:
    cd autoresearch && PYTHONPATH=.. python3 run_complete_2019.py
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataloader.direction import Direction
from algorithms.experiment_runner import run_grid_search
from experiment_config import build_fn, CONFIG

DATASET_PATH = '/data/LID-DS'
DATASET_VERSION = 'LID-DS-2019'

ALL_SCENARIOS = [
    'Bruteforce_CWE-307',
    'CVE-2012-2122',
    'CVE-2014-0160',
    'CVE-2017-7529',
    'CVE-2018-3760',
    'CVE-2019-5418',
    'EPS_CWE-434',
    'PHP_CWE-434',
    'SQL_Injection_CWE-89',
    'ZipSlip',
]

OUTPUT_TSV = os.path.join(os.path.dirname(__file__), 'results_2019_complete.tsv')

COLUMNS = [
    'scenario', 'detection_rate', 'CFP_normal', 'CFP_exploits', 'CFP_total',
    'F1_cfa', 'precision_cfa', 'correct_alarm_count', 'exploit_count',
    'TP', 'FP', 'TN', 'FN',
]


def main():
    print(f"Config: {CONFIG}")
    print(f"Scenarios: {len(ALL_SCENARIOS)}")
    print()

    t0 = time.time()
    results = run_grid_search(
        DATASET_PATH, DATASET_VERSION, ALL_SCENARIOS,
        [CONFIG], build_fn, Direction.BOTH,
        cache_recordings=True, max_workers=5,
    )
    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.0f}s\n")

    # Sort by scenario name for consistent output
    results.sort(key=lambda r: r['scenario'])

    # Print and write TSV
    rows = []
    for r in results:
        cfp_n = r['consecutive_false_positives_normal']
        cfp_e = r['consecutive_false_positives_exploits']
        row = {
            'scenario': r['scenario'],
            'detection_rate': r['detection_rate'],
            'CFP_normal': cfp_n,
            'CFP_exploits': cfp_e,
            'CFP_total': cfp_n + cfp_e,
            'F1_cfa': r['f1_cfa'],
            'precision_cfa': r['precision_with_cfa'],
            'correct_alarm_count': r['correct_alarm_count'],
            'exploit_count': r['exploit_count'],
            'TP': r['true_positives'],
            'FP': r['false_positives'],
            'TN': r['true_negatives'],
            'FN': r['false_negatives'],
        }
        rows.append(row)

    # Compute summary
    n = len(rows)
    summary = {
        'scenario': 'SUMMARY',
        'detection_rate': sum(r['detection_rate'] for r in rows) / n,
        'CFP_normal': sum(r['CFP_normal'] for r in rows) / n,
        'CFP_exploits': sum(r['CFP_exploits'] for r in rows) / n,
        'CFP_total': sum(r['CFP_total'] for r in rows) / n,
        'F1_cfa': sum(r['F1_cfa'] for r in rows) / n,
        'precision_cfa': sum(r['precision_cfa'] for r in rows) / n,
        'correct_alarm_count': sum(r['correct_alarm_count'] for r in rows),
        'exploit_count': sum(r['exploit_count'] for r in rows),
        'TP': sum(r['TP'] for r in rows),
        'FP': sum(r['FP'] for r in rows),
        'TN': sum(r['TN'] for r in rows),
        'FN': sum(r['FN'] for r in rows),
    }

    # Print to stdout
    header = f"{'scenario':30s}  {'DR':>6s}  {'CFP':>4s}  {'F1':>6s}  {'prec':>6s}  {'alarms':>6s}  {'expl':>5s}"
    print(header)
    print('-' * len(header))
    for row in rows:
        print(f"{row['scenario']:30s}  {row['detection_rate']:6.4f}  {row['CFP_total']:4d}  "
              f"{row['F1_cfa']:6.4f}  {row['precision_cfa']:6.4f}  "
              f"{row['correct_alarm_count']:6d}  {row['exploit_count']:5d}")
    print('-' * len(header))
    print(f"{'SUMMARY (mean)':30s}  {summary['detection_rate']:6.4f}  {summary['CFP_total']:4.1f}  "
          f"{summary['F1_cfa']:6.4f}  {summary['precision_cfa']:6.4f}  "
          f"{summary['correct_alarm_count']:6d}  {summary['exploit_count']:5d}")

    # Write TSV
    all_rows = rows + [summary]
    with open(OUTPUT_TSV, 'w') as f:
        f.write('\t'.join(COLUMNS) + '\n')
        for row in all_rows:
            values = []
            for col in COLUMNS:
                v = row[col]
                if isinstance(v, float):
                    values.append(f'{v:.6f}')
                else:
                    values.append(str(v))
            f.write('\t'.join(values) + '\n')

    print(f"\nResults written to {OUTPUT_TSV}")


if __name__ == '__main__':
    main()
