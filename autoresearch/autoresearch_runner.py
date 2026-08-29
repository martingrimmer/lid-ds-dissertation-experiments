"""
Autoresearch Evaluation Harness (FIXED — never modified by agent)

Single-stage parallel evaluation with per-recording early abort:
  All 10 scenarios run in parallel (max 15 workers, LPT-scheduled).
  Small scenarios finish first and tighten the upper bound for still-running
  large scenarios. Cross-worker cancellation aborts hopeless configs early.

Computes composite scalar metric, logs to TSV, prints grep-parseable summary.

Usage:
    PYTHONPATH=. python3 autoresearch/autoresearch_runner.py
    PYTHONPATH=. python3 autoresearch/autoresearch_runner.py \
        --config-file autoresearch/config_a.py \
        --output-dir autoresearch/runs/a \
        --max-workers 10 --max-cache-gb 16
"""
import sys
import os
import time
import math
import json
import signal
import importlib.util

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataloader.direction import Direction
from algorithms.experiment_runner import run_grid_search

_LOCAL_PATH = '/data/LID-DS'
_SERVER_PATH = '/root/datasets'
# Env override for controlled runs (default behavior unchanged):
DATASET_PATH = (os.environ.get('DATASET_PATH')
                 or (_LOCAL_PATH if os.path.isdir(_LOCAL_PATH) else _SERVER_PATH))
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

LAMBDA = 0.15
EVAL_TIMEOUT = int(os.environ.get('EVAL_TIMEOUT', 3600))  # per-config safety timeout (s); env-overridable for controlled P1 sweeps
EPSILON = 1.00         # rejection margin (wide open for AE exploration)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_TSV = os.path.join(_SCRIPT_DIR, 'results.tsv')
PARETO_FILE = os.path.join(_SCRIPT_DIR, 'pareto_archive.json')
BASELINE_FILE = os.path.join(_SCRIPT_DIR, 'baseline.json')


def compute_score(results):
    """Compute composite metric from list of result dicts.

    Returns: (score, mean_dr, mean_cfp, mean_f1, worst_dr, worst_cfp)
    """
    drs = [r['detection_rate'] for r in results]
    cfps = [r['consecutive_false_positives_normal'] +
            r['consecutive_false_positives_exploits'] for r in results]
    f1s = [r['f1_cfa'] for r in results]

    mean_dr = sum(drs) / len(drs)
    mean_cfp = sum(cfps) / len(cfps)
    mean_f1 = sum(f1s) / len(f1s)
    worst_dr = min(drs)
    worst_cfp = max(cfps)

    score = mean_dr - LAMBDA * math.log(1 + mean_cfp)
    return score, mean_dr, mean_cfp, mean_f1, worst_dr, worst_cfp


def print_summary(score, mean_dr, mean_cfp, mean_f1, worst_dr, worst_cfp,
                  runtime, stage, status):
    """Print grep-parseable summary."""
    print("---")
    print(f"score:            {score:.6f}")
    print(f"mean_DR:          {mean_dr:.6f}")
    print(f"mean_CFP:         {mean_cfp:.6f}")
    print(f"mean_F1:          {mean_f1:.6f}")
    print(f"worst_DR:         {worst_dr:.6f}")
    print(f"worst_CFP:        {worst_cfp:.6f}")
    print(f"runtime_seconds:  {runtime:.1f}")
    print(f"stage:            {stage}")
    print(f"status:           {status}")


def log_to_tsv(row_dict, results_tsv=None):
    """Append a row to results.tsv. Creates header if file doesn't exist."""
    tsv_path = results_tsv or RESULTS_TSV
    columns = ['timestamp', 'score', 'mean_DR', 'mean_CFP', 'mean_F1',
               'worst_DR', 'worst_CFP', 'runtime_seconds', 'stage', 'status',
               'description']
    write_header = not os.path.exists(tsv_path)
    with open(tsv_path, 'a') as f:
        if write_header:
            f.write('\t'.join(columns) + '\n')
        values = [str(row_dict.get(c, '')) for c in columns]
        f.write('\t'.join(values) + '\n')


def update_pareto_archive(score, mean_dr, mean_cfp, description,
                          pareto_file=None):
    """Update Pareto archive. A point is Pareto-optimal if no other point
    has both higher DR and lower CFP."""
    pf = pareto_file or PARETO_FILE
    archive = []
    if os.path.exists(pf):
        with open(pf) as f:
            archive = json.load(f)

    new_point = {
        'score': score,
        'mean_DR': mean_dr,
        'mean_CFP': mean_cfp,
        'description': description,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    archive.append(new_point)

    # Filter to Pareto-optimal points (maximize DR, minimize CFP)
    pareto = []
    for p in sorted(archive, key=lambda x: (-x['mean_DR'], x['mean_CFP'])):
        if not pareto or p['mean_CFP'] < pareto[-1]['mean_CFP']:
            pareto.append(p)

    with open(pf, 'w') as f:
        json.dump(pareto, f, indent=2)


def load_baseline():
    """Load baseline score for rejection gates."""
    if not os.path.exists(BASELINE_FILE):
        return None
    with open(BASELINE_FILE) as f:
        return json.load(f)


def _run_with_timeout(func, timeout, label):
    """Run func with a timeout. Returns result or raises TimeoutError."""
    def handler(signum, frame):
        raise TimeoutError(f"{label} exceeded {timeout}s timeout")

    old_handler = signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)
    try:
        result = func()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    return result



def _load_config_module(config_file):
    """Load a config module from an arbitrary file path using importlib."""
    config_path = os.path.abspath(config_file)
    mod_name = os.path.splitext(os.path.basename(config_path))[0]
    spec = importlib.util.spec_from_file_location(mod_name, config_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_experiment(description='', config_file=None, max_workers=15,
                   max_cache_gb=48, output_dir=None):
    """Run parallel evaluation with per-recording early abort.

    All 10 scenarios run in parallel. Per-recording upper bound checks
    abort early if the config cannot beat the baseline.

    Args:
        description: Human-readable description for logging.
        config_file: Path to config module (default: experiment_config.py
                     in script directory).
        max_workers: Max parallel scenario workers (default: 15).
        max_cache_gb: Cache budget in GB (default: 48).
        output_dir: Directory for results.tsv and pareto_archive.json.
                    Defaults to script directory. Created if it doesn't exist.

    Returns: (score, status) where status is 'success', 'rejected', or 'error'.
    """
    t_start = time.time()

    # Resolve output paths
    if output_dir is None:
        out = _SCRIPT_DIR
    else:
        out = os.path.abspath(output_dir)
        os.makedirs(out, exist_ok=True)
    results_tsv = os.path.join(out, 'results.tsv')
    pareto_file = os.path.join(out, 'pareto_archive.json')

    # Resolve config file
    if config_file is None:
        config_file = os.path.join(_SCRIPT_DIR, 'experiment_config.py')

    # Import config module
    try:
        config_mod = _load_config_module(config_file)
        build_fn = config_mod.build_fn
        config = config_mod.CONFIG
    except Exception as e:
        elapsed = time.time() - t_start
        print_summary(0, 0, 0, 0, 0, 0, elapsed, 'import', 'error')
        print(f"Import error: {e}")
        log_to_tsv({
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'score': 0, 'mean_DR': 0, 'mean_CFP': 0, 'mean_F1': 0,
            'worst_DR': 0, 'worst_CFP': 0, 'runtime_seconds': elapsed,
            'stage': 'import', 'status': 'error', 'description': description,
        }, results_tsv=results_tsv)
        return 0, 'error'

    # Load baseline for reject threshold (always from script dir)
    baseline = load_baseline()

    if baseline is None:
        print("ERROR: baseline.json not found")
        return 0, 'error'

    # Best known score from Pareto archive (falls back to baseline).
    # Check output_dir pareto first, then global pareto.
    best_score = baseline['full_score']
    for pf in [pareto_file, PARETO_FILE]:
        if os.path.exists(pf):
            with open(pf) as f:
                pareto = json.load(f)
            if pareto:
                best_score = max(best_score, max(p['score'] for p in pareto))
    reject_score = best_score - EPSILON

    def _ts():
        return time.strftime('[%H:%M:%S]')

    print(f"\n{_ts()} === Parallel eval: {len(ALL_SCENARIOS)} scenarios, "
          f"reject_score={reject_score:.4f}, "
          f"workers={max_workers}, cache={max_cache_gb}GB ===")

    # Helper to log and return
    def _log_and_return(score_tuple, stage, status, last_results=None):
        sc, dr, cfp, f1, wdr, wcfp = score_tuple
        elapsed = time.time() - t_start
        print(f"  -> {status.upper()}")
        print_summary(sc, dr, cfp, f1, wdr, wcfp, elapsed, stage, status)
        if last_results:
            print("\nPer-scenario results:")
            for r in sorted(last_results, key=lambda x: x['scenario']):
                c = (r['consecutive_false_positives_normal']
                     + r['consecutive_false_positives_exploits'])
                print(f"  {r['scenario']:30s}  DR={r['detection_rate']:.4f}  "
                      f"CFP={c:3d}  F1={r['f1_cfa']:.4f}")
        log_to_tsv({
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'score': round(sc, 6), 'mean_DR': round(dr, 6),
            'mean_CFP': round(cfp, 6), 'mean_F1': round(f1, 6),
            'worst_DR': round(wdr, 6), 'worst_CFP': round(wcfp, 6),
            'runtime_seconds': round(elapsed, 1),
            'stage': stage, 'status': status, 'description': description,
        }, results_tsv=results_tsv)
        return sc, status

    # Single-stage parallel evaluation with early abort
    try:
        def run_eval():
            return run_grid_search(
                DATASET_PATH, DATASET_VERSION, ALL_SCENARIOS,
                [config], build_fn, Direction.BOTH,
                cache_recordings=True,
                max_cache_bytes=int(max_cache_gb * 1024**3),
                max_workers=max_workers,
                reject_score=reject_score,
                score_lambda=LAMBDA,
            )
        all_results, aborted = _run_with_timeout(
            run_eval, EVAL_TIMEOUT, "Parallel-eval")
    except (TimeoutError, Exception) as e:
        print(f"Eval error: {e}")
        return _log_and_return((0, 0, 0, 0, 0, 0), 'parallel', 'error')

    if aborted:
        # Partial results — compute score only for logging, not as final
        if all_results:
            score_tuple = compute_score(all_results)
        else:
            score_tuple = (0, 0, 0, 0, 0, 0)
        return _log_and_return(score_tuple, 'parallel', 'rejected', all_results)

    # Full results — compute final score
    final_score, f_dr, f_cfp, f_f1, f_wdr, f_wcfp = compute_score(all_results)

    # Final check: score must beat threshold (should always be true if not aborted,
    # but verify to be safe)
    if final_score < reject_score:
        return _log_and_return(
            (final_score, f_dr, f_cfp, f_f1, f_wdr, f_wcfp),
            'parallel', 'rejected', all_results)

    # Success — log and update pareto archive
    elapsed = time.time() - t_start
    print_summary(final_score, f_dr, f_cfp, f_f1, f_wdr, f_wcfp,
                  elapsed, 'parallel', 'success')

    print("\nPer-scenario results:")
    for r in sorted(all_results, key=lambda x: x['scenario']):
        cfp = (r['consecutive_false_positives_normal']
               + r['consecutive_false_positives_exploits'])
        print(f"  {r['scenario']:30s}  DR={r['detection_rate']:.4f}  "
              f"CFP={cfp:3d}  F1={r['f1_cfa']:.4f}")

    log_to_tsv({
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'score': round(final_score, 6), 'mean_DR': round(f_dr, 6),
        'mean_CFP': round(f_cfp, 6), 'mean_F1': round(f_f1, 6),
        'worst_DR': round(f_wdr, 6), 'worst_CFP': round(f_wcfp, 6),
        'runtime_seconds': round(elapsed, 1),
        'stage': 'parallel', 'status': 'success', 'description': description,
    }, results_tsv=results_tsv)

    update_pareto_archive(final_score, f_dr, f_cfp, description,
                          pareto_file=pareto_file)
    return final_score, 'success'


def _parse_args(argv):
    """Parse CLI arguments. Returns namespace-like dict."""
    import argparse
    parser = argparse.ArgumentParser(
        description='Autoresearch evaluation harness')
    parser.add_argument('--desc', default='',
                        help='Experiment description for logging')
    parser.add_argument('--config-file', default=None,
                        help='Path to config module (default: experiment_config.py)')
    parser.add_argument('--max-workers', type=int, default=15,
                        help='Max parallel scenario workers (default: 15)')
    parser.add_argument('--max-cache-gb', type=int, default=48,
                        help='Cache budget in GB (default: 48)')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory for results.tsv and pareto_archive.json')
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = _parse_args(sys.argv[1:])

    # Fall back to run_desc.txt if --desc not provided
    desc = args.desc
    if not desc:
        desc_file = os.path.join(_SCRIPT_DIR, 'run_desc.txt')
        if os.path.exists(desc_file):
            with open(desc_file) as f:
                desc = f.read().strip()

    score, status = run_experiment(
        description=desc,
        config_file=args.config_file,
        max_workers=args.max_workers,
        max_cache_gb=args.max_cache_gb,
        output_dir=args.output_dir,
    )
    sys.exit(0 if status == 'success' else 1)
