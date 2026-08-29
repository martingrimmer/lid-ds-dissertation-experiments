#!/usr/bin/env python3
"""Launch parallel autoresearch experiments.

Starts up to 3 autoresearch_runner.py processes, one per config_{a,b,c}.py,
redirecting output to run_{a,b,c}.log. Waits for all to complete.

Usage:
    python3 autoresearch/scripts/launch_runs.py \
        --desc-a "config description" --desc-b "..." --desc-c "..."
    python3 autoresearch/scripts/launch_runs.py --only a,b --desc-a "..." --desc-b "..."
    python3 autoresearch/scripts/launch_runs.py --max-workers 10 --max-cache-gb 16 ...
"""
import argparse
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTORESEARCH_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(AUTORESEARCH_DIR)
RUNNER = os.path.join(AUTORESEARCH_DIR, 'autoresearch_runner.py')

ALL_RUNS = ['a', 'b', 'c']


def main():
    parser = argparse.ArgumentParser(description='Launch parallel autoresearch runs')
    parser.add_argument('--desc-a', default='', help='Description for run A')
    parser.add_argument('--desc-b', default='', help='Description for run B')
    parser.add_argument('--desc-c', default='', help='Description for run C')
    parser.add_argument('--only', default=None,
                        help='Comma-separated list of runs to launch (e.g. "a,b")')
    parser.add_argument('--max-workers', type=int, default=10,
                        help='Max workers per run (default: 10)')
    parser.add_argument('--max-cache-gb', type=int, default=16,
                        help='Cache budget per run in GB (default: 16)')
    args = parser.parse_args()

    descs = {'a': args.desc_a, 'b': args.desc_b, 'c': args.desc_c}

    if args.only:
        runs = [r.strip() for r in args.only.split(',')]
        for r in runs:
            if r not in ALL_RUNS:
                print(f"ERROR: unknown run '{r}', must be one of {ALL_RUNS}")
                sys.exit(1)
    else:
        runs = ALL_RUNS

    # Verify config files and run dirs exist
    for name in runs:
        config = os.path.join(AUTORESEARCH_DIR, f'config_{name}.py')
        run_dir = os.path.join(AUTORESEARCH_DIR, 'runs', name)
        if not os.path.exists(config):
            print(f"ERROR: {config} not found")
            sys.exit(1)
        if not os.path.isdir(run_dir):
            print(f"ERROR: {run_dir} not found (run prepare_runs.py first)")
            sys.exit(1)

    # Launch processes
    processes = {}
    log_files = {}
    t_start = time.time()

    for name in runs:
        config = os.path.join(AUTORESEARCH_DIR, f'config_{name}.py')
        run_dir = os.path.join(AUTORESEARCH_DIR, 'runs', name)
        log_path = os.path.join(AUTORESEARCH_DIR, f'run_{name}.log')

        cmd = [
            sys.executable, RUNNER,
            '--config-file', config,
            '--output-dir', run_dir,
            '--desc', descs[name],
            '--max-workers', str(args.max_workers),
            '--max-cache-gb', str(args.max_cache_gb),
        ]

        log_f = open(log_path, 'w')
        log_files[name] = (log_f, log_path)

        env = os.environ.copy()
        env['PYTHONPATH'] = REPO_ROOT + os.pathsep + env.get('PYTHONPATH', '')

        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT,
                                env=env, cwd=REPO_ROOT)
        processes[name] = proc
        print(f"Launched run {name} (PID {proc.pid}) -> {log_path}")

    # Write PID file for check_progress.py
    pid_path = os.path.join(AUTORESEARCH_DIR, 'runs', 'pids.txt')
    with open(pid_path, 'w') as f:
        for name, proc in processes.items():
            f.write(f"{name}\t{proc.pid}\t{time.time():.0f}\n")

    # Wait for all
    print(f"\nWaiting for {len(processes)} runs to complete...")
    for name, proc in processes.items():
        proc.wait()
        log_f, log_path = log_files[name]
        log_f.close()
        elapsed = time.time() - t_start
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"  Run {name}: {status} ({elapsed:.0f}s elapsed)")

    total = time.time() - t_start
    print(f"\nAll runs finished in {total:.0f}s")

    # Exit with error if any failed
    if any(p.returncode != 0 for p in processes.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
