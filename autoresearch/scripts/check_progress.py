#!/usr/bin/env python3
"""Check progress of running autoresearch experiments.

Shows process status, runtime, and last few lines of each log.

Usage:
    python3 autoresearch/scripts/check_progress.py
"""
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTORESEARCH_DIR = os.path.dirname(SCRIPT_DIR)

RUN_NAMES = ['a', 'b', 'c']
TAIL_LINES = 5


def is_pid_running(pid):
    """Check if a process with given PID is still running."""
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def load_pids():
    """Load PIDs and start times from pids.txt."""
    pid_path = os.path.join(AUTORESEARCH_DIR, 'runs', 'pids.txt')
    pids = {}
    if os.path.exists(pid_path):
        with open(pid_path) as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    name, pid, start_time = parts[0], int(parts[1]), float(parts[2])
                    pids[name] = (pid, start_time)
    return pids


def tail_file(path, n):
    """Return last n lines of a file."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        lines = f.readlines()
    return lines[-n:] if lines else []


def main():
    pids = load_pids()
    now = time.time()

    for name in RUN_NAMES:
        log_path = os.path.join(AUTORESEARCH_DIR, f'run_{name}.log')
        log_exists = os.path.exists(log_path)

        if name in pids:
            pid, start_time = pids[name]
            running = is_pid_running(pid)
            elapsed = now - start_time
            elapsed_str = f"{elapsed:.0f}s ({elapsed/60:.1f}m)"

            if running:
                status = f"RUNNING (PID {pid}, {elapsed_str})"
            else:
                status = f"FINISHED (PID {pid}, ran {elapsed_str})"
        elif log_exists:
            status = "FINISHED (no PID info)"
        else:
            status = "NOT STARTED"

        print(f"Run {name}: {status}")

        if log_exists:
            lines = tail_file(log_path, TAIL_LINES)
            if lines:
                log_size = os.path.getsize(log_path)
                print(f"  Log ({log_size} bytes, last {TAIL_LINES} lines):")
                for line in lines:
                    print(f"    {line.rstrip()}")
            else:
                print(f"  Log: empty")
        else:
            print(f"  Log: not found")
        print()


if __name__ == '__main__':
    main()
