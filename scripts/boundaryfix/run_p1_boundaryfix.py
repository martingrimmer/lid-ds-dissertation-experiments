#!/usr/bin/env python3
"""Recompute the Chapter 8 P1 sweep on LID-DS-2019 with the corrected
attack-start boundary — resumably.

Why not `autoresearch/autoresearch_runner.py`?
    That runner exists for *search*: it aborts scenarios early once a
    configuration cannot beat the best known score (`reject_score`). After the
    boundary fix the CFP values rise, so the score drops and scenarios would be
    aborted — we would not get full per-scenario results. It also does not
    resume: an interrupted invocation loses everything.

What this script does instead
    One subprocess per (p1 config, scenario). Each finished pair is written
    atomically to `<parts-dir>/<p1_id>__<scenario>.json`; on restart existing
    parts are skipped. After all parts exist (or on `--aggregate-only`) the
    results are aggregated into

      results/chapter07/p1_boundaryfix.json          (per scenario + means)
      autoresearch/p1/logs_boundaryfix/<p1_id>.log   (same format as the
                                                      original logs, parsable by
                                                      code/p1_sweep_ch8.py)

Usage
-----
  # run / resume everything (default: all 10 scenarios, 3 parallel workers)
  python3 tools/run_p1_boundaryfix.py --base "<LID-DS-2019>"

  # only the small scenarios (quick smoke run)
  python3 tools/run_p1_boundaryfix.py --base "<...>" \
      --scenarios CVE-2017-7529,CVE-2014-0160 --max-workers 2

  # just rebuild the aggregates from finished parts
  python3 tools/run_p1_boundaryfix.py --base "<...>" --aggregate-only
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

P1_DIR = os.path.join(_ROOT, 'autoresearch', 'p1')
P1_CONFIGS = {
    'p1_0': 'p1_0_stide5_baseline.py',
    'p1_1': 'p1_1_and_name.py',
    'p1_2': 'p1_2_and_name_ret.py',
    'p1_3': 'p1_3_and_name_ret_mode.py',
    'p1_4': 'p1_4_and_name_ret_uf.py',
    'p1_5': 'p1_5_and_name_flags.py',
    'p1_6': 'p1_6_and_name_fdcontent.py',
}
ALL_SCENARIOS = [
    'Bruteforce_CWE-307', 'CVE-2012-2122', 'CVE-2014-0160', 'CVE-2017-7529',
    'CVE-2018-3760', 'CVE-2019-5418', 'EPS_CWE-434', 'PHP_CWE-434',
    'SQL_Injection_CWE-89', 'ZipSlip',
]
DEFAULT_PARTS = os.path.join(_ROOT, 'results', 'chapter07', 'boundaryfix_parts')
DEFAULT_OUT = os.path.join(_ROOT, 'results', 'chapter07', 'p1_boundaryfix.json')
DEFAULT_LOGS = os.path.join(_ROOT, 'autoresearch', 'p1', 'logs_boundaryfix')
LAMBDA = 0.15


def _load_config(p1_id):
    path = os.path.join(P1_DIR, P1_CONFIGS[p1_id])
    spec = importlib.util.spec_from_file_location(f'p1cfg_{p1_id}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _part_path(parts_dir, p1_id, scenario):
    return os.path.join(parts_dir, f'{p1_id}__{scenario}.json')


def _worker(p1_id, scenario, base, parts_dir):
    """Run one (config, scenario) pair and write the part file atomically."""
    from dataloader.direction import Direction
    from algorithms.experiment_runner import run_scenario_configs

    os.environ['TQDM_DISABLE'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'

    cfg_mod = _load_config(p1_id)
    scenario_path = os.path.join(base, scenario)
    t0 = time.time()
    results = run_scenario_configs(
        scenario_path, [dict(cfg_mod.CONFIG)], cfg_mod.build_fn,
        direction=Direction.BOTH,
        cache_recordings=True,
        max_cache_bytes=int(3.5 * 1024**3),
        permute_seed=None,
        quiet=True)          # no cancel_event/reject_score -> no early abort
    if not results:
        raise RuntimeError(f'{p1_id}/{scenario}: empty result')
    row = results[0]
    row['p1_id'] = p1_id
    row['scenario'] = scenario
    row['runtime_seconds'] = round(time.time() - t0, 1)

    out = _part_path(parts_dir, p1_id, scenario)
    os.makedirs(parts_dir, exist_ok=True)
    tmp = out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(row, f, indent=1, default=str)
    os.replace(tmp, out)
    return out


def _cfp(row):
    return row['consecutive_false_positives_normal'] + row['consecutive_false_positives_exploits']


def _aggregate(parts_dir, out_path, logs_dir, scenarios):
    data = {}
    for p1_id in P1_CONFIGS:
        rows = []
        for scenario in scenarios:
            path = _part_path(parts_dir, p1_id, scenario)
            if os.path.exists(path):
                rows.append(json.load(open(path)))
        if not rows:
            continue
        drs = [r['detection_rate'] for r in rows]
        cfps = [_cfp(r) for r in rows]
        f1s = [r['f1_cfa'] for r in rows]
        mean_dr = sum(drs) / len(drs)
        mean_cfp = sum(cfps) / len(cfps)
        mean_f1 = sum(f1s) / len(f1s)
        data[p1_id] = {
            'complete': len(rows) == len(scenarios),
            'n_scenarios': len(rows),
            'score': mean_dr - LAMBDA * math.log(1 + mean_cfp),
            'mean_DR': mean_dr, 'mean_CFP': mean_cfp, 'mean_F1': mean_f1,
            'worst_DR': min(drs), 'worst_CFP': max(cfps),
            'per_scenario': {r['scenario']: {
                'DR': r['detection_rate'], 'CFP': _cfp(r), 'F1': r['f1_cfa'],
                'runtime_seconds': r.get('runtime_seconds')} for r in sorted(rows, key=lambda x: x['scenario'])},
        }

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    tmp = out_path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump({'scenarios': scenarios, 'lambda': LAMBDA, 'configs': data}, f, indent=1)
    os.replace(tmp, out_path)

    # log files in the format code/p1_sweep_ch8.py parses
    os.makedirs(logs_dir, exist_ok=True)
    for p1_id, d in data.items():
        lines = []
        if not d['complete']:
            lines.append(f"# INCOMPLETE: {d['n_scenarios']}/{len(scenarios)} scenarios")
        lines += [
            '---',
            f"score:            {d['score']:.6f}",
            f"mean_DR:          {d['mean_DR']:.6f}",
            f"mean_CFP:         {d['mean_CFP']:.6f}",
            f"mean_F1:          {d['mean_F1']:.6f}",
            f"worst_DR:         {d['worst_DR']:.6f}",
            f"worst_CFP:        {d['worst_CFP']:.6f}",
            'stage:            boundaryfix',
            'status:           success' if d['complete'] else 'status:           partial',
            '',
            'Per-scenario results:',
        ]
        for scenario, v in d['per_scenario'].items():
            lines.append(f"  {scenario:30s}  DR={v['DR']:.4f}  CFP={v['CFP']:3d}  F1={v['F1']:.4f}")
        with open(os.path.join(logs_dir, f'{p1_id}.log'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='directory holding the LID-DS-2019 scenario folders')
    ap.add_argument('--scenarios', default='', help='comma separated, default: all ten')
    ap.add_argument('--max-workers', type=int, default=3, help='parallel scenario subprocesses (default 3)')
    ap.add_argument('--parts-dir', default=DEFAULT_PARTS)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--logs-dir', default=DEFAULT_LOGS)
    ap.add_argument('--aggregate-only', action='store_true')
    ap.add_argument('--configs', default='', help='comma separated p1 ids, default: all seven')
    # internal
    ap.add_argument('--worker', nargs=2, metavar=('P1_ID', 'SCENARIO'), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        p1_id, scenario = args.worker
        path = _worker(p1_id, scenario, args.base, args.parts_dir)
        print(f'written {path}')
        return

    scenarios = ([s.strip() for s in args.scenarios.split(',') if s.strip()]
                 or ALL_SCENARIOS)
    p1_ids = ([c.strip() for c in args.configs.split(',') if c.strip()]
              or list(P1_CONFIGS))

    if not args.aggregate_only:
        todo = []
        for p1_id in p1_ids:
            for scenario in scenarios:
                if not os.path.exists(_part_path(args.parts_dir, p1_id, scenario)):
                    todo.append((p1_id, scenario))
        have = len(p1_ids) * len(scenarios) - len(todo)
        print(f'{len(p1_ids)} configs x {len(scenarios)} scenarios: {have} done, {len(todo)} to run')
        t_start = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(subprocess.run,
                            [sys.executable, os.path.abspath(__file__),
                             '--base', args.base, '--parts-dir', args.parts_dir,
                             '--worker', p1_id, scenario],
                            capture_output=True, text=True): (p1_id, scenario)
                for p1_id, scenario in todo}
            for fut in as_completed(futures):
                p1_id, scenario = futures[fut]
                done += 1
                res = fut.result()
                elapsed = time.time() - t_start
                if res.returncode != 0:
                    print(f'!! FAILED {p1_id}/{scenario}: {res.stderr.strip()[-300:]}', flush=True)
                else:
                    eta = elapsed / done * (len(todo) - done)
                    print(f'[{done}/{len(todo)}] {p1_id}/{scenario} ok '
                          f'({elapsed/60:.0f} min elapsed, ETA {eta/60:.0f} min)', flush=True)
                _aggregate(args.parts_dir, args.out, args.logs_dir, scenarios)

    data = _aggregate(args.parts_dir, args.out, args.logs_dir, scenarios)
    print(f'\n{"config":8s} {"scen":>5s} {"mean_DR":>8s} {"mean_CFP":>9s} {"mean_F1":>8s}')
    for p1_id in P1_CONFIGS:
        if p1_id in data:
            d = data[p1_id]
            print(f"{p1_id:8s} {d['n_scenarios']:5d} {d['mean_DR']:8.4f} "
                  f"{d['mean_CFP']:9.2f} {d['mean_F1']:8.4f}"
                  f"{'' if d['complete'] else '   (partial)'}")
    print(f'\naggregate: {args.out}\nlogs:      {args.logs_dir}')


if __name__ == '__main__':
    main()
