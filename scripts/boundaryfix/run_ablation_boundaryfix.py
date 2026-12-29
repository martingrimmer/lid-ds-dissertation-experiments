#!/usr/bin/env python3
"""Recompute the LID-DS-2019 thread-permutation ablation with the corrected
attack-start boundary — resumably.

Scope: the six sequence-based configurations of Table 7.9 (BOSC 1/9, STIDE
2/8/11, SCG 3) with the four seeds used in the dissertation (42, 123, 456, 789)
on all ten LID-DS-2019 scenarios. The other TI configurations are not part of
Table 7.9 and are not quoted in Section 7.6, so they are skipped on purpose
(the original `run_chapter07.sh --mode ablation` would run 15 configs x 5 seeds).

Parts
    One JSON per (algorithm group, scenario, seed) under
    `results/chapter07/boundaryfix_parts/ablation__<group>__<scenario>__seed<seed>.json`.
    Existing parts are skipped, so an interrupted run continues where it stopped.

Aggregates
    `results/chapter07/ablation_boundaryfix.json` plus a markdown table with
    baseline vs permuted DR (mean/std/delta) and the permuted CFP sums per seed.

Usage
-----
  python3 tools/run_ablation_boundaryfix.py --base "<LID-DS-2019>"
  python3 tools/run_ablation_boundaryfix.py --base "<...>" --aggregate-only
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

ALL_SCENARIOS = [
    'Bruteforce_CWE-307', 'CVE-2012-2122', 'CVE-2014-0160', 'CVE-2017-7529',
    'CVE-2018-3760', 'CVE-2019-5418', 'EPS_CWE-434', 'PHP_CWE-434',
    'SQL_Injection_CWE-89', 'ZipSlip',
]
SEEDS = [42, 123, 456, 789]
ABL_CFG_IDS = [1, 9, 2, 8, 11, 3]        # rows of Table 7.9
GROUPS = {'BOSC': [1, 9], 'STIDE': [2, 8, 11], 'SCG': [3]}
DEFAULT_PARTS = os.path.join(_ROOT, 'results', 'chapter07', 'boundaryfix_parts')
DEFAULT_OUT = os.path.join(_ROOT, 'results', 'chapter07', 'ablation_boundaryfix.json')
BASELINE_JSON = os.path.join(_ROOT, 'results', 'chapter07', 'baseline_2019.json')


def _load_configs():
    import importlib.util
    path = os.path.join(_ROOT, 'algorithms', '2026_chapter07_experiments.py')
    spec = importlib.util.spec_from_file_location('ch07_experiments', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {c['config_id']: c for c in mod.ALL_CONFIGS}


def _part_path(parts_dir, group, scenario, seed):
    return os.path.join(parts_dir, f'ablation__{group}__{scenario}__seed{seed}.json')


def _cfp(r):
    return r['consecutive_false_positives_normal'] + r['consecutive_false_positives_exploits']


def _worker(group, scenario, seed, base, parts_dir):
    from dataloader.direction import Direction
    from algorithms.experiment_runner import run_scenario_configs

    os.environ['TQDM_DISABLE'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'

    cfgs = _load_configs()
    configs = [cfgs[cid] for cid in GROUPS[group]]
    t0 = time.time()
    results = run_scenario_configs(
        os.path.join(base, scenario), configs, configs[0]['build_fn'],
        direction=Direction.BOTH,
        cache_recordings=True,
        max_cache_bytes=int(3.5 * 1024**3),
        permute_seed=seed,
        quiet=True)
    if not results:
        raise RuntimeError(f'{group}/{scenario}/seed{seed}: empty result')
    for r in results:
        r['permute_seed'] = seed
        r['runtime_seconds'] = round(time.time() - t0, 1)

    out = _part_path(parts_dir, group, scenario, seed)
    os.makedirs(parts_dir, exist_ok=True)
    tmp = out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(results, f, indent=1, default=str)
    os.replace(tmp, out)
    return out


def _rows(parts_dir, scenarios):
    rows = []
    for group in GROUPS:
        for scenario in scenarios:
            for seed in SEEDS:
                path = _part_path(parts_dir, group, scenario, seed)
                if os.path.exists(path):
                    rows.extend(json.load(open(path)))
    return rows


def _aggregate(parts_dir, out_path, scenarios):
    rows = _rows(parts_dir, scenarios)
    per_cfg = {}
    for cid in ABL_CFG_IDS:
        mine = [r for r in rows if r.get('config_id') == cid and isinstance(r, dict)]
        if not mine:
            continue
        by_seed = {}
        for seed in SEEDS:
            srows = [r for r in mine if r.get('permute_seed') == seed]
            if len(srows) == len(scenarios):
                by_seed[seed] = {
                    'mean_DR': sum(r['detection_rate'] for r in srows) / len(srows),
                    'cfp_sum': sum(_cfp(r) for r in srows),
                    'cfp_mean': sum(_cfp(r) for r in srows) / len(srows),
                }
        drs = [v['mean_DR'] for v in by_seed.values()]
        per_cfg[cid] = {
            'n_seeds_complete': len(by_seed),
            'permuted_mean_DR': (sum(drs) / len(drs)) if drs else None,
            'permuted_std_DR': statistics.pstdev(drs) if len(drs) > 1 else None,
            'per_seed': by_seed,
        }

    baseline = {}
    if os.path.exists(BASELINE_JSON):
        base_rows = json.load(open(BASELINE_JSON))
        for cid in ABL_CFG_IDS:
            mine = [r for r in base_rows if r.get('config_id') == cid]
            if mine:
                baseline[cid] = {
                    'mean_DR': sum(r['detection_rate'] for r in mine) / len(mine),
                    'cfp_sum': sum(_cfp(r) for r in mine),
                    'cfp_mean': sum(_cfp(r) for r in mine) / len(mine),
                    'n_scenarios': len(mine),
                }

    for cid, d in per_cfg.items():
        b = baseline.get(cid)
        d['baseline'] = b
        if b and d['permuted_mean_DR'] is not None:
            d['delta_DR'] = b['mean_DR'] - d['permuted_mean_DR']

    tmp = out_path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump({'seeds': SEEDS, 'scenarios': scenarios,
                   'configs': {str(k): v for k, v in per_cfg.items()}}, f, indent=1)
    os.replace(tmp, out_path)

    lines = ['# Ablation (Table 7.9) — recomputed with the corrected attack boundary', '',
             '| Conf. | Baseline DR | Permuted DR | std | ΔDR | Baseline CFP-Summe | Permuted CFP-Summe (Mittel über Seeds) |',
             '|---|---|---|---|---|---|---|']
    for cid in ABL_CFG_IDS:
        d = per_cfg.get(cid)
        if not d:
            continue
        b = d.get('baseline') or {}
        ps = d['per_seed']
        cfp_perm = (sum(v['cfp_sum'] for v in ps.values()) / len(ps)) if ps else None
        def fmt(x):
            return '—' if x is None else f'{x:.3f}'
        lines.append(f"| conf. {cid} | {fmt(b.get('mean_DR'))} | {fmt(d['permuted_mean_DR'])} | "
                     f"{fmt(d['permuted_std_DR'])} | {fmt(d.get('delta_DR'))} | "
                     f"{b.get('cfp_sum', '—')} | {('%.0f' % cfp_perm) if cfp_perm is not None else '—'} |")
    lines += ['', f'Seeds: {SEEDS}, Szenarien: {len(scenarios)}', '',
              f'Rohdaten: `{out_path}`']
    md_path = out_path.replace('.json', '.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return per_cfg, md_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--scenarios', default='')
    ap.add_argument('--max-workers', type=int, default=3)
    ap.add_argument('--parts-dir', default=DEFAULT_PARTS)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--aggregate-only', action='store_true')
    ap.add_argument('--worker', nargs=3, metavar=('GROUP', 'SCENARIO', 'SEED'), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        group, scenario, seed = args.worker
        print(_worker(group, scenario, int(seed), args.base, args.parts_dir))
        return

    scenarios = ([s.strip() for s in args.scenarios.split(',') if s.strip()]
                 or ALL_SCENARIOS)

    if not args.aggregate_only:
        todo = [(g, s, seed) for g in GROUPS for s in scenarios for seed in SEEDS
                if not os.path.exists(_part_path(args.parts_dir, g, s, seed))]
        total = len(GROUPS) * len(scenarios) * len(SEEDS)
        print(f'{total} work items ({len(GROUPS)} groups x {len(scenarios)} scenarios x {len(SEEDS)} seeds), '
              f'{total - len(todo)} done, {len(todo)} to run')
        t_start = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {pool.submit(subprocess.run,
                                   [sys.executable, os.path.abspath(__file__),
                                    '--base', args.base, '--parts-dir', args.parts_dir,
                                    '--worker', g, s, str(seed)],
                                   capture_output=True, text=True): (g, s, seed)
                       for g, s, seed in todo}
            for fut in as_completed(futures):
                g, s, seed = futures[fut]
                done += 1
                res = fut.result()
                elapsed = time.time() - t_start
                if res.returncode != 0:
                    print(f'!! FAILED {g}/{s}/seed{seed}: {res.stderr.strip()[-300:]}', flush=True)
                else:
                    eta = elapsed / done * (len(todo) - done)
                    print(f'[{done}/{len(todo)}] {g}/{s}/seed{seed} ok '
                          f'({elapsed/60:.0f} min, ETA {eta/60:.0f} min)', flush=True)

    per_cfg, md_path = _aggregate(args.parts_dir, args.out, scenarios)
    print(f'\n{"conf":6s} {"permDR":>7s} {"std":>6s} {"dDR":>6s}  seeds')
    for cid in ABL_CFG_IDS:
        d = per_cfg.get(cid)
        if not d:
            continue
        dr = d['permuted_mean_DR']
        std = d['permuted_std_DR']
        delta = d.get('delta_DR')
        print(f"{cid:<6d} {dr if dr is None else round(dr,3):>7} {std if std is None else round(std,3):>6} "
              f"{delta if delta is None else round(delta,3):>6}  {d['n_seeds_complete']}/{len(SEEDS)}")
    print(f'\naggregate: {args.out}\ntable:     {md_path}')


if __name__ == '__main__':
    main()
