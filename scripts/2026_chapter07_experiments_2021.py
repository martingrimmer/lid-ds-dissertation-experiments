"""
Chapter 07 Experiments — LID-DS-2021

Replicates the LID-DS-2019 ablation study (thread-awareness) on LID-DS-2021
to answer hypothesis H3: "Is the thread-awareness effect stable across datasets?"

AE configs (cfg07, cfg14, cfg15, cfg22) are dropped — DR near 0 on LID-DS-2019.
OHE configs (MLP/CNN/OCSVM) run in baseline only, not in ablation (OOM proven).

Each work-unit (algo-group × scenario) runs as an isolated subprocess.
If one subprocess is OOM-killed, the orchestrator continues with the rest.
Results are persisted per work-unit, enabling resume on restart.

Usage:
    PYTHONPATH=. python3 algorithms/2026_chapter07_experiments_2021.py /root/data --mode baseline
    PYTHONPATH=. python3 algorithms/2026_chapter07_experiments_2021.py /root/data --mode ablation
    PYTHONPATH=. python3 algorithms/2026_chapter07_experiments_2021.py /root/data --mode both

    # Resume after OOM — already-completed work-units are skipped automatically.
"""
import argparse
import asyncio
import json
import io
import os
import sys
import time
from statistics import mean

import torch

from dataloader.direction import Direction
from algorithms.experiment_runner import run_scenario_configs, SCENARIO_SIZES_GB

from algorithms.decision_engines.stide import Stide
from algorithms.decision_engines.scg import SystemCallGraph
from algorithms.decision_engines.ocsvm import OCSVM
from algorithms.decision_engines.mlp import MLP
from algorithms.decision_engines.cnn import CNN

from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.one_hot_encoding import OneHotEncoding
from algorithms.features.impl.ngram import Ngram
from algorithms.features.impl.select import Select
from algorithms.features.impl.stream_sum import StreamSum
from algorithms.features.impl.frequency_vector import FrequencyVector
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold


DATASET_VERSION = 'LID-DS-2021'

SCENARIOS_2021 = [
    'Bruteforce_CWE-307', 'CVE-2012-2122', 'CVE-2014-0160',
    'CVE-2017-12635_6', 'CVE-2017-7529', 'CVE-2018-3760',
    'CVE-2019-5418', 'CVE-2020-13942', 'CVE-2020-23839',
    'CVE-2020-9484', 'CWE-89-SQL-injection', 'EPS_CWE-434',
    'Juice-Shop', 'PHP_CWE-434', 'ZipSlip'
]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'chapter07')
PARTS_DIR = os.path.join(RESULTS_DIR, 'parts')


def _ts():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def _log(phase, **kwargs):
    """Print structured log line: [timestamp] PHASE key=value ..."""
    pairs = ' '.join(f'{k}={v}' for k, v in kwargs.items())
    print(f'[{_ts()}] {phase} {pairs}', flush=True)


# ---------------------------------------------------------------------------
# Build functions — each returns the final decider BuildingBlock
# ---------------------------------------------------------------------------

def build_stide(config):
    ie = IntEmbedding()
    ngram = Ngram([ie], thread_aware=config['thread_aware'],
                  ngram_length=config['ngram_length'])
    stide = Stide(ngram)
    ss = StreamSum(stide, config['thread_aware'], config['window_length'],
                   wait_until_full=False)
    return MaxScoreThreshold(ss)


def build_bosc(config):
    ie = IntEmbedding()
    fv = FrequencyVector(ie, window_length=config['ngram_length'],
                         thread_aware=config['thread_aware'])
    stide = Stide(fv)
    ss = StreamSum(stide, config['thread_aware'], config['window_length'],
                   wait_until_full=False)
    return MaxScoreThreshold(ss)


def build_scg(config):
    ie = IntEmbedding()
    ngram = Ngram([ie], thread_aware=config['thread_aware'],
                  ngram_length=config['ngram_length'])
    scg = SystemCallGraph(ngram, thread_aware=config['thread_aware'],
                          scoring_mode='probability')
    ss = StreamSum(scg, config['thread_aware'], config['window_length'],
                   wait_until_full=False)
    return MaxScoreThreshold(ss)


def build_ocsvm(config):
    ie = IntEmbedding()
    ohe = OneHotEncoding(ie)
    ngram = Ngram([ohe], thread_aware=config['thread_aware'],
                  ngram_length=config['ngram_length'])
    ocsvm = OCSVM(ngram, kernel='rbf')
    ss = StreamSum(ocsvm, config['thread_aware'], config['window_length'],
                   wait_until_full=False)
    return MaxScoreThreshold(ss)


def build_mlp(config):
    torch.manual_seed(0)
    ie = IntEmbedding()
    ohe = OneHotEncoding(ie)
    n = config['ngram_length']
    ngram = Ngram([ohe], thread_aware=config['thread_aware'],
                  ngram_length=n + 1)
    select_input = Select(ngram, start=0,
                          end=lambda: n * ohe.get_embedding_size())
    select_label = Select(ngram, start=lambda: n * ohe.get_embedding_size())
    mlp = MLP(input_vector=select_input,
              output_label=select_label,
              hidden_size=150,
              hidden_layers=4,
              batch_size=50,
              learning_rate=0.003)
    if config['window_length'] == 1:
        return MaxScoreThreshold(mlp)
    ss = StreamSum(mlp, config['thread_aware'], config['window_length'],
                   wait_until_full=False)
    return MaxScoreThreshold(ss)


def build_cnn(config):
    torch.manual_seed(0)
    ie = IntEmbedding()
    ohe = OneHotEncoding(ie)
    n = config['ngram_length']
    ngram = Ngram([ohe], thread_aware=config['thread_aware'],
                  ngram_length=n + 1)
    select_input = Select(ngram, start=0,
                          end=lambda: n * ohe.get_embedding_size())
    select_label = Select(ngram, start=lambda: n * ohe.get_embedding_size())
    cnn = CNN(input_vector=select_input,
              output_label=select_label,
              input_channels=n,
              num_filters=64,
              num_conv_layers=2,
              kernel_size=3,
              batch_size=64,
              learning_rate=0.003)
    if config['window_length'] == 1:
        return MaxScoreThreshold(cnn)
    ss = StreamSum(cnn, config['thread_aware'], config['window_length'],
                   wait_until_full=False)
    return MaxScoreThreshold(ss)


# ---------------------------------------------------------------------------
# Config definitions — 18 configs (AE configs dropped)
# ---------------------------------------------------------------------------

# With thread-ID (TI) — 12 configs (cfg07/14/15 AE dropped)
CONFIGS_TI = [
    {'config_id': 1,  'algo': 'BOSC',  'encoding': '-',     'ngram_length': 7,  'window_length': 1000, 'thread_aware': True,  'build_fn': build_bosc},
    {'config_id': 2,  'algo': 'STIDE', 'encoding': '-',     'ngram_length': 5,  'window_length': 1000, 'thread_aware': True,  'build_fn': build_stide},
    {'config_id': 3,  'algo': 'SCG',   'encoding': '-',     'ngram_length': 5,  'window_length': 10,   'thread_aware': True,  'build_fn': build_scg},
    {'config_id': 4,  'algo': 'OCSVM', 'encoding': 'OHE',   'ngram_length': 9,  'window_length': 100,  'thread_aware': True,  'build_fn': build_ocsvm},
    {'config_id': 5,  'algo': 'MLP',   'encoding': 'OHE',   'ngram_length': 7,  'window_length': 1,    'thread_aware': True,  'build_fn': build_mlp},
    {'config_id': 6,  'algo': 'CNN',   'encoding': 'OHE',   'ngram_length': 22, 'window_length': 10,   'thread_aware': True,  'build_fn': build_cnn},
    {'config_id': 8,  'algo': 'STIDE', 'encoding': '-',     'ngram_length': 5,  'window_length': 100,  'thread_aware': True,  'build_fn': build_stide},
    {'config_id': 9,  'algo': 'BOSC',  'encoding': '-',     'ngram_length': 3,  'window_length': 10,   'thread_aware': True,  'build_fn': build_bosc},
    {'config_id': 10, 'algo': 'MLP',   'encoding': 'OHE',   'ngram_length': 5,  'window_length': 1,    'thread_aware': True,  'build_fn': build_mlp},
    {'config_id': 11, 'algo': 'STIDE', 'encoding': '-',     'ngram_length': 9,  'window_length': 10,   'thread_aware': True,  'build_fn': build_stide},
    {'config_id': 12, 'algo': 'CNN',   'encoding': 'OHE',   'ngram_length': 9,  'window_length': 100,  'thread_aware': True,  'build_fn': build_cnn},
    {'config_id': 13, 'algo': 'MLP',   'encoding': 'OHE',   'ngram_length': 7,  'window_length': 100,  'thread_aware': True,  'build_fn': build_mlp},
]

# Without thread-ID — 6 configs (cfg22 AE dropped)
CONFIGS_NO_TI = [
    {'config_id': 16, 'algo': 'BOSC',  'encoding': '-',     'ngram_length': 11, 'window_length': 10000, 'thread_aware': False, 'build_fn': build_bosc},
    {'config_id': 17, 'algo': 'STIDE', 'encoding': '-',     'ngram_length': 3,  'window_length': 10000, 'thread_aware': False, 'build_fn': build_stide},
    {'config_id': 18, 'algo': 'SCG',   'encoding': '-',     'ngram_length': 9,  'window_length': 10000, 'thread_aware': False, 'build_fn': build_scg},
    {'config_id': 19, 'algo': 'OCSVM', 'encoding': 'OHE',   'ngram_length': 5,  'window_length': 100,   'thread_aware': False, 'build_fn': build_ocsvm},
    {'config_id': 20, 'algo': 'MLP',   'encoding': 'OHE',   'ngram_length': 11, 'window_length': 100,   'thread_aware': False, 'build_fn': build_mlp},
    {'config_id': 21, 'algo': 'CNN',   'encoding': 'OHE',   'ngram_length': 7,  'window_length': 100,   'thread_aware': False, 'build_fn': build_cnn},
]

ALL_CONFIGS = CONFIGS_TI + CONFIGS_NO_TI

# Configs eligible for ablation (permuted thread-IDs):
# Only sequence-based (no OHE) — OHE causes N-gram explosion + OOM
CONFIGS_ABLATION = [c for c in CONFIGS_TI
                    if c['algo'] in ('STIDE', 'BOSC', 'SCG')]

BUILD_FN_REGISTRY = {
    'stide': build_stide, 'bosc': build_bosc, 'scg': build_scg,
    'ocsvm': build_ocsvm, 'mlp': build_mlp, 'cnn': build_cnn,
}

# Map algo names to build_fn_name for JSON serialization
_ALGO_TO_BUILD_FN = {
    'STIDE': 'stide', 'BOSC': 'bosc', 'SCG': 'scg',
    'OCSVM': 'ocsvm', 'MLP': 'mlp', 'CNN': 'cnn',
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _group_configs_by_algo(configs):
    """Group configs by (algo, thread_aware) so each group uses one build_fn."""
    groups = {}
    for cfg in configs:
        key = (cfg['algo'], cfg['thread_aware'])
        groups.setdefault(key, []).append(cfg)
    return groups


def _config_to_grid_dict(cfg):
    """Extract the grid-search config dict (without metadata)."""
    d = {k: v for k, v in cfg.items()
         if k not in ('config_id', 'algo', 'encoding', 'build_fn')}
    return d


def _enrich_result(result, cfg):
    """Add config metadata to a result dict."""
    result['config_id'] = cfg['config_id']
    result['algo'] = cfg['algo']
    result['encoding'] = cfg['encoding']
    result['dataset'] = DATASET_VERSION
    return result


def _match_result_to_config(result, configs):
    """Match a result dict to its config based on parameter values."""
    for cfg in configs:
        grid = _config_to_grid_dict(cfg)
        match = all(result.get(k) == v for k, v in grid.items())
        if match:
            return cfg
    return None


def _write_results(all_results, basename, extra_columns=None):
    """Write results to JSON and TSV files."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # JSON
    json_path = os.path.join(RESULTS_DIR, f'{basename}.json')
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"Wrote {len(all_results)} results to {json_path}")

    # TSV
    tsv_path = os.path.join(RESULTS_DIR, f'{basename}.tsv')
    base_columns = [
        'config_id', 'algo', 'encoding', 'ngram_length', 'window_length',
        'thread_aware', 'scenario', 'dataset', 'detection_rate',
        'consecutive_false_positives_normal', 'consecutive_false_positives_exploits',
        'f1_cfa', 'precision_cfa',
        'correct_alarm_count', 'exploit_count',
        'true_positives', 'false_positives', 'true_negatives', 'false_negatives'
    ]
    if extra_columns:
        # Insert after 'dataset'
        idx = base_columns.index('dataset') + 1
        for col in reversed(extra_columns):
            base_columns.insert(idx, col)

    columns = base_columns

    with open(tsv_path, 'w') as f:
        f.write('\t'.join(columns) + '\n')
        for r in all_results:
            row = [str(r.get(c, '')) for c in columns]
            f.write('\t'.join(row) + '\n')

        # Summary lines per config_id
        config_ids = sorted(set(r.get('config_id', '') for r in all_results))
        f.write('\n# SUMMARY (mean over scenarios)\n')
        summary_cols = ['config_id', 'algo', 'encoding', 'ngram_length',
                        'window_length', 'thread_aware', 'dataset']
        if extra_columns:
            summary_cols.extend(extra_columns)
        summary_cols.extend(['detection_rate',
                             'consecutive_false_positives_normal',
                             'consecutive_false_positives_exploits',
                             'f1_cfa'])
        f.write('\t'.join(summary_cols) + '\n')

        for cid in config_ids:
            group = [r for r in all_results if r.get('config_id') == cid]
            if not group:
                continue

            # For ablation with multiple seeds, group by (config_id, permute_seed)
            if extra_columns and 'permute_seed' in extra_columns:
                seeds = sorted(set(str(r.get('permute_seed', '')) for r in group))
                for seed in seeds:
                    seed_group = [r for r in group
                                  if str(r.get('permute_seed', '')) == seed]
                    _write_summary_line(f, seed_group, summary_cols)
            else:
                _write_summary_line(f, group, summary_cols)

    print(f"Wrote TSV to {tsv_path}")


def _write_summary_line(f, group, summary_cols):
    """Write one summary line for a group of results."""
    r0 = group[0]
    vals = {}
    for c in summary_cols:
        if c in ('detection_rate', 'f1_cfa'):
            vals[c] = f"{mean(r.get(c, 0) for r in group):.4f}"
        elif c in ('consecutive_false_positives_normal',
                    'consecutive_false_positives_exploits'):
            vals[c] = f"{mean(r.get(c, 0) for r in group):.1f}"
        else:
            vals[c] = str(r0.get(c, ''))
    f.write('\t'.join(vals.get(c, '') for c in summary_cols) + '\n')


def _print_compact_table(results, title="Results"):
    """Print compact results table to stdout."""
    print(f"\n{'='*80}")
    print(f" {title}")
    print(f"{'='*80}")
    print(f"{'#':>3} {'Algo':<6} {'Enc':<6} {'n':>3} {'l':>6} {'TI':>3} "
          f"{'Scenario':<25} {'DR':>7} {'CFP_n':>6} {'CFP_e':>6} {'F1':>7}")
    print('-' * 80)

    for r in sorted(results, key=lambda x: (x.get('config_id', 0),
                                             x.get('scenario', ''))):
        print(f"{r.get('config_id', '?'):>3} "
              f"{r.get('algo', '?'):<6} "
              f"{r.get('encoding', '-'):<6} "
              f"{r.get('ngram_length', '?'):>3} "
              f"{r.get('window_length', '?'):>6} "
              f"{'T' if r.get('thread_aware') else 'F':>3} "
              f"{r.get('scenario', '?'):<25} "
              f"{r.get('detection_rate', 0):>7.4f} "
              f"{r.get('consecutive_false_positives_normal', 0):>6} "
              f"{r.get('consecutive_false_positives_exploits', 0):>6} "
              f"{r.get('f1_cfa', 0):>7.4f}")


# ---------------------------------------------------------------------------
# Work-unit construction
# ---------------------------------------------------------------------------

# Per-algo skip lists for large LID-DS-2021 scenarios known/expected to OOM with
# OHE encoding. Derived from observed OOMs in the 2026-04-10 run + extrapolation
# (CNN > MLP > OCSVM in memory footprint).
OHE_LARGE_SKIP = {
    'OCSVM': {
        'CVE-2017-12635_6',
    },
    'MLP': {
        'CVE-2017-12635_6', 'CVE-2020-13942', 'CVE-2019-5418',
        'EPS_CWE-434', 'Juice-Shop', 'ZipSlip',
    },
    'CNN': {
        'CVE-2017-12635_6', 'CVE-2020-13942', 'CVE-2019-5418',
        'EPS_CWE-434', 'Juice-Shop', 'ZipSlip',
        'CVE-2020-9484', 'CVE-2018-3760',
        'CWE-89-SQL-injection', 'PHP_CWE-434',
    },
}


def _build_work_units(configs, base_path, scenarios,
                      direction, cache_recordings, max_cache_bytes,
                      permute_seed=None, skip_ohe_large=False):
    """Build flat list of work-units from grouped configs.

    Each work-unit is one (algo-group × scenario) combination, containing
    all configs for that group to be run with loop-inversion.

    If skip_ohe_large is True, (algo, scenario) pairs in OHE_LARGE_SKIP are
    omitted entirely (RAM safety on the largest LID-DS-2021 scenarios).
    """
    groups = _group_configs_by_algo(configs)
    work_units = []
    skipped_pairs = []
    for (algo, ta), cfgs in groups.items():
        build_fn_name = _ALGO_TO_BUILD_FN[algo]
        config_dicts = [_config_to_grid_dict(c) for c in cfgs]
        # Strip non-serializable 'build_fn' from cfgs_meta
        cfgs_meta = [{k: v for k, v in c.items() if k != 'build_fn'}
                     for c in cfgs]
        algo_skip = OHE_LARGE_SKIP.get(algo, set()) if skip_ohe_large else set()
        for scenario in scenarios:
            if scenario in algo_skip:
                skipped_pairs.append((algo, ta, scenario))
                continue
            scenario_path = os.path.join(base_path, DATASET_VERSION, scenario)
            work_units.append({
                'scenario_path': scenario_path,
                'config_dicts': config_dicts,
                'build_fn_name': build_fn_name,
                'direction': direction.value,
                'cache_recordings': cache_recordings,
                'max_cache_bytes': max_cache_bytes,
                'permute_seed': permute_seed,
                'group_key': (algo, ta),
                'cfgs_meta': cfgs_meta,
            })
    if skipped_pairs:
        by_algo = {}
        for algo, ta, scenario in skipped_pairs:
            by_algo.setdefault((algo, ta), []).append(scenario)
        for (algo, ta), scs in sorted(by_algo.items()):
            ti_str = 'TI' if ta else 'noTI'
            _log('OHE_LARGE_SKIP', algo=algo, thread_aware=ti_str,
                 n=len(scs), scenarios=','.join(sorted(scs)))
    return work_units


def _work_unit_id(run_prefix, wu):
    """Deterministic filename-safe ID for a work-unit."""
    config_ids = sorted(c['config_id'] for c in wu['cfgs_meta'])
    cfg_str = '_'.join(f'cfg{c:02d}' for c in config_ids)
    scenario = os.path.basename(wu['scenario_path'])
    parts = [run_prefix, cfg_str, scenario]
    seed = wu.get('permute_seed')
    if seed is not None:
        parts.append(f'seed{seed}')
    return '__'.join(parts)


def _find_completed(run_prefix):
    """Return set of work-unit IDs already completed on disk."""
    os.makedirs(PARTS_DIR, exist_ok=True)
    completed = set()
    for fname in os.listdir(PARTS_DIR):
        if (fname.startswith(run_prefix + '__')
                and fname.endswith('.json')
                and not fname.endswith('.spec.json')):
            wuid = fname[:-5]  # strip .json
            completed.add(wuid)
    return completed


def _aggregate_parts(run_prefix):
    """Read all completed part files and return combined result list."""
    all_results = []
    for fname in sorted(os.listdir(PARTS_DIR)):
        if (fname.startswith(run_prefix + '__')
                and fname.endswith('.json')
                and not fname.endswith('.spec.json')):
            path = os.path.join(PARTS_DIR, fname)
            with open(path) as f:
                results = json.load(f)
            all_results.extend(results)
    return all_results


# ---------------------------------------------------------------------------
# Subprocess worker
# ---------------------------------------------------------------------------

def _run_worker(spec_path):
    """Entry point for subprocess worker. Reads spec, runs, writes result."""
    os.environ['TQDM_DISABLE'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'

    # Suppress stderr (tqdm leakage from MLP/CNN fit())
    sys.stderr = io.StringIO()

    with open(spec_path) as f:
        spec = json.load(f)

    scenario_path = spec['scenario_path']
    config_dicts = spec['config_dicts']
    build_fn = BUILD_FN_REGISTRY[spec['build_fn_name']]
    direction = Direction(spec['direction'])
    permute_seed = spec.get('permute_seed')
    output_path = spec['output_path']
    cfgs_meta = spec['cfgs_meta']

    scenario_name = os.path.basename(scenario_path)
    config_ids = [c['config_id'] for c in cfgs_meta]

    _log('START', scenario=scenario_name, configs=config_ids,
         seed=permute_seed)

    t0 = time.time()

    try:
        results = run_scenario_configs(
            scenario_path, config_dicts, build_fn,
            direction=direction,
            cache_recordings=spec.get('cache_recordings', True),
            max_cache_bytes=spec.get('max_cache_bytes', int(3.5 * 1024**3)),
            permute_seed=permute_seed,
            quiet=True)
    except Exception as e:
        _log('ERROR', scenario=scenario_name, error=str(e))
        sys.exit(1)

    t_total = time.time() - t0

    # Enrich results and log per config
    for r in results:
        cfg = _match_result_to_config(r, cfgs_meta)
        if cfg:
            _enrich_result(r, cfg)
        if permute_seed is not None:
            r['permute_seed'] = permute_seed
        _log('RESULT', scenario=scenario_name,
             cfg=r.get('config_id', '?'),
             dr=f"{r.get('detection_rate', 0):.4f}",
             cfp=r.get('consecutive_false_positives_normal', 0)
                 + r.get('consecutive_false_positives_exploits', 0),
             f1=f"{r.get('f1_cfa', 0):.4f}")

    # Write results atomically
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp_path = output_path + '.tmp'
    with open(tmp_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    os.rename(tmp_path, output_path)

    _log('DONE', scenario=scenario_name, duration_s=round(t_total, 1),
         n_results=len(results))


# ---------------------------------------------------------------------------
# Asyncio subprocess orchestrator
# ---------------------------------------------------------------------------

async def _run_one_worker(wu, wuid, sem, counters, n_total):
    """Spawn one subprocess worker for a work-unit."""
    async with sem:
        spec = {
            'scenario_path': wu['scenario_path'],
            'config_dicts': wu['config_dicts'],
            'build_fn_name': wu['build_fn_name'],
            'direction': wu['direction'],
            'cache_recordings': wu['cache_recordings'],
            'max_cache_bytes': wu['max_cache_bytes'],
            'permute_seed': wu.get('permute_seed'),
            'output_path': os.path.join(PARTS_DIR, f'{wuid}.json'),
            'cfgs_meta': wu['cfgs_meta'],
        }
        spec_path = os.path.join(PARTS_DIR, f'{wuid}.spec.json')
        with open(spec_path, 'w') as f:
            json.dump(spec, f, default=str)

        env = {**os.environ,
               'TQDM_DISABLE': '1',
               'OMP_NUM_THREADS': '1',
               'MKL_NUM_THREADS': '1'}

        proc = await asyncio.create_subprocess_exec(
            sys.executable, __file__, '--worker', spec_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env)

        # Stream worker stdout line-by-line (instead of buffering until completion)
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            print(line.decode(), end='', flush=True)

        await proc.wait()
        stderr = await proc.stderr.read()

        if proc.returncode == 0:
            counters['done'] += 1
            # Clean up spec file
            try:
                os.unlink(spec_path)
            except OSError:
                pass
        elif proc.returncode == -9:
            counters['oom'] += 1
            _log('OOM_KILLED', wuid=wuid)
        else:
            counters['failed'] += 1
            err_tail = stderr.decode()[-500:] if stderr else ''
            _log('FAILED', wuid=wuid, returncode=proc.returncode,
                 stderr=err_tail)

        done = counters['done'] + counters['failed'] + counters['oom']
        _log('PROGRESS', completed=f'{done}/{n_total}',
             ok=counters['done'], failed=counters['failed'],
             oom=counters['oom'])


async def _run_subprocess_pool(work_units, max_concurrent, run_prefix):
    """Run work-units as isolated subprocesses with concurrency limit.

    Already-completed work-units (result file exists in parts/) are skipped.
    """
    os.makedirs(PARTS_DIR, exist_ok=True)
    completed = _find_completed(run_prefix)

    # LPT scheduling
    sizes = SCENARIO_SIZES_GB.get(DATASET_VERSION, {})
    work_units.sort(
        key=lambda wu: sizes.get(os.path.basename(wu['scenario_path']), 0),
        reverse=True)

    # Filter already-done
    pending = []
    for wu in work_units:
        wuid = _work_unit_id(run_prefix, wu)
        if wuid in completed:
            _log('SKIP', wuid=wuid)
            continue
        pending.append((wu, wuid))

    # Round-robin over scenarios so workers spread across different scenarios
    # instead of all hitting the same large scenario simultaneously
    from collections import defaultdict
    by_scenario = defaultdict(list)
    for wu, wuid in pending:
        scenario = os.path.basename(wu['scenario_path'])
        by_scenario[scenario].append((wu, wuid))
    sorted_scenarios = sorted(by_scenario.keys(),
        key=lambda s: sizes.get(s, 0), reverse=True)
    interleaved = []
    max_per_scenario = max((len(v) for v in by_scenario.values()), default=0)
    for i in range(max_per_scenario):
        for s in sorted_scenarios:
            if i < len(by_scenario[s]):
                interleaved.append(by_scenario[s][i])
    pending = interleaved

    n_skipped = len(work_units) - len(pending)
    n_total = len(pending)
    _log('POOL_START', total=len(work_units), pending=n_total,
         skipped=n_skipped, max_concurrent=max_concurrent)

    if n_total == 0:
        _log('POOL_DONE', message='nothing_to_do')
        return

    sem = asyncio.Semaphore(max_concurrent)
    counters = {'done': 0, 'failed': 0, 'oom': 0}

    tasks = [_run_one_worker(wu, wuid, sem, counters, n_total)
             for wu, wuid in pending]
    await asyncio.gather(*tasks)

    _log('POOL_DONE', ok=counters['done'], failed=counters['failed'],
         oom=counters['oom'])


# ---------------------------------------------------------------------------
# Run logic
# ---------------------------------------------------------------------------

def run_baseline(base_path, max_workers=15, skip_ohe_large=False):
    """Run all 18 configs over 15 scenarios as isolated subprocesses."""
    n_configs = len(ALL_CONFIGS)
    n_scenarios = len(SCENARIOS_2021)
    print(f"\n{'#'*60}")
    print(f"# BASELINE — {n_configs} configs × {n_scenarios} scenarios"
          f" = {n_configs * n_scenarios} runs")
    print(f"# Dataset: {DATASET_VERSION}")
    print(f"{'#'*60}\n")

    work_units = _build_work_units(
        ALL_CONFIGS, base_path, SCENARIOS_2021,
        direction=Direction.BOTH,
        cache_recordings=True,
        max_cache_bytes=int(3.5 * 1024**3),
        skip_ohe_large=skip_ohe_large)

    print(f"Built {len(work_units)} work-units "
          f"({len(_group_configs_by_algo(ALL_CONFIGS))} groups × "
          f"{n_scenarios} scenarios)")

    asyncio.run(_run_subprocess_pool(
        work_units, max_workers, '2021_baseline'))

    all_results = _aggregate_parts('2021_baseline')
    _write_results(all_results, 'baseline_2021')
    _print_compact_table(all_results, "ALL BASELINE RESULTS (LID-DS-2021)")

    return all_results


def run_ablation(base_path, max_workers=15, baseline_results=None):
    """Run 6 seq-configs with permuted thread-IDs (4 seeds + reference)."""
    n_abl = len(CONFIGS_ABLATION)
    n_scenarios = len(SCENARIOS_2021)
    seeds = [42, 123, 456, 789]
    print(f"\n{'#'*60}")
    print(f"# ABLATION — {n_abl} configs × {n_scenarios} scenarios"
          f" × {len(seeds)+1} seeds = {n_abl * n_scenarios * (len(seeds)+1)} runs")
    print(f"# Dataset: {DATASET_VERSION}")
    print(f"# Ablation configs: {sorted(c['config_id'] for c in CONFIGS_ABLATION)}")
    print(f"{'#'*60}\n")

    # seed=None reference: reuse baseline parts if available, otherwise compute
    ref_prefix = '2021_ablation_seedNone'
    ref_completed = _find_completed(ref_prefix)

    if baseline_results:
        # Copy baseline TI results (ablation-eligible only) as seed=None part files
        abl_ids = {c['config_id'] for c in CONFIGS_ABLATION}
        ref_units = _build_work_units(
            CONFIGS_ABLATION, base_path, SCENARIOS_2021,
            direction=Direction.BOTH,
            cache_recordings=True,
            max_cache_bytes=int(3.5 * 1024**3),
            permute_seed=None)
        for wu in ref_units:
            wuid = _work_unit_id(ref_prefix, wu)
            if wuid in ref_completed:
                continue
            # Extract matching baseline results for this work-unit
            scenario = os.path.basename(wu['scenario_path'])
            wu_cfg_ids = {c['config_id'] for c in wu['cfgs_meta']}
            matched = [dict(r, permute_seed=None)
                       for r in baseline_results
                       if r.get('config_id') in wu_cfg_ids
                       and r.get('scenario') == scenario]
            if matched:
                out_path = os.path.join(PARTS_DIR, f'{wuid}.json')
                os.makedirs(PARTS_DIR, exist_ok=True)
                with open(out_path, 'w') as f:
                    json.dump(matched, f, indent=2, default=str)
        print(f"Copied baseline results as seed=None reference")
    else:
        print("No baseline results — computing seed=None reference")
        ref_units = _build_work_units(
            CONFIGS_ABLATION, base_path, SCENARIOS_2021,
            direction=Direction.BOTH,
            cache_recordings=True,
            max_cache_bytes=int(3.5 * 1024**3),
            permute_seed=None)
        asyncio.run(_run_subprocess_pool(
            ref_units, max_workers, ref_prefix))

    # Permuted seeds
    all_perm_units = []
    for seed in seeds:
        units = _build_work_units(
            CONFIGS_ABLATION, base_path, SCENARIOS_2021,
            direction=Direction.BOTH,
            cache_recordings=True,
            max_cache_bytes=int(3.5 * 1024**3),
            permute_seed=seed)
        all_perm_units.extend(units)

    print(f"Built {len(all_perm_units)} permutation work-units "
          f"({len(seeds)} seeds × "
          f"{len(_group_configs_by_algo(CONFIGS_ABLATION))} groups × "
          f"{n_scenarios} scenarios)")

    asyncio.run(_run_subprocess_pool(
        all_perm_units, max_workers, '2021_ablation'))

    # Aggregate all ablation results (seed=None + permuted seeds)
    all_results = _aggregate_parts(ref_prefix)
    all_results.extend(_aggregate_parts('2021_ablation'))

    _write_results(all_results, 'ablation_permuted_2021',
                   extra_columns=['permute_seed'])
    _print_compact_table(all_results, "ALL ABLATION RESULTS (LID-DS-2021)")

    return all_results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Chapter 07 experiments — LID-DS-2021')
    parser.add_argument('base_path', nargs='?',
                        help='Dataset root (e.g. /root/data)')
    parser.add_argument('--mode', choices=['baseline', 'ablation', 'both'],
                        default='both', help='Which experiments to run')
    parser.add_argument('--max-workers', type=int, default=15,
                        help='Max concurrent subprocess workers (default: 15)')
    parser.add_argument('--skip-ocsvm', action='store_true',
                        help='Skip OCSVM configs (OOM risk on large scenarios)')
    parser.add_argument('--skip-ohe-ml', action='store_true',
                        help='Skip MLP and CNN configs with OHE encoding')
    parser.add_argument('--skip-ohe-large', action='store_true',
                        help='Skip OHE-encoded (algo, scenario) pairs known/expected '
                             'to OOM on the largest LID-DS-2021 scenarios. See '
                             'OHE_LARGE_SKIP for the per-algo blacklist.')
    parser.add_argument('--worker', metavar='SPEC_PATH',
                        help='(internal) Run as subprocess worker with spec JSON')
    args = parser.parse_args()

    # Worker mode — invoked by the orchestrator as a subprocess
    if args.worker:
        _run_worker(args.worker)
        sys.exit(0)

    if not args.base_path:
        parser.error('base_path is required unless using --worker')

    # Apply --skip-ohe-ml: remove MLP/CNN with OHE
    if args.skip_ohe_ml:
        orig_ti = CONFIGS_TI[:]
        orig_no_ti = CONFIGS_NO_TI[:]
        CONFIGS_TI = [c for c in CONFIGS_TI
                      if not (c['algo'] in ('MLP', 'CNN') and c['encoding'] == 'OHE')]
        CONFIGS_NO_TI = [c for c in CONFIGS_NO_TI
                         if not (c['algo'] in ('MLP', 'CNN') and c['encoding'] == 'OHE')]
        ALL_CONFIGS = CONFIGS_TI + CONFIGS_NO_TI
        print(f"[FILTER] --skip-ohe-ml: CONFIGS_TI {len(orig_ti)} -> {len(CONFIGS_TI)}, "
              f"CONFIGS_NO_TI {len(orig_no_ti)} -> {len(CONFIGS_NO_TI)}")

    # Apply --skip-ocsvm: remove OCSVM configs
    if args.skip_ocsvm:
        orig_ti = CONFIGS_TI[:]
        orig_no_ti = CONFIGS_NO_TI[:]
        CONFIGS_TI = [c for c in CONFIGS_TI if c['algo'] != 'OCSVM']
        CONFIGS_NO_TI = [c for c in CONFIGS_NO_TI if c['algo'] != 'OCSVM']
        ALL_CONFIGS = CONFIGS_TI + CONFIGS_NO_TI
        print(f"[FILTER] --skip-ocsvm: CONFIGS_TI {len(orig_ti)} -> {len(CONFIGS_TI)}, "
              f"CONFIGS_NO_TI {len(orig_no_ti)} -> {len(CONFIGS_NO_TI)}")

    t0 = time.time()

    baseline_results = None
    if args.mode in ('baseline', 'both'):
        baseline_results = run_baseline(args.base_path, args.max_workers,
                                        skip_ohe_large=args.skip_ohe_large)

    if args.mode in ('ablation', 'both'):
        run_ablation(args.base_path, args.max_workers, baseline_results)

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed/3600:.1f} hours ({elapsed:.0f}s)")
