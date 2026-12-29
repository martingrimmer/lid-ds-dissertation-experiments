#!/usr/bin/env python3
"""Paired boundary evaluation of the LID-DS-2019 baseline work-units.

Why this exists
---------------
Retraining all detectors under the corrected attack-start boundary alone
would change the baseline. For deterministic algorithms that is
exactly what we want, but for the learned detectors (MLP, CNN, AE) the numbers
move because the *model* changes between environments (unseeded-enough
training, different torch version, different core count). The boundary effect
and the model-drift effect then cannot be separated any more.

This runner separates them: every configuration is trained ONCE, the decision
stream is computed ONCE, and the same decisions are counted under four
boundary definitions (see `tools/measure_exploit_boundary.py`):

    code    whatever `_calc_absolute_exploit_time()` returns now
            (on branch fix/exploit-start-boundary: identical to `fixed`)
    warmup  first_syscall + (warmup_time        - 2 s)  <- pre-fix behaviour
    fixed   first_syscall + (exploit_start_time - 2 s)  <- intended
    nosoft  first_syscall +  exploit_start_time         <- without the 2 s margin

So `warmup -> fixed` measures the effect of the boundary for this fitted model,
and `warmup` doubles as a control: for the deterministic
algorithms it must reproduce the numbers of the original run
(`results/chapter07/preboundaryfix/baseline_2019.json`).

Parts
-----
    results/chapter07/paired_parts/baseline__<cfgs>__<scenario>.json

One part per work-unit (algorithm group x scenario), written atomically, so an
interruption costs at most the units running at that moment. Existing parts are
skipped: the run is fully resumable.

Usage
-----
    python3 tools/run_paired_boundaryfix.py --base <dataset-root> [options]

    --scenarios A,B          limit to scenarios (default: all ten)
    --groups cfg03,cfg04     limit to algorithm groups (default: all fourteen)
    --max-workers N          concurrent units (default 6)
    --unit-timeout SECONDS   kill a single unit after this wall time (default 21600)
    --status                 print progress and exit
    --list                   print the work-unit plan and exit

    python3 tools/run_paired_boundaryfix.py --worker <spec.json>   # internal
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from tools import measure_exploit_boundary as meb                      # noqa: E402

RESULTS = os.path.join(ROOT, 'results', 'chapter07')
PARTS = os.path.join(RESULTS, 'paired_parts')
LOGDIR = os.path.join(ROOT, 'logs_boundaryfix_paired')
RUN_PREFIX = 'baseline'
TOTAL_UNITS = 140


# ---------------------------------------------------------------------------
# work-unit plan
# ---------------------------------------------------------------------------

def _mod():
    return meb._load_experiments()


def build_units(base, scenarios=None, groups=None):
    """All (group x scenario) work-units, in a cheap-first order."""
    mod = _mod()
    units = mod._build_work_units(
        mod.ALL_CONFIGS, base, 'LID-DS-2019', mod.SCENARIOS_2019,
        direction=mod.Direction.BOTH,
        cache_recordings=True,
        max_cache_bytes=int(3.5 * 1024 ** 3))

    scenarios = scenarios or mod.SCENARIOS_2019
    plan = []
    for wu in units:
        algo, thread_aware = wu['group_key']
        wuid = mod._work_unit_id(RUN_PREFIX, wu)
        group_slug = wuid.split('__')[1]
        scenario = os.path.basename(wu['scenario_path'])
        if scenario not in scenarios:
            continue
        if groups and group_slug not in groups:
            continue
        plan.append({
            'wuid': wuid,
            'group': group_slug,
            'algo': algo,
            'thread_aware': thread_aware,
            'scenario': scenario,
            'scenario_path': wu['scenario_path'],
            'config_ids': [c['config_id'] for c in wu['cfgs_meta']],
        })

    # cheap first: sequence-based detectors, then OCSVM/MLP/CNN/AE;
    # thread-aware before non-thread-aware within an algorithm.
    rank = {'BOSC': 0, 'STIDE': 0, 'SCG': 0, 'OCSVM': 1,
            'MLP': 2, 'CNN': 3, 'AE': 4}
    plan.sort(key=lambda u: (rank.get(u['algo'], 9), not u['thread_aware'],
                             u['group'], u['scenario']))
    return plan


def completed_units():
    if not os.path.isdir(PARTS):
        return set()
    done = set()
    for name in os.listdir(PARTS):
        if not name.startswith(RUN_PREFIX + '__') or not name.endswith('.json'):
            continue
        if '.spec.' in name or '.partial.' in name:
            continue          # Zwischenstand bzw. laufende Unit, keine fertige Unit
        path = os.path.join(PARTS, name)
        try:
            with open(path) as f:
                json.load(f)
        except Exception:
            continue          # half-written -> recompute
        done.add(name[:-len('.json')])
    return done


def status(plan):
    done = completed_units()
    want = {u['wuid'] for u in plan}
    have = len(want & done)
    by_algo = {}
    for u in plan:
        key = (u['algo'], 'TI' if u['thread_aware'] else 'noTI')
        n, d = by_algo.get(key, (0, 0))
        by_algo[key] = (n + 1, d + (1 if u['wuid'] in done else 0))
    print(f'=== Paired status ({time.strftime("%Y-%m-%d %H:%M")}) ===')
    print(f'Parts: {os.path.join("results", "chapter07", "paired_parts")}')
    print(f'Fortschritt: {have} / {len(plan)} Units')
    for (algo, ta), (n, d) in sorted(by_algo.items()):
        bar = '#' * int(20 * d / n) if n else ''
        print(f'  {algo:<6} {ta:<5} {d:>2}/{n:<2} {bar}')
    return have, len(plan)


# ---------------------------------------------------------------------------
# worker: one work-unit
# ---------------------------------------------------------------------------

def _write_atomic(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


def _partial_path(wuid):
    return os.path.join(PARTS, wuid + '.partial.json')


def run_unit(spec):
    """Train one config at a time and checkpoint after each of them.

    ZipSlip/EPS with a learned detector can exceed any sensible unit timeout, and
    a unit holds several configs. Without the checkpoint a timeout throws away
    every finished config, so the retry starts from zero again. The partial file
    keeps the finished entries and is removed once the real part is written.
    """
    mod = _mod()
    configs = {c['config_id']: c for c in mod.ALL_CONFIGS}
    out_path = os.path.join(PARTS, spec['wuid'] + '.json')
    partial = _partial_path(spec['wuid'])

    entries = []
    if os.path.exists(partial):
        try:
            with open(partial) as f:
                entries = json.load(f)
            done_ids = {e['config_id'] for e in entries}
            print(f"resume {spec['wuid']}: {sorted(done_ids)} already done", flush=True)
        except Exception:
            entries = []

    for cid in spec['config_ids']:
        if any(e['config_id'] == cid for e in entries):
            continue
        cfg = configs[cid]
        entry = meb.run(spec['scenario_path'], cfg, verbose=True)
        entry['encoding'] = cfg.get('encoding')
        entries.append(entry)
        _write_atomic(partial, entries)

    payload = {
        'wuid': spec['wuid'],
        'group': spec['group'],
        'algo': spec['algo'],
        'thread_aware': spec['thread_aware'],
        'scenario': spec['scenario'],
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'environment': {
            'python': sys.version.split()[0],
            'platform': sys.platform,
        },
        'results': entries,
    }
    entries.sort(key=lambda e: e['config_id'])
    _write_atomic(out_path, payload)
    try:
        os.remove(partial)
    except OSError:
        pass
    for entry in entries:
        v = entry['variants']
        print(f"PAIRED {spec['wuid']} cfg={entry['config_id']} "
              f"code={v['code']['detection_rate']:.4f}/{v['code']['cfp']} "
              f"fixed={v['fixed']['detection_rate']:.4f}/{v['fixed']['cfp']} "
              f"warmup={v['warmup']['detection_rate']:.4f}/{v['warmup']['cfp']}",
              flush=True)
    return payload


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------

async def _run_one(spec, unit_timeout, sem):
    out_path = os.path.join(PARTS, spec['wuid'] + '.json')
    spec_path = os.path.join(PARTS, spec['wuid'] + '.spec.json')
    os.makedirs(PARTS, exist_ok=True)
    with open(spec_path, 'w') as f:
        json.dump(spec, f)

    log_path = os.path.join(LOGDIR, spec['wuid'] + '.log')
    os.makedirs(LOGDIR, exist_ok=True)

    async with sem:
        t0 = time.time()
        with open(log_path, 'w') as log:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, os.path.abspath(__file__),
                '--worker', spec_path, '--out-dir', PARTS,
                stdout=log, stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, 'PYTHONPATH': ROOT})
            try:
                await asyncio.wait_for(proc.wait(), timeout=unit_timeout)
                rc = proc.returncode
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                rc = 'TIMEOUT'
        dur = time.time() - t0

    try:
        os.remove(spec_path)
    except OSError:
        pass

    ok = rc == 0 and os.path.exists(out_path)
    return spec['wuid'], ok, rc, dur


async def run_plan(plan, max_workers, unit_timeout):
    done = completed_units()
    pending = [u for u in plan if u['wuid'] not in done]
    skipped = len(plan) - len(pending)
    print(f'POOL_START total={len(plan)} pending={len(pending)} '
          f'skipped={skipped} max_concurrent={max_workers}', flush=True)

    sem = asyncio.Semaphore(max_workers)
    tasks = [asyncio.create_task(_run_one(u, unit_timeout, sem)) for u in pending]

    total, ok_n, fail_n = len(pending), 0, 0
    t_start = time.time()
    for coro in asyncio.as_completed(tasks):
        wuid, ok, rc, dur = await coro
        if ok:
            ok_n += 1
            verdict = 'OK'
        else:
            fail_n += 1
            verdict = f'FAILED rc={rc}'
        print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {verdict} {wuid} '
              f'{dur:.0f}s', flush=True)
        print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] PROGRESS '
              f'completed={ok_n + fail_n}/{total} ok={ok_n} failed={fail_n} '
              f'elapsed_min={(time.time() - t_start) / 60:.0f}', flush=True)

    return ok_n, fail_n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', help='dataset root containing the LID-DS-2019 directory')
    ap.add_argument('--scenarios', default='', help='comma separated subset')
    ap.add_argument('--groups', default='', help='comma separated group slugs (cfg03, cfg04, ...)')
    ap.add_argument('--max-workers', type=int, default=6)
    ap.add_argument('--unit-timeout', type=int, default=6 * 3600)
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--worker', metavar='SPEC', help='(internal) run one work-unit')
    ap.add_argument('--out-dir', default=None, help='override parts directory')
    args = ap.parse_args()

    global PARTS
    if args.out_dir:
        PARTS = args.out_dir

    if args.worker:
        with open(args.worker) as f:
            spec = json.load(f)
        run_unit(spec)
        return

    if not args.base:
        ap.error('--base is required')

    mod = _mod()
    scenarios = [s.strip() for s in args.scenarios.split(',') if s.strip()]
    scenarios = scenarios or mod.SCENARIOS_2019
    groups = [g.strip() for g in args.groups.split(',') if g.strip()]
    plan = build_units(args.base, scenarios, groups or None)

    if args.list:
        for u in plan:
            print(f"{u['wuid']:<56} {u['algo']:<6} "
                  f"{'TI' if u['thread_aware'] else 'noTI':<5} cfgs={u['config_ids']}")
        print(f'--- {len(plan)} units')
        return

    status(plan)
    if args.status:
        return

    missing = [u for u in plan if not os.path.isdir(u['scenario_path'])]
    if missing:
        sys.exit(f'!! missing scenario dirs: {[u["scenario_path"] for u in missing]}')

    ok_n, fail_n = asyncio.run(run_plan(plan, args.max_workers, args.unit_timeout))
    print(f'=== done: ok={ok_n} failed={fail_n}')
    status(plan)


if __name__ == '__main__':
    main()
