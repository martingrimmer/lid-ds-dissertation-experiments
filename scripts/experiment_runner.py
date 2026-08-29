"""
Grid-Search Experiment Runner

Scenario-level parallelism: 1 worker per scenario, loop-inversion preserved,
line-cache enabled. Uses LPT scheduling (largest scenarios first) to minimize
total wall-clock time.

Uses loop-inversion: iterates test recordings once (outer loop),
all configs (inner loop) — each recording's ZIP is opened only once
instead of N times for N configs.

Supports optional early abort: when reject_score is set (single-config only),
workers compute per-recording score upper bounds and cancel all workers
via shared state if the config cannot beat the threshold.
"""
import contextlib
import io
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

from tqdm import tqdm


def _ts():
    return time.strftime('[%H:%M:%S]')


@contextlib.contextmanager
def _suppress_stdout():
    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old

from dataloader.direction import Direction
from dataloader.dataloader_factory import dataloader_factory
from algorithms.ids import IDS


# Approximate scenario sizes in GB (for LPT scheduling — largest first).
# Unknown scenarios get size 0 (scheduled last — conservative).
SCENARIO_SIZES_GB = {
    'LID-DS-2019': {
        'ZipSlip': 45.0,
        'EPS_CWE-434': 23.0,
        'SQL_Injection_CWE-89': 4.2,
        'PHP_CWE-434': 3.9,
        'CVE-2019-5418': 2.6,
        'CVE-2018-3760': 2.7,
        'Bruteforce_CWE-307': 1.1,
        'CVE-2012-2122': 1.2,
        'CVE-2014-0160': 0.75,
        'CVE-2017-7529': 0.35,
    },
    'LID-DS-2021': {
        'CVE-2020-13942': 16.0,
        'CVE-2017-12635_6': 13.0,
        'EPS_CWE-434': 10.0,
        'ZipSlip': 8.8,
        'Juice-Shop': 7.4,
        'CVE-2019-5418': 7.3,
        'CVE-2017-7529': 5.8,
        'CVE-2020-9484': 5.2,
        'CVE-2018-3760': 4.1,
        'PHP_CWE-434': 3.8,
        'CWE-89-SQL-injection': 3.8,
        'CVE-2020-23839': 1.5,
        'Bruteforce_CWE-307': 1.3,
        'CVE-2012-2122': 0.7,
        'CVE-2014-0160': 0.4,
    },
}

# How often to check bounds during detection (every N recordings).
_BOUND_CHECK_INTERVAL = 10


class _SimpleFlag:
    """Non-multiprocessing Event substitute for sequential mode."""
    def __init__(self):
        self._set = False

    def is_set(self):
        return self._set

    def set(self):
        self._set = True


def _worker_init():
    """Sets thread limits for BLAS/OpenMP/native backends in worker processes."""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    # Suppress all tqdm progress bars in worker processes
    os.environ['TQDM_DISABLE'] = '1'


def _compute_score_upper_bound(shared_bounds, own_index, own_dr_ub, own_cfp_lb,
                                score_lambda):
    """Compute global score upper bound from shared scenario bounds.

    For each scenario slot in shared_bounds:
      - None (not started): optimistic DR=1.0, CFP=0
      - {'done': False, 'dr_ub': x, 'cfp_lb': y}: running, use published bounds
      - {'done': True, 'dr': x, 'cfp': y}: completed, use actual values

    The own_index slot is overridden with own_dr_ub / own_cfp_lb.

    Returns the score upper bound (float).
    """
    n = len(shared_bounds)
    sum_dr = 0.0
    sum_cfp = 0.0

    for i in range(n):
        if i == own_index:
            sum_dr += own_dr_ub
            sum_cfp += own_cfp_lb
        else:
            entry = shared_bounds[i]
            if entry is None:
                sum_dr += 1.0
            elif entry['done']:
                sum_dr += entry['dr']
                sum_cfp += entry['cfp']
            else:
                sum_dr += entry.get('dr_ub', 1.0)
                sum_cfp += entry.get('cfp_lb', 0.0)

    return (sum_dr / n) - score_lambda * math.log(1 + sum_cfp / n)


def _train_all_loop_inverted(dataloader, all_ids, scenario_name, single_pass,
                              quiet=False, cancel_event=None):
    """Training loop-inversion: recordings outer, all configs inner."""
    # Gather per-config BB generation info
    config_infos = []
    for ids, config in all_ids:
        dp = ids._data_preprocessor
        bb_gens = dp._building_block_manager.building_block_generations
        config_infos.append({
            'dp': dp,
            'bb_gens': bb_gens,
            'trainable': [i for i in range(len(bb_gens)) if dp._train_on_needed(bb_gens[i])],
            'validatable': [i for i in range(len(bb_gens)) if dp._val_on_needed(bb_gens[i])],
            'fittable': [i for i in range(len(bb_gens)) if dp._fit_needed(bb_gens[i])],
        })

    n_configs = len(all_ids)
    num_gens = len(config_infos[0]['bb_gens'])
    print(f"[{scenario_name}] loop-inverted training ({n_configs} configs, "
          f"{'single' if single_pass else 'multi'}-pass)")

    def _recording_pass(recordings, phase_name, gen_indices_key, method_name,
                        restrict_gen=None):
        """Generic loop-inverted pass over recordings.

        restrict_gen: if set, only process BBs from this generation index.
                      If None, process all gens in gen_indices_key.
        """
        rec_list = list(recordings) if not isinstance(recordings, list) else recordings
        n_recs = len(rec_list)
        progress_interval = max(1, min(100, n_recs // 10))
        t_phase = time.time()

        for rec_idx, recording in enumerate(tqdm(
                rec_list,
                desc=f"[{scenario_name}] {phase_name}".rjust(40),
                unit=" recording",
                disable=quiet)):
            # Check cancellation between recordings
            if cancel_event is not None and cancel_event.is_set():
                return

            # Enable temp cache
            if hasattr(recording, '_cache_lines'):
                recording._cache_lines = True

            # Process: all syscalls x all configs
            for syscall in recording.syscalls():
                for ci in config_infos:
                    gens = [restrict_gen] if restrict_gen is not None \
                           else ci[gen_indices_key]
                    for gen_idx in gens:
                        if gen_idx in ci[gen_indices_key]:
                            for bb in ci['bb_gens'][gen_idx]:
                                getattr(bb, method_name)(syscall)

            # new_recording for all configs
            for ci in config_infos:
                ci['dp'].new_recording()

            # Free cache
            if hasattr(recording, 'clear_cache'):
                recording.clear_cache()
            if hasattr(recording, '_cache_lines'):
                recording._cache_lines = False

            # Periodic progress print
            if (rec_idx + 1) % progress_interval == 0 or rec_idx == n_recs - 1:
                elapsed = time.time() - t_phase
                rate = (rec_idx + 1) / elapsed if elapsed > 0 else 0
                eta = (n_recs - rec_idx - 1) / rate if rate > 0 else 0
                print(f"{_ts()} [{scenario_name}] {phase_name} "
                      f"{rec_idx+1}/{n_recs} ({rate:.0f} rec/s, ETA {eta:.0f}s)",
                      flush=True)

    if single_pass:
        # Single-pass: train ALL trainable gens -> fit all -> val ALL validatable gens
        _recording_pass(dataloader.training_data(),
                        "train (loop-inv)", 'trainable', 'train_on')
        for ci in config_infos:
            for gen_idx in ci['fittable']:
                for bb in ci['bb_gens'][gen_idx]:
                    bb.fit()
        _recording_pass(dataloader.validation_data(),
                        "val (loop-inv)", 'validatable', 'val_on')
    else:
        # Multi-pass: per generation train -> val -> fit
        for gen_idx in range(num_gens):
            needs_train = any(gen_idx in ci['trainable'] for ci in config_infos)
            needs_val = any(gen_idx in ci['validatable'] for ci in config_infos)
            needs_fit = any(gen_idx in ci['fittable'] for ci in config_infos)

            if needs_train:
                _recording_pass(dataloader.training_data(),
                                f"train gen {gen_idx+1}/{num_gens} (loop-inv)",
                                'trainable', 'train_on', restrict_gen=gen_idx)
            if needs_val:
                _recording_pass(dataloader.validation_data(),
                                f"val gen {gen_idx+1}/{num_gens} (loop-inv)",
                                'validatable', 'val_on', restrict_gen=gen_idx)
            if needs_fit:
                for ci in config_infos:
                    if gen_idx in ci['fittable']:
                        for bb in ci['bb_gens'][gen_idx]:
                            bb.fit()


def run_scenario_configs(scenario_path, config_dicts, build_fn,
                         direction=Direction.BOTH, create_alarms=False,
                         cache_recordings=True, max_cache_bytes=int(3.5 * 1024**3),
                         permute_seed=None, quiet=True,
                         cancel_event=None, shared_bounds=None,
                         bound_index=None, reject_score=None,
                         score_lambda=0.15):
    """
    Worker function: runs all configs for one scenario with loop-inversion.

    Phase 1: Train all configs (fast with train+val line cache).
    Phase 2: Iterate test recordings ONCE, evaluate all configs per recording.
             Each recording's data is cached temporarily so ZIP/disk I/O
             happens only once regardless of how many configs are evaluated.
    Phase 3: Collect results.

    Early abort (when cancel_event + reject_score are set):
      - Checks cancel_event before each recording
      - Every ~10 recordings: computes score upper bound, aborts if hopeless
      - Returns [] if aborted

    Args:
        scenario_path: path to the scenario directory
        config_dicts: list of config dictionaries
        build_fn: callable(config_dict) -> BuildingBlock (the final decider)
        direction: syscall direction filter
        create_alarms: whether to create alarm objects
        cache_recordings: enable raw-line caching
        max_cache_bytes: max scenario size for caching
        permute_seed: seed for thread-ID permutation (None=off)
        quiet: suppress all tqdm progress bars in this worker
        cancel_event: shared Event for cross-worker cancellation (None=disabled)
        shared_bounds: shared list of per-scenario bound dicts (None=disabled)
        bound_index: this scenario's index in shared_bounds (None=disabled)
        reject_score: score threshold below which to abort (None=disabled)
        score_lambda: penalty coefficient for CFP in score formula

    Returns:
        list of result dicts (performance + config), or [] if aborted
    """
    # Early exit if already cancelled
    if cancel_event is not None and cancel_event.is_set():
        return []

    scenario_name = os.path.basename(scenario_path)
    ds_name = os.path.basename(os.path.dirname(scenario_path))
    size_gb = SCENARIO_SIZES_GB.get(ds_name, {}).get(scenario_name, 0)
    print(f"{_ts()} [{scenario_name}] start ({size_gb:.1f} GB)")

    with _suppress_stdout():
        dataloader = dataloader_factory(scenario_path, direction=direction,
                                        cache_recordings=cache_recordings,
                                        max_cache_bytes=max_cache_bytes,
                                        permute_seed=permute_seed)

    abort_enabled = (cancel_event is not None and reject_score is not None
                     and shared_bounds is not None and bound_index is not None)

    # Phase 1: Build all IDS objects without training, then train loop-inverted
    all_ids = []
    for i, config in enumerate(config_dicts):
        print(f"{_ts()} [{scenario_name}] building config {i+1}/{len(config_dicts)}: {config}")
        decider = build_fn(config)
        ids = IDS(data_loader=dataloader,
                  resulting_building_block=decider,
                  create_alarms=create_alarms,
                  plot_switch=False,
                  quiet=quiet,
                  skip_preprocess=True)
        all_ids.append((ids, config))

    # Train all configs with loop-inversion (or single config with cancel support)
    t_train = time.time()
    if len(config_dicts) > 1 or cancel_event is not None:
        # Use loop-inverted training for cancel-check support
        first_dp = all_ids[0][0]._data_preprocessor
        use_single_pass = first_dp._can_single_pass_train()
        _train_all_loop_inverted(dataloader, all_ids, scenario_name,
                                  use_single_pass, quiet=quiet,
                                  cancel_event=cancel_event)
    else:
        with _suppress_stdout():
            all_ids[0][0]._data_preprocessor.prepare_and_fit()
    print(f"{_ts()} [{scenario_name}] train done ({time.time() - t_train:.1f}s)")

    # Check cancel after training
    if cancel_event is not None and cancel_event.is_set():
        if hasattr(dataloader, 'clear_cache'):
            dataloader.clear_cache()
        return []

    # Compile pipelines after training
    from algorithms.compiled_pipeline import compile_pipeline
    compiled_fns = []
    for ids, config in all_ids:
        compiled_fns.append(compile_pipeline(ids._final_bb))

    # Phase 2: Detection with loop inversion and optional early abort
    test_recordings = dataloader.test_data()

    # Pre-scan: count total exploit recordings for DR upper bound
    total_exploits = 0
    if abort_enabled:
        total_exploits = sum(1 for r in test_recordings
                             if r.metadata()["exploit"])

    aborted = False
    n_recordings = len(test_recordings)
    detect_progress_interval = max(1, min(100, n_recordings // 10))
    t_detect = time.time()

    for rec_idx, recording in enumerate(tqdm(
            test_recordings, desc=f"[{scenario_name}] detect",
            unit=" recording", disable=quiet)):
        # Check cancellation before each recording
        if cancel_event is not None and cancel_event.is_set():
            aborted = True
            break

        if hasattr(recording, '_cache_lines'):
            recording._cache_lines = True

        for (ids, config), pipeline_fn in zip(all_ids, compiled_fns):
            ids.performance.new_recording(recording)
            for syscall in recording.syscalls():
                is_anomaly = pipeline_fn(syscall)
                ids.performance.analyze_syscall(syscall, is_anomaly)
            ids._data_preprocessor.new_recording()
            if ids.performance.alarms is not None:
                ids.performance.alarms.end_alarm()

        if hasattr(recording, 'clear_cache'):
            recording.clear_cache()
        if hasattr(recording, '_cache_lines'):
            recording._cache_lines = False

        # Periodic progress print
        if (rec_idx + 1) % detect_progress_interval == 0:
            elapsed = time.time() - t_detect
            rate = (rec_idx + 1) / elapsed if elapsed > 0 else 0
            eta = (n_recordings - rec_idx - 1) / rate if rate > 0 else 0
            print(f"{_ts()} [{scenario_name}] detect "
                  f"{rec_idx+1}/{n_recordings} ({rate:.0f} rec/s, ETA {eta:.0f}s)",
                  flush=True)

        # Per-recording upper bound check (throttled)
        if abort_enabled and (rec_idx % _BOUND_CHECK_INTERVAL == 0
                              or rec_idx == n_recordings - 1):
            perf = all_ids[0][0].performance
            remaining_exploits = total_exploits - perf._exploit_count
            if total_exploits > 0:
                dr_ub = (perf._alarm_count + remaining_exploits) / total_exploits
            else:
                dr_ub = 0.0
            cfp_lb = (perf._cfp_count_normal + perf._cfp_count_exploits)

            # Publish bounds atomically
            shared_bounds[bound_index] = {
                'dr_ub': dr_ub, 'cfp_lb': cfp_lb, 'done': False
            }

            # Compute global upper bound
            score_ub = _compute_score_upper_bound(
                shared_bounds, bound_index, dr_ub, cfp_lb, score_lambda)

            if score_ub < reject_score:
                print(f"{_ts()} [{scenario_name}] early abort: score_ub={score_ub:.4f} < "
                      f"reject={reject_score:.4f} after "
                      f"{rec_idx + 1}/{n_recordings} recordings "
                      f"(DR_ub={dr_ub:.3f}, CFP_lb={cfp_lb})")
                cancel_event.set()
                aborted = True
                break

    if not aborted:
        print(f"{_ts()} [{scenario_name}] detect done "
              f"({time.time() - t_detect:.1f}s, {n_recordings} recordings)")

    if aborted:
        if hasattr(dataloader, 'clear_cache'):
            dataloader.clear_cache()
        return []

    # Publish final actual values
    if abort_enabled:
        perf = all_ids[0][0].performance
        actual_dr = (perf._alarm_count / total_exploits
                     if total_exploits > 0 else 0.0)
        actual_cfp = perf._cfp_count_normal + perf._cfp_count_exploits
        shared_bounds[bound_index] = {
            'dr': actual_dr, 'cfp': actual_cfp, 'done': True
        }

    # Phase 3: Collect results
    results = []
    for ids, config in all_ids:
        result = ids.performance.get_results()
        result['scenario'] = scenario_name
        result.update(config)
        results.append(result)

    # Free train+val caches
    if hasattr(dataloader, 'clear_cache'):
        dataloader.clear_cache()

    return results


def run_grid_search(base_path, dataset_version, scenarios, config_dicts,
                    build_fn, direction=Direction.BOTH, create_alarms=False,
                    cache_recordings=True, max_cache_bytes=int(3.5 * 1024**3),
                    max_workers=None, permute_seed=None, quiet=True,
                    reject_score=None, score_lambda=0.15):
    """
    Grid search with scenario-level parallelism.

    Each scenario runs in its own worker process with loop-inversion and
    line-cache. LPT scheduling (largest scenarios first) minimizes idle time.

    When reject_score is set (single-config only), enables early abort:
    workers share bounds via multiprocessing.Manager and cancel all workers
    if the score upper bound drops below reject_score.

    Args:
        base_path: dataset root (e.g. /data/LID-DS)
        dataset_version: e.g. "LID-DS-2019"
        scenarios: list of scenario names
        config_dicts: list of config dicts (each scenario gets all configs)
        build_fn: callable(config_dict) -> BuildingBlock
        direction: syscall direction filter
        create_alarms: whether to create alarm objects
        cache_recordings: enable raw-line caching
        max_cache_bytes: max scenario size for caching
        max_workers: max parallel workers (default: min(scenarios, cpu_count-1))
        permute_seed: seed for thread-ID permutation (None=off)
        quiet: suppress tqdm progress bars in workers
        reject_score: score threshold for early abort (None=disabled)
        score_lambda: penalty coefficient for CFP in score formula

    Returns:
        Without reject_score: list of all result dicts
        With reject_score: (list of result dicts, aborted: bool)
    """
    if reject_score is not None and len(config_dicts) > 1:
        raise ValueError(
            "Early abort (reject_score) only supports single-config runs "
            f"(got {len(config_dicts)} configs). Use reject_score=None for "
            "multi-config grid search.")

    scenario_paths = [
        os.path.join(base_path, dataset_version, s) for s in scenarios
    ]

    # Scheduling: interleaved when early-abort enabled, LPT otherwise
    sizes = SCENARIO_SIZES_GB.get(dataset_version, {})
    if reject_score is not None:
        # Interleaved: mix large and small so early workers include fast scenarios
        scenario_paths.sort(key=lambda p: sizes.get(os.path.basename(p), 0),
                            reverse=True)
        big = scenario_paths[:len(scenario_paths) // 2]
        small = scenario_paths[len(scenario_paths) // 2:]
        small.reverse()
        interleaved = []
        for b, s in zip(big, small):
            interleaved.extend([b, s])
        if len(big) > len(small):
            interleaved.append(big[-1])
        elif len(small) > len(big):
            interleaved.append(small[-1])
        scenario_paths = interleaved
    else:
        scenario_paths.sort(
            key=lambda p: sizes.get(os.path.basename(p), 0),
            reverse=True)

    if max_workers is None:
        max_workers = min(len(scenarios), max(1, os.cpu_count() - 1))

    n_total = len(scenarios) * len(config_dicts)
    print(f"{_ts()} Grid search: {len(scenarios)} scenarios x {len(config_dicts)} configs "
          f"= {n_total} runs, {max_workers} workers"
          + (f", reject_score={reject_score:.4f}" if reject_score is not None else ""))

    all_results = []
    n_scenarios = len(scenario_paths)

    # Build scenario index mapping (post-sort order for shared_bounds)
    scenario_indices = {os.path.basename(sp): i
                        for i, sp in enumerate(scenario_paths)}

    if max_workers <= 1:
        # Sequential mode
        cancel_event = _SimpleFlag() if reject_score is not None else None
        shared_bounds = ([None] * n_scenarios
                         if reject_score is not None else None)

        for sp in scenario_paths:
            if cancel_event is not None and cancel_event.is_set():
                break
            idx = scenario_indices[os.path.basename(sp)]
            results = run_scenario_configs(
                sp, config_dicts, build_fn,
                direction=direction, create_alarms=create_alarms,
                cache_recordings=cache_recordings,
                max_cache_bytes=max_cache_bytes,
                permute_seed=permute_seed, quiet=quiet,
                cancel_event=cancel_event,
                shared_bounds=shared_bounds,
                bound_index=idx,
                reject_score=reject_score,
                score_lambda=score_lambda)
            all_results.extend(results)

        if reject_score is not None:
            return all_results, (cancel_event is not None
                                 and cancel_event.is_set())
    else:
        # Parallel mode
        per_worker_cache = (max_cache_bytes // max_workers
                            if reject_score is not None else max_cache_bytes)

        if reject_score is not None:
            from multiprocessing import Manager
            with Manager() as mgr:
                cancel_event = mgr.Event()
                shared_bounds = mgr.list([None] * n_scenarios)

                with ProcessPoolExecutor(max_workers=max_workers,
                                         initializer=_worker_init) as pool:
                    futures = {}
                    for sp in scenario_paths:
                        idx = scenario_indices[os.path.basename(sp)]
                        f = pool.submit(
                            run_scenario_configs, sp, config_dicts, build_fn,
                            direction, create_alarms,
                            cache_recordings, per_worker_cache,
                            permute_seed, quiet,
                            cancel_event, shared_bounds, idx,
                            reject_score, score_lambda)
                        futures[f] = os.path.basename(sp)

                    done_count = 0
                    for future in as_completed(futures):
                        scenario_name = futures[future]
                        done_count += 1
                        try:
                            results = future.result()
                            if results:
                                all_results.extend(results)
                                r = results[0]
                                cfp = (r['consecutive_false_positives_normal']
                                       + r['consecutive_false_positives_exploits'])
                                dr = r['detection_rate']
                                print(f"{_ts()} === [{done_count}/{n_scenarios}] "
                                      f"{scenario_name} done | DR={dr:.4f} CFP={cfp} ===")
                            else:
                                print(f"{_ts()} [{scenario_name}] cancelled")
                        except Exception as e:
                            print(f"{_ts()} [{scenario_name}] FAILED: {e}")

                aborted = cancel_event.is_set()
                if aborted:
                    print(f"{_ts()} === ABORTED after {done_count}/{n_scenarios} scenarios ===")
            return all_results, aborted
        else:
            with ProcessPoolExecutor(max_workers=max_workers,
                                     initializer=_worker_init) as pool:
                futures = {
                    pool.submit(
                        run_scenario_configs, sp, config_dicts, build_fn,
                        direction, create_alarms,
                        cache_recordings, max_cache_bytes,
                        permute_seed, quiet
                    ): os.path.basename(sp)
                    for sp in scenario_paths
                }
                done_count = 0
                for future in as_completed(futures):
                    scenario_name = futures[future]
                    done_count += 1
                    try:
                        results = future.result()
                        all_results.extend(results)
                        r = results[0]
                        cfp = (r['consecutive_false_positives_normal']
                               + r['consecutive_false_positives_exploits'])
                        dr = r['detection_rate']
                        print(f"{_ts()} === [{done_count}/{n_scenarios}] "
                              f"{scenario_name} done | DR={dr:.4f} CFP={cfp} ===")
                    except Exception as e:
                        print(f"{_ts()} [{scenario_name}] FAILED: {e}")

    return all_results


def make_config_grid(**param_lists):
    """
    Helper to generate config dicts from parameter lists.

    Example:
        configs = make_config_grid(
            ngram_length=[5, 7, 9],
            thread_aware=[True, False],
            window_length=[100, 500, 1000]
        )
    Returns:
        list of dicts like [{'ngram_length': 5, 'thread_aware': True, 'window_length': 100}, ...]
    """
    keys = list(param_lists.keys())
    values = list(param_lists.values())
    return [dict(zip(keys, combo)) for combo in product(*values)]
