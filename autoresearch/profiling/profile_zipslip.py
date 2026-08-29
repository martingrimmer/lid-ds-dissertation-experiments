"""
Profile ZipSlip scenario evaluation to find performance bottlenecks.

Runs the best-known config (AND multi-feat n=2 SA w=40 + n=4 SA w=5)
on ZipSlip (largest LID-DS-2019 scenario, 45 GB) with detailed timing.

Usage:
    cd /path/to/LID-DS
    source .venv/bin/activate

    # Phase timing only (quick overview):
    PYTHONPATH=. python3 autoresearch/profile_zipslip.py

    # Full cProfile (detailed function-level):
    PYTHONPATH=. python3 -m cProfile -s cumulative autoresearch/profile_zipslip.py 2>&1 | head -80
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataloader.direction import Direction
from dataloader.dataloader_factory import dataloader_factory
from algorithms.ids import IDS

from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold
from algorithms.features.impl.and_decider import AndDecider
from algorithms.features.impl.return_value import ReturnValue

DATASET_PATH = '/data/LID-DS'
# Use CVE-2017-7529 for fast profiling (353 MB vs 45 GB ZipSlip)
# Proportions scale linearly — same bottleneck distribution
USE_COMPILED = '--compiled' in sys.argv or '-c' in sys.argv
_positional = [a for a in sys.argv[1:] if not a.startswith('-')]
SCENARIO = _positional[0] if _positional else 'CVE-2017-7529'
SCENARIO_PATH = os.path.join(DATASET_PATH, 'LID-DS-2019', SCENARIO)


def build_best_config():
    """Build the known best config: AND(multi-feat n=2 SA w=35, n=4 SA w=5)."""
    # Branch A: multi-feature (SyscallName + ReturnValue)
    ie_name = IntEmbedding()
    ie_ret = IntEmbedding(ReturnValue())
    ngram_a = Ngram([ie_name, ie_ret], True, 2)
    stide_a = Stide(ngram_a)
    sa_a = StreamAverage(stide_a, False, 35)
    dec_a = MaxScoreThreshold(sa_a)

    # Branch B: single-feature n=4
    ie_b = IntEmbedding()
    ngram_b = Ngram([ie_b], True, 4)
    stide_b = Stide(ngram_b)
    sa_b = StreamAverage(stide_b, False, 5)
    dec_b = MaxScoreThreshold(sa_b)

    return AndDecider([dec_a, dec_b])


def main():
    print(f"=== Profiling {SCENARIO} ===")
    print(f"Dataset: {SCENARIO_PATH}")

    # --- Phase 0: Dataloader creation ---
    t0 = time.perf_counter()
    dataloader = dataloader_factory(SCENARIO_PATH, direction=Direction.BOTH,
                                     cache_recordings=False)
    t_dl = time.perf_counter()
    print(f"\nDataloader creation: {t_dl - t0:.2f}s")

    n_train = len(dataloader.training_data())
    n_val = len(dataloader.validation_data())
    n_test = len(dataloader.test_data())
    print(f"Recordings: train={n_train}, val={n_val}, test={n_test}")

    # --- Phase 1: Training (happens inside IDS constructor) ---
    print(f"\n--- Phase 1: Training ---")
    decider = build_best_config()
    t_train_start = time.perf_counter()
    ids = IDS(data_loader=dataloader, resulting_building_block=decider, plot_switch=False)
    t_train_end = time.perf_counter()
    print(f"Training (constructor): {t_train_end - t_train_start:.2f}s")

    # --- Phase 2: Threshold from validation ---
    t_thresh_start = time.perf_counter()
    ids.determine_threshold()
    t_thresh_end = time.perf_counter()
    print(f"Threshold determination: {t_thresh_end - t_thresh_start:.2f}s")

    # --- Phase 2.5: Compile pipeline if requested ---
    pipeline_fn = None
    if USE_COMPILED:
        from algorithms.compiled_pipeline import compile_pipeline
        t_comp_start = time.perf_counter()
        pipeline_fn = compile_pipeline(ids._final_bb)
        t_comp_end = time.perf_counter()
        print(f"\nCompiled pipeline in {(t_comp_end - t_comp_start)*1000:.1f}ms")
        print(f"Generated source ({len(pipeline_fn._source)} chars):")
        for line in pipeline_fn._source.split('\n')[:20]:
            print(f"  {line}")
        if len(pipeline_fn._source.split('\n')) > 20:
            print(f"  ... ({len(pipeline_fn._source.split(chr(10)))} lines total)")
    else:
        print(f"\nUsing original get_result() (pass --compiled or -c for compiled pipeline)")

    # --- Phase 3: Detection (the expensive part) ---
    mode = "COMPILED" if USE_COMPILED else "ORIGINAL"
    print(f"\n--- Phase 3: Detection ({n_test} recordings) [{mode}] ---")
    test_recordings = dataloader.test_data()

    total_syscalls = 0
    total_io_time = 0.0
    total_bb_time = 0.0
    total_perf_time = 0.0
    total_other_time = 0.0

    t_detect_start = time.perf_counter()

    for rec_idx, recording in enumerate(test_recordings):
        t_rec_start = time.perf_counter()
        ids.performance.new_recording(recording)

        rec_syscalls = 0
        rec_io_time = 0.0
        rec_bb_time = 0.0
        rec_perf_time = 0.0

        # Time the syscall generator (I/O + parsing)
        t_io = time.perf_counter()
        syscall_iter = recording.syscalls()

        for syscall in syscall_iter:
            t_after_io = time.perf_counter()
            rec_io_time += t_after_io - t_io

            # BB-DAG evaluation
            if pipeline_fn is not None:
                is_anomaly = pipeline_fn(syscall)
            else:
                is_anomaly = ids._final_bb.get_result(syscall)
            t_after_bb = time.perf_counter()
            rec_bb_time += t_after_bb - t_after_io

            # Performance tracking
            ids.performance.analyze_syscall(syscall, is_anomaly)
            t_after_perf = time.perf_counter()
            rec_perf_time += t_after_perf - t_after_bb

            rec_syscalls += 1
            t_io = t_after_perf  # next iteration: time until next yield = I/O

        ids._data_preprocessor.new_recording()
        if ids.performance.alarms is not None:
            ids.performance.alarms.end_alarm()

        t_rec_end = time.perf_counter()
        rec_other = (t_rec_end - t_rec_start) - rec_io_time - rec_bb_time - rec_perf_time

        total_syscalls += rec_syscalls
        total_io_time += rec_io_time
        total_bb_time += rec_bb_time
        total_perf_time += rec_perf_time
        total_other_time += rec_other

        # Progress every 50 recordings
        if (rec_idx + 1) % 50 == 0 or rec_idx == 0:
            elapsed = time.perf_counter() - t_detect_start
            rate = total_syscalls / elapsed if elapsed > 0 else 0
            print(f"  [{rec_idx+1:4d}/{n_test}] {rec_syscalls:7d} syscalls, "
                  f"io={rec_io_time:.2f}s bb={rec_bb_time:.2f}s perf={rec_perf_time:.2f}s "
                  f"({rate:.0f} sc/s cumulative)")

    t_detect_end = time.perf_counter()
    detect_total = t_detect_end - t_detect_start

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"PROFILING SUMMARY for {SCENARIO}")
    print(f"{'='*60}")
    print(f"Total syscalls:     {total_syscalls:,}")
    print(f"Total detect time:  {detect_total:.1f}s")
    print(f"  I/O + parsing:    {total_io_time:.1f}s ({100*total_io_time/detect_total:.1f}%)")
    print(f"  BB-DAG eval:      {total_bb_time:.1f}s ({100*total_bb_time/detect_total:.1f}%)")
    print(f"  Perf tracking:    {total_perf_time:.1f}s ({100*total_perf_time/detect_total:.1f}%)")
    print(f"  Other (overhead): {total_other_time:.1f}s ({100*total_other_time/detect_total:.1f}%)")
    print(f"  Throughput:       {total_syscalls/detect_total:,.0f} syscalls/s")
    print(f"\nTraining total:     {t_train_end - t_train_start:.1f}s")
    print(f"Threshold:          {t_thresh_end - t_thresh_start:.1f}s")
    print(f"Detection:          {detect_total:.1f}s")
    print(f"GRAND TOTAL:        {time.perf_counter() - t0:.1f}s")

    results = ids.performance.get_results()
    print(f"\nResults: DR={results['detection_rate']:.4f}, "
          f"CFP_n={results['consecutive_false_positives_normal']}, "
          f"CFP_e={results['consecutive_false_positives_exploits']}, "
          f"F1={results['f1_cfa']:.4f}")


if __name__ == '__main__':
    main()
