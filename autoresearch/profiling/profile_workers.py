"""
Benchmark worker count impact on a small scenario (CVE-2017-7529, 353 MB).

Tests max_workers=1,2,4,8 to measure parallelization overhead vs gain.

Usage:
    cd /path/to/LID-DS
    source .venv/bin/activate
    PYTHONPATH=. python3 autoresearch/profile_workers.py
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataloader.direction import Direction
from algorithms.experiment_runner import run_grid_search

from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold
from algorithms.features.impl.and_decider import AndDecider
from algorithms.features.impl.return_value import ReturnValue

DATASET_PATH = '/data/LID-DS'
SCENARIO = 'CVE-2017-7529'


def build_fn(config):
    """Build the best config."""
    ie_name = IntEmbedding()
    ie_ret = IntEmbedding(ReturnValue())
    ngram_a = Ngram([ie_name, ie_ret], True, 2)
    stide_a = Stide(ngram_a)
    sa_a = StreamAverage(stide_a, False, 35)
    dec_a = MaxScoreThreshold(sa_a)

    ie_b = IntEmbedding()
    ngram_b = Ngram([ie_b], True, 4)
    stide_b = Stide(ngram_b)
    sa_b = StreamAverage(stide_b, False, 5)
    dec_b = MaxScoreThreshold(sa_b)

    return AndDecider([dec_a, dec_b])


CONFIG = {
    'ngram_length_a': 2,
    'ngram_length_b': 4,
    'thread_aware': True,
    'window_length_a': 35,
    'window_length_b': 5,
}


def main():
    print(f"=== Worker Count Benchmark: {SCENARIO} (353 MB) ===\n")

    # Single scenario — worker count won't parallelize within 1 scenario,
    # but shows overhead. Also test with 2 scenarios.
    scenarios_single = [SCENARIO]
    scenarios_dual = [SCENARIO, 'CVE-2014-0160']

    for label, scenarios in [("1 scenario", scenarios_single),
                              ("2 scenarios", scenarios_dual)]:
        print(f"\n--- {label}: {scenarios} ---")
        for workers in [1, 2, 4]:
            t0 = time.perf_counter()
            results = run_grid_search(
                DATASET_PATH, 'LID-DS-2019', scenarios,
                [CONFIG], build_fn, Direction.BOTH,
                cache_recordings=True,
                max_workers=workers,
            )
            elapsed = time.perf_counter() - t0
            drs = [r['detection_rate'] for r in results]
            print(f"  workers={workers}: {elapsed:6.1f}s  DR={drs}")


if __name__ == '__main__':
    main()
