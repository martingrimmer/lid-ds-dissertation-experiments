"""
cProfile-instrumented run on CVE-2017-7529 (smallest scenario, 353 MB).
Shows function-level time breakdown for the detection phase.

Usage:
    cd /path/to/LID-DS
    source .venv/bin/activate
    PYTHONPATH=. python3 -m cProfile -s cumulative autoresearch/profile_cprofile.py 2>&1 | head -80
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
SCENARIO_PATH = os.path.join(DATASET_PATH, 'LID-DS-2019', 'CVE-2017-7529')


def main():
    dataloader = dataloader_factory(SCENARIO_PATH, direction=Direction.BOTH,
                                     cache_recordings=False)

    # Build best config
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

    decider = AndDecider([dec_a, dec_b])
    ids = IDS(data_loader=dataloader, resulting_building_block=decider, plot_switch=False)

    # Train
    ids._data_preprocessor.train_on()
    ids._data_preprocessor.val_on()
    ids._data_preprocessor.fit()
    ids.determine_threshold()

    # Detection only (this is what cProfile will measure primarily)
    t0 = time.perf_counter()
    for recording in dataloader.test_data():
        ids.performance.new_recording(recording)
        for syscall in recording.syscalls():
            is_anomaly = ids._final_bb.get_result(syscall)
            ids.performance.analyze_syscall(syscall, is_anomaly)
        ids._data_preprocessor.new_recording()
        if ids.performance.alarms is not None:
            ids.performance.alarms.end_alarm()
    elapsed = time.perf_counter() - t0
    print(f"Detection: {elapsed:.1f}s", file=sys.stderr)


if __name__ == '__main__':
    main()
