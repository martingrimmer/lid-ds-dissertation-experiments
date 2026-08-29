"""P1-sweep config 2/6: CANONICAL BEST — multi-feature (name+ret) AND filter.

AND( Ngram([name, ret], TI+, n=2) -> Stide -> SA w=40 -> Max,
     Ngram([name], TI+, n=4) -> Stide -> SA w=5 -> Max )

Purpose: VALIDATION ANCHOR of the P1 sweep. Must reproduce the canonical result
(mean_DR 0.876696, mean_CFP 0.0) — confirmed by >= 6 independent success rows in
results.tsv (2026-03-11 .. 2026-03-17). If this deviates, the protocol/environment
is broken: STOP and investigate before trusting any other P1 row.
Identical to the committed autoresearch/experiment_config.py.
"""
from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold
from algorithms.features.impl.and_decider import AndDecider
from algorithms.features.impl.return_value import ReturnValue

CONFIG = {
    'thread_aware': True,
    'window_length_a': 40,
    'window_length_b': 5,
}


def build_fn(config):
    ta = config['thread_aware']

    # Branch A: multi-feature (name + return value) n=2, SA w=40
    ie_name = IntEmbedding()
    ie_ret = IntEmbedding(ReturnValue())
    ngram_a = Ngram([ie_name, ie_ret], ta, 2)
    sa_a = StreamAverage(Stide(ngram_a), False, config['window_length_a'])
    dec_a = MaxScoreThreshold(sa_a)

    # Branch B: CFP filter (name-only n=4, SA w=5)
    ngram_b = Ngram([IntEmbedding()], ta, 4)
    sa_b = StreamAverage(Stide(ngram_b), False, config['window_length_b'])
    dec_b = MaxScoreThreshold(sa_b)

    return AndDecider([dec_a, dec_b])
