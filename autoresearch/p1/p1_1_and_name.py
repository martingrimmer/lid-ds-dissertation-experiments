"""P1-sweep config 1/6: AND architecture with NAME-ONLY branch A (ablation reference).

AND( Ngram([name], TI+, n=2) -> Stide -> SA w=40 -> Max,
     Ngram([name], TI+, n=4) -> Stide -> SA w=5  -> Max )

Purpose: isolates the return-value effect — identical AND architecture to p1_2,
only branch A feature set differs (name vs name+ret).
"""
from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold
from algorithms.features.impl.and_decider import AndDecider

CONFIG = {
    'thread_aware': True,
    'window_length_a': 40,
    'window_length_b': 5,
}


def build_fn(config):
    ta = config['thread_aware']

    # Branch A: name-only n=2, SA w=40
    ngram_a = Ngram([IntEmbedding()], ta, 2)
    sa_a = StreamAverage(Stide(ngram_a), False, config['window_length_a'])
    dec_a = MaxScoreThreshold(sa_a)

    # Branch B: CFP filter (name-only n=4, SA w=5) — identical to p1_2
    ngram_b = Ngram([IntEmbedding()], ta, 4)
    sa_b = StreamAverage(Stide(ngram_b), False, config['window_length_b'])
    dec_b = MaxScoreThreshold(sa_b)

    return AndDecider([dec_a, dec_b])
