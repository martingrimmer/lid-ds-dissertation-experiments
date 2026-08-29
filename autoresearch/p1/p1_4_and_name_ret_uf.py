"""P1-sweep config 4/6: branch A extended with UnknownFlags (name+ret+unknownflags).

AND( Ngram([name, ret, unknownflags], TI+, n=2) -> Stide -> SA w=40 -> Max,
     Ngram([name], TI+, n=4) -> Stide -> SA w=5 -> Max )

Purpose: feature ablation cell "name+ret+uf". Prior evidence (2026-03-17 18:59,
results.tsv) says identical to name+ret (score 0.876696).
"""
from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold
from algorithms.features.impl.and_decider import AndDecider
from algorithms.features.impl.return_value import ReturnValue
from algorithms.features.impl.unknown_flags import UnknownFlags

CONFIG = {
    'thread_aware': True,
    'window_length_a': 40,
    'window_length_b': 5,
}


def build_fn(config):
    ta = config['thread_aware']

    # Branch A: multi-feature (name + return value + unknown flags) n=2, SA w=40
    feats = [
        IntEmbedding(),
        IntEmbedding(ReturnValue()),
        IntEmbedding(UnknownFlags()),
    ]
    ngram_a = Ngram(feats, ta, 2)
    sa_a = StreamAverage(Stide(ngram_a), False, config['window_length_a'])
    dec_a = MaxScoreThreshold(sa_a)

    # Branch B: CFP filter (name-only n=4, SA w=5)
    ngram_b = Ngram([IntEmbedding()], ta, 4)
    sa_b = StreamAverage(Stide(ngram_b), False, config['window_length_b'])
    dec_b = MaxScoreThreshold(sa_b)

    return AndDecider([dec_a, dec_b])
