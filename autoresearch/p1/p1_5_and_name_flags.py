"""P1-sweep config 5/6: branch A with Flags instead of ReturnValue (name+flags).

AND( Ngram([name, flags], TI+, n=2) -> Stide -> SA w=40 -> Max,
     Ngram([name], TI+, n=4) -> Stide -> SA w=5 -> Max )

Purpose: feature ablation cell "name+flags". Prior evidence (experiment E7 /
2026-03-15 12:53, rejected row): flags variant produced sustained CFPs on
CVE-2014-0160 (CFP_lb 16) — this controlled run quantifies it (expected: mean_CFP > 0).
"""
from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold
from algorithms.features.impl.and_decider import AndDecider
from algorithms.features.impl.flags import Flags

CONFIG = {
    'thread_aware': True,
    'window_length_a': 40,
    'window_length_b': 5,
}


def build_fn(config):
    ta = config['thread_aware']

    # Branch A: multi-feature (name + flags) n=2, SA w=40
    feats = [
        IntEmbedding(),
        IntEmbedding(Flags()),
    ]
    ngram_a = Ngram(feats, ta, 2)
    sa_a = StreamAverage(Stide(ngram_a), False, config['window_length_a'])
    dec_a = MaxScoreThreshold(sa_a)

    # Branch B: CFP filter (name-only n=4, SA w=5)
    ngram_b = Ngram([IntEmbedding()], ta, 4)
    sa_b = StreamAverage(Stide(ngram_b), False, config['window_length_b'])
    dec_b = MaxScoreThreshold(sa_b)

    return AndDecider([dec_a, dec_b])
