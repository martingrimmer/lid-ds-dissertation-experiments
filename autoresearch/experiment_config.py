"""Agent-modifiable experiment configuration.

This is the ONLY file the agent edits. Contains build_fn + CONFIG.
The runner imports build_fn and CONFIG from here.
"""
from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold
from algorithms.features.impl.and_decider import AndDecider
from algorithms.features.impl.return_value import ReturnValue


# Configuration parameters
CONFIG = {
    'thread_aware': True,
    'window_length_mf': 40,
    'window_length_b': 5,
}


def build_fn(config):
    """Build the IDS pipeline. Returns a decider BuildingBlock.

    AND(multi-feat n=2 SA w=40, single-feat n=4 SA w=5)

    Best known config: score=0.8767, DR=0.8767, CFP=0.
    Multi-feat (SyscallName+ReturnValue) n=2 for detection,
    single-feat n=4 for CFP filtering.
    """
    ta = config['thread_aware']

    # Branch A: multi-feat (name+ret) n=2 SA w=40
    ie_name = IntEmbedding()
    ie_ret = IntEmbedding(ReturnValue())
    ngram_mf = Ngram([ie_name, ie_ret], ta, 2)
    stide_mf = Stide(ngram_mf)
    sa_mf = StreamAverage(stide_mf, False, config['window_length_mf'])
    dec_mf = MaxScoreThreshold(sa_mf)

    # Branch B: CFP filter (single-feat n=4 SA w=5)
    ie_b = IntEmbedding()
    ngram_b = Ngram([ie_b], ta, 4)
    stide_b = Stide(ngram_b)
    sa_b = StreamAverage(stide_b, False, config['window_length_b'])
    dec_b = MaxScoreThreshold(sa_b)

    return AndDecider([dec_mf, dec_b])
