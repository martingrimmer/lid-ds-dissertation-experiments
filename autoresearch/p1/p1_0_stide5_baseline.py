"""P1-sweep config 0/6: STIDE name-only baseline (diss Ch7 conf. 8 replica), 10 scenarios.

Single branch: Ngram([name], TI+, n=5) -> Stide -> StreamAverage(w=100) -> MaxScoreThreshold

Purpose: canonical name-only baseline on the full 10-scenario protocol with per-scenario
logging (answers the l=100 ZipSlip question; anchors autoresearch vs diss Table 7.6).
Expected (diss conf. 8): mean_DR ~ 0.986, mean_FA ~ 259 (tolerance: protocol details).
"""
from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold

CONFIG = {
    'thread_aware': True,
    'ngram_length': 5,
    'window_length': 100,
}


def build_fn(config):
    ta = config['thread_aware']
    ngram = Ngram([IntEmbedding()], ta, config['ngram_length'])
    stide = Stide(ngram)
    sa = StreamAverage(stide, False, config['window_length'])
    return MaxScoreThreshold(sa)
