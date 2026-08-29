"""P1-sweep config 6/6: branch A with FD-Content (name+fd-content).

AND( Ngram([name, fd_content], TI+, n=2) -> Stide -> SA w=40 -> Max,
     Ngram([name], TI+, n=4) -> Stide -> SA w=5 -> Max )

Purpose: feature ablation cell "name+fd-content". Prior evidence (E13, 2026-03-16
06:07): FD-Content did not detect ZipSlip; here it is measured as a branch-A feature
dimension instead of an OR extension.

NOTE: SafeFileDescriptor guards the known None+None TypeError bug in
FileDescriptor._calculate (splice/sendfile with empty in_fd AND out_fd),
documented in autoresearch/experiment_log.md ("SafeFileDescriptor-Wrapper").
"""
from algorithms.features.impl.int_embedding import IntEmbedding
from algorithms.features.impl.ngram import Ngram
from algorithms.decision_engines.stide import Stide
from algorithms.features.impl.stream_average import StreamAverage
from algorithms.features.impl.max_score_threshold import MaxScoreThreshold
from algorithms.features.impl.and_decider import AndDecider
from algorithms.features.impl.filedescriptor import FileDescriptor, FDMode


class SafeFileDescriptor(FileDescriptor):
    """FileDescriptor that returns None instead of crashing on None+None concat."""

    def _calculate(self, syscall):
        try:
            return super()._calculate(syscall)
        except TypeError:
            return None


CONFIG = {
    'thread_aware': True,
    'window_length_a': 40,
    'window_length_b': 5,
}


def build_fn(config):
    ta = config['thread_aware']

    # Branch A: multi-feature (name + fd content) n=2, SA w=40
    feats = [
        IntEmbedding(),
        IntEmbedding(SafeFileDescriptor(FDMode.Content)),
    ]
    ngram_a = Ngram(feats, ta, 2)
    sa_a = StreamAverage(Stide(ngram_a), False, config['window_length_a'])
    dec_a = MaxScoreThreshold(sa_a)

    # Branch B: CFP filter (name-only n=4, SA w=5)
    ngram_b = Ngram([IntEmbedding()], ta, 4)
    sa_b = StreamAverage(Stide(ngram_b), False, config['window_length_b'])
    dec_b = MaxScoreThreshold(sa_b)

    return AndDecider([dec_a, dec_b])
