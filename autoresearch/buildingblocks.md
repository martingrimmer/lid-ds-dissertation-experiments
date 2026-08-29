# BuildingBlock Reference

All components inherit from `BuildingBlock` (`algorithms/building_block.py`).
Three-phase lifecycle: `train_on()` -> `fit()` -> `_calculate()` (inference via `get_result()`).
Optional: `val_on()`, `new_recording()` (reset per-recording state).
A block with `is_decider()=True` is a final decision block (passed to `IDS`).

## Decision Engines (`algorithms/decision_engines/`)

- **Stide** (`stide.py`) — Exact n-gram matching. Stores all training n-grams in a set. Returns binary score: `1` (unseen n-gram) or `0` (known). Online-trainable (no `fit()` needed). Simplest engine, baseline for comparison.
- **AE** (`ae.py`) — PyTorch Autoencoder (4 hidden layers, 0.7x factor, SELU, dropout 0.5). `mode`: `AEMode.LOSS` (default, MSE reconstruction loss), `AEMode.HIDDEN` (latent vector as tuple), `AEMode.LOSS_AND_HIDDEN` (both). Params: `batch_size=256`, `max_training_time=600`s, `early_stopping_epochs=50`. LRU cache (1000). GPU-aware.
- **LSTM** (`lstm.py`) — Predicts next syscall via LSTM. Score = `1 - softmax_prob[actual]`. Params: `distinct_syscalls`, `input_dim`, `epochs=300`, `hidden_layers=1`, `hidden_dim=64`. Stateful: carries hidden state across syscalls, reset per recording. Can load/save models (`model_path`, `force_train`).
- **MLP** (`mlp.py`) — Feedforward net (ReLU hidden, Softmax output, dropout 0.5). Score = `1 - softmax[label_index]`. Requires separate `output_label` BuildingBlock. Params: `hidden_size`, `hidden_layers`, `batch_size`, `learning_rate=0.003`. Early stopping (1000 epochs no improvement). LRU cache (1000).
- **Som** (`som.py`) — Self-Organizing Map (MiniSOM). Score = Euclidean distance to best-matching codebook neuron. Grid size auto-estimated as `sqrt(#distinct_vectors)+1`. Params: `epochs=50`, `sigma=1.0`, `learning_rate=0.5`. Trains on distinct vectors only.
- **TorusSom** (`torus_som.py`) — SOM with toroidal topology (wraparound distances). Fixed neuron count. Params: `size`, `tscale`, `tfac` (epochs = `tscale * tfac`, learning rate = `100 / #vectors`). LRU cache (1000).
- **AE_TF** (`aetf.py`) — Keras/TensorFlow Autoencoder. Same architecture as AE (5 encoding + 5 decoding layers, 0.7x, SELU, max-norm). Score = MSE loss. Params: `batch_size=256`, `epochs=1000`. No early stopping. LRU cache (1000). Simpler alternative to PyTorch AE.
- **SystemCallGraph** (`scg.py`) — Directed graph of syscall transitions. `scoring_mode`: `'probability'` (default, `1-p`), `'frequency'` (normalized edge frequency `1-f/max_f`), `'confidence'` (frequency-weighted probability via `1 - (1-exp(-f/tau)) * p`), `'2-tuple'` `(prob, freq)`, `'3-tuple'` `(prob, freq, conf)`. Optional `confidence_tau` (default 10.0). Tuple modes pair with `Select(index=i)` for element extraction.
- **OCSVM** (`ocsvm.py`) — One-Class SVM (scikit-learn). Score = negated `decision_function()` (higher = more anomalous). Trains on distinct vectors. Params: `kernel='rbf'` (`'rbf'`, `'linear'`, `'poly'`, `'sigmoid'`), `nu=0.5` (upper bound on training error fraction, range (0,1]), `gamma='scale'` (kernel coefficient for rbf/poly/sigmoid). Dict-cached inference.
- **ExampleDecisionEngine** (`example_decision_engine.py`) — Template/placeholder returning random values. Not functional.

## Syscall Extractors (`algorithms/features/impl/`)

- **SyscallName** (`syscall_name.py`) — Returns `syscall.name()` as string. No params, no training.
- **ProcessID** (`processID.py`) — Returns `syscall.process_id()` as int. No params, no training.
- **ThreadID** (`threadID.py`) — Returns `syscall.thread_id()` as int. No params, no training.
- **ProcessName** (`process_name.py`) — Returns `syscall.process_name()` as string. No params, no training.
- **ReturnValue** (`return_value.py`) — Returns normalized return value (float 0-1). `min_max_scaling=True` (default): scales by max training value per syscall name. Returns -1 for non-integer values or unseen syscalls. Requires training.
- **Timestamp** (`timestamp.py`) — Returns `syscall.timestamp_unix_in_ns()` as int. No params, no training.
- **TimeDelta** (`time_delta.py`) — Returns normalized time delta to previous syscall (float, `delta / max_delta`). `thread_aware: bool` — separate tracking per thread or global. Returns 0 for first syscall. Online-trainable, requires training for max_delta.
- **Flags** (`flags.py`) — Returns raw flags parameter as string (e.g. `"65(O_NONBLOCK|O_RDONLY)"`), `"0"` if absent. No params, no training.
- **UnknownFlags** (`unknown_flags.py`) — Binary: `1` if flags unseen in training for this syscall name, `0` if known or no flags. Requires training (builds per-syscall-name flag set).
- **FileDescriptor** (`filedescriptor.py`) — `mode: FDMode.ID` (int FD) or `FDMode.Content` (filepath/IP string). Returns tuple of FD values (handles `fd`, `in_fd`, `out_fd`). None if no FD present. No training.
- **Mode** (`mode.py`) — Returns raw mode parameter as string, `"0"` if absent. No params, no training.
- **DataBuffer** (`data_buffer.py`) — Returns data buffer content. `decode=True` (default): base64-decodes for LID-DS-2021, raw for 2019. None if no data param. No training.
- **PositionInFile** (`position_in_file.py`) — Returns `syscall.line_id` as int (position in recording file). No params, no training.

## Encoding / Embedding

- **IntEmbedding** (`int_embedding.py`) — Maps input values to unique integers (starting at 1). `building_block: BuildingBlock = None` (default: SyscallName). Returns 0 for unknown values. Requires training (builds vocabulary).
- **OneHotEncoding** (`one_hot_encoding.py`) — Input value to one-hot tuple (length = vocab_size + 1). `input: BuildingBlock`. Extra dimension for unseen values. Requires training + fit (pre-computes vectors).
- **W2VEmbedding** (`w2v_embedding.py`) — Word2Vec embedding trained on syscall sequences. Returns float tuple (length = `vector_size`). Params: `word: BuildingBlock`, `vector_size`, `window_size`, `epochs`, `distinct=True`, `thread_aware=True`, `unknown_input_value=0.0`. Internally builds Ngram sentences. Requires training + fit.
- **PositionalEncoding** (`positional_encoding.py`) — Sinusoidal positional encoding (Vaswani et al.). `number: BuildingBlock`, `n: int` (output dimensions). Returns float tuple with alternating sin/cos. No training.

## N-Gram / Sequence Features

- **Ngram** (`ngram.py`) — Sliding window over feature stream. `feature_list: list`, `thread_aware: bool`, `ngram_length: int`. Returns flattened tuple (length = ngram_length x feature_dim). Supports multiple input features (multi-feature ngram). Per-thread deques, reset on `new_recording()`. None until buffer full. No training.
- **NgramMinusOne** (`ngram_minus_one.py`) — Strips last `element_size` elements from Ngram result (context without prediction target). `ngram: Ngram`, `element_size: int`. Used with LSTM/MLP for next-syscall prediction. No training.
- **Dgram** (`dgram.py`) — Variable-length sequences delimited by value repetition. `feature_list: list`, `thread_aware: bool`, `min_length=2`. Returns flattened tuple when a repeated multi-feature combination appears and buffer >= min_length, None otherwise. No training.
- **FrequencyVector** (`frequency_vector.py`) — Sliding-window frequency counter (Bag of System Calls). `feature: BuildingBlock`, `window_length: int`, `thread_aware=True`. Returns int tuple (length = vocab_size) with per-value counts. O(1) window updates (increment new, decrement old). Auto-wraps input in IntEmbedding. Requires training (vocab_size from max int seen).

## Window Aggregation (Sliding Window)

- **StreamSum** (`stream_sum.py`) — Rolling sum over sliding window. `feature: BuildingBlock`, `thread_aware: bool`, `window_length: int`, `wait_until_full=True`. Incremental updates (add new, subtract dropped). Per-thread buffers. `wait_until_full=False` enables partial-window output. No training.
- **StreamAverage** (`stream_average.py`) — Rolling average over sliding window. `feature: BuildingBlock`, `thread_aware: bool`, `window_length: int`. Wraps StreamSum internally, returns sum / window_length. None until window full. No training.
- **StreamMaximum** (`stream_maximum.py`) — Maximum in sliding window. `feature: BuildingBlock`, `thread_aware: bool`, `window_length: int`. Per-thread buffer, rescans on old-max dropout. Returns immediately (no wait-until-full). No training.
- **StreamMinimum** (`stream_minimum.py`) — Minimum in sliding window. `feature: BuildingBlock`, `thread_aware: bool`, `window_length: int`. Symmetric to StreamMaximum. No training.
- **StreamProduct** (`stream_product.py`) — Product over sliding window. `feature: BuildingBlock`, `thread_aware: bool`, `window_length: int`. Per-thread buffer, only returns once window full. No training.
- **StreamVariance** (`stream_variance.py`) — Variance across n-gram elements (not a sliding window). `ngram: Ngram`. Returns `np.var(ngram_tuple)`. No thread-awareness, no training.

## Arithmetic / Logic

- **Sum** (`sum.py`) — Element-wise sum of multiple BBs. `bbs_to_concider: list`. Handles scalars and tuples (same shape required). Returns None if any input is None. Shape validated during `val_on()`. No training.
- **Difference** (`difference.py`) — Element-wise subtraction: first BB minus rest. `bbs_to_concider: list`. Scalars and tuples. Shape validated during `val_on()`. No training.
- **Maximum** (`maximum.py`) — Max across multiple BB outputs (scalar). `bbs_to_concider: list`. Returns None if any input is None. No training.
- **Minimum** (`minimum.py`) — Min across multiple BB outputs (scalar). `bbs_to_concider: list`. Returns None if any input is None. No training.
- **OneMinusX** (`one_minus_x.py`) — Returns `1.0 - x`. `x: BuildingBlock`. Commonly used to invert anomaly scores. No training.

## Data Transformation

- **Concat** (`concat.py`) — Concatenates multiple BB results into a single tuple. `bbs_to_concat: list`. Flattens iterables, appends scalars/strings directly. None if any input is None. No training.
- **ConcatStrings** (`concat_strings.py`) — Joins Concat output as single string. `bb: BuildingBlock` (must be Concat). No training.
- **Select** (`select.py`) — Slices BB result (`start:end:step`) or extracts single element (`index=i` returns scalar).
- **RepetitionRemover** (`repetition_remover.py`) — Filters consecutive duplicates. `input: BuildingBlock`, `thread_aware: bool`. Returns value only if different from last seen (per thread or global). Resets on `new_recording()`. No training.
- **MinMaxScaling** (`min_max_scaling.py`) — Min-max normalization to [0,1]. `bb_to_scale: BuildingBlock`. Formula: `(val - min) / (max - min)`, identity if max == min. Requires training + validation (tracks min/max across both phases).
- **Entropy** (`entropy.py`) — Shannon entropy (base-2) of input distribution. `feature: BuildingBlock`. Supports int, str, tuple inputs. Returns 0 for length <= 1. No training.
- **CollectSyscall** (`collect_syscall.py`) — Pairs OPEN/CLOSE syscall directions. `feature_list: list`. Buffers opening-side features per thread+syscall-name, returns combined tuple on close. Requires `Direction.BOTH`. Resets on `new_recording()`. No training.

## Time-based

- **SyscallsInTimeWindow** (`syscalls_in_time_window.py`) — Normalized syscall count in time window. `window_length_in_s: int`. Returns float [0,1] (count / max training count). Per-thread sliding window. None until window full. Online-trainable, requires training for max count.
- **StartEndTimes** (`syscall_start_end_times.py`) — Pairs OPEN/CLOSE syscall timestamps. `mode: StartEndTimesMode.DURATION` (default, end-start in ns) or `ABSOLUTE_VALUES` (tuple of start, end). Buffers opening timestamp per thread+syscall-name. None on opening side. No training.

## Filesystem

- **PathLength** (`path_length.py`) — Normalized file path length [0,1]. Extracts path from `fd`/`in_fd`/`out_fd` params (`<f>` tags). Formula: `(len - min) / (max - min)`. Returns 0 if no FD found. Requires training (tracks min/max length).
- **PathEvilness** (`path_evilness.py`) — File tree anomaly score. `scenario_path`, `path='Models'`, `force_retrain=False`. Builds treelib hierarchy from training paths, pickles for reuse. Returns 0 for known paths, `1 / (tree_depth + 1)` for unknown. Online-trainable. Requires training + fit.

## Clustering / Anomaly Detection

- **DBScan** (`dbscan.py`) — 1D DBSCAN clustering (scikit-learn). `bb_to_cluster: BuildingBlock`, `eps=0.01` (min_samples=10 hardcoded). Returns cluster ID (int) or -1 for noise. Cached. Requires training (collects distinct values) + fit (runs DBSCAN).
- **KCenter** (`k_center.py`) — Greedy k-center anomaly detector. `feature: BuildingBlock`, `k: int`. **Decider**: True if distance to nearest center > max validation radius. Builds distance matrix from validation data, selects k centers greedily. Cached. Requires val + fit.
- **NearestNeighbour** (`nearest_neighbour.py`) — Nearest-neighbour anomaly detector. `feature: BuildingBlock`. **Decider**: True if distance to nearest validation neighbor > that neighbor's own NN distance (double-neighbor heuristic). Cached. Requires val + fit.
- **AABB** (`aabb.py`) — Axis-aligned bounding box. `feature: BuildingBlock`. **Decider**: True if any dimension outside min/max range from validation. N-dimensional. Cached. Requires val.

## Thread-aware

- **ThreadChangeFlag** (`thread_change_flag.py`) — Binary flag for thread context switches. `ngram: Ngram`. Returns 1 if thread_id differs from last complete n-gram, 0 if same, None if ngram incomplete. Resets on `new_recording()`. No training.

## Deciders (final decision blocks, `is_decider()=True`)

- **MaxScoreThreshold** (`max_score_threshold.py`) — Simple threshold decider. `feature: BuildingBlock`. Returns True if score > max validation value. Threshold set automatically from `val_on()` phase. Standard decider for single-pipeline setups.
- **AndDecider** (`and_decider.py`) — Logical AND of multiple deciders. `decider_list: list` (validates all are deciders). True only if ALL sub-deciders agree. Always iterates all deciders (ensures ngram state updates). Reduces false positives.
- **OrDecider** (`or_decider.py`) — Logical OR of multiple deciders. `decider_list: list` (validates all are deciders). True if ANY sub-decider flags. Always iterates all deciders. Increases detection rate.

## Typical Pipeline Composition

```
Decider (MaxScoreThreshold / AndDecider / OrDecider)
  -> Aggregator (StreamSum / StreamAverage / ...)
    -> Decision Engine (Stide / AE / LSTM / MLP / ...)
      -> Ngram
        -> Feature (IntEmbedding / OneHotEncoding / ...)
          -> Extractor (SyscallName / ProcessID / ThreadID / ...)
```

## Summary

61 BuildingBlocks total: 10 decision engines, 48 features/aggregators, 3 deciders.
