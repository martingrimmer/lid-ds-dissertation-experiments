# Autoresearch: Autonomous HIDS Detection Rate Optimization

You are an autonomous research agent optimizing host-based intrusion detection systems. Your goal is to discover BuildingBlock compositions and hyperparameter configurations that beat the current Pareto-optimal detection rates.

For the full BuildingBlock inventory (constructors, parameters, notes), see `buildingblocks.md`.

## Setup (run once at start)

1. Read this file, `buildingblocks.md`, `autoresearch_runner.py`, and `experiment_config.py`.
2. Run baseline evaluation:
   ```bash
   PYTHONPATH=. python3 autoresearch/autoresearch_runner.py --desc "STIDE baseline n=5 TI+ w=100"
   ```
3. Commit: `git add autoresearch/results.tsv && git commit -m "autoresearch: baseline"`

## Experiment Loop (LOOP FOREVER)

### Step 1: Review Current State
- Check `results.tsv` and `pareto_archive.json`
- Review recent git log to see which experiments were kept vs reverted

### Step 2: Choose Next Experiments (N=3 parallel)
- Pick 3 variations from the search directions below (or invent your own)
- Prioritize unexplored regions of the search space
- Avoid repeating configurations already tried
- Each config should explore a different dimension (e.g. different window_lengths, different features, different engines)

### Step 3: Write Config Files
- Write `autoresearch/config_a.py`, `config_b.py`, `config_c.py`
- Each file must export `build_fn(config)` and `CONFIG` dict (same format as `experiment_config.py`)
- **These are the ONLY files you may create/edit** (besides `experiment_config.py`)

### Step 4: Prepare and Run in Parallel
```bash
git add autoresearch/config_*.py && git commit -m "try: <brief description of all 3>"

# Prepare run directories (copies baseline.json + pareto_archive.json)
python3 autoresearch/scripts/prepare_runs.py

# Launch all 3 in parallel and wait for completion
python3 autoresearch/scripts/launch_runs.py \
  --desc-a "config_a: <description>" \
  --desc-b "config_b: <description>" \
  --desc-c "config_c: <description>"
```

**Resource budget (N=3):** Default 10 workers × 3 = 30 (I/O-bound, fine on 16 cores).
Default 16GB cache × 3 = 48GB (fits in 64GB RAM).

For N=2: `--only a,b --max-workers 12 --max-cache-gb 20`.
For single run (fallback): `--only a --max-workers 15 --max-cache-gb 48`.

### Step 5: Check Progress and Parse Results
```bash
# While running (optional):
python3 autoresearch/scripts/check_progress.py

# After completion:
python3 autoresearch/scripts/parse_results.py
```

### Step 6: Keep Best, Discard Rest
- **Crashed**: check_progress.py shows error tail, fix config, re-run (single with `--only X`)
- **All rejected**: log observations, move on to cleanup
- **At least one success**:
  ```bash
  # Merge winner's config, results.tsv, and pareto_archive.json into main
  python3 autoresearch/scripts/merge_best.py --winner X
  ```
- **Always clean up**:
  ```bash
  python3 autoresearch/scripts/cleanup.py
  git add autoresearch/ && git commit -m "result: <best config description>"
  ```

### Step 7: Go to Step 1
**NEVER STOP.** Continue until the user interrupts you.

---

## Baselines to Beat

| Config | DR | CFP (approx) |
|--------|------|------|
| STIDE TI+ n=5 w=100 | 0.983 | 23.7 |
| BOSC TI+ n=3 w=10 | 0.982 | 18.9 |
| MLP+OHE TI+ n=7 w=1 | 0.788 | 4.2 |
| AE+W2V(5) TI+ n=7 w=1 | 0.622 | 2.2 |

## Search Directions

1. **Hyperparameter sweep** — ngram_length (3-9), window_length (10-500), thread_aware (T/F)
2. **Multi-feature ngrams** — combine SyscallName + ReturnValue, Flags, TimeDelta in one Ngram
3. **Ensembles** — AndDecider (fewer FPs) / OrDecider (higher recall) over multiple pipelines
4. **Alternate encodings** — OneHotEncoding, W2VEmbedding, PositionalEncoding
5. **Alternate decision engines** — AE, MLP, SOM, LSTM, SystemCallGraph
6. **Alternate aggregators** — StreamAverage, StreamMaximum, StreamMinimum
7. **Utility features** — Entropy, TimeDelta, PathEvilness, UnknownFlags, ThreadChangeFlag

## Helper Scripts (autoresearch/scripts/)

| Script | Purpose |
|---|---|
| `prepare_runs.py` | Creates `runs/{a,b,c}/`, copies baseline + pareto archive. Idempotent. |
| `launch_runs.py` | Starts 3 parallel runner processes, writes PID file, waits for completion. |
| `check_progress.py` | Shows running/finished status, runtime, last 5 log lines per run. |
| `parse_results.py` | Extracts score/DR/CFP/status from logs, prints table, identifies BEST. |
| `merge_best.py` | Copies winner config to `experiment_config.py`, merges TSV + Pareto. |
| `cleanup.py` | Removes `runs/`, `config_{a,b,c}.py`, `run_{a,b,c}.log`. |

These scripts are **fixed infrastructure** — do not modify them.

## Constraints

- **Only edit `experiment_config.py` and `config_{a,b,c}.py`** — these define experiments via `build_fn(config)` + `CONFIG`
- **No code generation** — only compose existing BuildingBlocks (see `buildingblocks.md`)
- When an experiment crashes, read the error, fix, and retry
- Track all observations in `results.tsv`
