# Autoresearch: Autonomous HIDS Optimization

Inspired by Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) pattern: an AI agent autonomously iterates on IDS configurations overnight — modify, evaluate, keep/discard, repeat — to discover compositions that beat the current Pareto-optimal detection rates from the LID-DS-2019 paper.

## How It Works

```
┌─────────────────────┐
│   program.md        │  Agent reads instructions
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│ experiment_config.py│  Agent edits build_fn + CONFIG (ONLY file modified)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐     ┌──────────────────────┐
│autoresearch_runner.py├────►│ Parallel eval        │  All 10 scenarios in parallel
│   (FIXED, never     │     │ per-recording abort  │  (max 4 workers, early abort)
│    modified)         │     │ score < best?        ├──► REJECT immediately
└──────────────────────┘     └──────┬───────────────┘
                                    │ pass
                             ┌──────▼───────┐
                             │ Keep/Discard │  score improved? keep : git revert
                             └──────────────┘
```

The agent composes existing BuildingBlocks (~50 blocks: features, encodings, decision engines, aggregators, deciders) with different hyperparameters. No new code is generated — only existing framework components are recombined.

## Files

| File | Role | Modified by agent? |
|------|------|--------------------|
| `autoresearch_runner.py` | Evaluation harness, metric computation, TSV logging, Pareto archive | Never |
| `experiment_config.py` | `build_fn(config)` + `CONFIG` dict | Yes (only file) |
| `program.md` | Agent instructions, search directions, block inventory | Never |
| `results.tsv` | Experiment log (generated at runtime) | Never (append-only by runner) |
| `pareto_archive.json` | Pareto frontier tracker (generated) | Never (updated by runner) |
| `baseline.json` | Baseline scores (generated) | Never |

## Metric

```
score = mean_DR - 0.15 * log(1 + mean_CFP)
```

- `mean_DR` = mean detection rate across scenarios (higher = better)
- `mean_CFP` = mean consecutive false positive streams (lower = better)
- `lambda = 0.15` calibrated so ~1% DR drop costs ~1-2 extra CFP streams

## Baselines to Beat

| Config | DR | CFP |
|--------|----|-----|
| STIDE TI+ n=5 w=100 | 0.983 | 23.7 |
| BOSC TI+ n=3 w=10 | 0.982 | 18.9 |
| MLP+OHE TI+ n=7 w=1 | 0.788 | 4.2 |
| AE+W2V(5) TI+ n=7 w=1 | 0.622 | 2.2 |

## Quick Start

```bash
# Activate venv first (Python 3.12 required)
source .venv/bin/activate

# 1. Single evaluation (to test manually)
cd autoresearch
PYTHONPATH=.. python3 autoresearch_runner.py --desc "STIDE baseline"

# 2. Start autonomous agent loop
#    Start a coding agent in the repo root with the instruction:
#    "Read autoresearch/program.md and follow the instructions"
```

## Evaluation

Single-stage parallel evaluation: all 10 LID-DS-2019 scenarios run in parallel (max 4 workers, LPT-scheduled). Per-recording early abort cancels configs that cannot beat the best known score. Results are logged to `results.tsv` and the Pareto archive is updated. Safety timeout: 60 min.

## Search Space

The agent explores these directions (see `program.md` for full block inventory):

1. **Hyperparameter sweeps** — ngram length, window size, thread-awareness
2. **Multi-feature ngrams** — SyscallName + ReturnValue, + Flags, + TimeDelta
3. **Ensemble architectures** — OrDecider/AndDecider combining multiple pipelines
4. **Alternate encodings** — OneHotEncoding, W2VEmbedding, PositionalEncoding
5. **Alternate decision engines** — AE, MLP, SOM, LSTM, SystemCallGraph
6. **Alternate aggregators** — StreamAverage, StreamMaximum, StreamMinimum
7. **Utility features** — Entropy, TimeDelta, PathEvilness, UnknownFlags
