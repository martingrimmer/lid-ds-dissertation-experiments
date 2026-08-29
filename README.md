# LID-DS Dissertation Experiments — Experimental Record

This repository is the public, machine-readable experimental record of the evaluation
in **Chapters 7 and 8** of the dissertation *"Anomaly based Systemcall Intrusion
Detection Systems — a Holistic Approach"* (Martin Grimmer, Leipzig University):
the thread-awareness ablation study on system call sequences (Chapter 7) and the
parameter study on composite detection pipelines (Chapter 8, Section "Adding
Parameters"), together with the per-scenario results from which every reported
number is derived.

It complements the evaluation framework, which is maintained separately:
[github.com/LID-DS/LID-DS](https://github.com/LID-DS/LID-DS) — the library state
used here is release **v0.4.0** (the framework library files of the dissertation
working state are byte-identical with this release).

## Repository layout

| Path | Content |
|------|---------|
| `results/` | Chapter 7 per-scenario results: `baseline_2019.json`/`.tsv` (LID-DS-2019 baseline, 22 configurations), `baseline_2021.json`/`.tsv` (LID-DS-2021 baseline, 18 configurations), `ablation_permuted_2021.json`/`.tsv` (permutation ablation), `ohe_memory_estimation.json`, and `parts/` (601 files: 558 per-work-unit result files with all raw counts — true/false positives/negatives, CFP, DR, precision, recall, F1 — plus 43 `*.spec.json` files recording the exact building-block composition) |
| `autoresearch/` | Chapter 8 parameter study: runner (`autoresearch_runner.py`), configuration (`experiment_config.py`), program and building-block documentation (`program.md`, `buildingblocks.md`), experiment log, `results.tsv` (91 logged runs of the automated search + 7 rows of the controlled re-run), `pareto_archive.json`, and `p1/` (controlled 7-configuration × 10-scenario feature-ablation sweep with per-run logs) |
| `autoresearch/profiling/` | Performance profiling scripts and the optimization log for the detection pipeline |
| `scripts/` | Chapter 7 experiment drivers: `2026_chapter07_experiments.py` (LID-DS-2019 configuration grids `CONFIGS_TI`/`CONFIGS_NO_TI`), `2026_chapter07_experiments_2021.py` (LID-DS-2021 grids), shared runner library `experiment_runner.py`, and the shell wrappers used to launch the runs |
| `logs/` | Chapter 7 evaluation logs (LID-DS-2019 baseline + ablation, LID-DS-2021 baseline + ablation, OCSVM re-run) |

**Which file feeds which part of the dissertation:** `results/baseline_2019.*` →
Chapter 7 results on LID-DS-2019 and Appendix A1.2 (per-scenario tables);
`results/baseline_2021.*` and `results/ablation_permuted_2021.*` → Chapter 7
generalization/ablation on LID-DS-2021 and Appendix A1.3; `results/parts/` → raw
counts behind every aggregate in Chapter 7 and Appendix A1; `autoresearch/` →
Chapter 8, Section "Adding Parameters" (including the 91 automated-search runs and
the controlled re-run referenced in Appendix A1.1); `logs/` → evaluation logs of
the Chapter 7 grid evaluations.

## How to reproduce

### 1. Framework

```bash
git clone https://github.com/LID-DS/LID-DS
cd LID-DS
git checkout v0.4.0
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Datasets

* LID-DS-2019: [download](https://drive.proton.me/urls/4DCRHJC9XC#pn6TukLN0Wq5)
* LID-DS-2021: [download](https://drive.proton.me/urls/BWKRGQK994#fCK9JKL93Sjm)

Extract both so that the dataset root contains the version folders, e.g.
`<dataset-root>/LID-DS-2019/CVE-2012-2122/…` (the scripts take this dataset root
as their `base_path` argument).

### 3. Chapter 7 grid evaluations

The drivers expect to live inside the framework checkout's `algorithms/` package
(they import framework components via `PYTHONPATH=.` from the repository root):

```bash
cp /path/to/this-archive/scripts/2026_chapter07_experiments.py algorithms/
cp /path/to/this-archive/scripts/2026_chapter07_experiments_2021.py algorithms/
cp /path/to/this-archive/scripts/experiment_runner.py algorithms/

# LID-DS-2019: baseline (220 runs) + ablation (750 runs)
PYTHONPATH=. python3 algorithms/2026_chapter07_experiments.py <dataset-root> --mode both

# LID-DS-2021: baseline (270 runs) + ablation (360 runs)
PYTHONPATH=. python3 algorithms/2026_chapter07_experiments_2021.py <dataset-root> --mode both --max-workers 15 --skip-ohe-large
```

The `scripts/run_*.sh` wrappers in this archive document the exact invocations
used for the dissertation runs (`--mode ablation --skip-ocsvm --skip-ohe-ml`
for the 2019 ablation, resume behaviour, etc.); they assume execution from the
framework repository root with a `.venv` in place.

### 4. Chapter 8 parameter study

```bash
cp -r /path/to/this-archive/autoresearch .

# single evaluation
cd autoresearch && PYTHONPATH=.. python3 autoresearch_runner.py --desc "STIDE baseline"

# controlled 7-configuration sweep (Chapter 8, feature ablation)
EVAL_TIMEOUT=7200 MAX_CACHE_GB=24 bash autoresearch/p1/run_p1_sweep.sh
```

The sweep is gated: it aborts unless `p1_2` reproduces the canonical result
(mean DR 0.876696, mean CFP 0.0); see `autoresearch/p1/README.md`.
The agent-driven methodology of the automated search is described in the
dissertation, Chapter 8 ("Adding Parameters"), and in `autoresearch/README.md`
and `autoresearch/program.md`.

## Provenance

* This archive corresponds to the state of the author's private working
  repository at commit `9a4600c` (15 August 2026) — the state used for all
  dissertation evaluations. `results/` and `autoresearch/` are unmodified copies
  of that state.
* The framework library files are byte-identical with the public release
  [v0.4.0](https://github.com/LID-DS/LID-DS/releases/tag/v0.4.0) of
  [LID-DS/LID-DS](https://github.com/LID-DS/LID-DS) (PR #448).
* Sanitization for publication: personal filesystem paths in scripts, logs, and
  one usage docstring were replaced with generic placeholders (`/data/LID-DS`,
  `/data/LID-DS-private`, `/path/to/LID-DS`). No measured values, results, or
  program logic were altered. Explorative one-off test scripts that are not part
  of the reported evaluations are not included.

## License

The result data and logs in `results/`, `autoresearch/` (results and logs), and
`logs/` are published under **CC-BY-4.0** (see `LICENSE`).

The Python scripts in `scripts/` and `autoresearch/` are provided for
reproducibility documentation; they depend on the LID-DS evaluation framework,
which is licensed under GPL-3.0
([github.com/LID-DS/LID-DS](https://github.com/LID-DS/LID-DS)).
