# LID-DS dissertation experiments

Experimental record for Chapters 7 and 8 and Appendix A of Martin Grimmer's
*Anomaly-Based Host Intrusion Detection on System Calls: Datasets, Thread-Aware
Detection, and a Modular Evaluation Framework* (Leipzig University).

> **v1.1: use [`results/boundaryfix/`](results/boundaryfix/) for the corrected
> LID-DS-2019 results.** The top-level `results/baseline_2019.*` files and the
> logs under `autoresearch/` still contain the original measurements. The 2021
> results and the historical search are unchanged. The original archive remains
> available at [v1.0](https://github.com/martingrimmer/lid-ds-dissertation-experiments/tree/v1.0).

## Which files support which results?

| Dissertation | Source | Scope |
|---|---|---|
| Chapter 7, 2019 comparison and Appendix A.2 | [Corrected baseline](results/boundaryfix/baseline_2019.json) | 22 selected configurations × 10 scenarios. The main comparison excludes the four autoencoders. The original grid search was not repeated. |
| Chapter 7, effect of correcting the boundary | [Paired JSON](results/boundaryfix/baseline_2019_paired.json) and [TSV](results/boundaryfix/baseline_2019_paired.tsv) | Four evaluations of each decision stream and a comparison with v1.0. [140 work units](results/boundaryfix/paired_parts/). |
| Chapter 7, 2019 permutation study | [Ablation](results/boundaryfix/ablation_boundaryfix.json) | Six configurations × ten scenarios × four seeds, grouped into 120 `ablation__*.json` files in [boundaryfix_parts](results/boundaryfix/boundaryfix_parts/). |
| Chapter 7, 2021 comparison and Appendix A.3 | [Baseline](results/baseline_2021.json) and [permutations](results/ablation_permuted_2021.json) | Original 2021 evaluation. For the ablation, restrict both sides to the same completed scenarios: 14 for BOSC and STIDE, eight for SCG. The full symbolic baselines each cover 15. |
| Chapter 7, memory estimates | [OHE estimates](results/ohe_memory_estimation.json) | Unchanged from v1.0. |
| Chapter 8, Tables 8.1–8.2 and Table A.7 | [Controlled P1 study](results/boundaryfix/p1_boundaryfix.json) | Seven configurations × ten scenarios. The 70 `p1_*.json` files in [boundaryfix_parts](results/boundaryfix/boundaryfix_parts/) contain the individual measurements. |
| Chapter 8, Table 8.3, Figure 8.1 and Table A.8 | [Search log](autoresearch/results.tsv) and [Pareto archive](autoresearch/pareto_archive.json) | **Historical boundary.** The log includes 91 exploratory runs and seven original reference runs. None of these rows are corrected measurements. |

## Verify the archived results without retraining

From this repository root, run the following command with Python 3.12. It uses
only the standard library. No framework checkout or dataset is needed.

```bash
python3.12 scripts/boundaryfix/verify.py
```

This checks the coverage of all three 2019 experiments and verifies that the
patched loader and the explicit corrected boundary agree in all 220 cells. It
then rebuilds the four JSON aggregates and the paired TSV from the individual
work units in a temporary directory and compares them with the archived files.

## What changed in v1.1?

In LID-DS-2019, `runs.csv` records the duration of the warm-up and the start
of the exploit separately. The original loader used the former, so it placed
the boundary eight seconds after the first system call in every attack recording.
The correction uses the recorded exploit start and retains the two-second
allowance for timestamp precision. The data split and the 2021 loader are unchanged.

For each selected configuration and scenario we trained one model and evaluated
the same decisions four times. Times are relative to the first system call.

| Paired field | Boundary |
|---|---|
| `warmup` | `warmup_time - 2 s`, the original rule applied to the new model |
| `fixed` | `exploit_start_time - 2 s`, used in the corrected comparison |
| `code` | Boundary returned by the patched loader, checked against `fixed` |
| `nosoft` | `exploit_start_time` without the allowance |

Compare **`warmup` with `fixed`** to measure the timing effect for a given
model. `manuscript` refers to the **original v1.0** measurements, not to the
corrected tables. The `model_reproduced` flag indicates agreement in detection
rate, both consecutive false-positive counts and the system-call false-positive
count. These checks passed for 145 of 220 cells. Training differences can affect
comparisons between separate runs, especially for learned detectors.

- **DR** is the fraction of attack recordings detected. **CFP** is the sum of
  consecutive false-positive counts on normal recordings and before the boundary
  in attack recordings. Chapter 7 sums scores per thread from the first available
  score in thread-aware configurations. P1 uses a global average and waits for a
  full window. The two STIDE references therefore need not produce the same CFP.
- **Ablation:** compute the mean DR across scenarios for each seed (42, 123, 456,
  789), then the mean and population standard deviation of these four means.
  The loader uses the recording path in seed derivation, so moving the dataset
  can change the permutation. It also omits unmatched events and can misassign
  exits for overlapping calls. The comparison does not isolate control flow perfectly.
- **P1:** the single-branch reference (`p1_0`) produced 238 CFP in total at mean
  DR 0.986. The return-value AND detector (`p1_2`) produced two at mean DR 0.876.
  Both CFP occurred on CVE-2017-7529. The detector missed every ZipSlip attack.
  The zero-CFP result in the original search is historical.

## Run the corrected experiments on the dataset

Use a **fresh** checkout of [LID-DS v0.4.0](https://github.com/LID-DS/LID-DS/releases/tag/v0.4.0)
(`5b8e4143`) and the included [one-line loader patch](scripts/boundaryfix/recording_2019.patch).
The unpatched release uses the original boundary. The commands below start in
this archive. Set `BASE` to the absolute path of the directory **containing**
`LID-DS-2019/`, with the [2019 dataset](https://drive.proton.me/urls/4DCRHJC9XC#pn6TukLN0Wq5)
extracted into that folder. Use a separate working directory for the framework.

```bash
ARCHIVE="$PWD"
BASE=/path/to/dataset-root
cd /path/to/working-directory
git clone --branch v0.4.0 --depth 1 https://github.com/LID-DS/LID-DS.git framework
cd framework
git apply "$ARCHIVE/scripts/boundaryfix/recording_2019.patch"
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r "$ARCHIVE/scripts/boundaryfix/PIP_FREEZE_boundaryfix.txt"
cp "$ARCHIVE/scripts/2026_chapter07_experiments.py" "$ARCHIVE/scripts/experiment_runner.py" algorithms/
cp "$ARCHIVE"/scripts/boundaryfix/*boundary*.py tools/
mkdir -p autoresearch/p1 results/chapter07/preboundaryfix
cp "$ARCHIVE"/autoresearch/p1/p1_*.py autoresearch/p1/
cp "$ARCHIVE/results/baseline_2019.json" results/chapter07/preboundaryfix/

# Check the plan (140 work units) before starting the expensive runs.
python tools/run_paired_boundaryfix.py --base "$BASE" --list
export OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
python tools/run_paired_boundaryfix.py --base "$BASE" --max-workers 4 --unit-timeout 57600
python tools/run_paired_boundaryfix.py --base "$BASE" --status
# Continue only after all 140 work units have completed.
python tools/aggregate_paired_boundaryfix.py --write-baseline --quiet

# Unlike the paired runner, these two runners take the version directory.
python tools/run_ablation_boundaryfix.py --base "$BASE/LID-DS-2019" --max-workers 4
python tools/run_p1_boundaryfix.py --base "$BASE/LID-DS-2019" --max-workers 4
```

The runners write to `results/chapter07/` in the framework checkout. They skip
completed units on restart. Do not mix parts from different runs. Check that all
six ablation configurations have four complete seeds and all seven P1 variants
have ten scenarios. The original environment used Python 3.12.13 on macOS and
[these package versions](scripts/boundaryfix/PIP_FREEZE_boundaryfix.txt), not the
older framework `requirements.txt`. Runtime, available memory and training results
can differ across machines. The archived work units are the source for exact
numerical comparisons.

## Provenance and earlier experiments

- **v1.0** (`e3035dc`) records the original evaluation from working revision
  `9a4600c`. Its [README](https://github.com/martingrimmer/lid-ds-dissertation-experiments/blob/v1.0/README.md)
  documents the historical workflows, including [LID-DS-2021](https://drive.proton.me/urls/BWKRGQK994#fCK9JKL93Sjm).
  The [original parts](results/parts/), [logs](logs/), [search](autoresearch/) and
  [experiment drivers](scripts/) remain in their original locations. The old
  `run_p1_sweep.sh` checks the **old** result and is not the corrected runner.
- **v1.1** adds `results/boundaryfix/` and `scripts/boundaryfix/` from working
  revision `b1f3f63`. These revision IDs document provenance. Neither private
  checkout is needed to verify the results. All 330 new work-unit files are
  unchanged. The public patch implements the same loader calculation. The archive
  includes the five evaluation and aggregation scripts, corrected usage notes and
  a standalone verification script.
- **Encoding metadata:** 214 paired rows lacked an encoding label. The original
  exporter defaulted missing values to `OHE`. The archive aggregator now retrieves
  missing labels from the same configuration and scenario in v1.0 after checking
  algorithm, thread setting, n-gram length and window length. This restores `-` for
  symbolic detectors and the Word2Vec dimensions for autoencoders. No measurements
  or model settings changed.

## License

Result data and logs in `results/`, `autoresearch/` and `logs/` are published
under **CC-BY-4.0** (see [LICENSE](LICENSE)). The scripts document the evaluation
and depend on the [LID-DS framework](https://github.com/LID-DS/LID-DS), licensed
under GPL-3.0.
