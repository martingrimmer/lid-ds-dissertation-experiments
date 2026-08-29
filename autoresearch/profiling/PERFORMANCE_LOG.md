# Performance Optimization Log

## Baseline (vor Optimierungen)

Profiling mit `profile_zipslip.py` auf 3 Szenarien (best-config AND multi-feat):

| Szenario | Groesse | Syscalls | Detect-Zeit | BB-DAG | I/O+Parse | Perf | Throughput |
|---|---|---|---|---|---|---|---|
| CVE-2017-7529 | 0.35 GB | 2.85M | 18.1s | 70.7% | 17.7% | 11.5% | 157k sc/s |
| CVE-2014-0160 | 0.75 GB | 6.26M | 41.7s | 72.0% | 16.1% | 11.8% | 150k sc/s |
| Bruteforce_CWE-307 | 1.1 GB | 9.55M | 60.6s | 72.4% | 16.0% | 11.5% | 158k sc/s |

Skaliert linear. Throughput konstant ~155k sc/s.
Gesamtlaufzeit alle 10 Szenarien: ~60 min (4 Workers).

### Root Cause
- 72% der Detection-Zeit in BB-DAG Python Function-Call Overhead
- 8.5M `get_result()` Aufrufe fuer 257k Syscalls (17 DAG-Nodes)
- I/O ist NICHT der Bottleneck (Dataset-Drive = SSD-Speed: 0.07s fuer 60 MB)

### cProfile Top Functions (CVE-2017-7529)

| Funktion | tottime | cumtime | calls |
|---|---|---|---|
| get_result() | 1.94s | 6.92s | 8.5M |
| ngram._calculate() | 1.78s | 4.62s | 1.48M |
| params() lazy parse | 0.79s | 1.25s | 1.35M |
| syscall_2019.__init__() | 0.63s | 0.94s | 771k |
| int_embedding._calculate() | 0.61s | 1.47s | 2.21M |
| str.split | 0.46s | 0.46s | 3.2M |
| dict.get | 0.53s | 0.53s | 5.4M |

---

## Phase 1: Quick Wins (2025-03-15)

### Aenderungen

#### 1a. Eager `res`-Param in Syscall2019
- **Datei**: `dataloader/syscall_2019.py`
- **Problem**: `ReturnValue._calculate()` ruft `syscall.param('res')` auf, triggert `params()` das ALLE params parsed (0.79s tottime)
- **Fix**: `res=` Wert direkt in `__init__()` per String-Suche extrahieren. `param('res')` gibt gecachtes `_res_value` zurueck.
- **Slots**: `_res_value` zu `__slots__` hinzugefuegt

#### 1b. Eager Timestamp-Parsing
- **Datei**: `dataloader/syscall_2019.py`
- **Problem**: `analyze_syscall()` ruft `timestamp_unix_in_ns()` fuer jeden Syscall auf (lazy parsed)
- **Fix**: Timestamp eagerly in `__init__()` parsen. `timestamp_unix_in_ns()` gibt direkt den Wert zurueck.

#### 1c. Name-Mangling entfernen in BuildingBlock
- **Datei**: `algorithms/building_block.py`
- **Problem**: `self.__last_syscall` wird zu `self._BuildingBlock__last_syscall` (langsamer Attribut-Lookup)
- **Fix**: Alle doppel-Underscore Attribute umbenannt: `__last_syscall` -> `_last_syscall`, `__last_result` -> `_last_result`, `__config` -> `_config`, `__instance_id` -> `_instance_id`, `__arguments()` -> `_arguments()`

### Ergebnis (CVE-2017-7529)

| Metrik | Vorher | Nachher | Verbesserung |
|---|---|---|---|
| Detect time | 18.1s | 15.9s | **12% schneller** |
| Throughput | 157k sc/s | 180k sc/s | **+15%** |
| BB-DAG Anteil | 70.7% (12.8s) | ~65% (~10.3s) | -2.5s |
| Perf tracking | 11.5% (2.1s) | ~4% (~0.6s) | **-1.5s** (eager timestamp) |
| DR/CFP/F1 | 0.9885/0/0.9942 | 0.9885/0/0.9942 | Identisch |

### Hochrechnung Gesamtlaufzeit
- Vorher: ~60 min
- Nachher: ~52 min (geschaetzt, 12% schneller)

---

## Phase 2: FastPipeline (VERWORFEN)

### Idee
BB-DAG in topologisch sortierte Liste kompilieren. Vor jedem Node die gecachten Dependency-Ergebnisse setzen, damit `get_result()` Cache-Hits liefert.

### Ergebnis
**Langsamer als ohne** (18.5s vs 15.9s). Grund: `_calculate()` ruft intern immer noch `get_result()` auf. Der Pre-Setting-Overhead (2 Attribut-Stores pro Dependency) + Python-Loop-Overhead addiert sich, statt Funktionsaufrufe zu eliminieren.

### Erkenntnis
Die rekursive `get_result()`-Kaskade laesst sich nicht durch Cache-Pre-Setting beschleunigen, weil `_calculate()` seine Dependencies weiterhin per `get_result()` holt. Ein echter Speedup erfordert entweder:
1. **Inlined Pipeline**: Gesamte Pipeline als eine Funktion ohne BB-Abstraktion
2. **Cython/C Extension**: Hot-Path Nodes (Ngram, Stide) nativ kompilieren
3. **Batch Processing**: Alle Syscalls einer Recording durch jeden Node einzeln schleusen

---

## Phase 2: Compiled Pipeline (2026-03-15)

### Idee

Den gesamten BB-DAG nach Training in **eine einzige flache Python-Funktion** kompilieren via `exec()`/`compile()`. Eliminiert ALLE `get_result()`/`_calculate()`-Aufrufe im Hot-Path. Pro Syscall: 1 Funktionsaufruf statt 34 (17x get_result + 17x _calculate).

### Aenderungen

#### 2a. `algorithms/compiled_pipeline.py` (NEU)
- `compile_pipeline(final_bb)` — Hauptfunktion
- DFS Post-Order Topo-Sort ueber `depends_on()`, shared Nodes via `id()` dedupliziert
- Code-Generation fuer 9 Node-Typen (SyscallName, IntEmbedding, Ngram, Stide, StreamSum, StreamAverage, MaxScoreThreshold, AndDecider, OrDecider)
- Fallback fuer alle anderen Typen: Cache-Pre-Setting auf Dependencies + `get_result()`
- Local Aliasing: `_nodes[i]` und Hot-Dicts (z.B. `_normal_database`, `_syscall_dict`) zu lokalen Variablen am Funktionsstart
- State lebt auf Original-BB-Objekten → `new_recording()` funktioniert transparent

#### 2b. Integration in `algorithms/ids.py`
- `IDS.compile()` — kompiliert die Pipeline nach Training
- `IDS._detect_syscall()` — dispatcht zu compiled pipeline oder fallback `get_result()`
- `detect()` und `detect_on_single_recording()` nutzen `_detect_syscall()`

#### 2c. Integration in `algorithms/experiment_runner.py`
- Kompiliert alle Pipelines nach Training (vor Detection-Loop)
- Detection-Loop nutzt `pipeline_fn(syscall)` statt `ids._final_bb.get_result(syscall)`

### Ergebnis (3 Szenarien, best-config AND multi-feat)

| Szenario | Syscalls | Detect (Phase 1) | Detect (Compiled) | Speedup | Throughput |
|---|---|---|---|---|---|
| CVE-2017-7529 | 2.85M | 15.5s | **9.1s** | **-41%** | **312k sc/s** |
| CVE-2014-0160 | 6.26M | — | **20.0s** | — | **314k sc/s** |
| Bruteforce_CWE-307 | 9.55M | — | **31.5s** | — | **303k sc/s** |

**BB-DAG Breakdown (CVE-2017-7529):**

| Metrik | Phase 1 | Compiled | Verbesserung |
|---|---|---|---|
| BB-DAG eval | 10.3s (66%) | **4.1s (45%)** | **-60%** |
| I/O + parsing | 4.6s (30%) | 4.5s (49%) | unveraendert |
| Perf tracking | 0.6s (4%) | 0.6s (7%) | unveraendert |
| Throughput | 180k sc/s | **312k sc/s** | **+73%** |
| DR/CFP/F1 | 0.9885/0/0.9942 | 0.9885/0/0.9942 | **Identisch** |

**Korrektheit**: DR/CFP/F1 exakt identisch auf allen 3 Szenarien. 10 Differential-Tests in `test_compiled_pipeline.py`.

### Vergleich ueber alle Phasen (CVE-2017-7529)

| Phase | Detect-Zeit | Throughput | BB-DAG Anteil |
|---|---|---|---|
| Baseline | 18.1s | 157k sc/s | 71% |
| Phase 1 (eager parse) | 15.5s | 180k sc/s | 66% |
| **Phase 2 (compiled)** | **9.1s** | **312k sc/s** | **45%** |

**Gesamtverbesserung Baseline → Phase 2: 2× schneller** (157k → 312k sc/s).

I/O ist jetzt der dominante Kostenfaktor (49%). Weiteres BB-DAG-Tuning hat abnehmenden Ertrag.

### Hochrechnung Gesamtlaufzeit (alle 10 Szenarien, 4 Workers)
- Baseline: ~60 min
- Phase 1: ~52 min
- **Phase 2: ~35 min** (geschaetzt, ~40% schneller als Phase 1)

---

## Profiling-Skripte

- `autoresearch/profile_zipslip.py` — Phase-Timing mit I/O/BB/Perf Breakdown
  - Usage: `PYTHONPATH=. python3 autoresearch/profile_zipslip.py [SCENARIO] [--compiled]`
  - Default: CVE-2017-7529 (353 MB). `--compiled`/`-c` aktiviert compiled pipeline.
- `autoresearch/profile_cprofile.py` — cProfile Function-Level Breakdown
  - Usage: `PYTHONPATH=. python3 -m cProfile -s cumulative autoresearch/profile_cprofile.py`
- `autoresearch/profile_workers.py` — Worker-Count Benchmark
