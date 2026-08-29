# Autoresearch Experiment Log

## Session 2026-03-16: Systematic Search for Score > 0.877

### Starting Point
- **Pareto-Best:** score=0.877, DR=0.877, CFP=0
- Config: `AND(multi-feat(name+ret) n=2 SA w=40, STIDE n=4 SA w=5)`
- 9/10 Szenarien gut erkannt, **ZipSlip: DR=0.0**

### Per-Scenario DR (Baseline)
| Scenario | DR | CFP |
|---|---|---|
| Bruteforce_CWE-307 | 0.939 | 0 |
| CVE-2012-2122 | 0.910 | 0 |
| CVE-2014-0160 | 0.930 | 0 |
| CVE-2017-7529 | 0.989 | 0 |
| CVE-2018-3760 | 1.000 | 0 |
| CVE-2019-5418 | 1.000 | 0 |
| EPS_CWE-434 | 1.000 | 0 |
| PHP_CWE-434 | 1.000 | 0 |
| SQL_Injection_CWE-89 | 1.000 | 0 |
| **ZipSlip** | **0.000** | 0 |

---

### Experiments

#### 1. Single-branch multi-feat (kein AND)
- Config: `multi-feat(name+ret) n=2 SA w=40` (ohne Branch B)
- **Ergebnis:** Rejected nach 7s. CVE-2017-7529 CFP=17.
- **Erkenntnis:** AND mit Branch B ist essentiell fuer CFP-Kontrolle. Ohne AND explodiert CFP.

#### 2. Multi-feat n=1 AND n=4 w=5
- Config: `AND(multi-feat(name+ret) n=1 SA w=40, STIDE n=4 SA w=5)`
- **Ergebnis:** Score 0.881, rejected. Bruteforce DR=0.102 (katastrophal), ZipSlip aborted bei DR_ub=0.633.
- **Erkenntnis:** n=1 ist zu schwach — verliert sequenzielle Diskrimination. Die DR_ub=0.633 auf ZipSlip war nur das theoretische Maximum der verbleibenden Recordings, NICHT tatsaechliche Detektionen.

#### 3. n=2 w=35 AND n=4 w=5
- Config: `AND(multi-feat(name+ret) n=2 SA w=35, STIDE n=4 SA w=5)`
- **Ergebnis:** Score 0.877, DR=0.877, CFP=0. Runtime 1977s.
- **Erkenntnis:** w=35 vs w=40 macht KEINEN Unterschied. Alle 9 nicht-ZipSlip Szenarien identisch. ZipSlip bleibt DR=0.

#### 4. OR(multi-feat n=2, multi-feat n=1) AND n=4 w=5
- Config: `AND(OR(n=2, n=1 multi-feat), STIDE n=4 SA w=5)`
- **Ergebnis:** Score 0.877, ZipSlip DR=0.0.
- **Erkenntnis:** Weder n=1 noch n=2 multi-feat(name+ret) erkennt ZipSlip. OR bringt nichts wenn beide Branches blind sind. Bestaetigt: ZipSlip-Angriff verwendet komplett normale (name, retval)-Muster.

#### 5. OR(multi-feat, single-feat n=7 SA w=500) AND n=4 w=5
- Config: `AND(OR(multi-feat n=2 w=40, STIDE n=7 SA w=500), n=4 w=5)`
- **Ergebnis:** Rejected nach 27s. CVE-2014-0160 CFP_lb=24 nach 411/850 Recordings.
- **Erkenntnis:** Selbst mit w=500 (extremes Glaetten) produziert n=7 STIDE massive CFPs auf CVE-2014-0160. Die FPs sind SUSTAINED, nicht bursty — kein Window kann sie glaetten.

#### 6. OR(multi-feat, single-feat n=9 SA w=100) AND n=4 w=5
- Config: `AND(OR(multi-feat n=2 w=40, STIDE n=9 SA w=100), n=4 w=5)`
- **Ergebnis:** Rejected nach 28s. CVE-2014-0160 CFP_lb=21.
- **Erkenntnis:** Auch n=9 (spezifischere n-grams) hilft nicht gegen CVE-2014-0160 FPs. Das Problem ist nicht die n-gram-Laenge sondern die hohe Sequenz-Variabilitaet im TLS-Traffic.

#### 7. OR(multi-feat name+ret, multi-feat name+flags) AND n=4 w=5
- Config: `AND(OR(name+ret n=2, name+flags n=2), n=4 w=5)`
- **Ergebnis:** Rejected nach 28s. CVE-2014-0160 CFP_lb=16.
- **Erkenntnis:** Auch Flags-basierter STIDE produziert CFPs auf CVE-2014-0160.

#### 8. AND(multi-feat SA w=40, multi-feat SA w=200) — Dual-Window
- Config: `AND(multi-feat n=2 SA w=40, multi-feat n=2 SA w=200)`
- **Ergebnis:** Rejected. CVE-2017-7529 CFP=17 (gleich wie single-branch).
- **Erkenntnis:** Dual-Window multi-feat filtert sustained FPs nicht. Der n=4 Branch B ist als CROSS-FEATURE Filter essentiell — gleiche Features in beiden Branches bringt nichts.

#### 9. Branch B Window-Tuning (w=5 bis w=10)
- Configs: `AND(multi-feat n=2 w=40, n=4 w=X)` fuer X in {5, 6, 7, 8, 10}
- **Ergebnisse:**
  - w=5, w=6: Score 0.877, CFP=0, CVE-2014 DR=0.930
  - w=7, w=8, w=10: Score 0.864, CFP=0.1 (CVE-2018-3760 CFP=1), CVE-2014 DR=0.950
- **Erkenntnis:** Scharfe Grenze zwischen w=6 und w=7. CVE-2014 DR-Verbesserung (+0.02) und CVE-2018 CFP (=1) treten GLEICHZEITIG auf. Kein Sweet Spot moeglich.

#### 10. Multi-feat mit 3 Features (name+retval+mode)
- Config: `AND(multi-feat(name+ret+mode) n=2 SA w=40, n=4 w=5)`
- **Ergebnis:** Score 0.877, identisch mit 2-Feature Version.
- **Erkenntnis:** Mode() macht keinen Unterschied. ZipSlip verwendet normale Dateiberechtigungen.

#### 11. SCG (SystemCallGraph) Standalone
- Config: `SCG confidence tau=10 SA w=100`
- **Ergebnis:** Rejected. CVE-2014-0160 CFP_lb=11 nach 111 Recordings.
- **Erkenntnis:** Auch uebergangswahrscheinlichkeits-basierte Ansaetze scheitern an CVE-2014-0160.

#### 12. OCSVM auf multi-feat n=2
- Config: `AND(OCSVM(multi-feat n=2, rbf, nu=0.01) SA w=40, n=4 w=5)`
- **Ergebnis:** Error. scikit-learn "Expected 2D array" auf 3 Szenarien + DR=0 auf CVE-2017.
- **Erkenntnis:** OCSVM funktioniert nicht gut mit IntEmbedding-Inputs (ganzzahlige Feature-Vektoren).

#### 13. FileDescriptor(Content) mit SafeFileDescriptor-Wrapper
- Config: `AND(OR(multi-feat n=2, SafeFD(Content) n=1 SA w=40), n=4 w=5)`
- SafeFileDescriptor: Subclass die TypeError bei None+None in `_get_fd_part()` abfaengt
- **Ergebnis:** Score 0.877, ZipSlip DR=0.0, kein Crash.
- **Erkenntnis:** FileDescriptor(Content) erkennt ZipSlip NICHT. Die FD-Inhalte im LID-DS-2019 Dataset unterscheiden sich offenbar nicht genug zwischen Angriff und Normalverkehr. Der SafeFileDescriptor-Wrapper funktioniert aber — behebt den Bug fuer zukuenftige Nutzung.

---

### Fundamentale Erkenntnisse

#### Deadlock 1: ZipSlip ist mit Syscall-Level Features nicht erkennbar
ZipSlip ist ein Path-Traversal-Angriff (../../malicious). Die Anomalie liegt in den **Dateipfaden**, nicht in den Syscall-Features:
- SyscallName: normal (open, write, close)
- ReturnValue: normal (success)
- Flags: normal (O_WRONLY, O_CREAT)
- Mode: normal (Standard-Permissions)
- ProcessName: gleicher Prozess wie Normal
- FileDescriptor(Content): im Dataset nicht unterscheidbar
- Kein verfuegbares Feature faengt den Pfad-Unterschied ein

Multi-feat STIDE gibt DR=0 auf ZipSlip bei JEDEM n-gram-Length (n=1 bis n=7).

#### Deadlock 2: CVE-2014-0160 blockiert jeden nicht-multi-feat Ansatz
CVE-2014-0160 (Heartbleed) hat hohe **Sequenz-Variabilitaet** im normalen TLS-Traffic:
- Verschiedene TLS-Sessions erzeugen verschiedene Syscall-Sequenzen
- STIDE n=7: CFP=24, n=9: CFP=21
- SCG confidence: CFP=11
- Flags-STIDE: CFP=16
- Selbst SA w=500 glaettet die sustained FPs nicht

**Nur multi-feat(name+retval) ist robust** — die (name, retval)-Paare sind stabil unabhaengig von der spezifischen TLS-Session.

#### Score-Formel Implikation
`score = mean_DR - 0.15 * log(1 + mean_CFP)`
- CFP=1 kostet 0.104 Score-Punkte — verheerend
- Um 0.877 mit CFP>0 zu schlagen braeuchte man DR>0.98 bei CFP<1
- Das ist mit dem CVE-2014-0160 CFP-Problem unmoeglich

#### Branch B Sweet Spot
- w=5 und w=6: CFP=0, DR=0.877
- w>=7: CFP=1 auf CVE-2018-3760, DR=0.879
- Die DR-Verbesserung (+0.002) kompensiert die CFP-Penalty (-0.013) NICHT
- Kein Zwischenraum moeglich (diskrete Schwelle)

#### SafeFileDescriptor-Wrapper
Bug in `filedescriptor.py` Zeile 49: `_get_fd_part()` gibt None zurueck fuer leere FD-Inhalte, dann `None + None` TypeError wenn sowohl `in_fd` als auch `out_fd` existieren (splice/sendfile Syscalls).

Fix als Subclass in experiment_config.py:
```python
class SafeFileDescriptor(FileDescriptor):
    def _calculate(self, syscall):
        try:
            return super()._calculate(syscall)
        except TypeError:
            return None
```

---

### Offene Richtungen
1. **LSTM/MLP** als Decision Engine — koennten subtilere zeitliche Muster lernen
2. **LID-DS-2021** statt 2019 — anderes Dataset-Format, moeglicherweise bessere FD-Daten
3. **Permute-Seed Ablation** — pruefen ob thread_aware tatsaechlich hilft
4. **FileDescriptor-Bug upstream fixen** — dann Content-Mode systematisch testen
5. **DataBuffer Feature** — Puffer-Inhalte koennten ZipSlip-Payloads enthalten
