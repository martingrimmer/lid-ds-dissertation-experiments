# P1 — Controlled Feature-Ablation Sweep (Ch8 "Adding Parameters")

Kontrollierter Sweep für die Dissertation (Ch8, Sektion 1 „Adding Parameters"):
**7 Konfigurationen × 10 Szenarien** auf LID-DS-2019, einheitliches Protokoll,
Per-Szenario-Logging — ersetzt die teils verrauschte autoresearch-Suche als
Evidenzbasis für die Ablationstabelle.

## Konfigurationen

| # | Datei | Branch A (n=2, SA w=40) | Branch B | Erwartung (Vorwissen) |
|---|-------|-------------------------|----------|------------------------|
| 2 | `p1_2_and_name_ret.py` | name+**ret** ← **ANKER** | name n=4 SA w=5 | **mean_DR 0.876696, CFP 0** (6+ Success-Rows) |
| 0 | `p1_0_stide5_baseline.py` | Single-branch STIDE name-only n=5 SA w=100 | — | ≈ Diss Ch7 conf. 8 (0.986 / 259.3), jetzt per-Szenario inkl. ZIP |
| 1 | `p1_1_and_name.py` | name-only | name n=4 SA w=5 | isoliert Rückgabewert-Effekt (vs. p1_2) |
| 3 | `p1_3_and_name_ret_mode.py` | name+ret+**mode** | name n=4 SA w=5 | = p1_2 (E10: Mode bringt nichts) |
| 4 | `p1_4_and_name_ret_uf.py` | name+ret+**unknownflags** | name n=4 SA w=5 | = p1_2 (E20) |
| 5 | `p1_5_and_name_flags.py` | name+**flags** | name n=4 SA w=5 | CFP>0, sustained FPs auf CVE-2014-0160 (E7) |
| 6 | `p1_6_and_name_fdcontent.py` | name+**fd-content** | name n=4 SA w=5 | ≈ p1_2, ZipSlip weiterhin blind (E13) |

Alle: thread-aware=True, `MaxScoreThreshold` je Branch, `AndDecider`.
**Bewusst nicht dabei:** TimeDelta (Crash E19 — kein Schluss aus einem Crash), W2V/AE-Engines.

## Durchführung

```bash
cd <repo-root>
EVAL_TIMEOUT=7200 MAX_CACHE_GB=24 bash autoresearch/p1/run_p1_sweep.sh
```

- Reihenfolge fest im Skript: **p1_2 zuerst** (Gate: muss 0.876696/CFP 0 exakt
  reproduzieren, sonst Abbruch — Protokoll/Umfeld stimmt dann nicht).
- `EPSILON=1.00` im Runner → kein Early-Abort; alle Runs laufen voll und landen als
  `success` in `autoresearch/results.tsv` (append-only, Deskription `"P1-sweep <name>: ..."`).
- Logs mit Per-Szenario-DR/CFP/F1: `autoresearch/p1/logs/<name>.log`.
- Referenz-Laufzeiten (MacBook Air M3, 16 GB): 2000–3400 s je Konfig → gesamt ~5–7 h.

## Nach dem Sweep

1. Anker prüfen (Gate-Ausgabe + `grep "P1-sweep" autoresearch/results.tsv`).
2. p1_0 gegen Diss Ch7 Tabelle (conf. 8) vergleichen; ZIP-Zeile im p1_0-Log extrahieren.
3. CVE-2012-2122-Diskrepanz klären (Profiling 0.890 vs. Runner 0.910): p1_2-Log entscheidet.
4. `git add autoresearch/results.tsv autoresearch/p1/logs && git commit && git push`.
