#!/usr/bin/env python3
"""Aggregate the paired boundary evaluation and compare it with archive v1.0.

Reads `results/chapter07/paired_parts/baseline__*.json` (written by
`tools/run_paired_boundaryfix.py`) and compares, per (scenario, config):

    warmup  == the attack-start boundary of the original run
    fixed   == the corrected boundary

Both variants are evaluated on the SAME trained model, so `warmup -> fixed` is
an exact measurement of the boundary correction (no training noise). In
addition, `warmup` is a control: for the deterministic algorithms it must equal
the values in `preboundaryfix/baseline_2019.json` (the original manuscript).
The v1.0 file also supplies missing encoding labels for the same configurations.

Outputs
-------
  results/chapter07/baseline_2019_paired.json    long format, one row per cell
  results/chapter07/baseline_2019_paired.tsv     same, tab separated
  <report path>                                  Markdown diff report

Usage
-----
  python3 tools/aggregate_paired_boundaryfix.py [--report PATH] [--quiet]
"""
import argparse
import glob
import json
import os
import statistics
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, 'results', 'chapter07')
PARTS = os.path.join(RESULTS, 'paired_parts')
MANUSCRIPT = os.path.join(RESULTS, 'preboundaryfix', 'baseline_2019.json')

VARIANTS = ('warmup', 'code', 'fixed', 'nosoft')
TOL = 1e-9


def _rows():
    """One row per (scenario, config_id) with all four variants."""
    manuscript = {}
    if os.path.exists(MANUSCRIPT):
        for d in json.load(open(MANUSCRIPT)):
            manuscript[(d['scenario'], d['config_id'])] = d

    rows, skipped = [], []
    for path in sorted(glob.glob(os.path.join(PARTS, 'baseline__*.json'))):
        if '.spec.' in path or '.partial.' in path:
            continue          # laufende Unit bzw. Zwischenstand
        try:
            part = json.load(open(path))
        except Exception as exc:                     # noqa: BLE001
            skipped.append((os.path.basename(path), str(exc)))
            continue
        for entry in part['results']:
            key = (part['scenario'], entry['config_id'])
            row = {
                'scenario': part['scenario'],
                'group': part['group'],
                'algo': part['algo'],
                'thread_aware': part['thread_aware'],
                'config_id': entry['config_id'],
                'ngram_length': entry['ngram_length'],
                'window_length': entry['window_length'],
                'train_s': entry['train_s'],
                'detect_s': entry['detect_s'],
            }
            for name in VARIANTS:
                v = entry['variants'][name]
                # CFP of the dissertation = normal + exploits
                # (see code/a1_appendix_tables.py:100); cfp_normal alone is
                # boundary-independent by construction, cfp_exploits is not.
                row[name] = {
                    'dr': v['detection_rate'],
                    'cfp': v['cfp_normal'] + v['cfp_exploits'],
                    'cfp_normal': v['cfp_normal'],
                    'cfp_exploits': v['cfp_exploits'],
                    'fp': v['false_positives'],
                    'tp': v['true_positives'],
                    'alarms': v['alarm_count'],
                    'tn': v['true_negatives'],
                    'fn': v['false_negatives'],
                    'exploit_count': v['exploit_count'],
                }
            m = manuscript.get(key)
            if m:
                row['manuscript'] = {
                    'dr': m['detection_rate'],
                    'cfp': (m['consecutive_false_positives_normal']
                            + m['consecutive_false_positives_exploits']),
                    'cfp_normal': m['consecutive_false_positives_normal'],
                    'cfp_exploits': m['consecutive_false_positives_exploits'],
                    'fp': m['false_positives'],
                    'tp': m['true_positives'],
                }
                row['model_reproduced'] = (
                    abs(m['detection_rate'] - row['warmup']['dr']) < TOL
                    and m['consecutive_false_positives_normal'] == row['warmup']['cfp_normal']
                    and m['consecutive_false_positives_exploits'] == row['warmup']['cfp_exploits']
                    and m['false_positives'] == row['warmup']['fp'])
            else:
                row['manuscript'] = None
                row['model_reproduced'] = None
            # a detector that never raises an alarm carries no boundary signal
            row['degenerate'] = row['warmup']['alarms'] == 0 and row['fixed']['alarms'] == 0
            row['d_dr'] = row['fixed']['dr'] - row['warmup']['dr']
            row['d_cfp'] = row['fixed']['cfp'] - row['warmup']['cfp']
            # Earlier work units omitted this label. Check the configuration
            # before using v1.0 metadata. Never substitute a measured score.
            if not entry.get('encoding'):
                fields = ('algo', 'ngram_length', 'window_length', 'thread_aware')
                if not m or any(m[k] != row[k] for k in fields) or not m.get('encoding'):
                    raise ValueError(f'No matching encoding metadata for {key}')
            row['encoding'] = entry.get('encoding') or m['encoding']
            rows.append(row)
    return rows, skipped


def _markdown(rows, skipped, total_units_done, total_units):
    out = []
    w = out.append
    w('# Boundary-Fix: gepaarte Auswertung (warmup vs. fixed)')
    w('')
    w(f'Erzeugt: {time.strftime("%Y-%m-%d %H:%M")}  |  '
      f'Units: **{total_units_done}/{total_units}**  |  Zellen: {len(rows)}')
    w('')
    w('Jede Zeile stammt aus **einem** trainierten Modell: `warmup` (alte Grenze) und '
      '`fixed` (korrigierte Grenze) sind zwei Auswertungen desselben Entscheidungsstroms. '
      'Das Delta ist damit frei von Trainingsrauschen.')
    w('')
    w('CFP = `consecutive_false_positives_normal` + `..._exploits` (Definition der '
      'Dissertation, `code/a1_appendix_tables.py`). Der normal-Anteil ist per Konstruktion '
      'grenzunabhängig (Normal-Recordings haben keinen Angriffsbeginn); messbar ist der '
      'exploits-Anteil.')
    w('')

    # -- Modell-Reproduktion ------------------------------------------------
    w('## 1. Kontrolle: reproduziert das Modell den Manuskript-Lauf?')
    w('')
    w('`warmup` wird mit `preboundaryfix/baseline_2019.json` (v1.0) verglichen. Wo das nicht '
      'gelingt, driftet das Modell (Umgebung/Hardware), nicht die Grenze.')
    w('')
    w('| Algorithmus | TI | Zellen | reproduziert | Drift |')
    w('|---|---|---|---|---|')
    by = {}
    for r in rows:
        if r['model_reproduced'] is None:
            continue
        key = (r['algo'], r['thread_aware'])
        n, ok = by.get(key, (0, 0))
        by[key] = (n + 1, ok + (1 if r['model_reproduced'] else 0))
    tot_n = tot_ok = 0
    for (algo, ta), (n, ok) in sorted(by.items()):
        tot_n += n
        tot_ok += ok
        flag = '' if ok == n else '  **!!**'
        w(f'| {algo} | {"yes" if ta else "no"} | {n} | {ok} | {n - ok}{flag} |')
    w(f'| **Summe** | | **{tot_n}** | **{tot_ok}** | **{tot_n - tot_ok}** |')
    w('')

    # -- Delta je Algorithmus ----------------------------------------------
    w('## 2. Wirkung der Grenzkorrektur je Algorithmus')
    w('')
    w('Nur reproduzierte Zellen (siehe 1.) — sonst mischt sich Modell-Drift ins Delta.')
    w('')
    w('| Algorithmus | TI | Zellen | DR gleich | DR geändert | Ø ΔDR | Ø ΔCFP | CFP gestiegen |')
    w('|---|---|---|---|---|---|---|---|')
    agg = {}
    for r in rows:
        if not r['model_reproduced']:
            continue
        agg.setdefault((r['algo'], r['thread_aware']), []).append(r)
    for (algo, ta), rs in sorted(agg.items()):
        same = sum(1 for r in rs if abs(r['d_dr']) < TOL)
        ddr = statistics.mean(r['d_dr'] for r in rs)
        dcfp = statistics.mean(r['d_cfp'] for r in rs)
        up = sum(1 for r in rs if r['d_cfp'] > 0)
        w(f'| {algo} | {"yes" if ta else "no"} | {len(rs)} | {same} | '
          f'{len(rs) - same} | {ddr:+.4f} | {dcfp:+.1f} | {up} |')
    w('')

    # -- Zellen, die sich im DR bewegen ------------------------------------
    changed = [r for r in rows if not r['degenerate'] and abs(r['d_dr']) > TOL]
    w('## 3. Zellen mit geänderter Detection Rate')
    w('')
    if changed:
        w('| Szenario | Algo | TI | cfg | n | w | DR alt | DR neu | ΔDR | CFP alt | CFP neu |')
        w('|---|---|---|---|---|---|---|---|---|---|---|')
        for r in sorted(changed, key=lambda r: (r['algo'], r['scenario'], r['config_id'])):
            w(f"| {r['scenario']} | {r['algo']} | {'y' if r['thread_aware'] else 'n'} | "
              f"{r['config_id']} | {r['ngram_length']} | {r['window_length']} | "
              f"{r['warmup']['dr']:.4f} | {r['fixed']['dr']:.4f} | {r['d_dr']:+.4f} | "
              f"{r['warmup']['cfp']} | {r['fixed']['cfp']} |")
    else:
        w('_keine_')
    w('')

    # -- degenerierte Detektoren -------------------------------------------
    degen = [r for r in rows if r['degenerate']]
    w('## 4. Degenerierte Detektoren (kein einziger Alarm, Δ nicht interpretierbar)')
    w('')
    if degen:
        w('| Szenario | Algo | TI | cfg | n | w | DR (Manuskript) |')
        w('|---|---|---|---|---|---|---|')
        for r in sorted(degen, key=lambda r: (r['algo'], r['scenario'], r['config_id'])):
            m = r['manuscript']['dr'] if r['manuscript'] else float('nan')
            w(f"| {r['scenario']} | {r['algo']} | {'y' if r['thread_aware'] else 'n'} | "
              f"{r['config_id']} | {r['ngram_length']} | {r['window_length']} | {m:.4f} |")
        w('')
        w('Diese Zellen liefern kein Grenz-Signal: das Modell alarmiert nie, weil '
          '`MaxScoreThreshold` die Schwelle auf den Maximal-Score der Validierungsdaten '
          'legt und das Modell dort auf ~1.0 überfittet. Kein Effekt des Fixes.')
    else:
        w('_keine_')
    w('')

    # -- Modell-Drift -------------------------------------------------------
    drift = [r for r in rows if r['model_reproduced'] is False]
    w('## 5. Modell-Drift (warmup ≠ Manuskript)')
    w('')
    if drift:
        w('| Szenario | Algo | TI | cfg | DR Manuskript | DR warmup | CFP Manuskript | CFP warmup |')
        w('|---|---|---|---|---|---|---|---|')
        for r in sorted(drift, key=lambda r: (r['algo'], r['scenario'], r['config_id'])):
            m = r['manuscript']
            w(f"| {r['scenario']} | {r['algo']} | {'y' if r['thread_aware'] else 'n'} | "
              f"{r['config_id']} | {m['dr']:.4f} | {r['warmup']['dr']:.4f} | "
              f"{m['cfp']} | {r['warmup']['cfp']} |")
        w('')
        w('Für diese Zellen ist nur das **Delta** übertragbar, nicht der Absolutwert: '
          'die Modelle sind in dieser Umgebung andere als im Manuskript-Lauf.')
    else:
        w('_keine_')
    w('')

    if skipped:
        w('## 6. Unlesbare Parts')
        w('')
        for name, err in skipped:
            w(f'- `{name}`: {err}')
        w('')
    return '\n'.join(out)


def _write_baseline_json(rows, variant='fixed'):
    """Rebuild results/chapter07/baseline_2019.json from the paired parts.

    `run_ablation_boundaryfix.py` and `run_p1_boundaryfix.py` compare their results
    against this file. The original one was produced before the boundary fix (it
    lives in `preboundaryfix/` now), so the ablation would compare against the
    wrong state. Schema and derived metrics mirror
    `algorithms/performance_measurement.py:get_results()`.
    """
    out = []
    for r in sorted(rows, key=lambda r: (r['scenario'], r['config_id'])):
        v = r[variant]
        alarms, exploits = v['alarms'], v['exploit_count']
        cfp_n, cfp_e = v['cfp_normal'], v['cfp_exploits']
        dr = v['dr']
        prec_cfa = alarms / (alarms + cfp_n + cfp_e) if (alarms + cfp_n + cfp_e) else 0
        prec_sys = alarms / (alarms + v['fp']) if (alarms + v['fp']) else 0
        f1 = (2 * prec_cfa * dr / (prec_cfa + dr)) if (prec_cfa + dr) else 0
        out.append({
            'false_positives': v['fp'],
            'true_positives': v['tp'],
            'true_negatives': v['tn'],
            'false_negatives': v['fn'],
            'correct_alarm_count': alarms,
            'exploit_count': exploits,
            'detection_rate': dr,
            'consecutive_false_positives_normal': cfp_n,
            'consecutive_false_positives_exploits': cfp_e,
            'recall': dr,
            'precision_with_cfa': prec_cfa,
            'precision_with_syscalls': prec_sys,
            'f1_cfa': f1,
            'scenario': r['scenario'],
            'ngram_length': r['ngram_length'],
            'window_length': r['window_length'],
            'thread_aware': r['thread_aware'],
            'config_id': r['config_id'],
            'algo': r['algo'],
            'encoding': r['encoding'],
        })
    path = os.path.join(RESULTS, 'baseline_2019.json')
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, path)
    return path, len(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', default=os.path.join(RESULTS, 'boundaryfix_paired_report.md'))
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--write-baseline', action='store_true',
                    help='rebuild results/chapter07/baseline_2019.json from the '
                         'fixed variant (needed by the ablation/P1 runners)')
    args = ap.parse_args()

    rows, skipped = _rows()
    if not rows:
        raise SystemExit('keine paired_parts gefunden')

    json_path = os.path.join(RESULTS, 'baseline_2019_paired.json')
    tsv_path = os.path.join(RESULTS, 'baseline_2019_paired.tsv')
    with open(json_path, 'w') as f:
        json.dump(rows, f, indent=1)

    cols = ['scenario', 'config_id', 'algo', 'thread_aware', 'ngram_length', 'window_length']
    cols += [f'{v}_{k}' for v in VARIANTS
             for k in ('dr', 'cfp', 'cfp_normal', 'cfp_exploits', 'fp', 'tp')]
    cols += ['manuscript_dr', 'manuscript_cfp', 'manuscript_cfp_normal',
             'd_dr', 'd_cfp',
             'model_reproduced', 'degenerate']
    with open(tsv_path, 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for r in rows:
            vals = [str(r[c]) for c in cols[:6]]
            for v in VARIANTS:
                vals += [f"{r[v]['dr']:.6f}", str(r[v]['cfp']),
                         str(r[v]['cfp_normal']), str(r[v]['cfp_exploits']),
                         str(r[v]['fp']), str(r[v]['tp'])]
            m = r['manuscript'] or {}
            vals += [f"{m.get('dr', float('nan')):.6f}", str(m.get('cfp', '')),
                     str(m.get('cfp_normal', '')),
                     f"{r['d_dr']:+.6f}", f"{r['d_cfp']:+d}",
                     str(r['model_reproduced']), str(r['degenerate'])]
            f.write('\t'.join(vals) + '\n')

    if args.write_baseline:
        path, n = _write_baseline_json(rows, 'fixed')
        print(f'baseline_2019.json rebuilt from {n} paired cells: {path}')

    units_done = len({r['group'] + '__' + r['scenario'] for r in rows})
    report = _markdown(rows, skipped, units_done, 140)
    with open(args.report, 'w') as f:
        f.write(report + '\n')

    if not args.quiet:
        print(report)
    print(f'\njson:   {json_path}\ntsv:    {tsv_path}\nreport: {args.report}')


if __name__ == '__main__':
    main()
