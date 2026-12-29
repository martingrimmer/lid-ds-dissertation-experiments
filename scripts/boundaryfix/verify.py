#!/usr/bin/env python3
"""Rebuild the v1.1 tables from archived parts, without a dataset or framework."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / 'results'
ARCHIVE = RESULTS / 'boundaryfix'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, path):
    """Allow only rounding differences in floating-point arithmetic across systems."""
    require(type(actual) is type(expected), f'{path}: wrong type')
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f'{path}: keys differ')
        for key in expected:
            compare(actual[key], expected[key], f'{path}.{key}')
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f'{path}: lengths differ')
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f'{path}[{i}]')
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=1e-14, abs_tol=1e-14),
                f'{path}: {actual} != {expected}')
    else:
        require(actual == expected, f'{path}: {actual} != {expected}')


def check_parts():
    scenarios = {r['scenario'] for r in load(RESULTS / 'baseline_2019.json')}
    require(len(scenarios) == 10, 'Expected ten v1.0 scenarios')
    paired = sorted((ARCHIVE / 'paired_parts').glob('*.json'))
    parts = ARCHIVE / 'boundaryfix_parts'
    ablation = sorted(parts.glob('ablation__*.json'))
    p1 = sorted(parts.glob('p1_*.json'))
    require((len(paired), len(ablation), len(p1)) == (140, 120, 70), 'Unexpected part counts')
    cells = []
    for path in paired:
        part = load(path)
        require(path.stem == part['wuid'], f'{path.name}: inconsistent work unit')
        for row in part['results']:
            require(row['scenario'] == part['scenario'], f'{path.name}: inconsistent scenario')
            cells.append((row['config_id'], row['scenario']))
            variants = row['variants']
            require(set(variants) == {'warmup', 'code', 'fixed', 'nosoft'}, path.name)
            require(variants['code'] == variants['fixed'], f'{path.name}: code != fixed')
    require(len(cells) == 220 and set(cells) == {(i, s) for i in range(1, 23) for s in scenarios},
            'Incomplete or duplicate baseline cells')
    permutations = [(r['config_id'], r['scenario'], r['permute_seed'])
                    for path in ablation for r in load(path)]
    expected = {(i, s, seed) for i in (1, 9, 2, 8, 11, 3) for s in scenarios
                for seed in (42, 123, 456, 789)}
    require(len(permutations) == 240 and set(permutations) == expected,
            'Incomplete or duplicate permutation cells')
    trials = [load(path) for path in p1]
    require({(r['p1_id'], r['scenario']) for r in trials} ==
            {(f'p1_{i}', s) for i in range(7) for s in scenarios}, 'Incomplete P1 sweep')
    print('Verified 220 paired cells (code = fixed), 240 permutations and 70 P1 trials.')


def rebuild(root):
    # The original aggregators expect the framework's directory layout.
    work = root / 'results' / 'chapter07'
    old = work / 'preboundaryfix'
    old.mkdir(parents=True)
    shutil.copyfile(RESULTS / 'baseline_2019.json', old / 'baseline_2019.json')
    for name in ('paired_parts', 'boundaryfix_parts'):
        shutil.copytree(ARCHIVE / name, work / name)
    tools = root / 'tools'
    tools.mkdir()
    commands = [('aggregate_paired_boundaryfix.py', '--write-baseline', '--quiet'),
                ('run_ablation_boundaryfix.py', '--base', '.', '--aggregate-only'),
                ('run_p1_boundaryfix.py', '--base', '.', '--aggregate-only')]
    for name, *args in commands:
        shutil.copyfile(HERE / name, tools / name)
        subprocess.run([sys.executable, str(tools / name), *args], cwd=root,
                       stdout=subprocess.DEVNULL, check=True)
    for name in ('baseline_2019.json', 'baseline_2019_paired.json',
                 'ablation_boundaryfix.json', 'p1_boundaryfix.json'):
        compare(load(work / name), load(ARCHIVE / name), name)
    tsv = 'baseline_2019_paired.tsv'
    require((work / tsv).read_text() == (ARCHIVE / tsv).read_text(), f'{tsv} differs')
    print('All four JSON aggregates and the paired TSV match the archive.')


if __name__ == '__main__':
    check_parts()
    with tempfile.TemporaryDirectory() as tmp:
        rebuild(Path(tmp))
