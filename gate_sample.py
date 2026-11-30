"""Predetermined diagnostic sample (fixed before any revised method was run).

For each size n in {15, 50, 75, 100}, the first-replication instances (R01) are scanned in ascending scenario
order, and an instance is selected if it covers a level of eligible share, endurance, or priority profile that is
not yet covered at that size; the scan stops when all 2 + 3 + 4 levels are covered.

Usage: python3 -I gate_sample.py
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import csv
import json

M = str(ROOT / 'outputs' / 'final_m3_m4_m5_alns_720_semantics_corrected_20261113' / 'input_manifest.csv')
rows = [r for r in csv.DictReader(open(M)) if r['instance_id'].endswith('_R01')]
rows.sort(key=lambda r: r['scenario_id'])
sample = []
for n in ('15', '50', '75', '100'):
    need = {('e', '0.25'), ('e', '0.75'), ('d', 'low'), ('d', 'medium'), ('d', 'high'),
            ('p', 'base'), ('p', 'flat'), ('p', 'moderate'), ('p', 'strict')}
    for r in rows:
        if r['n'] != n:
            continue
        levels = {('e', r['eligible_share_target']), ('d', r['endurance_level']), ('p', r['priority_weight_profile'])}
        if levels & need:
            sample.append(r['instance_id'])
            need -= levels
        if not need:
            break
    assert not need, (n, need)
print(len(sample), ','.join(sample))
json.dump(sample, open(str(ROOT / 'outputs' / 'revision_v3' / 'gate_sample.json'), 'w'))
