"""Joint exhaustive check of swap placement across all drones (plans with greedy swaps)."""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import copy
import csv
import itertools
import sys

sys.path.insert(0, HERE_DIR)
from common import load_instance, load_record, _solution_from_final_payload, OUTDIR  # noqa: E402
from support_policy_sensitivity import minimal_swap_sets, apply_swaps, physical_ok, metrics  # noqa: E402

METHOD = {'M3': 'paired_baseline', 'M4': 'no_unpairing', 'M5': 'nils'}
rows = [r for r in csv.DictReader(open(OUTDIR / 'support_policy_sensitivity.csv')) if int(r['G_swaps']) > 0]
max_combo, checked, mismatches = 0, 0, []
for r in rows:
    inst = load_instance(r['instance'])
    ratio = float(inst.metadata.get('battery_slack_ratio', 0.10))
    base = _solution_from_final_payload(load_record(r['instance'], METHOD[r['method']])['evaluated_solution'])
    per = []
    for d in inst.drone_ids():
        route, events, sets = minimal_swap_sets(inst, base, d, ratio)
        if any(len(s) > 0 for s in sets) or any(v > 0.5 for k, v in base.z2.items() if k[1] == d):
            per.append((d, route, events, sets))
    combos = 1
    for _, _, _, s in per:
        combos *= max(1, len(s))
    max_combo = max(max_combo, combos)
    if combos > 200000:
        mismatches.append((r['instance'], r['method'], 'skipped', combos))
        continue
    best = float('inf')
    for choice in itertools.product(*[s for _, _, _, s in per]):
        cand = copy.deepcopy(base)
        for (d, route, events, _), s in zip(per, choice):
            apply_swaps(cand, d, route, events, s)
        if not physical_ok(inst, cand, ratio)[0]:
            continue
        best = min(best, metrics(inst, cand)[0])
    checked += 1
    if abs(best - float(r['O_obj'])) > 1e-6:
        mismatches.append((r['instance'], r['method'], best, float(r['O_obj'])))
print('plans checked', checked, 'of', len(rows), '| largest joint combination count', max_combo)
print('mismatches with coordinate-descent optimum:', mismatches)
