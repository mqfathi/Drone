"""Diagnostic gate for the revised design (criteria fixed before the gate run).

G1  every plan of every method passes the validator and the architecture check, and no run raised an exception;
G2  Z(M3..M7) <= Z(M1 backbone) on every instance (incumbent preservation);
G3  repaired M8: every run completes at least one multi-customer repair, every size has runs that accept moves
    and runs that accept improving moves, and operator weights move away from their initial value of one;
G4  drone energy of the evaluated plans equals an independent recomputation with parcel-specific power;
G5  on the exact-test instances, the MILP with the best M5 plan fixed reproduces the evaluator objective and the
    battery trajectory (read from outputs/revision_v3/exact/validate_*.json);
plus a runtime projection for the definitive run and the guarded 2-opt sensitivity arm (reported, not gating).

Usage: python3 -I gate_check.py GATE_OUT_DIR
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import glob
import gzip
import json
import math
import sys
from collections import defaultdict

sys.path.insert(0, str(ROOT))
from src.distance_utils import euclidean_distance  # noqa: E402
from src.energy import aerodynamic_power_w  # noqa: E402
from src.instance_generator import load_instance_json  # noqa: E402

RAW = str(ROOT / 'outputs' / 'full_m3_m4_m5_alns_720_frozen_20261106' / 'raw') + '/'
CODES = {'truck_backbone': 'M1', 'simple_drone': 'M2', 'paired_baseline': 'M3', 'no_unpairing': 'M4', 'nils': 'M5',
         'nils_no_local_search': 'M6', 'nils_no_perturbation': 'M7', 'feasibility_aware_alns': 'M8',
         'nils_guarded': 'M5-G', 'paired_baseline_guarded': 'M3-G', 'no_unpairing_guarded': 'M4-G',
         'nils_no_perturbation_guarded': 'M7-G', 'alns_truck_only': 'M8-T', 'alns_time_matched': 'M8-E',
         'feasibility_aware_alns_guarded': 'M8-G', 'alns_truck_only_guarded': 'M8-T-G',
         'alns_time_matched_guarded': 'M8-E-G'}


def independent_energy_ok(inst, sol):
    """Recompute every drone leg energy from scratch and compare with the battery trajectory rules."""
    worst = 0.0
    cmap = {c.node_id: c for c in inst.customers}
    xy = {0: (0.0, 0.0)}
    xy.update({c.node_id: (c.x, c.y) for c in inst.customers})
    for d, route in sol['drone_routes'].items():
        route = [int(x) for x in route]
        if len(route) <= 2:
            continue
        dr = inst.drones[int(d) - 1]
        def active(name):
            return [tuple(int(x) for x in item['key']) for item in sol.get(name, []) if float(item['value']) > 0.5]
        services = {c for dd, c in active('u_drone') if dd == int(d)}
        reloads = {n for n, dd, t in active('z1') if dd == int(d)}
        swaps = {n for n, dd, t in active('z2') if dd == int(d)}
        p0 = aerodynamic_power_w(dr.speed_kmph, dr.curb_weight_kg)
        pbar = aerodynamic_power_w(dr.speed_kmph, dr.curb_weight_kg + dr.parcel_weight_kg)
        loaded, battery, low = True, dr.max_battery_wh, dr.max_battery_wh
        for k in range(1, len(route)):
            a, b = route[k - 1], route[k]
            minutes = math.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1]) / dr.speed_kmph * 60.0
            if loaded:
                parcel = next(x for x in route[k:] if x in services)
                q = cmap[parcel].demand_kg
                rate = dr.energy_per_min_when_empty + (dr.energy_per_min_when_loaded - dr.energy_per_min_when_empty) * (
                    aerodynamic_power_w(dr.speed_kmph, dr.curb_weight_kg + q) - p0) / (pbar - p0)
            else:
                rate = dr.energy_per_min_when_empty
            battery -= rate * minutes
            low = min(low, battery)
            if b in services:
                loaded = False
            if b in reloads:
                loaded = True
            if b in swaps:
                battery = dr.max_battery_wh
        worst = min(worst, low - 0.10 * dr.max_battery_wh)
    return worst >= -1e-6, worst


def main():
    out = sys.argv[1]
    R = defaultdict(dict)
    for f in glob.glob(f'{out}/records/*.json.gz'):
        r = json.load(gzip.open(f, 'rt'))
        R[r['instance_id']][CODES[r['method']]] = r
    res = {'instances': len(R)}
    g1 = [(i, m, r.get('error_codes'), r.get('architecture_violations'), r.get('exception'))
          for i, mm in R.items() for m, r in mm.items()
          if r.get('exception') or r.get('error_codes') or r.get('architecture_violations')]
    res['G1_failures'] = g1
    g2 = [(i, m, r['objective'], mm['M1']['objective']) for i, mm in R.items() for m, r in mm.items()
          if m in ('M3', 'M4', 'M5', 'M6', 'M7', 'M3-G', 'M4-G', 'M5-G', 'M7-G') and 'objective' in r
          and r['objective'] > mm['M1']['objective'] + 1e-9]
    res['G2_failures'] = g2
    by_n = defaultdict(list)
    alns_variants = {}
    for variant in ('M8-T', 'M8-E'):
        rows = [mm[variant] for mm in R.values() if variant in mm and 'raw_components' in mm[variant]]
        alns_variants[variant] = [dict(n=r['n'], repairs=r['raw_components'].get('alns_repairs_completed', 0),
                                       accepted=r['raw_components'].get('alns_accepted_moves', 0),
                                       improving=r['raw_components'].get('improving_moves_accepted', 0),
                                       iterations=r['raw_components'].get('iterations', 0),
                                       runtime=r['runtime_seconds'], budget=r.get('time_budget_seconds'))
                                  for r in rows]
    res['alns_variants'] = alns_variants
    for i, mm in R.items():
        if 'M8' in mm and 'raw_components' in mm['M8']:
            c = mm['M8']['raw_components']
            by_n[mm['M8']['n']].append(dict(
                repairs=c.get('alns_repairs_completed', 0), accepted=c.get('alns_accepted_moves', 0),
                improving=c.get('improving_moves_accepted', 0), iterations=c.get('iterations', 0),
                weights_moved=any(abs(v - 1.0) > 1e-9 for k, v in c.items() if k.startswith('alns_weight_')),
                runtime=mm['M8']['runtime_seconds']))
    res['G3_by_size'] = {n: dict(runs=len(v), min_repairs=min(x['repairs'] for x in v),
                                 runs_accepting=sum(x['accepted'] > 0 for x in v),
                                 runs_improving=sum(x['improving'] > 0 for x in v),
                                 runs_weights_moved=sum(x['weights_moved'] for x in v),
                                 mean_iterations=sum(x['iterations'] for x in v) / len(v),
                                 mean_runtime=sum(x['runtime'] for x in v) / len(v)) for n, v in sorted(by_n.items())}
    res['G3_pass'] = all(s['min_repairs'] > 0 and s['runs_accepting'] > 0 and s['runs_improving'] > 0
                         and s['runs_weights_moved'] > 0 for s in res['G3_by_size'].values())
    g4 = []
    for i, mm in R.items():
        inst = load_instance_json(RAW + f'{i}.json')
        for m, r in mm.items():
            if 'evaluated_solution' in r and not r.get('error_codes'):
                ok, worst = independent_energy_ok(inst, r['evaluated_solution'])
                if not ok:
                    g4.append((i, m, worst))
    res['G4_failures'] = g4
    g5 = []
    for f in sorted(glob.glob(str(ROOT / 'outputs' / 'revision_v3' / 'exact') + '/validate_*.json')):
        v = json.load(open(f))
        g5.append((v['instance'], v.get('abs_diff'), v.get('battery_max_abs_diff_wh'), v.get('milp_fixed_status')))
    res['G5'] = g5
    res['G5_pass'] = bool(g5) and all(a is not None and a <= 1e-6 * 10 and (b or 0) <= 1e-6 and s == 'optimal'
                                      for _, a, b, s in g5)
    # runtime projection: mean runtime per method and size, scaled to the 720-instance design
    sizes = {15: 230, 50: 210, 75: 90, 100: 190}
    rt = defaultdict(list)
    for i, mm in R.items():
        for m, r in mm.items():
            if m != 'M1' and 'runtime_seconds' in r:
                rt[(m, r['n'])].append(r['runtime_seconds'])
    proj = {}
    for m in ('M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M3-G', 'M4-G', 'M5-G', 'M7-G', 'M8-E'):
        proj[m] = sum(sizes[n] * (sum(rt[(m, n)]) / len(rt[(m, n)])) for n in sizes if rt.get((m, n))) / 3600.0
    # M8-T on one replicate per scenario class (23, 21, 9, and 19 classes by size); sizes without a gate run use
    # the M8 runtime of that size
    classes = {15: 23, 50: 21, 75: 9, 100: 19}
    proj['M8-T (72 classes)'] = sum(classes[n] * (sum(rt[('M8-T', n)]) / len(rt[('M8-T', n)]) if rt.get(('M8-T', n))
                                                  else sum(rt[('M8', n)]) / max(1, len(rt[('M8', n)])))
                                    for n in classes) / 3600.0
    res['projected_cpu_hours'] = proj
    res['projected_cpu_hours_total'] = sum(proj.values())
    # guarded 2-opt sensitivity
    res['guarded'] = {}
    for base in ('M3', 'M4', 'M5', 'M7'):
        g = base + '-G'
        pairs = [(mm[base]['objective'], mm[g]['objective'], mm['M1']['objective'], mm['M6']['objective'])
                 for mm in R.values() if base in mm and g in mm and 'objective' in mm[base] and 'objective' in mm[g]]
        if not pairs:
            continue
        res['guarded'][base] = dict(
            pairs=len(pairs), guarded_better=sum(gz < z - 1e-9 for z, gz, _, _ in pairs),
            guarded_worse=sum(gz > z + 1e-9 for z, gz, _, _ in pairs),
            unguarded_below_backbone=sum(z < b - 1e-9 for z, _, b, _ in pairs),
            guarded_below_backbone=sum(gz < b - 1e-9 for _, gz, b, _ in pairs),
            mean_index_unguarded=100.0 * sum(z / b for z, _, b, _ in pairs) / len(pairs),
            mean_index_guarded=100.0 * sum(gz / b for _, gz, b, _ in pairs) / len(pairs),
            mean_index_m6=100.0 * sum(m6 / b for _, _, b, m6 in pairs) / len(pairs))
    res['gate_pass'] = (not g1 and not g2 and res['G3_pass'] and not g4 and res['G5_pass'])
    json.dump(res, open(f'{out}/gate_result.json', 'w'), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str)[:6000])


if __name__ == '__main__':
    main()
