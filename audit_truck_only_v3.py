"""Independent objective audit of truck-only plans (no repository code is imported).

The UTDRP-DP objective of a truck-only plan is recomputed from the frozen instance file alone: Manhattan
distances between the depot (0, 0) and customer coordinates, travel times at the truck speed, waiting until the
window lower bound e_i, service times, departures at time zero, tardiness max(0, L_i - ell_i) weighted by the class
penalty pi_c, and truck cost per km (plus energy cost per minute of travel, zero in all instances). The plan is
also checked for single service of every customer, depot start and end, truck capacity, fleet size, the route-
duration limit, and the absence of drone service. The recomputed objective is compared with the objective stored
by the common evaluator and, for OR-Tools plans, with the routing objective.

Usage: python3 -I audit_truck_only_v3.py OUT.json
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import csv
import glob
import gzip
import json
import math
import sys
from pathlib import Path

RAW = ROOT / 'outputs' / 'full_m3_m4_m5_alns_720_frozen_20261106' / 'raw'
MANIFEST = ROOT / 'outputs' / 'final_m3_m4_m5_alns_720_semantics_corrected_20261113' / 'input_manifest.csv'
REPO = ROOT


def evaluate(inst, routes):
    cust = {c['node_id']: c for c in inst['customers']}
    xy = {0: (0.0, 0.0)}
    xy.update({c['node_id']: (c['x'], c['y']) for c in inst['customers']})
    trucks = {t['truck_id']: t for t in inst['trucks']}
    shift = float(inst['constants']['max_shift_minutes'])
    pen = inst['priority_penalties']
    issues, served = [], []
    truck_cost = tard_cost = 0.0
    tard = {'high': 0.0, 'medium': 0.0, 'low': 0.0}
    ontime_high = 0
    for t, route in routes.items():
        truck = trucks.get(int(t))
        if truck is None:
            issues.append(f'unknown truck {t}')
            continue
        route = [int(v) for v in route]
        if route[0] != 0 or route[-1] != 0:
            issues.append(f'truck {t} does not start and end at the depot')
        clock, km, load = 0.0, 0.0, 0.0
        for a, b in zip(route, route[1:]):
            d = abs(xy[a][0] - xy[b][0]) + abs(xy[a][1] - xy[b][1])
            km += d
            clock += d / truck['speed_kmph'] * 60.0
            truck_cost += truck['energy_cost_per_min'] * d / truck['speed_kmph'] * 60.0
            if b != 0:
                c = cust[b]
                clock = max(clock, float(c['lb']))
                late = max(0.0, clock - float(c['ub']))
                tard[c['priority']] += late
                tard_cost += pen[c['priority']] * late
                if c['priority'] == 'high' and clock <= float(c['ub']) + 1e-9:
                    ontime_high += 1
                clock += float(c['service_time_min'])
                load += float(c['demand_kg'])
                served.append(b)
        truck_cost += truck['cost_per_km'] * km
        if load > truck['capacity_kg'] + 1e-9:
            issues.append(f'truck {t} capacity')
        if len(route) > 2 and clock > shift + 1e-7:
            issues.append(f'truck {t} route duration {clock:.3f} > {shift}')
    if sorted(served) != sorted(cust):
        issues.append('coverage')
    return truck_cost + tard_cost, dict(truck_cost=truck_cost, tardiness_cost=tard_cost, hpt=tard['high'],
                                        ontime_high=ontime_high), issues


def summarize(rows, key):
    d = [abs(r['z_indep'] - r[key]) for r in rows if r.get(key) is not None]
    rel = [abs(r['z_indep'] - r[key]) / max(1.0, abs(r[key])) for r in rows if r.get(key) is not None]
    return dict(n=len(d), max_abs=max(d) if d else None, max_rel=max(rel) if rel else None)


def main():
    out = {}
    insts = {}

    def inst(iid):
        if iid not in insts:
            insts[iid] = json.load(open(RAW / f'{iid}.json'))
        return insts[iid]

    sets = {
        'M1 (common priority-aware backbone, 3 s)': (glob.glob(str(ROOT / 'outputs' / 'revision_v3' / 'backbones' / 'design' / 'S*.json')), 'pa'),
        'M1 (run records)': (glob.glob(str(ROOT / 'outputs' / 'revision_v3' / 'records' / '*__truck_backbone.json.gz')), 'gz'),
        'M8-T (truck-only ALNS, 72 instances)': (glob.glob(str(ROOT / 'outputs' / 'revision_v3' / 'records' / '*__alns_truck_only_guarded.json.gz')), 'gz'),
    }
    for name, (files, kind) in sets.items():
        rows = []
        for f in sorted(files):
            if kind == 'gz':
                r = json.load(gzip.open(f, 'rt'))
                routes = r['evaluated_solution']['truck_routes']
                drones = r['evaluated_solution'].get('u_drone') or []
                z_eval, z_rout, iid = r.get('objective'), r.get('routing_objective'), r['instance_id']
                active = [float(x['value']) >= 0.5 for x in drones] if isinstance(drones, list) else \
                         [float(v) >= 0.5 for v in drones.values()]
            else:
                r = json.load(open(f))
                routes, active = r['truck_routes'], []
                z_eval, z_rout, iid = r.get('objective'), r.get('routing_objective'), r['instance_id']
            z, comps, issues = evaluate(inst(iid), routes)
            if any(active):
                issues.append('drone service present')
            rows.append(dict(instance=iid, z_indep=z, z_eval=z_eval, z_routing=z_rout, issues=issues, **comps))
        out[name] = dict(plans=len(rows), plans_with_issues=sum(1 for r in rows if r['issues']),
                         issues=[(r['instance'], r['issues']) for r in rows if r['issues']][:10],
                         vs_evaluator=summarize(rows, 'z_eval'), vs_routing=summarize(rows, 'z_routing'),
                         mean_z=sum(r['z_indep'] for r in rows) / max(1, len(rows)),
                         ontime_high=sum(r['ontime_high'] for r in rows))
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    for k, v in out.items():
        print(k, json.dumps({a: b for a, b in v.items() if a != 'issues'}), v['issues'][:3])


if __name__ == '__main__':
    main()
