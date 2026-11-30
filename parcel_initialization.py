"""Empty-departure alternative for each active drone whose route visits a rendezvous before its
first delivery: depart empty, load the first parcel at a pre-delivery rendezvous (best choice), use
the best inclusion-minimal swap set; all other drones keep the support decisions of the plan."""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import copy
import csv
import statistics as st
import sys

sys.path.insert(0, HERE_DIR)
from common import instance_ids, load_instance, load_record, evaluate_solution, _solution_from_final_payload  # noqa
import support_full_optimization as S  # noqa

rows = []
for iid in instance_ids():
    inst = load_instance(iid)
    ratio = float(inst.metadata.get('battery_slack_ratio', 0.10))
    for m, code in (('paired_baseline', 'M3'), ('no_unpairing', 'M4'), ('nils', 'M5')):
        base = _solution_from_final_payload(load_record(iid, m)['evaluated_solution'])
        choices, structs = {}, {}
        for d in inst.drone_ids():
            route, events, svc_pos, rv_pos = S.drone_struct(base, d)
            if svc_pos:
                o, a = S.options_and_implemented(base, route, events, svc_pos, rv_pos)
                choices[d] = (route, a)
                structs[d] = (route, events, svc_pos, rv_pos, o, a)
        g = S.score(inst, copy.deepcopy(base), choices)
        for d, (route, events, svc_pos, rv_pos, o, a) in structs.items():
            if len(o[0]) < 2:
                continue
            budget = (1.0 - ratio) * float(inst.drones[d - 1].max_battery_wh) + 1e-7
            best, load_blocked, n_feasible, shift_blocked = None, 0, 0, 0
            for p in o[0][1:]:
                choice = (p,) + tuple(a[1:])
                energies, _ = S.profile(inst, d, route, svc_pos, choice)
                if energies is None:
                    continue
                for swaps in S.minimal_sets(energies, rv_pos, len(route), budget):
                    cand = copy.deepcopy(base)
                    S.set_support(cand, d, route, events, choice, swaps)
                    if not S.truck_load_ok(inst, cand):
                        load_blocked += 1
                        continue
                    trial = dict(choices)
                    trial[d] = (route, choice)
                    val = S.score(inst, cand, trial)
                    if not S.shift_ok(cand, float(inst.constants.max_shift_minutes) + 1e-7):
                        shift_blocked += 1
                        continue
                    n_feasible += 1
                    if best is None or val[0] < best[0]:
                        best = val
            rows.append(dict(instance=iid, method=code, drone=d, G=g[0], best_empty=(best[0] if best else ''),
                             G_hpt=g[1], E_hpt=(best[1] if best else ''), feasible=n_feasible, load_blocked=load_blocked,
                             shift_blocked=shift_blocked))
with open(S.OUTDIR / 'parcel_initialization.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for code in ('M3', 'M4', 'M5'):
    sub = [r for r in rows if r['method'] == code]
    feas = [r for r in sub if r['best_empty'] != '']
    worse = [r for r in feas if r['best_empty'] > r['G'] + 1e-9]
    equal = [r for r in feas if abs(r['best_empty'] - r['G']) <= 1e-9]
    better = [r for r in feas if r['best_empty'] < r['G'] - 1e-9]
    pct = [100 * (r['best_empty'] - r['G']) / r['G'] for r in feas if r['G'] > 0]
    print(code, 'drones with alternative', len(sub), 'feasible', len(feas), 'worse', len(worse), 'equal', len(equal),
          'better', len(better), 'load-blocked candidates', sum(r['load_blocked'] for r in sub),
          'mean pct', round(st.mean(pct), 4), 'median pct', round(st.median(pct), 4), 'max pct', round(max(pct), 4))
