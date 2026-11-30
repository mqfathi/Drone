"""Validator-independent physical checks of all M2-M8 plans of the 720-instance study.

For every plan: battery reserve at every drone arrival, including the final depot return, with the
battery restored at executed swaps; parcel state (a delivery requires a loaded drone, a reload requires
an empty drone) and empty return to the depot; truck capacity including reloaded parcels; and no drone
visiting a node twice (per-drone single visit).

Usage: python3 -I physical_checks.py
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import sys
from collections import Counter

sys.path.insert(0, HERE_DIR)
from common import instance_ids, load_instance, load_record, evaluate_solution, _solution_from_final_payload  # noqa
from support_policy_sensitivity import physical_ok  # noqa: E402
from common import reload_weight, OUTDIR  # noqa: E402

METHODS = {'simple_drone': 'M2', 'paired_baseline': 'M3', 'no_unpairing': 'M4', 'nils': 'M5',
           'nils_no_local_search': 'M6', 'nils_no_perturbation': 'M7', 'feasibility_aware_alns': 'M8'}


def truck_load_ok(inst, sol):
    cmap = inst.customer_map()
    for t in inst.truck_ids():
        demand = sum(cmap[c].demand_kg for (tt, c), v in sol.u_truck.items() if tt == t and v >= 0.5)
        reloads = sum(reload_weight(inst, sol, k) for k, v in sol.z1.items() if k[2] == t and v > 0.5)
        if demand + reloads > inst.trucks[t - 1].capacity_kg + 1e-7:
            return False
    return True


def main():
    out = {code: Counter() for code in METHODS.values()}
    for iid in (instance_ids()[:int(sys.argv[1])] if len(sys.argv) > 1 else instance_ids()):
        inst = load_instance(iid)
        ratio = float(inst.metadata.get('battery_slack_ratio', 0.10))
        for m, code in METHODS.items():
            rec = load_record(iid, m)
            if 'evaluated_solution' not in rec:
                out[code]['missing'] += 1
                continue
            if rec.get('error_codes') or rec.get('architecture_violations'):
                out[code]['invalid_skipped'] += 1
                continue
            sol = _solution_from_final_payload(rec['evaluated_solution'])
            evaluate_solution(inst, sol)
            ok, why = physical_ok(inst, sol, ratio)
            out[code]['plans'] += 1
            out[code]['battery_parcel_fail'] += int(not ok)
            if not ok:
                out[code]['fail_' + why] += 1
            out[code]['truck_load_fail'] += int(not truck_load_ok(inst, sol))
            out[code]['repeated_drone_visit'] += int(any(
                len([x for x in r if x != 0]) != len({x for x in r if x != 0}) for r in sol.drone_routes.values()))
    json.dump({k: dict(v) for k, v in out.items()}, open(OUTDIR / 'physical_checks.json', 'w'), indent=1)
    for code, c in out.items():
        print(code, dict(c))


if __name__ == '__main__':
    main()
