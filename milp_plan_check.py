"""Independent physical check of the decoded MILP plans (support decisions as chosen by the MILP).

For each SCIP solution: rebuild the heuristic representation of the plan, then recompute every drone leg with the
parcel-specific power of the parcel carried, apply the MILP's own reloads and swaps (battery restored to capacity
at a swap), and check the reserve on every arrival, including the final depot return, the single-parcel state
(loaded before every drone delivery, empty on the final return), and truck capacity with the transferred parcels.
Also reports the support deviations from the heuristics' lazy-swap convention flagged by the validator.

Usage: python3 -I milp_plan_check.py OUT.json
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import sys
from pathlib import Path

sys.path.insert(0, HERE_DIR)
sys.path.insert(0, str(ROOT))
import exact_benchmark2 as X  # noqa: E402
import utdrp_milp as U  # noqa: E402
from src.drone_state import _leg_energy, parcel_weight, next_served_customer  # noqa: E402

OUT = ROOT / 'outputs' / 'revision_v3' / 'exact'
TOL = 1e-6


def check(name):
    res = json.load(open(OUT / f'solve_scip_{name}.json'))
    if 'plan' not in res:
        return None
    inst = X.load(name)
    m = U.build(inst, backend='SCIP')
    plan = {k: {tuple(x) if isinstance(x, list) else x for x in v} for k, v in res['plan'].items()}
    sol = X.heuristic_solution_from_plan(inst, m, plan)
    worst, parcel_ok = float('inf'), True
    for d in inst.drone_ids():
        route = [int(x) for x in sol.drone_routes.get(d, [0, 0])]
        if all(x == 0 for x in route):
            continue
        services = {int(c) for (dd, c), v in sol.u_drone.items() if dd == d and v >= 0.5}
        reloads = {int(n) for (n, dd, t), v in sol.z1.items() if dd == d and v > 0.5}
        swaps = {int(n) for (n, dd, t), v in sol.z2.items() if dd == d and v > 0.5}
        cap = float(inst.drones[d - 1].max_battery_wh)
        reserve = 0.10 * cap
        battery, loaded = cap, True
        for k in range(1, len(route)):
            a, b = route[k - 1], route[k]
            parcel = next((x for x in route[k:] if x in services), None) if loaded else None
            if loaded and parcel is None:
                parcel_ok = False
            battery -= _leg_energy(inst, d, a, b, loaded, parcel=parcel)
            worst = min(worst, battery - reserve)
            if b in services:
                if not loaded:
                    parcel_ok = False
                loaded = False
            if b in reloads:
                if loaded:
                    parcel_ok = False
                loaded = True
            if b in swaps:
                battery = cap
        if loaded:
            parcel_ok = False
    load_ok = True
    cmap = inst.customer_map()
    for t in inst.truck_ids():
        demand = sum(cmap[c].demand_kg for (tt, c), v in sol.u_truck.items() if tt == t and v >= 0.5)
        transferred = sum(parcel_weight(inst, k[1], next_served_customer(sol, k[1], k[0]))
                          for k, v in sol.z1.items() if k[2] == t and v > 0.5)
        load_ok &= demand + transferred <= inst.trucks[t - 1].capacity_kg + TOL
    ver = res.get('verification') or {}
    return dict(instance=name, status=res['status'], reserve_slack_min_wh=worst, reserve_ok=worst >= -TOL,
                parcel_ok=parcel_ok, load_ok=bool(load_ok), validator_codes=ver.get('errors'),
                swaps=sorted(plan.get('sig', [])), reloads=sorted(plan.get('rho', [])))


def main():
    rows = [r for r in (check(p.name[len('solve_scip_'):-len('.json')]) for p in sorted(OUT.glob('solve_scip_*.json')))
            if r is not None]
    json.dump(rows, open(sys.argv[1], 'w'), indent=1, default=str)
    for r in rows:
        print(r['instance'], r['status'], 'reserve slack', round(r['reserve_slack_min_wh'], 3) if r['reserve_slack_min_wh'] != float('inf') else 'no drone',
              r['reserve_ok'], r['parcel_ok'], r['load_ok'], r['validator_codes'])


if __name__ == '__main__':
    main()
