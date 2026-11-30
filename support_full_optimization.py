"""Joint optimization of parcel-loading points and battery swaps for the fixed routes.

For every M3/M4/M5 plan, truck and drone routes, service assignments and rendezvous
events are held fixed. For each drone, the parcel of its k-th delivery may be loaded

  * at the depot (first delivery only; the implemented always-loaded departure), or
  * at any truck rendezvous after the (k-1)-th delivery and before the k-th delivery
    (a rendezvous at the (k-1)-th delivery node is admissible because service precedes
    support at a node).

For every choice of loading points, all inclusion-minimal battery-feasible swap sets are
enumerated (supersets add swap time and cannot reduce the objective). Candidates are re-timed and
re-costed with the repository evaluator; because that evaluator always starts a drone loaded, the
energy cost of legs flown empty before the first reload is corrected explicitly. Truck-capacity
feasibility (truck-served demand plus reloaded parcels) is checked for every candidate. Drones are
optimized by coordinate descent from the plan returned by the heuristic (implemented policy).
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import copy
import csv
import itertools
import sys
import time

sys.path.insert(0, HERE_DIR)
from common import instance_ids, load_instance, load_record, evaluate_solution  # noqa: E402
from common import _solution_from_final_payload  # noqa: E402
from src.drone_state import _leg_energy  # noqa: E402
from common import reload_weight, OUTDIR  # noqa: E402

METHODS = {'paired_baseline': 'M3', 'no_unpairing': 'M4', 'nils': 'M5'}
TOL = 1e-9


def drone_struct(sol, d):
    route = [int(x) for x in sol.drone_routes.get(d, [0, 0])]
    services = {int(c) for (dd, c), v in sol.u_drone.items() if dd == d and v >= 0.5}
    events = {int(k[0]): (int(k[0]), int(k[1]), int(k[2])) for k, v in sol.u_sync.items()
              if k[1] == d and v > 0.5 and k[0] != 0}
    svc_pos = [p for p in range(1, len(route)) if route[p] in services]
    rv_pos = [p for p in range(1, len(route) - 1) if route[p] in events]
    return route, events, svc_pos, rv_pos


def options_and_implemented(sol, route, events, svc_pos, rv_pos):
    opts, implemented = [], []
    reload_pos = [p for p in rv_pos if sol.z1.get(events[route[p]], 0) > 0.5]
    prev = None
    for k, s in enumerate(svc_pos):
        if k == 0:
            cand = [0] + [p for p in rv_pos if p < s]
            src = [0] + [p for p in reload_pos if p < s]
        else:
            cand = [p for p in rv_pos if prev <= p < s]
            src = [p for p in reload_pos if prev <= p < s]
        opts.append(cand)
        implemented.append(max(src) if src else None)
        prev = s
    return opts, tuple(implemented)


def profile(inst, d, route, svc_pos, choice):
    load_at = set(choice)
    loaded = 0 in load_at
    svc = set(svc_pos)
    energies = []
    for p in range(1, len(route)):
        parcel = next((route[s] for s in sorted(svc) if s >= p), None)
        energies.append(_leg_energy(inst, d, route[p - 1], route[p], loaded, parcel=parcel))
        if p in svc:
            if not loaded:
                return None, None
            loaded = False
        if p in load_at:
            if loaded:
                return None, None
            loaded = True
    if loaded:
        return None, None
    return energies, loaded


def minimal_sets(energies, rv_pos, n, budget, cap=20000):
    prefix = [0.0]
    for e in energies:
        prefix.append(prefix[-1] + e)

    def seg(a, b):
        return prefix[b] - prefix[a]

    end = n - 1
    found = []

    def dfs(last, seq):
        if len(found) >= cap:
            return
        if seg(last, end) <= budget:
            if seq:
                prev = seq[-2] if len(seq) >= 2 else 0
                if seg(prev, end) <= budget:
                    return
            found.append(tuple(seq))
            return
        for r in rv_pos:
            if r <= last:
                continue
            if seg(last, r) > budget:
                break
            if seq:
                prev = seq[-2] if len(seq) >= 2 else 0
                if seg(prev, r) <= budget:
                    continue
            dfs(r, seq + [r])

    dfs(0, [])
    return found


def set_support(sol, d, route, events, choice, swaps):
    for key in [k for k in sol.z1 if k[1] == d]:
        sol.z1[key] = 0
    for key in [k for k in sol.z2 if k[1] == d]:
        sol.z2[key] = 0
    for p in choice:
        if p != 0:
            sol.z1[events[route[p]]] = 1
    for p in swaps:
        sol.z2[events[route[p]]] = 1


def truck_load_ok(inst, sol):
    served = {int(c) for (t, c), v in sol.u_truck.items() if v >= 0.5}
    for t in inst.truck_ids():
        demand = sum(inst.customer_map()[c].demand_kg for (tt, c), v in sol.u_truck.items() if tt == t and v >= 0.5)
        reload_w = sum(reload_weight(inst, sol, k) for k, v in sol.z1.items() if k[2] == t and v > 0.5)
        if demand + reload_w > inst.trucks[t - 1].capacity_kg + 1e-7:
            return False
    del served
    return True


def shift_ok(sol, tmax=480.0 + 1e-7):
    """Route-duration limit of an evaluated plan (times set by the evaluator in score())."""
    for t, r in sol.truck_routes.items():
        if len(r) > 2 and sol.a_truck.get((t, 0), 0.0) > tmax:
            return False
    for d, r in sol.drone_routes.items():
        if len(r) > 2 and sol.a_drone.get((d, 0), 0.0) > tmax:
            return False
    return True


def score(inst, sol, choices):
    obj, _ = evaluate_solution(inst, sol)
    corr = 0.0
    for d, (route, choice) in choices.items():
        if 0 in choice:
            continue
        first = min(choice)
        drone = inst.drones[d - 1]
        services = {int(c) for (dd, c), v in sol.u_drone.items() if dd == d and v >= 0.5}
        for p in range(1, first + 1):
            parcel = next((int(x) for x in route[p:] if int(x) in services), None)
            corr += drone.energy_cost_per_min * (_leg_energy(inst, d, route[p - 1], route[p], True, parcel=parcel)
                                                 - _leg_energy(inst, d, route[p - 1], route[p], False))
    obj -= corr
    hp = [c.node_id for c in inst.customers if c.priority == 'high']
    hpt = sum(float(sol.tardiness.get(c, 0.0)) for c in hp)
    ont = sum(1 for c in hp if float(sol.tardiness.get(c, 0.0)) <= 1e-9)
    return obj, hpt, ont


def optimize(inst, base, ratio, rounds=4):
    sol = copy.deepcopy(base)
    structs, choices, opts, implemented = {}, {}, {}, {}
    for d in inst.drone_ids():
        route, events, svc_pos, rv_pos = drone_struct(sol, d)
        if not svc_pos:
            continue
        o, a = options_and_implemented(sol, route, events, svc_pos, rv_pos)
        if any(x is None for x in a):
            raise RuntimeError('implemented parcel source not found')
        structs[d] = (route, events, svc_pos, rv_pos)
        opts[d], implemented[d] = o, a
        choices[d] = (route, a)
    best = score(inst, sol, choices)
    n_eval = 0
    for _ in range(rounds):
        improved = False
        for d, (route, events, svc_pos, rv_pos) in structs.items():
            budget = (1.0 - ratio) * float(inst.drones[d - 1].max_battery_wh) + 1e-7
            for choice in itertools.product(*opts[d]):
                energies, _ = profile(inst, d, route, svc_pos, choice)
                if energies is None:
                    continue
                for swaps in minimal_sets(energies, rv_pos, len(route), budget):
                    cand = copy.deepcopy(sol)
                    set_support(cand, d, route, events, choice, swaps)
                    if not truck_load_ok(inst, cand):
                        continue
                    trial = dict(choices)
                    trial[d] = (route, tuple(choice))
                    val = score(inst, cand, trial)
                    n_eval += 1
                    if not shift_ok(cand):
                        continue
                    if val[0] < best[0] - 1e-9:
                        sol, best, choices, improved = cand, val, trial, True
        if not improved:
            break
    empty_dep = sum(1 for d, (_, c) in choices.items() if 0 not in c)
    moved = sum(sum(1 for k in range(1, len(c)) if c[k] != implemented[d][k]) for d, (_, c) in choices.items())
    swaps = sum(1 for v in sol.z2.values() if v > 0.5)
    reloads = sum(1 for v in sol.z1.values() if v > 0.5)
    return best, swaps, reloads, empty_dep, moved, n_eval


def main():
    rows = []
    t0 = time.time()
    for iid in instance_ids():
        inst = load_instance(iid)
        ratio = float(inst.metadata.get('battery_slack_ratio', 0.10))
        for m, code in METHODS.items():
            base = _solution_from_final_payload(load_record(iid, m)['evaluated_solution'])
            g = copy.deepcopy(base)
            g_obj, _ = evaluate_solution(inst, g)
            g_reloads = sum(1 for v in base.z1.values() if v > 0.5)
            (a_obj, a_hpt, a_ont), sw, rl, empty_dep, moved, n_eval = optimize(inst, base, ratio)
            rows.append(dict(instance=iid, method=code, n=inst.num_customers,
                             handling=inst.metadata.get('handling_time_class'),
                             endurance=inst.metadata.get('endurance_level'),
                             G_obj=g_obj, G_reloads=g_reloads, A_obj=a_obj, A_hpt=a_hpt, A_ontime=a_ont,
                             A_swaps=sw, A_reloads=rl, A_empty_departures=empty_dep, A_moved_reloads=moved,
                             evaluations=n_eval))
    with open(OUTDIR / 'support_full_optimization.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('rows', len(rows), 'seconds', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
