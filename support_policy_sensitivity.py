"""Battery-support policy sensitivity on the 720-instance plans.

For every M3/M4/M5 plan, routes, service assignments, rendezvous events and
parcel reloads are held fixed; only the battery-swap decisions change:

  G  greedy (implemented rule): swap only if the residual energy cannot complete the
     next flight segment with the reserve (z2 of the plan);
  E  eager: swap at every truck-drone rendezvous of the drone;
  O  optimized placement: the swap set that minimizes the objective among all
     inclusion-minimal battery-feasible swap sets (coordinate descent over drones).

Each variant is re-timed and re-costed with the repository evaluator. Physical battery
feasibility is checked independently of the support policy: reserve on every arrival,
including the final depot return, with a battery restored to capacity at each swap.
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import csv
import copy
import sys
import time

sys.path.insert(0, HERE_DIR)
from common import instance_ids, load_instance, load_record, evaluate_solution  # noqa: E402
from common import _solution_from_final_payload, parcel_after, OUTDIR  # noqa: E402
from src.drone_state import _leg_energy  # noqa: E402
from src.feasibility import validate_solution  # noqa: E402

METHODS = {'paired_baseline': 'M3', 'no_unpairing': 'M4', 'nils': 'M5'}
TOL = 1e-9


def drone_events(sol, d):
    """Rendezvous keys (node, drone, truck) of drone d, by node."""
    out = {}
    for (node, dd, t), v in sol.u_sync.items():
        if dd == d and v > 0.5 and node != 0:
            out[int(node)] = (int(node), int(dd), int(t))
    return out


def leg_profile(inst, sol, d):
    """Leg energies of drone d under the parcel state of the plan (independent of swaps)."""
    route = [int(x) for x in sol.drone_routes.get(d, [0, 0])]
    services = {int(c) for (dd, c), v in sol.u_drone.items() if dd == d and v >= 0.5}
    events = drone_events(sol, d)
    loaded = True
    energies, loaded_at_end, parcel_ok = [], None, True
    for k in range(1, len(route)):
        frm, to = route[k - 1], route[k]
        energies.append(_leg_energy(inst, d, frm, to, loaded, parcel=parcel_after(route, services, k)))
        if to in services:
            if not loaded:
                parcel_ok = False
            loaded = False
        if to in events and sol.z1.get(events[to], 0) > 0.5:
            if loaded:
                parcel_ok = False
            loaded = True
    loaded_at_end = loaded
    return route, energies, events, loaded_at_end, parcel_ok


def physical_ok(inst, sol, ratio):
    """Policy-neutral battery and parcel feasibility of the plan's actual support actions."""
    for d in inst.drone_ids():
        route, energies, events, loaded_end, parcel_ok = leg_profile(inst, sol, d)
        if len(route) < 2 or all(x == 0 for x in route):
            continue
        cap = float(inst.drones[d - 1].max_battery_wh)
        reserve = ratio * cap
        battery = cap
        for k in range(1, len(route)):
            battery -= energies[k - 1]
            if battery < reserve - 1e-7:
                return False, 'reserve'
            to = route[k]
            if to in events and sol.z2.get(events[to], 0) > 0.5:
                battery = cap
        if not parcel_ok:
            return False, 'parcel'
        if any(x != 0 for x in route) and loaded_end:
            return False, 'loaded_return'
    return True, ''


def minimal_swap_sets(inst, sol, d, ratio, cap_sets=20000):
    """All inclusion-minimal battery-feasible swap sets of drone d (positions on its route)."""
    route, energies, events, _, _ = leg_profile(inst, sol, d)
    cap = float(inst.drones[d - 1].max_battery_wh)
    budget = (1.0 - ratio) * cap + 1e-7
    n = len(route)
    prefix = [0.0]
    for e in energies:
        prefix.append(prefix[-1] + e)

    def seg(a, b):  # energy from route position a to position b
        return prefix[b] - prefix[a]

    rv_pos = [k for k in range(1, n - 1) if route[k] in events]
    end = n - 1
    found = []

    def dfs(last, seq):
        if len(found) >= cap_sets:
            return
        if seg(last, end) <= budget:
            if seq:
                prev = seq[-2] if len(seq) >= 2 else 0
                if seg(prev, end) <= budget:
                    return  # last swap removable: not minimal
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
                    continue  # current last swap would be removable
            dfs(r, seq + [r])

    dfs(0, [])
    return route, events, found


def apply_swaps(sol, d, route, events, positions):
    for key in [k for k in sol.z2 if k[1] == d]:
        sol.z2[key] = 0
    for p in positions:
        sol.z2[events[route[p]]] = 1


def shift_ok(inst, sol):
    """Route-duration limit for every active vehicle of an evaluated plan (times set by the evaluator)."""
    tmax = float(inst.constants.max_shift_minutes) + 1e-7
    for t, r in sol.truck_routes.items():
        if len(r) > 2 and sol.a_truck.get((t, 0), 0.0) > tmax:
            return False
    for d, r in sol.drone_routes.items():
        if len(r) > 2 and sol.a_drone.get((d, 0), 0.0) > tmax:
            return False
    return True


def validator_errors(inst, sol):
    return sorted({f.code for f in validate_solution(inst, copy.deepcopy(sol)) if f.severity == 'ERROR'})


def metrics(inst, sol):
    obj, _ = evaluate_solution(inst, sol)
    hp = [c.node_id for c in inst.customers if c.priority == 'high']
    hpt = sum(float(sol.tardiness.get(c, 0.0)) for c in hp)
    on_time = sum(1 for c in hp if float(sol.tardiness.get(c, 0.0)) <= 1e-9)
    swaps = sum(1 for v in sol.z2.values() if v > 0.5)
    return obj, hpt, on_time, len(hp), swaps


def optimize_placement(inst, sol, ratio, rounds=4):
    best = copy.deepcopy(sol)
    best_obj = metrics(inst, best)[0]
    drones = [d for d in inst.drone_ids()
              if any(v > 0.5 for k, v in sol.z2.items() if k[1] == d)]
    sets_seen = 0
    exhaustive = True
    for _ in range(rounds):
        improved = False
        for d in drones:
            route, events, sets = minimal_swap_sets(inst, best, d, ratio)
            sets_seen += len(sets)
            if len(sets) >= 20000:
                exhaustive = False
            for s in sets:
                cand = copy.deepcopy(best)
                apply_swaps(cand, d, route, events, s)
                ok, _ = physical_ok(inst, cand, ratio)
                if not ok:
                    continue
                obj = metrics(inst, cand)[0]
                if not shift_ok(inst, cand):
                    continue
                if obj < best_obj - 1e-9:
                    best, best_obj, improved = cand, obj, True
        if not improved:
            break
    return best, sets_seen, exhaustive


def main():
    out_rows = []
    t0 = time.time()
    for iid in instance_ids():
        inst = load_instance(iid)
        ratio = float(inst.metadata.get('battery_slack_ratio', 0.10))
        for m, code in METHODS.items():
            rec = load_record(iid, m)
            base = _solution_from_final_payload(rec['evaluated_solution'])
            row = dict(instance=iid, method=code, n=inst.num_customers, drones=len(inst.drones),
                       handling=inst.metadata.get('handling_time_class'),
                       endurance=inst.metadata.get('endurance_level'),
                       rendezvous=sum(1 for v in base.u_sync.values() if v > 0.5))
            ok_g, why_g = physical_ok(inst, base, ratio)
            z, hpt, ont, nhp, sw = metrics(inst, base)
            row.update(G_obj=z, G_hpt=hpt, G_ontime=ont, hp_customers=nhp, G_swaps=sw, G_phys_ok=ok_g, G_phys_note=why_g,
                       G_shift_ok=shift_ok(inst, base), G_validator=' '.join(validator_errors(inst, base)))
            eager = copy.deepcopy(base)
            for k in list(eager.u_sync):
                if eager.u_sync[k] > 0.5 and k[0] != 0:
                    eager.z2[k] = 1
            ok_e, why_e = physical_ok(inst, eager, ratio)
            z, hpt, ont, _, sw = metrics(inst, eager)
            row.update(E_obj=z, E_hpt=hpt, E_ontime=ont, E_swaps=sw, E_phys_ok=ok_e,
                       E_shift_ok=shift_ok(inst, eager), E_validator=' '.join(validator_errors(inst, eager)))
            if row['G_swaps'] > 0:
                opt, nsets, exhaustive = optimize_placement(inst, base, ratio)
                ok_o, _ = physical_ok(inst, opt, ratio)
                z, hpt, ont, _, sw = metrics(inst, opt)
                row.update(O_obj=z, O_hpt=hpt, O_ontime=ont, O_swaps=sw, O_phys_ok=ok_o,
                           O_sets=nsets, O_exhaustive=exhaustive, O_shift_ok=shift_ok(inst, opt),
                           O_validator=' '.join(validator_errors(inst, opt)))
            else:
                row.update(O_obj=row['G_obj'], O_hpt=row['G_hpt'], O_ontime=row['G_ontime'], O_swaps=0,
                           O_phys_ok=ok_g, O_sets=1, O_exhaustive=True, O_shift_ok=row['G_shift_ok'],
                           O_validator=row['G_validator'])
            out_rows.append(row)
    with open(OUTDIR / 'support_policy_sensitivity.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print('rows', len(out_rows), 'seconds', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
