"""Schedule checks for all M2-M8 plans of the 720-instance study.

(i) Every arrival and departure time of the evaluator schedule is compared with the largest of its
    lower bounds under the corrected timing constraints with parallel handling at shared stops:
      arrival      a_j >= l_i + tau_ij, and a_j >= e_j if the vehicle serves j;
      truck dep.   l^K_j >= r^K_j and l^K_j >= max(r^K_j, r^D_jd) + H_jd for every drone d meeting the truck at j;
      drone dep.   l^D_j >= r^D_j, and l^D_j >= max(r^D_j, r^K_jk) + H_jd if the drone meets truck k at j;
    where r is arrival plus own service time. A schedule meeting every bound with equality is the
    componentwise-earliest schedule of Proposition B.6.
(ii) Physical arrivals before the window opening, terminal-depot arrivals beyond the shift limit.
(iii) Shared truck stops (two or more drones meeting the same truck at the same node), nodes visited by
    two or more drones, drone visits at a node that the drone neither serves nor uses for a rendezvous,
    and repeated visits of one drone to the same node.

Usage: python3 -I timing_shared_check.py
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import copy
import json
import sys
from collections import Counter, defaultdict

sys.path.insert(0, HERE_DIR)
from common import instance_ids, load_instance, load_record, evaluate_solution, _solution_from_final_payload  # noqa
from src.distance_utils import euclidean_distance, manhattan_distance  # noqa: E402
from src.timing import active_rendezvous_events, synchronization_handling_minutes  # noqa: E402

METHODS = {'simple_drone': 'M2', 'paired_baseline': 'M3', 'no_unpairing': 'M4', 'nils': 'M5',
           'nils_no_local_search': 'M6', 'nils_no_perturbation': 'M7', 'feasibility_aware_alns': 'M8'}
TOL = 1e-6


def new_stats():
    return dict(invalid_skipped=0, plans=0, times=0, loose=0, below=0, max_dev=0.0, early_physical=0, services=0, shift=0,
                plans_shared_stop=0, shared_stops=0, plans_multi_drone_node=0, plans_pass_through=0,
                pass_through_visits=0, repeated_visits=0, max_lb=0.0)


def main():
    out = {code: new_stats() for code in METHODS.values()}
    shared_plans = defaultdict(list)
    for iid in (instance_ids()[:int(sys.argv[1])] if len(sys.argv) > 1 else instance_ids()):
        inst = load_instance(iid)
        coords = inst.coordinate_map()
        cmap = inst.customer_map()
        tmax = inst.constants.max_shift_minutes
        for m, code in METHODS.items():
            rec = load_record(iid, m)
            if 'evaluated_solution' not in rec:
                continue
            if rec.get('error_codes') or rec.get('architecture_violations'):
                out[code]['invalid_skipped'] += 1
                continue
            sol = _solution_from_final_payload(rec['evaluated_solution'])
            evaluate_solution(inst, sol)
            st = out[code]
            st['plans'] += 1
            events = active_rendezvous_events(sol)
            by_truck_stop = defaultdict(list)
            by_drone_stop = {}
            for (node, d, t) in events:
                by_truck_stop[(t, node)].append(d)
                by_drone_stop[(d, node)] = t
            shared = [key for key, ds in by_truck_stop.items() if len(ds) > 1]
            st['shared_stops'] += len(shared)
            if shared:
                st['plans_shared_stop'] += 1
                shared_plans[code].append(iid)
            visits = Counter(int(x) for r in sol.drone_routes.values() for x in set(int(y) for y in r) if int(x) != 0)
            st['plans_multi_drone_node'] += int(any(v > 1 for v in visits.values()))
            pass_through = 0
            shortcut = {}
            for d, route in sol.drone_routes.items():
                inner = [int(x) for x in route if int(x) != 0]
                st['repeated_visits'] += len(inner) - len(set(inner))
                keep = [int(route[0])]
                for x in [int(y) for y in route[1:-1]]:
                    if x != 0 and sol.u_drone.get((d, x), 0) < 0.5 and (d, x) not in by_drone_stop:
                        pass_through += 1
                    else:
                        keep.append(x)
                keep.append(int(route[-1]))
                shortcut[d] = keep
            st['pass_through_visits'] += pass_through
            st['plans_pass_through'] += int(pass_through > 0)
            if pass_through:
                z0, _ = evaluate_solution(inst, copy.deepcopy(sol))
                alt = copy.deepcopy(sol)
                alt.drone_routes = shortcut
                z1, _ = evaluate_solution(inst, alt)
                gain = 100.0 * (z0 - z1) / z0 if z0 > 0 else 0.0
                st['shortcut_gain_sum'] = st.get('shortcut_gain_sum', 0.0) + gain
                st['shortcut_gain_max'] = max(st.get('shortcut_gain_max', 0.0), gain)
                st['shortcut_worse'] = st.get('shortcut_worse', 0) + int(z1 > z0 + 1e-9)

            def ready(kind, v, j):
                a = (sol.a_truck if kind == 'K' else sol.a_drone)[(v, j)]
                served = (sol.u_truck if kind == 'K' else sol.u_drone).get((v, j), 0) >= 0.5
                return a + (cmap[j].service_time_min if served else 0.0)

            for kind, routes, A, L, U, dist, fleet in (
                    ('K', sol.truck_routes, sol.a_truck, sol.l_truck, sol.u_truck, manhattan_distance, inst.trucks),
                    ('D', sol.drone_routes, sol.a_drone, sol.l_drone, sol.u_drone, euclidean_distance, inst.drones)):
                for v, r in routes.items():
                    r = [int(x) for x in r]
                    if len(r) < 2 or all(x == 0 for x in r):
                        continue
                    dep_prev = 0.0
                    for k in range(1, len(r)):
                        i, j = r[k - 1], r[k]
                        tau = dist(coords[i], coords[j]) / fleet[v - 1].speed_kmph * 60.0
                        physical = dep_prev + tau
                        lb = physical
                        if j != 0 and U.get((v, j), 0) >= 0.5:
                            st['services'] += 1
                            st['max_lb'] = max(st['max_lb'], float(cmap[j].lb))
                            if physical < cmap[j].lb - TOL:
                                st['early_physical'] += 1
                            lb = max(lb, cmap[j].lb)
                        if j == 0 and k < len(r) - 1:
                            # intermediate depot visit of a drone (stored times are keyed by node and
                            # hold the final return only): no handling at the depot, departure = arrival
                            dep_prev = physical
                            continue
                        a = A[(v, j)]
                        st['times'] += 1
                        st['max_dev'] = max(st['max_dev'], abs(a - lb))
                        st['loose'] += int(a > lb + TOL)
                        st['below'] += int(a < lb - TOL)
                        if j == 0:
                            st['shift'] += int(a > tmax + TOL)
                            break
                        own = ready(kind, v, j)
                        if kind == 'K':
                            lb_dep = own
                            for d in by_truck_stop.get((v, j), []):
                                lb_dep = max(lb_dep, max(own, ready('D', d, j))
                                             + synchronization_handling_minutes(inst, sol, j, d, v))
                        else:
                            t = by_drone_stop.get((v, j))
                            lb_dep = own if t is None else (max(own, ready('K', t, j))
                                                           + synchronization_handling_minutes(inst, sol, j, v, t))
                        dep = L[(v, j)]
                        st['times'] += 1
                        st['max_dev'] = max(st['max_dev'], abs(dep - lb_dep))
                        st['loose'] += int(dep > lb_dep + TOL)
                        st['below'] += int(dep < lb_dep - TOL)
                        dep_prev = dep
    json.dump({'stats': out, 'shared_stop_plans': shared_plans},
              open(__import__('common').OUTDIR / 'timing_shared.json', 'w'), indent=1)
    for code, s in out.items():
        print(code, s)


if __name__ == '__main__':
    main()
