"""Single-station (sequential) handling sensitivity for the shared truck stops of the M4-M7 plans.

Under Assumption 10, the operations of several drones that meet the same truck at a stop overlap, and the truck
departs when the last of them ends. This script re-times every valid plan that contains such a shared stop under
the alternative in which the truck has one handling station: the operations at a shared stop are performed one
at a time, in order of their earliest possible start max(r^K, r^D_d) (ties by drone index); the truck departs
when the last operation ends, and each drone departs when its own operation ends. Routes, service assignments,
reloads, and swaps are held fixed, and the evaluator's fixed-point timing is otherwise unchanged (the function
below is the evaluator's _schedule_routes with only the waiting rule at shared stops replaced).

Reported per method: plans and stops with shared handling, drones per shared stop, the direct departure delay
at shared stops, the change in Z, high-priority on-time deliveries, and the route-duration limit.

Usage: python3 -I sequential_handling.py OUT.json [IDS]
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import copy
import json
import sys
from collections import defaultdict

sys.path.insert(0, HERE_DIR)
from common import instance_ids, load_instance, load_record, _solution_from_final_payload  # noqa: E402
import src.heuristics.nils as nils  # noqa: E402
from src.distance_utils import euclidean_distance, manhattan_distance  # noqa: E402
from src.timing import active_rendezvous_events, synchronization_handling_minutes  # noqa: E402

METHODS = {'no_unpairing': 'M4', 'nils': 'M5', 'nils_no_local_search': 'M6', 'nils_no_perturbation': 'M7'}
ORIGINAL = nils._schedule_routes


def sequential_schedule_routes(instance, solution, coords):
    """Copy of nils._schedule_routes in which the operations at a shared truck stop are sequenced."""
    truck_wait, drone_wait, truck_event_wait = {}, {}, {}
    events = active_rendezvous_events(solution)

    def schedule_vehicle(route, speed, metric, vehicle_id, is_truck, waits):
        arrivals, departures, readiness = {}, {}, {}
        current = 0.0
        for idx in range(len(route) - 1):
            frm = route[idx]
            if frm != 0:
                service = instance.customer_map()[frm].service_time_min
                assigned = (solution.u_truck.get((vehicle_id, frm), 0) >= 0.5 if is_truck
                            else solution.u_drone.get((vehicle_id, frm), 0) >= 0.5)
                readiness[(vehicle_id, frm)] = current + (service if assigned else 0.0)
            else:
                readiness[(vehicle_id, frm)] = current
            to = route[idx + 1]
            if frm != 0:
                if is_truck:
                    current += instance.customer_map()[frm].service_time_min * solution.u_truck.get((vehicle_id, frm), 0)
                else:
                    current += instance.customer_map()[frm].service_time_min * solution.u_drone.get((vehicle_id, frm), 0)
            if is_truck:
                ops = [truck_event_wait.get((vehicle_id, frm, d), 0.0)
                       + synchronization_handling_minutes(instance, solution, frm, d, vehicle_id)
                       for node, d, t in events if node == frm and t == vehicle_id]
                current += max(ops) if ops else 0.0
            else:
                current += waits.get((vehicle_id, frm), 0.0)
                current += sum(synchronization_handling_minutes(instance, solution, frm, vehicle_id, t)
                               for node, d, t in events if node == frm and d == vehicle_id)
            departures[(vehicle_id, frm)] = current
            dist = (manhattan_distance(coords[frm], coords[to]) if metric == 'manhattan'
                    else euclidean_distance(coords[frm], coords[to]))
            current += nils._travel_time(dist, speed)
            if to != 0:
                assigned = (solution.u_truck.get((vehicle_id, to), 0) >= 0.5 if is_truck
                            else solution.u_drone.get((vehicle_id, to), 0) >= 0.5)
                if assigned:
                    current = max(current, instance.customer_map()[to].lb)
            arrivals[(vehicle_id, to)] = current
        if route:
            last = route[-1]
            if last not in readiness:
                readiness[(vehicle_id, last)] = current
            departures[(vehicle_id, route[-1])] = current
        return arrivals, departures, readiness

    for _ in range(max(1, 2 * (instance.num_customers + 1))):
        ta, td, tr, da, dd, dr = {}, {}, {}, {}, {}, {}
        for t, route in solution.truck_routes.items():
            a, d_, r = schedule_vehicle(route, instance.trucks[t - 1].speed_kmph, 'manhattan', t, True, truck_wait)
            ta.update(a), td.update(d_), tr.update(r)
        for dr_id, route in solution.drone_routes.items():
            a, d_, r = schedule_vehicle(route, instance.drones[dr_id - 1].speed_kmph, 'euclidean', dr_id, False, drone_wait)
            da.update(a), dd.update(d_), dr.update(r)
        groups = defaultdict(list)
        for node, d, t in events:
            if ta.get((t, node)) is None or da.get((d, node)) is None:
                continue
            groups[(t, node)].append(d)
        n_tw, n_dw, n_tew = {}, {}, {}
        for (t, node), drones in groups.items():
            truck_ready = tr.get((t, node), ta[(t, node)])
            starts = {d: max(truck_ready, dr.get((d, node), da[(d, node)])) for d in drones}
            end = float('-inf')
            for d in sorted(drones, key=lambda x: (starts[x], x)):
                drone_ready = dr.get((d, node), da[(d, node)])
                begin = max(end, starts[d])
                end = begin + synchronization_handling_minutes(instance, solution, node, d, t)
                n_tew[(t, node, d)] = begin - truck_ready
                n_tw[(t, node)] = max(n_tw.get((t, node), 0.0), begin - truck_ready)
                n_dw[(d, node)] = max(n_dw.get((d, node), 0.0), begin - drone_ready)
        changed = any(abs(truck_wait.get(k, 0.0) - n_tw.get(k, 0.0)) > 1e-9 for k in set(truck_wait) | set(n_tw))
        changed = changed or any(abs(drone_wait.get(k, 0.0) - n_dw.get(k, 0.0)) > 1e-9 for k in set(drone_wait) | set(n_dw))
        changed = changed or any(abs(truck_event_wait.get(k, 0.0) - n_tew.get(k, 0.0)) > 1e-9
                                 for k in set(truck_event_wait) | set(n_tew))
        truck_wait, drone_wait, truck_event_wait = n_tw, n_dw, n_tew
        if not changed:
            break
    return ta, td, da, dd, truck_wait, drone_wait, tr, dr


def shift_ok(inst, sol):
    tmax = float(inst.constants.max_shift_minutes) + 1e-7
    return all(not (len(r) > 2 and sol.a_truck.get((t, 0), 0.0) > tmax) for t, r in sol.truck_routes.items()) and \
        all(not (len(r) > 2 and sol.a_drone.get((d, 0), 0.0) > tmax) for d, r in sol.drone_routes.items())


def measure(inst, sol):
    obj, _ = nils.evaluate_solution(inst, sol)
    hp = [c.node_id for c in inst.customers if c.priority == 'high']
    on_time = sum(1 for c in hp if float(sol.tardiness.get(c, 0.0)) <= 1e-9)
    hpt = sum(float(sol.tardiness.get(c, 0.0)) for c in hp)
    return obj, on_time, hpt, shift_ok(inst, sol)


def main():
    out = {}
    for m, code in METHODS.items():
        out[code] = dict(plans=0, plans_shared=0, shared_stops=0, drones_per_stop={}, overlapping_stops=0,
                         direct_delay_sum=0.0, direct_delay_max=0.0, z_par=0.0, z_seq=0.0, pct=[],
                         ontime_par=0, ontime_seq=0, hpt_par=0.0, hpt_seq=0.0, shift_violations_seq=0,
                         shift_violations_par=0, plans_worse=0, plans_equal=0)
    ids = sys.argv[2].split(',') if len(sys.argv) > 2 else instance_ids()
    for iid in ids:
        inst = load_instance(iid)
        for m, code in METHODS.items():
            rec = load_record(iid, m)
            if 'evaluated_solution' not in rec or rec.get('error_codes') or rec.get('architecture_violations'):
                continue
            st = out[code]
            st['plans'] += 1
            base = _solution_from_final_payload(rec['evaluated_solution'])
            nils._schedule_routes = ORIGINAL
            par = copy.deepcopy(base)
            z_par, ot_par, hpt_par, sh_par = measure(inst, par)
            events = active_rendezvous_events(par)
            groups = defaultdict(list)
            for node, d, t in events:
                groups[(t, node)].append(d)
            shared = {k: v for k, v in groups.items() if len(v) > 1}
            if not shared:
                if st.get('identity_checks', 0) < 40:
                    # the modified timing must reproduce the evaluator exactly when no stop is shared
                    nils._schedule_routes = sequential_schedule_routes
                    z_chk = measure(inst, copy.deepcopy(base))[0]
                    nils._schedule_routes = ORIGINAL
                    st['identity_checks'] = st.get('identity_checks', 0) + 1
                    st['identity_max_dev'] = max(st.get('identity_max_dev', 0.0), abs(z_chk - z_par))
                continue
            st['plans_shared'] += 1
            st['shared_stops'] += len(shared)
            for (t, node), drones in shared.items():
                k = str(len(drones))
                st['drones_per_stop'][k] = st['drones_per_stop'].get(k, 0) + 1
                # direct departure delay at the stop in the parallel schedule (no propagation)
                rk = par.a_truck[(t, node)] + inst.customer_map()[node].service_time_min * par.u_truck.get((t, node), 0)
                ops = []
                for d in drones:
                    rd = par.a_drone[(d, node)] + inst.customer_map()[node].service_time_min * par.u_drone.get((d, node), 0)
                    ops.append((max(rk, rd), d, synchronization_handling_minutes(inst, par, node, d, t)))
                ops.sort()
                par_end = max(s + h for s, _, h in ops)
                end = float('-inf')
                for s, _, h in ops:
                    end = max(end, s) + h
                delay = end - par_end
                st['overlapping_stops'] += int(delay > 1e-9)
                st['direct_delay_sum'] += delay
                st['direct_delay_max'] = max(st['direct_delay_max'], delay)
            nils._schedule_routes = sequential_schedule_routes
            seq = copy.deepcopy(base)
            z_seq, ot_seq, hpt_seq, sh_seq = measure(inst, seq)
            nils._schedule_routes = ORIGINAL
            st['z_par'] += z_par
            st['z_seq'] += z_seq
            st['pct'].append(100.0 * (z_seq - z_par) / z_par if z_par > 0 else 0.0)
            st['ontime_par'] += ot_par
            st['ontime_seq'] += ot_seq
            st['hpt_par'] += hpt_par
            st['hpt_seq'] += hpt_seq
            st['shift_violations_par'] += int(not sh_par)
            st['shift_violations_seq'] += int(not sh_seq)
            st['plans_worse'] += int(z_seq > z_par + 1e-9)
            st['plans_equal'] += int(abs(z_seq - z_par) <= 1e-9)
    for code, st in out.items():
        p = sorted(st.pop('pct'))
        st['pct_mean'] = sum(p) / len(p) if p else 0.0
        st['pct_median'] = p[len(p) // 2] if p else 0.0
        st['pct_max'] = p[-1] if p else 0.0
        print(code, json.dumps(st))
    json.dump(out, open(sys.argv[1], 'w'), indent=1)


if __name__ == '__main__':
    main()
