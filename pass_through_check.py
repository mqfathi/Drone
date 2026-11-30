"""Pass-through drone visits (a drone flies through a customer node that it does not serve and at which no
truck is present) in the M4-M7 plans: objective and validator-independent battery/parcel feasibility of
the plan in which these visits are removed (direct flight between the neighbouring nodes).

Usage: python3 -I pass_through_check.py
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import copy
import json
import statistics as st
import sys

sys.path.insert(0, HERE_DIR)
from common import instance_ids, load_instance, load_record, evaluate_solution, _solution_from_final_payload  # noqa
from support_policy_sensitivity import physical_ok  # noqa: E402
from src.timing import active_rendezvous_events  # noqa: E402

METHODS = {'no_unpairing': 'M4', 'nils': 'M5', 'nils_no_local_search': 'M6', 'nils_no_perturbation': 'M7'}
out = {}
for m, code in METHODS.items():
    gains, plans, visits, infeasible, worse, served_by_drone = [], 0, 0, 0, 0, 0
    for iid in instance_ids():
        inst = load_instance(iid)
        ratio = float(inst.metadata.get('battery_slack_ratio', 0.10))
        sol = _solution_from_final_payload(load_record(iid, m)['evaluated_solution'])
        events = {(d, node) for (node, d, t) in active_rendezvous_events(sol)}
        drone_served = {c for (d, c), v in sol.u_drone.items() if v >= 0.5}
        short, count = {}, 0
        for d, route in sol.drone_routes.items():
            keep = [int(route[0])]
            for x in [int(y) for y in route[1:-1]]:
                if x != 0 and sol.u_drone.get((d, x), 0) < 0.5 and (d, x) not in events:
                    count += 1
                    served_by_drone += int(x in drone_served)
                else:
                    keep.append(x)
            keep.append(int(route[-1]))
            short[d] = keep
        if not count:
            continue
        plans += 1
        visits += count
        z0, _ = evaluate_solution(inst, copy.deepcopy(sol))
        alt = copy.deepcopy(sol)
        alt.drone_routes = short
        z1, _ = evaluate_solution(inst, alt)
        ok, _ = physical_ok(inst, alt, ratio)
        infeasible += int(not ok)
        worse += int(z1 > z0 + 1e-9)
        gains.append(100.0 * (z0 - z1) / z0 if z0 > 0 else 0.0)
    out[code] = dict(plans=plans, visits=visits, visited_node_served_by_other_drone=served_by_drone,
                     shortcut_infeasible=infeasible, shortcut_worse=worse,
                     mean_gain_pct=st.mean(gains) if gains else 0.0, max_gain_pct=max(gains) if gains else 0.0,
                     plans_gain_over_0_01pct=sum(g > 0.01 for g in gains))
    print(code, out[code])
json.dump(out, open(__import__('common').OUTDIR / 'pass_through.json', 'w'), indent=1)
