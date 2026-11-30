"""Priority-aware truck-only benchmark (M1-P): OR-Tools vehicle routing with priority-weighted soft time windows.

For every instance of the 720-instance design, a truck-only plan is computed with the OR-Tools routing solver.
Arc costs are the truck cost per kilometre times the Manhattan distance; the time dimension contains service and
travel times, the window lower bounds e_i (waiting allowed), departures at time zero, and the route-duration limit
T^max; truck capacities are enforced; and lateness beyond the window upper bound ell_i is penalized linearly with
the class weight pi_c(i) (soft upper bound). The routing objective is therefore the UTDRP-DP objective restricted
to truck-only plans, up to integer scaling (time in 0.01 min, cost in units of 0.001). The search starts from
PATH_CHEAPEST_ARC and continues with guided local search until the time limit. The returned routes are evaluated
and validated with the evaluator and validator used for all methods.

Usage: python3 -I run_truck_priority.py WORKER WORKERS CAP [--reverse]
  The time limit on each instance is the realized NILS effort on that instance (M5 search time plus backbone
  construction), capped at CAP seconds, so that M1-P never receives more time than NILS.
Records: out_alns/records/{instance}__truck_priority.json.gz (resumable; written atomically)
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import csv
import gzip
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = ROOT / 'outputs' / 'revision_v3'
REPO = ROOT
OUT = HERE / 'out_alns'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from ortools.constraint_solver import pywrapcp, routing_enums_pb2  # noqa: E402

from run_all import FROZEN_DIR, RAW, solution_payload, _json_safe  # noqa: E402
from src.distance_utils import manhattan_distance  # noqa: E402
from src.feasibility import validate_solution  # noqa: E402
from src.heuristics.construction import _fill_solution_from_routes  # noqa: E402
from src.heuristics.nils import evaluate_solution  # noqa: E402
from src.instance_generator import load_instance_json  # noqa: E402
from run_alns_variants import m5_effort  # noqa: E402

TS = 100      # time units per minute
CS = 1000     # cost units per objective unit
DS = 1000     # load units per kg


def solve(inst, time_limit):
    coords = inst.coordinate_map()
    cust = inst.customer_map()
    nodes = [0] + [c.node_id for c in inst.customers]
    position = {node: k for k, node in enumerate(nodes)}
    K = len(inst.trucks)
    manager = pywrapcp.RoutingIndexManager(len(nodes), K, 0)
    routing = pywrapcp.RoutingModel(manager)
    dist = [[manhattan_distance(coords[a], coords[b]) for b in nodes] for a in nodes]
    keep = []
    for k, truck in enumerate(inst.trucks):
        def cost(fi, ti, truck=truck):
            return int(round(truck.cost_per_km * dist[manager.IndexToNode(fi)][manager.IndexToNode(ti)] * CS))
        keep.append(cost)
        routing.SetArcCostEvaluatorOfVehicle(routing.RegisterTransitCallback(cost), k)
    time_idx = []
    for k, truck in enumerate(inst.trucks):
        def ttime(fi, ti, truck=truck):
            i, j = manager.IndexToNode(fi), manager.IndexToNode(ti)
            service = cust[nodes[i]].service_time_min if i != 0 else 0.0
            return int(round((service + dist[i][j] / truck.speed_kmph * 60.0) * TS))
        keep.append(ttime)
        time_idx.append(routing.RegisterTransitCallback(ttime))
    horizon = int(math.floor(float(inst.constants.max_shift_minutes) * TS))
    routing.AddDimensionWithVehicleTransits(time_idx, horizon, horizon, False, 'Time')
    td = routing.GetDimensionOrDie('Time')
    for c in inst.customers:
        index = manager.NodeToIndex(position[c.node_id])
        td.CumulVar(index).SetMin(int(math.ceil(float(c.lb) * TS)))
        coef = int(round(float(inst.priority_penalties[c.priority]) * CS / TS))
        td.SetCumulVarSoftUpperBound(index, int(math.floor(float(c.ub) * TS)), coef)
    for k in range(K):
        td.CumulVar(routing.Start(k)).SetRange(0, 0)
        td.CumulVar(routing.End(k)).SetMax(horizon)

    def demand(fi):
        i = manager.IndexToNode(fi)
        return 0 if i == 0 else int(round(cust[nodes[i]].demand_kg * DS))
    keep.append(demand)
    routing.AddDimensionWithVehicleCapacity(routing.RegisterUnaryTransitCallback(demand), 0,
                                            [int(math.floor(t.capacity_kg * DS)) for t in inst.trucks], True, 'Load')
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(max(1, int(round(time_limit * 1000))))
    assignment = routing.SolveWithParameters(params)
    if assignment is None:
        return None, routing.status(), None
    routes = {}
    for k, truck in enumerate(inst.trucks):
        index = routing.Start(k)
        route = [0]
        while not routing.IsEnd(index):
            index = assignment.Value(routing.NextVar(index))
            node = manager.IndexToNode(index)
            if node != 0:
                route.append(nodes[node])
        route.append(0)
        routes[truck.truck_id] = route
    return routes, routing.status(), assignment.ObjectiveValue() / CS


def main():
    worker, workers = int(sys.argv[1]), int(sys.argv[2])
    cap = float(sys.argv[3])
    reverse = '--reverse' in sys.argv
    (OUT / 'records').mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    log = open(OUT / 'logs' / f'truck_priority_worker{worker}{"r" if reverse else ""}.log', 'a', buffering=1)
    rows = list(csv.DictReader(open(FROZEN_DIR / 'input_manifest.csv')))
    order = list(enumerate(rows))
    if reverse:
        order.reverse()
    for idx, row in order:
        if idx % workers != worker:
            continue
        iid = row['instance_id']
        path = OUT / 'records' / f'{iid}__truck_priority.json.gz'
        if path.exists():
            continue
        inst = load_instance_json(RAW / f'{iid}.json')
        effort = m5_effort(iid)
        seconds = min(effort, cap)
        t0 = time.monotonic()
        try:
            routes, status, routing_obj = solve(inst, seconds)
            runtime = time.monotonic() - t0
            if routes is None:
                record = {'instance_id': iid, 'method': 'truck_priority', 'n': inst.num_customers,
                          'runtime_seconds': runtime, 'time_limit_seconds': seconds, 'routing_status': status,
                          'exception': 'no solution'}
            else:
                sol = _fill_solution_from_routes(inst, routes)
                sol.objective, comps = evaluate_solution(inst, sol)
                findings = validate_solution(inst, sol)
                record = {'instance_id': iid, 'method': 'truck_priority', 'n': inst.num_customers,
                          'runtime_seconds': runtime, 'time_limit_seconds': seconds, 'm5_effort_seconds': effort,
                          'routing_status': status, 'routing_objective': routing_obj, 'objective': float(sol.objective),
                          'components': _json_safe(comps),
                          'error_codes': sorted({f.code for f in findings if f.severity == 'ERROR'}),
                          'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                          'evaluated_solution': solution_payload(sol)}
        except Exception as exc:  # recorded, never silently replaced
            runtime = time.monotonic() - t0
            record = {'instance_id': iid, 'method': 'truck_priority', 'n': inst.num_customers,
                      'runtime_seconds': runtime, 'exception': repr(exc), 'traceback': traceback.format_exc()}
        tmp = path.with_suffix('.tmp')
        with gzip.open(tmp, 'wt') as fh:
            json.dump(record, fh)
        os.replace(tmp, path)
        log.write(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {iid} n={inst.num_customers} t={runtime:.1f}s "
                  f"z={record.get('objective')} routing={record.get('routing_objective')} "
                  f"err={record.get('error_codes')} exc={record.get('exception')}\n")


if __name__ == '__main__':
    main()
