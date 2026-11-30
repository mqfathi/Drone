"""Revised exact benchmark: extended MILP (parcel-specific payloads) against the revised heuristics.

Instances: the seven original small instances small_n_01 (n = 3, ..., 9) and the six predetermined binding
instances binding_n_ss (gen_binding_instances.py). Heuristics use the revised code (rerun2/repo): M1 is the common
priority-aware backbone, M5 is NILS from it (50 restarts with the small-instance settings of the previous version),
and M8 is the repaired ALNS (design settings).

Usage:
  python3 -I exact_benchmark2.py heur NAME            run M1, M5 (50 restarts), and M8 on instance NAME
  python3 -I exact_benchmark2.py validate NAME        fix the best M5 plan in the MILP and compare objectives
  python3 -I exact_benchmark2.py solve NAME TLIM      solve the MILP with SCIP (time limit TLIM seconds)
  python3 -I exact_benchmark2.py highs NAME TLIM      solve the same model with HiGHS in full double precision
Results are written to outputs/revision_v3/exact/.
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, HERE_DIR)
sys.path.insert(0, str(ROOT))
import utdrp_milp as U  # noqa: E402
from ortools.linear_solver import pywraplp  # noqa: E402

from src.data_models import SolutionData  # noqa: E402
from src.feasibility import validate_solution, is_feasible  # noqa: E402
from src.heuristics.nils import evaluate_solution, run_nils  # noqa: E402
from src.heuristics.alns import run_alns  # noqa: E402
from src.heuristics.construction import _fill_solution_from_routes  # noqa: E402
from src.instance_generator import load_instance_json  # noqa: E402
from src.timing import active_rendezvous_events  # noqa: E402

DIRS = [ROOT / 'outputs' / 'final_legacy_semantics_refresh_20261114' / 'inputs' / 'small_instances', ROOT / 'outputs' / 'revision_v3' / 'exact' / 'inputs_binding']
BACKBONES = ROOT / 'outputs' / 'revision_v3' / 'backbones' / 'small'
OUT = ROOT / 'outputs' / 'revision_v3' / 'exact'
OUT.mkdir(parents=True, exist_ok=True)
STATUS = {pywraplp.Solver.OPTIMAL: 'optimal', pywraplp.Solver.FEASIBLE: 'feasible',
          pywraplp.Solver.INFEASIBLE: 'infeasible', pywraplp.Solver.UNBOUNDED: 'unbounded',
          pywraplp.Solver.ABNORMAL: 'abnormal', pywraplp.Solver.NOT_SOLVED: 'not_solved'}


def load(name):
    for d in DIRS:
        if (d / f'{name}.json').exists():
            return load_instance_json(d / f'{name}.json')
    raise FileNotFoundError(name)


def _tuple_map(raw):
    if isinstance(raw, dict):
        return {tuple(int(p) for p in k.split(',')): v for k, v in raw.items()}
    return {tuple(int(p) for p in item['key']): item['value'] for item in raw}


def _route_map(raw):
    if isinstance(raw, dict):
        return {int(k): [int(x) for x in v] for k, v in raw.items()}
    return {int(item['key']): [int(x) for x in item['value']] for item in raw}


def solution_from_payload(p, name):
    sol = SolutionData(instance_name=name, status=str(p.get('status', '')), objective=float(p.get('objective', 0.0)),
                       components={})
    sol.truck_routes = _route_map(p['truck_routes'])
    sol.drone_routes = _route_map(p['drone_routes'])
    for key in ('u_truck', 'u_drone', 'z1', 'z2', 'u_sync', 'y_loaded', 'x_truck', 'x_drone'):
        if key in p:
            setattr(sol, key, _tuple_map(p[key]))
    return sol


def plan_from_solution(inst, sol, m):
    """Binary decisions of a heuristic plan in MILP indices."""
    S, E = m.data['S'], m.data['E']

    def arcs(routes):
        out = set()
        for v, r in routes.items():
            r = [int(z) for z in r]
            if len(r) < 2 or all(z == 0 for z in r):
                continue
            for a, b in zip(r[:-1], r[1:]):
                out.add((S if a == 0 else a, E if b == 0 else b, v))
        return out

    x, y = arcs(sol.truck_routes), arcs(sol.drone_routes)
    events = {(int(node), int(d), int(k)) for (node, d, k) in active_rendezvous_events(sol)}
    rho = {(int(i), int(d), int(k)) for (i, d, k), v in sol.z1.items() if v > 0.5}
    sig = {(int(i), int(d), int(k)) for (i, d, k), v in sol.z2.items() if v > 0.5}
    sK = {(int(i), int(k)) for (k, i), v in sol.u_truck.items() if v >= 0.5}
    sD = {(int(i), int(d)) for (d, i), v in sol.u_drone.items() if v >= 0.5}
    lam = set()
    for d, r in sol.drone_routes.items():
        r = [int(z) for z in r]
        if len(r) < 2 or all(z == 0 for z in r):
            continue
        loaded = True  # loaded depot departure (heuristic convention)
        for a, b in zip(r[:-1], r[1:]):
            if loaded:
                lam.add((S if a == 0 else a, E if b == 0 else b, int(d)))
            if b != 0:
                if (b, int(d)) in sD:
                    loaded = False
                if any((b, int(d), k) in rho for k in m.data['K']):
                    loaded = True
    return dict(x=x, y=y, lam=lam, sK=sK, sD=sD, rho=rho, sig=sig, u=events)


def heuristic_solution_from_plan(inst, m, plan):
    S, E = m.data['S'], m.data['E']
    sol = SolutionData(instance_name=inst.name, status='milp', objective=0.0, components={})
    sol.truck_routes = U.routes_from_arcs(plan['x'], m.data['K'], S, E)
    sol.drone_routes = U.routes_from_arcs(plan['y'], m.data['D'], S, E)
    sol.u_truck = {(k, i): (1 if (i, k) in plan['sK'] else 0) for i in m.data['C'] for k in m.data['K']}
    sol.u_drone = {(d, i): (1 if (i, d) in plan['sD'] else 0) for i in m.data['C'] for d in m.data['D']}
    sol.z1 = {key: 1 for key in plan['rho']}
    sol.z2 = {key: 1 for key in plan['sig']}
    sol.u_sync = {key: 1 for key in plan['u']}
    sol.x_truck = {(0 if i == S else i, 0 if j == E else j, k): 1 for (i, j, k) in plan['x']}
    sol.x_drone = {(0 if i == S else i, 0 if j == E else j, d): 1 for (i, j, d) in plan['y']}
    return sol


def verify(inst, m, plan):
    """Evaluate an MILP plan with the heuristic evaluator and the validator."""
    sol = heuristic_solution_from_plan(inst, m, plan)
    empty_departures = [d for d in m.data['D']
                        if any((m.data['S'], j, d) in plan['y'] for j in m.data['C'])
                        and not any((m.data['S'], j, d) in plan['lam'] for j in m.data['C'])]
    z, comps = evaluate_solution(inst, deepcopy(sol))
    findings = validate_solution(inst, deepcopy(sol))
    return dict(evaluator_objective=float(z), components=comps,
                errors=sorted({f.code for f in findings if f.severity == 'ERROR'}),
                empty_departure_drones=empty_departures, truck_routes=sol.truck_routes, drone_routes=sol.drone_routes,
                reloads=sorted(plan['rho']), swaps=sorted(plan['sig']), rendezvous=sorted(plan['u']))




def payload(sol):
    return {
        'truck_routes': {str(k): [int(x) for x in v] for k, v in sol.truck_routes.items()},
        'drone_routes': {str(k): [int(x) for x in v] for k, v in sol.drone_routes.items()},
        'u_truck': {f'{t},{c}': 1 for (t, c), v in sol.u_truck.items() if v >= 0.5},
        'u_drone': {f'{d},{c}': 1 for (d, c), v in sol.u_drone.items() if v >= 0.5},
        'u_sync': {f'{n},{d},{t}': 1 for (n, d, t), v in sol.u_sync.items() if v > 0.5},
        'z1': {f'{n},{d},{t}': 1 for (n, d, t), v in sol.z1.items() if v > 0.5},
        'z2': {f'{n},{d},{t}': 1 for (n, d, t), v in sol.z2.items() if v > 0.5},
    }


def _nils_starts(inst, routes):
    starts = []
    for k in range(50):
        seed = 2026 + int(inst.seed) + 10000 * k
        t0 = time.perf_counter()
        sol = run_nils(inst, seed=seed, max_iter=80, max_no_improve=18, time_limit=45, strict_candidate_check_cap=24,
                       full_feasibility_check_interval=1, require_feasible_incumbent=True,
                       repair_infeasible_candidates=True, repair_max_steps=4, battery_slack_ratio=0.10,
                       initial_truck_routes=deepcopy(routes))
        secs = time.perf_counter() - t0
        z, _ = evaluate_solution(inst, sol)
        errs = sorted({f.code for f in validate_solution(inst, deepcopy(sol)) if f.severity == 'ERROR'})
        starts.append(dict(k=k, seed=seed, objective=float(z), seconds=secs, errors=errs, solution=payload(sol)))
    valid = [s for s in starts if not s['errors']]
    best = min(valid, key=lambda s: (s['objective'], s['k']))
    return starts, valid, best


def _alns(inst):
    t0 = time.perf_counter()
    a = run_alns(inst, seed=2237, max_iter=40, time_limit=120, battery_slack_ratio=0.10, max_positions_per_route=3,
                 min_destroy=2, max_destroy=5)
    secs = time.perf_counter() - t0
    za, _ = evaluate_solution(inst, a)
    errs = sorted({f.code for f in validate_solution(inst, deepcopy(a)) if f.severity == 'ERROR'})
    return float(za), secs, errs, payload(a)


def heur(name):
    """M1, NILS (50 seeds) and ALNS on an exact-test instance, with the unguarded 2-opt refinement (m5, m8) and with
    the objective-guarded refinement (m5g, m8g); the guarded configuration is the primary one."""
    import src.heuristics.nils as NILS
    import src.heuristics.alns as ALNS
    inst = load(name)
    bb = json.loads((BACKBONES / f'{name}.json').read_text())
    routes = {int(k): [int(x) for x in v] for k, v in bb['truck_routes'].items()}
    m1 = _fill_solution_from_routes(inst, routes)
    z1, _ = evaluate_solution(inst, m1)
    res = dict(instance=name, n=inst.num_customers, m1_objective=float(z1), m1_seconds=bb['seconds'])
    for tag, guard in (('', False), ('g', True)):
        NILS.OBJECTIVE_GUARDED_TWO_OPT = guard
        ALNS.OBJECTIVE_GUARDED_TWO_OPT = guard
        try:
            starts, valid, best = _nils_starts(inst, routes)
            za, a_secs, a_errs, a_payload = _alns(inst)
        finally:
            NILS.OBJECTIVE_GUARDED_TWO_OPT = False
            ALNS.OBJECTIVE_GUARDED_TWO_OPT = False
        res.update({f'm5{tag}_best': best['objective'], f'm5{tag}_best_k': best['k'],
                    f'm5{tag}_distinct': sorted({round(s['objective'], 6) for s in valid}), f'm5{tag}_valid': len(valid),
                    f'm5{tag}_seconds_mean': sum(s['seconds'] for s in starts) / len(starts),
                    f'm5{tag}_solution': best['solution'], f'm8{tag}_objective': za, f'm8{tag}_seconds': a_secs,
                    f'm8{tag}_errors': a_errs, f'm8{tag}_solution': a_payload})
    json.dump(res, open(OUT / f'heur_{name}.json', 'w'), indent=1)
    print({k: v for k, v in res.items() if not k.endswith('solution')}, flush=True)


def best_solution(name, tag='g'):
    r = json.load(open(OUT / f'heur_{name}.json'))
    return r[f'm5{tag}_best'], solution_from_payload(dict(r[f'm5{tag}_solution'], status='', objective=r[f'm5{tag}_best']),
                                                      name)


def validate(name):
    rows = [validate_one(name, tag) for tag in ('g', '')]
    json.dump(dict(rows[0], unguarded=rows[1]), open(OUT / f'validate_{name}.json', 'w'), indent=1)


def validate_one(name, tag):
    inst = load(name)
    zb, sol = best_solution(name, tag)
    z_eval, _ = evaluate_solution(inst, deepcopy(sol))
    m = U.build(inst)
    plan = plan_from_solution(inst, sol, m)
    U.fix_plan(m, plan)
    t0 = time.monotonic()
    st = m.solver.Solve()
    row = dict(instance=name, m5_objective=zb, evaluator=z_eval, milp_fixed_status=STATUS.get(st, st),
               milp_fixed_objective=(m.solver.Objective().Value() if st in (0, 1) else None),
               seconds=time.monotonic() - t0)
    row['abs_diff'] = abs(row['milp_fixed_objective'] - z_eval) if row['milp_fixed_objective'] is not None else None
    if st in (0, 1):
        # battery on arrival: MILP variables against the evaluator's drone-state simulation (own swaps)
        from src.drone_state import simulate_drone_states
        sim_sol = deepcopy(sol)
        evaluate_solution(inst, sim_sol)
        sim = simulate_drone_states(inst, sim_sol)
        E = m.data['E']
        active = {int(d) for d, r in sol.drone_routes.items() if any(int(x) != 0 for x in r)}
        diffs = [abs(m.var['barr'][(E if leg.to_node == 0 else leg.to_node, leg.drone_id)].solution_value()
                     - leg.battery_after_arrival_wh) for leg in sim.legs if int(leg.drone_id) in active]
        row['battery_legs_compared'] = len(diffs)
        row['battery_max_abs_diff_wh'] = max(diffs) if diffs else 0.0
    return row
    print(row, flush=True)


def solve(name, tlim, backend='SCIP'):
    inst = load(name)
    m = U.build(inst, backend=backend)
    m.solver.SetNumThreads(1)
    m.solver.SetTimeLimit(int(tlim * 1000))
    if backend == 'SCIP':
        m.solver.SetSolverSpecificParametersAsString('limits/gap = 0\nlimits/absgap = 0\nrandomization/randomseedshift = 0\n')
    t0 = time.monotonic()
    st = m.solver.Solve()
    secs = time.monotonic() - t0
    res = dict(instance=name, n=inst.num_customers, backend=backend, solver_version=m.solver.SolverVersion(),
               time_limit=tlim, status=STATUS.get(st, st), seconds=secs, nodes=m.solver.nodes(), counts=m.counts)
    if st in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        res['primal'] = m.solver.Objective().Value()
        res['dual_bound'] = m.solver.Objective().BestBound()
        plan = U.solution_plan(m)
        res['plan'] = {k: sorted(v) for k, v in plan.items()}
        res['verification'] = verify(inst, m, plan)
    else:
        res['dual_bound'] = m.solver.Objective().BestBound() if st != pywraplp.Solver.NOT_SOLVED else None
    json.dump(res, open(OUT / f'solve_{backend.lower()}_{name}.json', 'w'), indent=1, default=str)
    print({k: v for k, v in res.items() if k not in ('plan', 'verification')}, flush=True)
    if 'verification' in res:
        print('verification', {k: v for k, v in res['verification'].items() if k in ('evaluator_objective', 'errors', 'empty_departure_drones')})


def highs_model(name):
    """Pass the OR-Tools model to HiGHS in full double precision (the OR-Tools MPS export rounds coefficients
    to six significant digits, which makes the SCIP optimum slightly infeasible in the exported file)."""
    import highspy
    import numpy as np
    from ortools.linear_solver import linear_solver_pb2
    inst = load(name)
    m = U.build(inst, backend='SCIP')
    proto = linear_solver_pb2.MPModelProto()
    m.solver.ExportModelToProto(proto)
    assert not proto.maximize
    lp = highspy.HighsLp()
    lp.num_col_ = len(proto.variable)
    lp.num_row_ = len(proto.constraint)
    lp.col_cost_ = np.array([v.objective_coefficient for v in proto.variable], dtype=float)
    lp.col_lower_ = np.array([v.lower_bound for v in proto.variable], dtype=float)
    lp.col_upper_ = np.array([v.upper_bound for v in proto.variable], dtype=float)
    lp.row_lower_ = np.array([c.lower_bound for c in proto.constraint], dtype=float)
    lp.row_upper_ = np.array([c.upper_bound for c in proto.constraint], dtype=float)
    lp.offset_ = float(proto.objective_offset)
    starts, index, value = [0], [], []
    for c in proto.constraint:
        index.extend(int(k) for k in c.var_index)
        value.extend(float(a) for a in c.coefficient)
        starts.append(len(index))
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.num_col_ = lp.num_col_
    lp.a_matrix_.num_row_ = lp.num_row_
    lp.a_matrix_.start_ = np.array(starts, dtype=np.int32)
    lp.a_matrix_.index_ = np.array(index, dtype=np.int32)
    lp.a_matrix_.value_ = np.array(value, dtype=float)
    lp.integrality_ = [highspy.HighsVarType.kInteger if v.is_integer else highspy.HighsVarType.kContinuous
                       for v in proto.variable]
    lp.col_names_ = [v.name for v in proto.variable]
    lp.row_names_ = [c.name or f'r{i}' for i, c in enumerate(proto.constraint)]
    return lp


def highs(name, tlim):
    import highspy
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('time_limit', float(tlim))
    h.setOptionValue('mip_rel_gap', 0.0)
    h.setOptionValue('mip_abs_gap', 0.0)
    h.setOptionValue('threads', 1)
    h.setOptionValue('random_seed', 0)
    h.passModel(highs_model(name))
    h.writeModel(str(OUT / f'model_{name}_full.mps'))
    t0 = time.monotonic()
    h.run()
    secs = time.monotonic() - t0
    info = h.getInfo()
    res = dict(instance=name, backend='HiGHS', solver_version=h.version(), time_limit=tlim,
               status=h.modelStatusToString(h.getModelStatus()), seconds=secs,
               primal=info.objective_function_value, dual_bound=info.mip_dual_bound, gap=info.mip_gap,
               nodes=info.mip_node_count)
    json.dump(res, open(OUT / f'solve_highs_{name}.json', 'w'), indent=1, default=str)
    print(res, flush=True)




if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'heur':
        heur(sys.argv[2])
    elif mode == 'validate':
        validate(sys.argv[2])
    elif mode == 'solve':
        solve(sys.argv[2], float(sys.argv[3]))
    elif mode == 'highs':
        highs(sys.argv[2], float(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
