"""Revised design on the real-data case: M1-M8 on the eight scaled instances (Table 18).

M1 is the common priority-aware backbone (3-second OR-Tools limit, backbone_pa/real); M2 applies the simple-drone
rule to it; M3-M7 start from it with the real-case configuration of the previous version (180-second budget);
M8 is the repaired ALNS with the settings of the synthetic study and a 180-second budget.

Usage: python3 -I run_real_v2.py [METHOD,METHOD,...]
Records: outputs/revision_v3/real_case/{lambda}__{method}.json (resumable)
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path

HERE = ROOT / 'outputs' / 'revision_v3'
sys.path.insert(0, str(ROOT))

from src.experiments.refresh_legacy_semantics import LAMBDAS, solution_metrics, validator_result  # noqa: E402
from src.experiments.run_real_case import _make_config  # noqa: E402
from src.heuristics.alns import run_alns  # noqa: E402
from src.heuristics.baselines import (nils_no_local_search_baseline, nils_no_perturbation_baseline,  # noqa: E402
                                      no_unpairing_baseline, paired_baseline, simple_drone_assignment_baseline)
from src.heuristics.construction import _fill_solution_from_routes  # noqa: E402
from src.heuristics.nils import evaluate_solution, run_nils  # noqa: E402
from src.heuristics import nils as NILS  # noqa: E402
from src.heuristics import alns as ALNS  # noqa: E402
from src.instance_generator import load_instance_json  # noqa: E402

INST = ROOT / 'outputs' / 'final_legacy_semantics_refresh_20261114' / 'inputs' / 'real_case_instances'
BB = ROOT / 'outputs' / 'revision_v3' / 'backbones' / 'real'
OUT = HERE / 'out_real'
METHODS = [('truck_backbone', 'M1', 'M5'), ('simple_drone', 'M2', 'M5'), ('paired_baseline', 'M3', 'M3'),
           ('no_unpairing', 'M4', 'M4'), ('nils', 'M5', 'M5'), ('nils_no_local_search', 'M6', 'M5'),
           ('nils_no_perturbation', 'M7', 'M5'), ('paired_baseline_guarded', 'M3-G', 'M3'), ('no_unpairing_guarded', 'M4-G', 'M4'),
           ('nils_guarded', 'M5-G', 'M5'), ('nils_no_perturbation_guarded', 'M7-G', 'M5'),
           ('feasibility_aware_alns', 'M8', 'M5'), ('feasibility_aware_alns_guarded', 'M8-G', 'M5')]


def run(method, inst, config, routes):
    if method.endswith('_guarded'):
        NILS.OBJECTIVE_GUARDED_TWO_OPT = True
        ALNS.OBJECTIVE_GUARDED_TWO_OPT = True
        try:
            return run(method[:-len('_guarded')], inst, config, routes)
        finally:
            NILS.OBJECTIVE_GUARDED_TWO_OPT = False
            ALNS.OBJECTIVE_GUARDED_TWO_OPT = False
    r = deepcopy(routes)
    if method == 'truck_backbone':
        sol = _fill_solution_from_routes(inst, r)
        sol.objective, sol.components = evaluate_solution(inst, sol)
        return sol
    if method == 'simple_drone':
        return simple_drone_assignment_baseline(inst, config, initial_truck_routes=r).solution
    if method == 'paired_baseline':
        return paired_baseline(inst, config, initial_truck_routes=r).solution
    if method == 'no_unpairing':
        return no_unpairing_baseline(inst, config, initial_truck_routes=r).solution
    if method == 'nils':
        return run_nils(inst, seed=config.heuristics.random_seed, max_iter=config.heuristics.max_outer_iter,
                        max_no_improve=config.heuristics.max_no_improve, time_limit=config.heuristics.time_limit_seconds,
                        battery_slack_ratio=float(inst.metadata.get('battery_slack_ratio', 0.10)),
                        max_displacement_candidates=config.heuristics.max_displacement_candidates,
                        max_repair_candidates=config.heuristics.max_repair_candidates, initial_truck_routes=r)
    if method == 'nils_no_local_search':
        return nils_no_local_search_baseline(inst, config, initial_truck_routes=r).solution
    if method == 'nils_no_perturbation':
        return nils_no_perturbation_baseline(inst, config, initial_truck_routes=r).solution
    if method == 'feasibility_aware_alns':
        return run_alns(inst, seed=2237, max_iter=40, time_limit=180, battery_slack_ratio=0.10,
                        max_positions_per_route=3, min_destroy=2, max_destroy=5)
    raise ValueError(method)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for lam in LAMBDAS:
        name = f'real_case_lambda_{lam:.3f}'
        inst = load_instance_json(INST / f'{name}.json')
        bb = json.loads((BB / f'{name}.json').read_text())
        config = _make_config(seed=inst.seed)
        for method, code, arch in METHODS:
            if len(sys.argv) > 1 and method not in sys.argv[1].split(','):
                continue
            path = OUT / f'{lam:.3f}__{method}.json'
            if path.exists():
                continue
            if bb.get('truck_routes') is None and not method.startswith('feasibility_aware_alns'):
                rec = {'lambda': lam, 'method': method, 'code': code, 'status': 'no_backbone',
                       'validators': {'final_valid': False}, 'metrics': {}}
                path.write_text(json.dumps(rec))
                continue
            routes = {int(k): [int(x) for x in v] for k, v in (bb.get('truck_routes') or {}).items()}
            t0 = time.perf_counter()
            try:
                sol = run(method, inst, config, routes)
                secs = time.perf_counter() - t0 if method != 'truck_backbone' else float(bb['seconds'])
                rec = {'lambda': lam, 'method': method, 'code': code, 'status': 'complete', 'elapsed_wall_seconds': secs,
                       'metrics': solution_metrics(inst, sol), 'validators': validator_result(inst, sol, arch),
                       'backbone_objective': bb.get('objective')}
            except Exception as exc:
                rec = {'lambda': lam, 'method': method, 'code': code, 'status': 'exception', 'exception': repr(exc),
                       'traceback': traceback.format_exc(), 'validators': {'final_valid': False}, 'metrics': {}}
            path.write_text(json.dumps(rec))
            print(lam, code, rec['status'], rec.get('metrics', {}).get('candidate_objective'),
                  rec['validators'].get('final_valid'), flush=True)


if __name__ == '__main__':
    main()
