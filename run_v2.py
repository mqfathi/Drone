"""Revised design: all methods on the frozen 720-instance design with the revised code version (rerun2/repo).

Changes relative to the original design (disclosed in the manuscript):
  * common backbone: priority-aware OR-Tools truck routes (fixed 3-second limit), persisted in
    outputs/revision_v3/backbones/design; M1 is this backbone, and M2-M7 start from it;
  * NILS family (M3-M7): objective-aware 2-opt refinement of the backbone before the search, and the
    (refined) backbone is the initial best incumbent;
  * M8: repair operators check partial plans with every validator condition except the coverage of
    customers not yet reinserted; complete coverage is required before acceptance;
  * all methods: loaded-flight power and reload weights of the parcel actually carried.

Usage: python3 -I run_v2.py WORKER WORKERS [--ids=ID,ID] [--methods=m1,m2] [--reverse] [--out=DIR]
Records: outputs/revision_v3/records/{instance}__{method}.json.gz (resumable; written atomically)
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
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

HERE = ROOT
REPO = ROOT
OUT = ROOT / 'outputs' / 'revision_v3'
BACKBONES = ROOT / 'outputs' / 'revision_v3' / 'backbones' / 'design'
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import yaml  # noqa: E402

from src.parameters import build_search_config  # noqa: E402
from src.instance_generator import load_instance_json  # noqa: E402
from src.experiments.heuristic_study import _run_method, _scenario_config  # noqa: E402
from src.heuristics import nils as NILS  # noqa: E402
from src.heuristics.baselines import (nils_no_local_search_baseline, nils_no_perturbation_baseline,  # noqa: E402
                                      simple_drone_assignment_baseline)
from src.heuristics.construction import _fill_solution_from_routes  # noqa: E402
from src.heuristics.nils import evaluate_solution, default_drone_to_truck  # noqa: E402
from src.heuristics.architecture import validate_drone_architecture  # noqa: E402
from src.feasibility import validate_solution  # noqa: E402
from src.heuristics.alns import run_alns  # noqa: E402
from src.heuristics import alns as ALNS  # noqa: E402
import dataclasses  # noqa: E402

FROZEN_DIR = REPO / 'outputs/final_m3_m4_m5_alns_720_semantics_corrected_20261113'
RAW = REPO / 'outputs/full_m3_m4_m5_alns_720_frozen_20261106/raw'
METHODS = ['truck_backbone', 'simple_drone', 'paired_baseline', 'no_unpairing', 'nils', 'nils_no_local_search',
           'nils_no_perturbation', 'feasibility_aware_alns']
ARCH = {'truck_backbone': 'M5', 'simple_drone': 'M5', 'paired_baseline': 'M3', 'no_unpairing': 'M4', 'nils': 'M5',
        'nils_no_local_search': 'M5', 'nils_no_perturbation': 'M5', 'feasibility_aware_alns': 'M5',
        'nils_guarded': 'M5', 'alns_truck_only': 'M5', 'alns_time_matched': 'M5', 'paired_baseline_guarded': 'M3',
        'no_unpairing_guarded': 'M4', 'nils_no_perturbation_guarded': 'M5', 'feasibility_aware_alns_guarded': 'M5',
        'alns_truck_only_guarded': 'M5', 'alns_time_matched_guarded': 'M5'}
SEED = 2026
M8E_REFERENCE = 'nils_guarded'


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if hasattr(value, 'item'):
        return value.item()
    return value


def solution_payload(solution):
    """Full solution payload (same format as run_all.py; read by _solution_from_final_payload)."""
    payload = {}
    for name, value in vars(solution).items():
        if name in {'truck_routes', 'drone_routes'}:
            payload[name] = {str(int(v)): [int(x) for x in r] for v, r in sorted(value.items(), key=lambda p: int(p[0]))}
        elif isinstance(value, dict) and any(isinstance(k, tuple) for k in value):
            payload[name] = [{'key': _json_safe(list(k)), 'value': _json_safe(v)}
                             for k, v in sorted(value.items(), key=lambda p: repr(p[0]))]
        else:
            payload[name] = _json_safe(value)
    return payload


def scenario_from_instance(instance):
    md = instance.metadata
    return {
        'scenario_id': str(md['scenario_id']), 'n': int(instance.num_customers),
        'eligible_share': float(md['eligible_share_target']), 'drones_available': int(instance.num_drones),
        'endurance': str(md['endurance_level']), 'speed_ratio': float(md['speed_ratio']),
        'handling_time': str(md['handling_time_class']), 'spatial_pattern': str(md['spatial_pattern']),
        'priority_weight_profile': str(md['priority_weight_profile']),
        'battery_slack_ratio': float(md.get('battery_slack_ratio', 0.10)),
        'depot_position': str(md.get('depot_position', 'peripheral')),
    }


def alns_arguments(cfg):
    """Arguments of M8 (identical to feasibility_aware_alns_baseline)."""
    exp_cfg = dict(cfg.experiment or {})
    return dict(
        seed=int(cfg.seed + 211),
        max_iter=int(exp_cfg.get('alns_max_iter', max(40, cfg.heuristics.max_outer_iter * 4))),
        time_limit=float(exp_cfg.get('alns_time_limit_seconds', min(60, max(10, cfg.heuristics.time_limit_seconds)))),
        battery_slack_ratio=float(exp_cfg.get('battery_slack_ratio', exp_cfg.get('alns_battery_slack_ratio', 0.10))),
        max_positions_per_route=int(exp_cfg.get('alns_max_positions_per_route', 6)),
        max_destroy=int(exp_cfg.get('alns_max_destroy', 8)),
    )


def truck_only_view(instance):
    """Copy of the instance in which no customer is drone-eligible (M8-T); plans are evaluated on the original."""
    view = deepcopy(instance)
    view.metadata = dict(view.metadata)
    view.metadata['drone_eligible_customers'] = []
    view.drones = [dataclasses.replace(d, capacity_kg=0.0) for d in view.drones]
    assert min(c.demand_kg for c in view.customers) > 0.0
    return view


def run_method(method, instance, cfg, routes, budget=None):
    if method == 'truck_backbone':
        sol = _fill_solution_from_routes(instance, deepcopy(routes))
        sol.objective, sol.components = evaluate_solution(instance, sol)
        return sol
    if method == 'simple_drone':
        return simple_drone_assignment_baseline(instance, cfg, initial_truck_routes=deepcopy(routes)).solution
    if method in ('paired_baseline', 'no_unpairing', 'nils'):
        return _run_method(instance, cfg, method, initial_truck_routes=deepcopy(routes))
    if method.endswith('_guarded'):
        # objective-guarded arms: a 2-opt result is kept only if it does not raise the complete objective
        NILS.OBJECTIVE_GUARDED_TWO_OPT = True
        ALNS.OBJECTIVE_GUARDED_TWO_OPT = True
        try:
            return run_method(method[:-len('_guarded')], instance, cfg, routes, budget=budget)
        finally:
            NILS.OBJECTIVE_GUARDED_TWO_OPT = False
            ALNS.OBJECTIVE_GUARDED_TWO_OPT = False
    if method == 'nils_no_local_search':
        return nils_no_local_search_baseline(instance, cfg, initial_truck_routes=deepcopy(routes), seed=SEED).solution
    if method == 'nils_no_perturbation':
        return nils_no_perturbation_baseline(instance, cfg, initial_truck_routes=deepcopy(routes), seed=SEED).solution
    if method == 'feasibility_aware_alns':
        return _run_method(instance, cfg, method)
    if method == 'alns_truck_only':
        return run_alns(truck_only_view(instance), **alns_arguments(cfg))
    if method == 'alns_time_matched':
        args = alns_arguments(cfg)
        args['time_limit'] = float(budget)
        return run_alns(instance, **args)
    raise ValueError(method)


def main():
    worker, workers = int(sys.argv[1]), int(sys.argv[2])
    only_ids, methods, reverse = None, METHODS, False
    for arg in sys.argv[3:]:
        if arg.startswith('--ids='):
            only_ids = arg.split('=', 1)[1].split(',')
        if arg.startswith('--methods='):
            methods = arg.split('=', 1)[1].split(',')
        if arg == '--reverse':
            reverse = True
        if arg.startswith('--out='):
            global OUT
            OUT = Path(arg.split('=', 1)[1])
    (OUT / 'records').mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    log = open(OUT / 'logs' / f'worker{worker}{"r" if reverse else ""}.log', 'a', buffering=1)
    config = build_search_config(yaml.safe_load((FROZEN_DIR / 'run_config.yaml').read_text()))
    rows = list(csv.DictReader(open(FROZEN_DIR / 'input_manifest.csv')))
    order = [r['instance_id'] for r in rows]
    if only_ids is not None:
        order = [i for i in order if i in set(only_ids)]
    if reverse:
        order = list(reversed(order))
    for idx, iid in enumerate(order):
        if idx % workers != worker:
            continue
        instance = load_instance_json(RAW / f'{iid}.json')
        cfg = _scenario_config(config, scenario_from_instance(instance))
        backbone = json.loads((BACKBONES / f'{iid}.json').read_text())
        routes = {int(k): [int(x) for x in v] for k, v in backbone['truck_routes'].items()}
        for method in methods:
            path = OUT / 'records' / f'{iid}__{method}.json.gz'
            if path.exists():
                continue
            budget = None
            t0 = time.monotonic()
            try:
                if method in ('alns_time_matched', 'alns_time_matched_guarded'):
                    # realized effort of the primary M5 (objective-guarded 2-opt) on this instance: search time plus
                    # backbone construction time
                    with gzip.open(OUT / 'records' / f'{iid}__{M8E_REFERENCE}.json.gz', 'rt', encoding='utf-8') as fh:
                        budget = float(json.load(fh)['runtime_seconds']) + float(backbone['seconds'])
                    t0 = time.monotonic()
                raw = run_method(method, instance, cfg, routes, budget=budget)
                runtime = time.monotonic() - t0
                if method == 'truck_backbone':
                    runtime = float(backbone['seconds'])
                evaluated = deepcopy(raw)
                evaluated.objective, comps = evaluate_solution(instance, evaluated)
                findings = validate_solution(instance, deepcopy(evaluated))
                pairing = default_drone_to_truck(instance) if ARCH[method] == 'M3' else None
                arch = validate_drone_architecture(instance, evaluated, ARCH[method], pairing)
                record = {
                    'instance_id': iid, 'method': method, 'n': instance.num_customers,
                    'runtime_seconds': runtime, 'objective': float(evaluated.objective),
                    'raw_objective': float(raw.objective), 'components': _json_safe(comps),
                    'raw_components': _json_safe(dict(raw.components or {})),
                    'backbone_objective': float(backbone['objective']),
                    'error_codes': sorted({f.code for f in findings if f.severity == 'ERROR'}),
                    'architecture_violations': len(arch), 'seed': SEED, 'status': getattr(raw, 'status', None),
                    'time_budget_seconds': budget,
                    'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                    'evaluated_solution': solution_payload(evaluated),
                }
            except Exception as exc:  # recorded, never silently replaced
                runtime = time.monotonic() - t0
                record = {'instance_id': iid, 'method': method, 'n': instance.num_customers,
                          'runtime_seconds': runtime, 'exception': repr(exc), 'traceback': traceback.format_exc()}
            tmp = path.with_suffix('.tmp')
            with gzip.open(tmp, 'wt', encoding='utf-8') as fh:
                json.dump(record, fh)
            os.replace(tmp, path)
            log.write(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {iid} {method} n={instance.num_customers} "
                      f"t={runtime:.1f}s obj={record.get('objective')} bb={record.get('backbone_objective')} "
                      f"err={record.get('error_codes', record.get('exception'))}\n")
    log.write(f"{datetime.now(timezone.utc).isoformat()} WORKER {worker} DONE\n")


if __name__ == '__main__':
    main()
