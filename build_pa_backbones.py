"""Common priority-aware truck backbone for the revised design.

For every instance, the truck-only restriction of the UTDRP-DP is solved with the OR-Tools routing model of
run_truck_priority.py (truck cost per km, service and travel times, window lower bounds, route-duration limit,
truck capacities, class-weighted lateness beyond ell_i) with a fixed time limit (default 3 s). The routes are
evaluated and validated with the common evaluator and persisted; they are the M1 plan and the starting truck
routes of M2-M7.

Usage: python3 -I build_pa_backbones.py SET WORKER WORKERS [SECONDS]
  SET in {design, small, real}; design = the 720 frozen instances, small = out_exact instances, real = case study
Output: backbone_pa/{SET}/{instance}.json (resumable; written atomically)
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = ROOT / 'outputs' / 'revision_v3'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from run_all import FROZEN_DIR, RAW  # noqa: E402
from run_truck_priority import solve  # noqa: E402
from src.feasibility import validate_solution  # noqa: E402
from src.heuristics.construction import _fill_solution_from_routes  # noqa: E402
from src.heuristics.nils import evaluate_solution  # noqa: E402
from src.instance_generator import load_instance_json  # noqa: E402


def instance_paths(which):
    if which == 'design':
        rows = list(csv.DictReader(open(FROZEN_DIR / 'input_manifest.csv')))
        return [(r['instance_id'], RAW / f"{r['instance_id']}.json") for r in rows]
    if which == 'small':
        return [(p.stem, p) for p in sorted((HERE / 'inputs_sr' / 'small_instances').glob('*.json'))] + \
               [(p.stem, p) for p in sorted((HERE / 'inputs_exact_binding').glob('*.json'))]
    if which == 'real':
        return [(p.stem, p) for p in sorted((HERE / 'inputs_sr' / 'real_case_instances').glob('*.json'))]
    raise SystemExit(f'unknown set {which}')


def main():
    which, worker, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
    out_dir = HERE / 'backbone_pa' / which
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / f'log_worker{worker}.txt', 'a', buffering=1)
    for idx, (iid, path) in enumerate(instance_paths(which)):
        if idx % workers != worker:
            continue
        target = out_dir / f'{iid}.json'
        if target.exists():
            continue
        inst = load_instance_json(path)
        t0 = time.monotonic()
        routes, status, routing_obj = solve(inst, seconds)
        elapsed = time.monotonic() - t0
        rec = {'instance_id': iid, 'source': str(path.name), 'time_limit_seconds': seconds, 'seconds': elapsed,
               'routing_status': status, 'routing_objective': routing_obj,
               'completed_at_utc': datetime.now(timezone.utc).isoformat()}
        if routes is None:
            rec.update(truck_routes=None, objective=None, error_codes=['NO_SOLUTION'])
        else:
            sol = _fill_solution_from_routes(inst, routes)
            z, comps = evaluate_solution(inst, sol)
            rec.update(truck_routes={str(k): v for k, v in routes.items()}, objective=float(z),
                       components={k: float(v) for k, v in comps.items() if isinstance(v, (int, float))},
                       error_codes=sorted({f.code for f in validate_solution(inst, sol) if f.severity == 'ERROR'}))
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, target)
        log.write(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {iid} t={elapsed:.2f}s z={rec['objective']} "
                  f"err={rec['error_codes']}\n")


if __name__ == '__main__':
    main()
