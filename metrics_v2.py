"""Per-plan metrics for all methods, computed with the evaluator of a given code version.

Usage: python3 -I metrics_v2.py OUT [WORKER WORKERS]
  REPO   code version whose evaluator/validator is used (original or patched repository)
  SOURCE 'archived' (frozen run records + audit payloads) or 'rerun' (records of run_all.py)
  OUT    output JSON-lines file, one row per (instance, method)
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import csv
import gzip
import json
import statistics
import sys
from pathlib import Path

REPO = ROOT
SOURCE = 'v2'
OUT = Path(sys.argv[1])
sys.path.insert(0, str(REPO))

from src.experiments.final_submission_evidence_audit import _solution_from_final_payload  # noqa: E402
from src.instance_generator import load_instance_json  # noqa: E402
from src.heuristics.nils import evaluate_solution, compute_drone_operation_metrics, default_drone_to_truck  # noqa: E402
from src.heuristics.architecture import validate_drone_architecture, active_rendezvous_events  # noqa: E402
from src.heuristics.construction import _fill_solution_from_routes  # noqa: E402
from src.feasibility import validate_solution  # noqa: E402
from src.timing import compute_synchronization_waiting  # noqa: E402
from src.experiments.refresh_legacy_semantics import sortie_diagnostics  # noqa: E402
from src.distance_utils import euclidean_distance, manhattan_distance  # noqa: E402

ARCH_ROOT = REPO / 'outputs'
FROZEN = ARCH_ROOT / 'final_m3_m4_m5_alns_720_semantics_corrected_20261113'
RAW = ARCH_ROOT / 'full_m3_m4_m5_alns_720_frozen_20261106/raw'
AUDIT = ARCH_ROOT / 'final_submission_evidence_audit_20261125/new_method_raw_results.jsonl'
RERUN = Path(__import__('os').environ.get('V2_RECORDS', str(ROOT / 'outputs' / 'revision_v3' / 'records')))
BACKBONES = ROOT / 'outputs' / 'revision_v3' / 'backbones' / 'design'
CODE = {'paired_baseline': 'M3', 'no_unpairing': 'M4', 'nils': 'M5', 'nils_no_local_search': 'M6',
        'nils_no_perturbation': 'M7', 'feasibility_aware_alns': 'M8', 'simple_drone': 'M2',
        'alns_truck_only': 'M8-T', 'alns_time_matched': 'M8-E', 'nils_guarded': 'M5-G', 'paired_baseline_guarded': 'M3-G',
        'no_unpairing_guarded': 'M4-G', 'nils_no_perturbation_guarded': 'M7-G',
        'paired_baseline_unguarded': 'M3-U', 'no_unpairing_unguarded': 'M4-U', 'nils_unguarded': 'M5-U',
        'nils_no_perturbation_unguarded': 'M7-U', 'feasibility_aware_alns_unguarded': 'M8-U',
        'feasibility_aware_alns_guarded': 'M8-G', 'alns_truck_only_guarded': 'M8-T-G', 'alns_time_matched_guarded': 'M8-E-G'}
KEEP = ('iterations', 'alns_repairs_completed', 'alns_accepted_moves', 'improving_moves_accepted',
        'alns_infeasible_rejections', 'candidate_reassignments_evaluated', 'backbone_refinement_applied',
        'backbone_refinement_gain', 'outer_iterations', 'accepted_moves')
ARCH = {'M2': 'M5', 'M3': 'M3', 'M4': 'M4', 'M5': 'M5', 'M6': 'M5', 'M7': 'M5', 'M8': 'M5', 'M1': 'M5',
        'M8-T': 'M5', 'M8-E': 'M5', 'M5-G': 'M5', 'M3-G': 'M3', 'M4-G': 'M4', 'M7-G': 'M5',
        'M3-U': 'M3', 'M4-U': 'M4', 'M5-U': 'M5', 'M7-U': 'M5', 'M8-U': 'M5', 'M8-G': 'M5', 'M8-T-G': 'M5',
        'M8-E-G': 'M5'}


def plan_metrics(inst, sol, code, runtime):
    z, comps = evaluate_solution(inst, sol)
    findings = validate_solution(inst, sol)
    errors = sorted({f.code for f in findings if f.severity == 'ERROR'})
    pairing = default_drone_to_truck(inst) if ARCH[code] == 'M3' else None
    arch = validate_drone_architecture(inst, sol, ARCH[code], pairing)
    coords = inst.coordinate_map()
    truck_km = sum(manhattan_distance(coords[a], coords[b]) for r in sol.truck_routes.values() for a, b in zip(r, r[1:]))
    drone_km = sum(euclidean_distance(coords[a], coords[b]) for r in sol.drone_routes.values() for a, b in zip(r, r[1:]))
    sync = compute_synchronization_waiting(inst, sol)
    op = compute_drone_operation_metrics(inst, sol)
    sorties = sortie_diagnostics(inst, sol)
    delivery = {}
    for c in inst.customers:
        cid = c.node_id
        d = next((d for d in inst.drone_ids() if sol.u_drone.get((d, cid), 0) >= 0.5), None)
        t = next((t for t in inst.truck_ids() if sol.u_truck.get((t, cid), 0) >= 0.5), None)
        if d is not None:
            delivery[cid] = sol.a_drone.get((d, cid))
        elif t is not None:
            delivery[cid] = sol.a_truck.get((t, cid))
    hp = [c for c in inst.customers if c.priority == 'high']
    tard = {p: sum(float(sol.tardiness.get(c.node_id, 0.0)) for c in inst.customers if c.priority == p)
            for p in ('high', 'medium', 'low')}
    md = inst.metadata
    return {
        'n': inst.num_customers, 'drones': inst.num_drones, 'endurance': md['endurance_level'],
        'speed_ratio': float(md['speed_ratio']), 'handling': md['handling_time_class'],
        'spatial': md['spatial_pattern'], 'profile': md['priority_weight_profile'],
        'eligible_target': float(md['eligible_share_target']),
        'objective': float(z), 'truck_cost': float(comps.get('truck_cost', 0.0)),
        'drone_cost': float(comps.get('drone_cost', 0.0)), 'tardiness_cost': float(comps.get('tardiness_cost', 0.0)),
        'errors': errors, 'arch_violations': len(arch), 'valid': (not errors) and not arch,
        'runtime': runtime, 'truck_km': truck_km, 'drone_km': drone_km,
        'drone_served': int(op.get('drone_served_customers', 0)),
        'drone_share': int(op.get('drone_served_customers', 0)) / max(1, inst.num_customers),
        'rendezvous': len(active_rendezvous_events(sol)),
        'reloads': int(sum(v >= 0.5 for v in sol.z1.values())), 'swaps': int(sum(v >= 0.5 for v in sol.z2.values())),
        'sync_wait': float(sync.get('total_waiting_minutes', 0.0)),
        'sorties': {k: int(v) for k, v in sorties.items()},
        'hpt': tard['high'], 'mpt': tard['medium'], 'lpt': tard['low'],
        'hp_ids': [c.node_id for c in hp],
        'hp_delivery': [None if delivery.get(c.node_id) is None else float(delivery[c.node_id]) for c in hp],
        'hp_ub': [float(c.ub) for c in hp],
        'hp_on_time': int(sum((delivery.get(c.node_id) is not None) and delivery[c.node_id] <= c.ub + 1e-9 for c in hp)),
    }


def main():
    rows = list(csv.DictReader(open(FROZEN / "input_manifest.csv")))
    if len(sys.argv) > 3:
        k, w = int(sys.argv[2]), int(sys.argv[3])
        rows = [r for idx, r in enumerate(rows) if idx % w == k]
    audit = {}
    if SOURCE == 'archived':
        with open(AUDIT) as fh:
            for line in fh:
                rec = json.loads(line)
                audit[(rec['instance_id'], rec['method'])] = rec
    out = open(OUT, 'w')
    for row in rows:
        iid = row['instance_id']
        if not (RERUN / f'{iid}__nils.json.gz').exists():
            continue
        inst = load_instance_json(RAW / f'{iid}.json')
        entry = json.loads((BACKBONES / f'{iid}.json').read_text())
        routes = {int(k): [int(x) for x in v] for k, v in entry['truck_routes'].items()}
        m1 = _fill_solution_from_routes(inst, routes)
        rec = plan_metrics(inst, m1, 'M1', float(entry['seconds']))
        rec.update(instance=iid, method='M1')
        out.write(json.dumps(rec) + '\n')
        # reference of the previous version: its persisted greedy/distance-based backbone, evaluated with the
        # revised evaluator (decomposition component "priority-aware ground routing")
        prev = json.loads((REPO / row['backbone_file']).read_text())
        prev_routes = {int(k): [int(x) for x in v] for k, v in prev['truck_routes'].items()}
        rec = plan_metrics(inst, _fill_solution_from_routes(inst, prev_routes), 'M1', None)
        rec.update(instance=iid, method='M1-prev')
        out.write(json.dumps(rec) + '\n')
        for name, code in CODE.items():
            if SOURCE == 'archived':
                if code in ('M2', 'M6', 'M7'):
                    a = audit[(iid, code)]
                    if a.get('solution_payload') is None:
                        out.write(json.dumps({'instance': iid, 'method': code, 'valid': False, 'n': inst.num_customers}) + '\n')
                        continue
                    sol = _solution_from_final_payload(a['solution_payload'])
                    runtime = a.get('algorithm_wall_seconds')
                    extra = {'elapsed_wall_seconds': a.get('elapsed_wall_seconds'),
                             'audit_valid': a.get('valid_run'), 'audit_objective': a.get('objective')}
                else:
                    with gzip.open(FROZEN / 'run_records' / f'{iid}__{name}.json.gz', 'rt') as fh:
                        r = json.load(fh)
                    sol = _solution_from_final_payload(r['evaluated_solution'])
                    runtime = r['method_runtime_seconds']
                    extra = {}
            else:
                path = RERUN / f'{iid}__{name}.json.gz'
                if not path.exists():
                    continue
                with gzip.open(path, 'rt') as fh:
                    r = json.load(fh)
                if 'evaluated_solution' not in r:
                    out.write(json.dumps({'instance': iid, 'method': code, 'valid': False, 'n': inst.num_customers,
                                          'exception': r.get('exception')}) + '\n')
                    continue
                sol = _solution_from_final_payload(r['evaluated_solution'])
                runtime = r['runtime_seconds']
                raw = r.get('raw_components') or {}
                extra = {'time_budget': r.get('time_budget_seconds'), 'backbone_objective': r.get('backbone_objective'),
                         'raw': {k: raw.get(k) for k in KEEP if k in raw}}
            rec = plan_metrics(inst, sol, code, runtime)
            rec.update(instance=iid, method=code, **extra)
            out.write(json.dumps(rec) + '\n')
    out.close()
    print('done', OUT)


if __name__ == '__main__':
    main()
