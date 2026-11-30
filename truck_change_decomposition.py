"""Separate drone deployment from truck re-optimization in the NILS (M5) improvements over M1.

Reads the existing run records only (no optimization). For every instance:
  * drone-served customers  = customers absent from the M5 truck routes;
  * residual backbone        = M1 truck routes with the drone-served customers removed;
  * a plan keeps the backbone sequence if every M5 truck route equals the residual route of the same truck.
Also reports the gain of the objective-aware backbone refinement recorded by NILS.

Usage: python3 -I truck_change_decomposition.py RECORDS_DIR OUT.json [METHOD_FILE_SUFFIX]
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import gzip
import json
import sys
from pathlib import Path

REC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SUFFIX = sys.argv[3] if len(sys.argv) > 3 else 'nils_guarded'


def load(path):
    with gzip.open(path, 'rt') as fh:
        return json.load(fh)


def routes(rec):
    sol = rec['evaluated_solution']
    return {str(k): [v for v in r if v != 0] for k, r in sol['truck_routes'].items()}


def drone_customers(rec, customers):
    on_truck = {c for r in routes(rec).values() for c in r}
    return customers - on_truck


rows = []
for p in sorted(REC.glob(f'*__{SUFFIX}.json.gz')):
    iid = p.name.split('__')[0]
    b = REC / f'{iid}__truck_backbone.json.gz'
    if not b.exists():
        continue
    m5, m1 = load(p), load(b)
    r1, r5 = routes(m1), routes(m5)
    customers = {c for r in r1.values() for c in r}
    dc = drone_customers(m5, customers)
    resid = {k: [c for c in r if c not in dc] for k, r in r1.items()}
    same_labeled = all(resid.get(k, []) == r5.get(k, []) for k in set(resid) | set(r5))
    same_multiset = sorted(map(tuple, (r for r in resid.values() if r))) == sorted(map(tuple, (r for r in r5.values() if r)))
    comp = m5.get('raw_components', {})
    rows.append({
        'instance': iid, 'n': m5['n'],
        'z1': m1['objective'], 'z5': m5['objective'],
        'drone_customers': len(dc),
        'same_sequence': bool(same_labeled), 'same_sequence_unlabeled': bool(same_multiset),
        'refinement_applied': float(comp.get('backbone_refinement_applied', 0.0)),
        'refinement_gain': float(comp.get('backbone_refinement_gain', 0.0)),
        'perturbation_moves': float(comp.get('perturbation_moves', 0.0)),
        'improving_moves_accepted': float(comp.get('improving_moves_accepted', 0.0)),
    })

eps = 1e-9
imp = [r for r in rows if r['z5'] < r['z1'] - eps]
tot_gain = sum(r['z1'] - r['z5'] for r in imp)
summary = {
    'instances': len(rows),
    'improved': len(imp),
    'improved_without_drone': sum(r['drone_customers'] == 0 for r in imp),
    'improved_same_sequence': sum(r['same_sequence'] for r in imp),
    'improved_same_sequence_unlabeled': sum(r['same_sequence_unlabeled'] for r in imp),
    'improved_changed_sequence': sum(not r['same_sequence_unlabeled'] for r in imp),
    'gain_share_same_sequence': (sum(r['z1'] - r['z5'] for r in imp if r['same_sequence_unlabeled']) / tot_gain) if tot_gain else None,
    'refinement_applied_any': sum(r['refinement_applied'] > 0 for r in rows),
    'refinement_gain_total': sum(r['refinement_gain'] for r in rows),
    'refinement_gain_share_of_improvement': (sum(r['refinement_gain'] for r in rows) / tot_gain) if tot_gain else None,
    'not_improved_with_drone': sum(r['drone_customers'] > 0 for r in rows if r not in imp),
    'by_size': {},
}
for n in sorted({r['n'] for r in rows}):
    sub = [r for r in imp if r['n'] == n]
    summary['by_size'][str(n)] = {
        'improved': len(sub),
        'same_sequence': sum(r['same_sequence_unlabeled'] for r in sub),
        'changed_sequence': sum(not r['same_sequence_unlabeled'] for r in sub),
    }
OUT.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1))
print(json.dumps(summary, indent=1))
