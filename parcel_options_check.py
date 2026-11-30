"""Admissible loading rendezvous per drone delivery in the M3/M4/M5 plans.

For the k-th delivery of a drone (k >= 2), the admissible loading points are the truck rendezvous of
that drone after its (k-1)-th delivery and before its k-th delivery (a rendezvous at the (k-1)-th
delivery node is admissible because service precedes support at a node). The script counts deliveries
with zero, one, or several admissible loading points and the first deliveries with at least one
pre-delivery rendezvous (where an empty departure is possible).

Usage: python3 -I parcel_options_check.py
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import sys
from collections import Counter

sys.path.insert(0, HERE_DIR)
from common import instance_ids, load_instance, load_record, _solution_from_final_payload  # noqa: E402
import support_full_optimization as S  # noqa: E402

out = {}
for m, code in (('paired_baseline', 'M3'), ('no_unpairing', 'M4'), ('nils', 'M5')):
    c = Counter()
    for iid in (instance_ids()[:int(sys.argv[1])] if len(sys.argv) > 1 else instance_ids()):
        inst = load_instance(iid)
        sol = _solution_from_final_payload(load_record(iid, m)['evaluated_solution'])
        for d in inst.drone_ids():
            route, events, svc_pos, rv_pos = S.drone_struct(sol, d)
            if not svc_pos:
                continue
            opts, _ = S.options_and_implemented(sol, route, events, svc_pos, rv_pos)
            c['drones_active'] += 1
            c['first_with_rendezvous'] += int(len(opts[0]) > 1)
            for o in opts[1:]:
                c['later_deliveries'] += 1
                c[f'later_options_{min(len(o), 2)}'] += 1
    out[code] = dict(c)
    print(code, dict(c))
json.dump(out, open(S.OUTDIR / 'parcel_options.json', 'w'), indent=1)
