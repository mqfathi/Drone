"""Shared loaders for the support and consistency analyses of the revised design (rerun2 code and records).

The record directory can be redirected with the environment variable V2_RECORDS (used for the diagnostic gate).
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import gzip
import json
import os
import sys
from pathlib import Path

REPO = ROOT
RECORDS = Path(os.environ.get('V2_RECORDS', str(ROOT / 'outputs' / 'revision_v3' / 'records')))
OUTDIR = Path(os.environ.get('V2_SENS', str(ROOT / 'outputs' / 'revision_v3' / 'analysis')))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.experiments.final_submission_evidence_audit import _solution_from_final_payload  # noqa: E402,F401
from src.instance_generator import load_instance_json  # noqa: E402
from src.heuristics.nils import evaluate_solution  # noqa: E402,F401
from src.feasibility import validate_solution  # noqa: E402,F401
from src.drone_state import next_served_customer, parcel_weight  # noqa: E402,F401

RAW = REPO / 'outputs/full_m3_m4_m5_alns_720_frozen_20261106/raw'


def load_record(instance_id, method):
    with gzip.open(RECORDS / f'{instance_id}__{method}.json.gz', 'rt', encoding='utf-8') as fh:
        return json.load(fh)


def load_instance(instance_id):
    return load_instance_json(RAW / f'{instance_id}.json')


def instance_ids():
    return sorted({p.name.split('__')[0] for p in RECORDS.glob('*__nils.json.gz')})


def parcel_after(route, services, position):
    """Customer whose parcel a loaded drone carries on the leg that ends at route[position]."""
    return next((int(x) for x in route[position:] if int(x) in services), None)


def reload_weight(inst, sol, key):
    """Weight of the parcel transferred at rendezvous key (node, drone, truck)."""
    node, drone = int(key[0]), int(key[1])
    return parcel_weight(inst, drone, next_served_customer(sol, drone, node))
