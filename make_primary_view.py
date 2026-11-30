"""Record view of the primary configuration for the analysis scripts (symbolic links, no copies).

With PRIMARY=guarded, the objective-guarded NILS arms are exposed under the canonical method names used by every
analysis script (paired_baseline, no_unpairing, nils, nils_no_perturbation) and the unguarded arms under the
suffix _unguarded; all other methods are linked unchanged. With PRIMARY=unguarded, the canonical names point to the
unguarded arms and the guarded arms keep their _guarded names.

Usage: python3 -I make_primary_view.py RECORDS_DIR VIEW_DIR guarded|unguarded
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import os
import sys
from pathlib import Path

SRC, DST, PRIMARY = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
assert PRIMARY in ('guarded', 'unguarded')
GUARDED = {'paired_baseline', 'no_unpairing', 'nils', 'nils_no_perturbation', 'feasibility_aware_alns',
           'alns_truck_only', 'alns_time_matched'}
DST.mkdir(parents=True, exist_ok=True)
for old in DST.glob('*.json.gz'):
    old.unlink()
count = 0
for path in sorted(SRC.glob('*.json.gz')):
    iid, method = path.name[:-len('.json.gz')].split('__')
    if PRIMARY == 'guarded':
        if method.endswith('_guarded') and method[:-len('_guarded')] in GUARDED:
            name = method[:-len('_guarded')]
        elif method in GUARDED:
            name = method + '_unguarded'
        else:
            name = method
    else:
        name = method
    os.symlink(path.resolve(), DST / f'{iid}__{name}.json.gz')
    count += 1
print('linked', count, 'records into', DST, 'primary =', PRIMARY)
