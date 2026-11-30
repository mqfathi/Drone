"""Operating conditions under which truck-drone coordination adds value beyond the priority-aware truck-only
backbone (M1), revised design.

For a hybrid method m (default M5) and each level of each design factor, reports
  incidence   share of instances with Z_m < Z_M1 by more than 0.01 %,
  magnitude   mean and median percentage improvement 100 (Z_M1 - Z_m) / Z_M1, and the mean among improved instances,
  service     pooled high-priority on-time share under M1 and m, and mean high-priority tardiness,
  drone use   mean drone-service share,
with 95 % bootstrap intervals that resample the 72 scenario classes (all replicates of a class together) within
problem-size strata. Also lists the scenario classes with the largest mean improvement.

Usage: python3 -I conditions_v2.py METRICS.jsonl OUT.json [METHOD] [MIN_N]
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import sys
from collections import defaultdict

import numpy as np

METHOD = sys.argv[3] if len(sys.argv) > 3 else 'M5'
MIN_N = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # optional: restrict to instances with n >= MIN_N
P = defaultdict(dict)
for line in open(sys.argv[1]):
    r = json.loads(line)
    P[r['method']][r['instance']] = r
IDS = [i for i in sorted(P['M1']) if P[METHOD].get(i, {}).get('valid') and P['M1'][i].get('valid')
       and P['M1'][i]['n'] >= MIN_N]
TOL = 0.01
rng = np.random.default_rng(20261128)


def scenario(i):
    return i.split('_')[0]


imp = {i: 100.0 * (P['M1'][i]['objective'] - P[METHOD][i]['objective']) / P['M1'][i]['objective'] for i in IDS}
FACTORS = {
    'n': lambda r: r['n'], 'drones': lambda r: r['drones'], 'eligible': lambda r: r['eligible_target'],
    'endurance': lambda r: r['endurance'], 'speed_ratio': lambda r: r['speed_ratio'], 'handling': lambda r: r['handling'],
    'spatial': lambda r: r['spatial'], 'profile': lambda r: r['profile'],
}


def summary(ids):
    x = np.array([imp[i] for i in ids])
    hp = sum(len(P['M1'][i]['hp_ids']) for i in ids)
    on1 = sum(P['M1'][i]['hp_on_time'] for i in ids)
    onm = sum(P[METHOD][i]['hp_on_time'] for i in ids)
    improved = x > TOL
    return dict(instances=len(ids), incidence=100.0 * improved.mean(), mean_imp=float(x.mean()), median_imp=float(np.median(x)),
                mean_imp_improved=(float(x[improved].mean()) if improved.any() else 0.0),
                max_imp=float(x.max()), worse=int((x < -TOL).sum()),
                ontime_m1=(100.0 * on1 / hp if hp else None), ontime_m=(100.0 * onm / hp if hp else None),
                hpt_m1=float(np.mean([P['M1'][i]['hpt'] for i in ids])), hpt_m=float(np.mean([P[METHOD][i]['hpt'] for i in ids])),
                drone_share=100.0 * float(np.mean([P[METHOD][i]['drone_share'] for i in ids])))


def boot(ids, B=5000):
    by_size = defaultdict(lambda: defaultdict(list))
    for i in ids:
        by_size[P['M1'][i]['n']][scenario(i)].append(i)
    inc, mean = np.empty(B), np.empty(B)
    for b in range(B):
        sample = []
        for n, classes in by_size.items():
            keys = list(classes)
            for k in rng.choice(len(keys), size=len(keys), replace=True):
                sample.extend(classes[keys[k]])
        x = np.array([imp[i] for i in sample])
        inc[b], mean[b] = 100.0 * (x > TOL).mean(), x.mean()
    return [float(np.percentile(inc, 2.5)), float(np.percentile(inc, 97.5))], \
           [float(np.percentile(mean, 2.5)), float(np.percentile(mean, 97.5))]


out = {'method': METHOD, 'tolerance_pct': TOL, 'overall': summary(IDS)}
out['overall']['incidence_ci'], out['overall']['mean_imp_ci'] = boot(IDS)
out['factors'] = {}
for name, f in FACTORS.items():
    levels = defaultdict(list)
    for i in IDS:
        levels[f(P['M1'][i])].append(i)
    out['factors'][name] = {}
    for lev in sorted(levels, key=lambda v: (isinstance(v, str), v)):
        s = summary(levels[lev])
        s['incidence_ci'], s['mean_imp_ci'] = boot(levels[lev], B=2000)
        out['factors'][name][str(lev)] = s
classes = defaultdict(list)
for i in IDS:
    classes[scenario(i)].append(i)
ranked = sorted(classes, key=lambda c: -np.mean([imp[i] for i in classes[c]]))
out['top_classes'] = [dict(scenario=c, **{k: P['M1'][classes[c][0]][k] for k in ('n', 'drones', 'eligible_target', 'endurance',
                                                                                 'speed_ratio', 'handling', 'spatial', 'profile')},
                           **summary(classes[c])) for c in ranked[:10]]
out['classes_with_any_improvement'] = sum(1 for c in classes if any(imp[i] > TOL for i in classes[c]))
out['classes'] = len(classes)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
o = out['overall']
print(METHOD, f"incidence {o['incidence']:.1f}% {o['incidence_ci']}, mean {o['mean_imp']:.3f}% {o['mean_imp_ci']}, "
      f"median {o['median_imp']:.3f}, max {o['max_imp']:.2f}, worse {o['worse']}, drone {o['drone_share']:.2f}%, "
      f"on-time {o['ontime_m1']:.2f}->{o['ontime_m']:.2f}")
for name, levels in out['factors'].items():
    print(name, {lev: (round(s['incidence'], 1), round(s['mean_imp'], 3)) for lev, s in levels.items()})
print('classes with any improvement', out['classes_with_any_improvement'], 'of', out['classes'])
