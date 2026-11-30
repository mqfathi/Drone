"""All result-table quantities of Section 5 from a per-plan metrics file (metrics_v2.py output, revised design).

M1 is the common priority-aware backbone; its runtime is the backbone construction time.
Usage: python3 -I tables_v2.py METRICS.jsonl OUT.json
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import statistics as st
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, wilcoxon

rows = [json.loads(l) for l in open(sys.argv[1])]
P = defaultdict(dict)  # method -> instance -> row
for r in rows:
    P[r['method']][r['instance']] = r
IDS = sorted(P['M1'])
SIZES = (15, 50, 75, 100)
n_of = {i: P['M1'][i]['n'] for i in IDS}
z1 = {i: P['M1'][i]['objective'] for i in IDS}


def valid(m, i):
    r = P[m].get(i)
    return r is not None and r.get('valid', False)


def rel_index(m, ids):
    return [100.0 * P[m][i]['objective'] / z1[i] for i in ids if valid(m, i)]


def size_balanced(m):
    return st.mean(st.mean(rel_index(m, [i for i in IDS if n_of[i] == n])) for n in SIZES)


def rank_biserial(improvement):
    nz = improvement[np.abs(improvement) > 1e-12]
    if not len(nz):
        return 0.0
    ranks = rankdata(np.abs(nz), method='average')
    return float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())


def paired(a, b, ids):
    ids = [i for i in ids if valid(a, i) and valid(b, i)]
    za = np.array([P[a][i]['objective'] for i in ids])
    zb = np.array([P[b][i]['objective'] for i in ids])
    imp = zb - za
    pct = 100.0 * (zb - za) / np.abs(zb)
    try:
        p = float(wilcoxon(za, zb, alternative='two-sided', method='auto').pvalue)
    except ValueError:
        p = 1.0
    ha = np.array([P[a][i]['hpt'] for i in ids])
    hb = np.array([P[b][i]['hpt'] for i in ids])
    return dict(pairs=len(ids), wins_a=int((imp > 1e-9).sum()), wins_b=int((imp < -1e-9).sum()),
                ties=int(np.isclose(za, zb, rtol=0.0, atol=1e-9).sum()), mean_a=float(za.mean()), mean_b=float(zb.mean()),
                median_pct=float(np.median(pct)), mean_pct=float(np.mean(pct)), p=p, rank_biserial=rank_biserial(imp),
                hpt_a=float(ha.mean()), hpt_b=float(hb.mean()), hpt_wins_a=int((hb - ha > 1e-9).sum()),
                hpt_wins_b=int((hb - ha < -1e-9).sum()), hpt_ties=int(np.isclose(ha, hb, atol=1e-9, rtol=0.0).sum()))


def customer_compare(a, b, ids):
    earlier_a = earlier_b = tie = ontime_a = ontime_b = only_a = only_b = total = 0
    for i in ids:
        ra, rb = P[a][i], P[b][i]
        for da, db, ub in zip(ra['hp_delivery'], rb['hp_delivery'], ra['hp_ub']):
            total += 1
            if abs(da - db) <= 1e-6:
                tie += 1
            elif da < db:
                earlier_a += 1
            else:
                earlier_b += 1
            oa, ob = da <= ub + 1e-9, db <= ub + 1e-9
            ontime_a += oa
            ontime_b += ob
            only_a += oa and not ob
            only_b += ob and not oa
    tot = max(1, total)
    return dict(total=total, earlier_a=earlier_a, earlier_b=earlier_b, tie=tie, ontime_a=ontime_a, ontime_b=ontime_b,
                only_a=only_a, only_b=only_b, earlier_a_pct=100 * earlier_a / tot, earlier_b_pct=100 * earlier_b / tot,
                tie_pct=100 * tie / tot, ontime_a_pct=100 * ontime_a / tot, ontime_b_pct=100 * ontime_b / tot)


def group_stats(m, ids):
    v = [i for i in ids if valid(m, i)]
    imp = [100.0 - 100.0 * P[m][i]['objective'] / z1[i] for i in v]
    return dict(runs=len(v), mean_z=st.mean(P[m][i]['objective'] for i in v), improvement=st.mean(imp),
                drone_share=100.0 * st.mean(P[m][i]['drone_share'] for i in v),
                time=st.mean(P[m][i]['runtime'] for i in v) if all(P[m][i].get('runtime') is not None for i in v) else None)


out = {}
methods = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8'] + [m for m in ('M8-T', 'M8-E') if len(P[m]) == len(IDS)]
t7 = {}
for m in methods:
    v = [i for i in IDS if valid(m, i)]
    t7[m] = dict(valid=len(v), mean_z=st.mean(P[m][i]['objective'] for i in v), index=size_balanced(m))
    t7[m]['improvement'] = 100.0 - t7[m]['index']
out['T7'] = t7
t8 = {}
for n in SIZES:
    v = [i for i in IDS if n_of[i] == n and valid('M5', i)]
    t8[n] = dict(runs=len(v), mean_z=st.mean(P['M5'][i]['objective'] for i in v),
                 median_z=st.median(P['M5'][i]['objective'] for i in v), hpt=st.mean(P['M5'][i]['hpt'] for i in v),
                 index=st.mean(rel_index('M5', v)), time=st.mean(P['M5'][i]['runtime'] for i in v))
out['T8'] = t8
t9 = {}
for m in methods:
    v = [i for i in IDS if valid(m, i)]
    t9[m] = dict(valid=len(v), time=st.mean(P[m][i]['runtime'] for i in v),
                 hpt=st.mean(P[m][i]['hpt'] for i in v), drone_share=100 * st.mean(P[m][i]['drone_share'] for i in v),
                 drone_share_pooled=100 * sum(P[m][i]['drone_served'] for i in v) / sum(n_of[i] for i in v),
                 truck_km=st.mean(P[m][i]['truck_km'] for i in v), drone_km=st.mean(P[m][i]['drone_km'] for i in v),
                 sync_wait=st.mean(P[m][i]['sync_wait'] for i in v))
out['T9'] = t9
t10 = {}
for e in ('high', 'low', 'medium'):
    for s in (1.25, 2.0):
        ids = [i for i in IDS if P['M5'][i]['endurance'] == e and abs(P['M5'][i]['speed_ratio'] - s) < 1e-9]
        if ids:
            t10[f'{e}|{s}'] = group_stats('M5', ids)
out['T10'] = t10
t11 = {}
for el in (0.25, 0.75):
    for sp in ('clustered', 'uniform'):
        ids = [i for i in IDS if abs(P['M5'][i]['eligible_target'] - el) < 1e-9 and P['M5'][i]['spatial'] == sp]
        if ids:
            t11[f'{el}|{sp}'] = group_stats('M5', ids)
out['T11'] = t11
out['T12'] = {p: group_stats('M5', [i for i in IDS if P['M5'][i]['profile'] == p]) for p in ('flat', 'moderate', 'base', 'strict')}
t13 = {}
for n in SIZES:
    for d in (1, 2, 3):
        ids = [i for i in IDS if n_of[i] == n and P['M5'][i]['drones'] == d]
        if ids:
            t13[f'{n}|{d}'] = group_stats('M5', ids)
out['T13'] = t13
t14 = {'all|M4': paired('M5', 'M4', IDS), 'all|M3': paired('M5', 'M3', IDS)}
for n in SIZES:
    t14[f'{n}|M4'] = paired('M5', 'M4', [i for i in IDS if n_of[i] == n])
    t14[f'{n}|M3'] = paired('M5', 'M3', [i for i in IDS if n_of[i] == n])
out['T14'] = t14
t15 = {'all': dict(paired('M5', 'M8', IDS), **customer_compare('M5', 'M8', IDS))}
for n in SIZES:
    ids = [i for i in IDS if n_of[i] == n]
    t15[str(n)] = dict(paired('M5', 'M8', ids), **customer_compare('M5', 'M8', ids))
for cell in ((50, 2), (75, 3)):
    ids = [i for i in IDS if n_of[i] == cell[0] and P['M5'][i]['drones'] == cell[1]]
    if len(ids) >= 2:
        t15[f'cell{cell[0]}_{cell[1]}'] = dict(paired('M5', 'M8', ids), **customer_compare('M5', 'M8', ids))
out['T15'] = t15
t16 = {}
for abl in ('M6', 'M7'):
    t16[f'{abl}|all'] = paired('M5', abl, IDS)
    for n in SIZES:
        t16[f'{abl}|{n}'] = paired('M5', abl, [i for i in IDS if n_of[i] == n])
out['T16'] = t16
sort_tot = {}
for m in methods:
    agg = defaultdict(int)
    for i in IDS:
        if valid(m, i):
            for k, v in P[m][i].get('sorties', {}).items():
                agg[k] += v
    sort_tot[m] = dict(agg)
out['sorties'] = sort_tot
out['max_runtime'] = {m: max(P[m][i]['runtime'] for i in IDS if valid(m, i)) for m in methods}
out['runtime_by_n'] = {m: {n: st.mean(P[m][i]['runtime'] for i in IDS if n_of[i] == n and valid(m, i))
                           for n in SIZES} for m in methods}
out['over_budget'] = {m: sum(1 for i in IDS if valid(m, i) and P[m][i]['runtime'] > 120.0) for m in methods if m != 'M1'}
out['m1_hpt'] = t9['M1']['hpt']
out['hp_customers'] = sum(len(P['M1'][i]['hp_ids']) for i in IDS)
json.dump(out, open(sys.argv[2], 'w'), indent=1, default=float)
print('written', sys.argv[2])
