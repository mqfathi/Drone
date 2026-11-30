"""Decomposition of the revised design: the priority-aware truck-only backbone (M1), the coordination
architectures built on it (M2-M5), and the ALNS benchmarks (M8-T truck-only, M8, M8-E effort-matched).

Inputs: per-plan metrics of the revised design (metrics_v2.py output; one file, or two files to be merged).
Outputs, for M1, M2, M3, M4, M5, M8-T, M8, M8-E:
  size-balanced objective index (100 Z_m / Z_M1, averaged within sizes, then across sizes), by-size indices,
  mean high-priority tardiness, pooled high-priority on-time share, drone share, runtime;
and paired comparisons (wins, losses, ties, median and Hodges-Lehmann percentage improvement with a
distribution-free interval, two-sided Wilcoxon signed-rank p, Holm adjustment within the family of comparisons
reported here, stratified bootstrap interval for the difference of size-balanced indices).

Usage: python3 -I decomposition_v2.py METRICS.jsonl OUT.json
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import math
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

rng = np.random.default_rng(20261127)
P = defaultdict(dict)
for path in sys.argv[1:-1]:
    for line in open(path):
        r = json.loads(line)
        P[r['method']][r['instance']] = r
IDS = sorted(P['M1'])
SIZES = (15, 50, 75, 100)
size = np.array([P['M1'][i]['n'] for i in IDS])
strata = {n: np.where(size == n)[0] for n in SIZES}
METHODS = [m for m in ['M1-prev', 'M1', 'M2', 'M3', 'M4', 'M5', 'M8-T', 'M8', 'M8-E'] if P.get(m)]
out = {'coverage': {m: dict(records=len(P[m]), valid=sum(1 for i in IDS if P[m].get(i, {}).get('valid')))
                    for m in METHODS}}
SUBSAMPLE = {'M8-T'}  # run on one predetermined replicate per scenario class
for m in [x for x in METHODS if x != 'M2']:
    have = [i for i in IDS if P[m].get(i)]
    missing = [i for i in have if not P[m][i].get('valid')]
    if missing or (m not in SUBSAMPLE and len(have) != len(IDS)):
        raise SystemExit(f'{m}: {len(missing)} invalid plans, {len(IDS) - len(have)} missing records')
SET = {m: [j for j, i in enumerate(IDS) if P[m].get(i, {}).get('valid')] for m in METHODS}
VALID_M2 = [i for i in IDS if P['M2'].get(i, {}).get('valid')] if P.get('M2') else []


def index(m):
    return np.array([100.0 * P[m][i]['objective'] / P['M1'][i]['objective'] if P[m].get(i, {}).get('valid')
                     else np.nan for i in IDS])


IDX = {m: index(m) for m in METHODS}


def sb(v, idx_by_size=None):
    idx_by_size = idx_by_size or [strata[n] for n in SIZES]
    return float(np.mean([v[ix].mean() for ix in idx_by_size]))


def hodges_lehmann(x):
    x = np.sort(np.asarray(x, float))
    walsh = np.add.outer(x, x)[np.triu_indices(len(x))] / 2.0
    walsh.sort()
    m, N = len(x), len(walsh)
    mu = m * (m + 1) / 4.0
    sd = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
    k = max(0, min(int(math.floor(mu - 1.959964 * sd)), N - 1))
    return float(np.median(walsh)), [float(walsh[k]), float(walsh[N - 1 - k])]


summary = {}
for m in [x for x in METHODS if x != 'M2']:
    own = set(SET[m])
    st_m = {n: [j for j in strata[n] if j in own] for n in SIZES}
    ids_m = [IDS[j] for j in sorted(own)]
    hp = sum(len(P[m][i]['hp_ids']) for i in ids_m)
    ot = sum(P[m][i]['hp_on_time'] for i in ids_m)
    rt = [P[m][i].get('runtime') for i in ids_m]
    summary[m] = dict(
        instances=len(ids_m),
        sb_index=float(np.mean([IDX[m][st_m[n]].mean() for n in SIZES if st_m[n]])),
        index_by_size={n: float(IDX[m][st_m[n]].mean()) for n in SIZES if st_m[n]},
        mean_z=float(np.mean([P[m][i]['objective'] for i in ids_m])),
        mean_hpt=float(np.mean([P[m][i]['hpt'] for i in ids_m])),
        hpt_by_size={n: float(np.mean([P[m][IDS[j]]['hpt'] for j in st_m[n]])) for n in SIZES if st_m[n]},
        ontime_pct=100.0 * ot / hp, ontime=ot, hp=hp,
        ontime_by_size={n: 100.0 * sum(P[m][IDS[j]]['hp_on_time'] for j in st_m[n]) /
                        sum(len(P[m][IDS[j]]['hp_ids']) for j in st_m[n]) for n in SIZES if st_m[n]},
        drone_share_pct=100.0 * float(np.mean([P[m][i]['drone_share'] for i in ids_m])),
        truck_km=float(np.mean([P[m][i]['truck_km'] for i in ids_m])),
        runtime=(float(np.mean(rt)) if all(v is not None for v in rt) else None),
        runtime_by_size=({n: float(np.mean([P[m][IDS[j]]['runtime'] for j in st_m[n]])) for n in SIZES if st_m[n]}
                         if all(v is not None for v in rt) else None),
    )
out['summary'] = summary

# effort matching: realized ALNS runtime against its budget (M5 search time plus backbone construction)
for eff_m in ('M8-E',):
    if not P.get(eff_m):
        continue
    e = [P[eff_m][i] for i in IDS]
    out.setdefault('effort', {})[eff_m] = dict(
        budget_mean=float(np.mean([r['time_budget'] for r in e])),
        runtime_mean=float(np.mean([r['runtime'] for r in e])),
        budget_by_size={n: float(np.mean([e[j]['time_budget'] for j in strata[n]])) for n in SIZES if len(strata[n])},
        runtime_by_size={n: float(np.mean([e[j]['runtime'] for j in strata[n]])) for n in SIZES if len(strata[n])},
        overrun_runs=int(sum(r['runtime'] > r['time_budget'] + 1e-9 for r in e)),
        max_overrun=float(max(r['runtime'] - r['time_budget'] for r in e)),
    )

PAIRS = [p for p in [('M3', 'M1'), ('M4', 'M3'), ('M5', 'M4'), ('M5', 'M1'), ('M8-T', 'M1'), ('M8', 'M8-T'),
                      ('M8', 'M1'), ('M5', 'M8'), ('M5', 'M8-E'), ('M8', 'M8-E')]
         if P.get(p[0]) and P.get(p[1])]


def compare(a, b, idx):
    za = np.array([P[a][IDS[j]]['objective'] for j in idx])
    zb = np.array([P[b][IDS[j]]['objective'] for j in idx])
    tol = 1e-9 * np.maximum(1.0, np.abs(zb))
    wins = int(np.sum(za < zb - tol))
    losses = int(np.sum(za > zb + tol))
    pct = 100.0 * (zb - za) / zb
    d = za - zb
    p = float(wilcoxon(d[np.abs(d) > 1e-9]).pvalue) if np.sum(np.abs(d) > 1e-9) >= 1 else 1.0
    hl, hl_ci = hodges_lehmann(pct)
    return dict(pairs=len(idx), wins=wins, losses=losses, ties=len(idx) - wins - losses,
                median_pct=float(np.median(pct)), hl_pct=hl, hl_ci=hl_ci, p=p,
                hpt_a=float(np.mean([P[a][IDS[j]]['hpt'] for j in idx])),
                hpt_b=float(np.mean([P[b][IDS[j]]['hpt'] for j in idx])))


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, k in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[k])
        adj[k] = min(1.0, running)
    return adj


comps, keys = {}, []
for a, b in PAIRS:
    if not P.get(a) or not P.get(b):
        continue
    common = sorted(set(SET[a]) & set(SET[b]))
    st_ab = {n: np.array([j for j in strata[n] if j in set(common)], dtype=int) for n in SIZES}
    for n in ('all',) + SIZES:
        idx = np.array(common, dtype=int) if n == 'all' else st_ab[n]
        if len(idx) < 2:
            continue
        key = f'{a}|{b}|{n}'
        comps[key] = compare(a, b, idx)
        keys.append(key)
    # stratified bootstrap of the size-balanced index difference (own random stream per contrast)
    B = 20000
    rng = np.random.default_rng([20261127, sum(map(ord, a + '|' + b))])
    vals = np.empty(B)
    ia, ib = IDX[a], IDX[b]
    use = [n for n in SIZES if len(st_ab[n])]
    for k in range(B):
        res = [rng.choice(st_ab[n], size=len(st_ab[n]), replace=True) for n in use]
        vals[k] = np.mean([ia[ix].mean() - ib[ix].mean() for ix in res])
    comps[f'{a}|{b}|all']['sb_diff'] = float(np.mean([ia[st_ab[n]].mean() - ib[st_ab[n]].mean() for n in use]))
    comps[f'{a}|{b}|all']['sb_diff_ci'] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
adj = holm([comps[k]['p'] for k in keys])
for k, a_ in zip(keys, adj):
    comps[k]['p_holm'] = float(a_)
out['comparisons'] = comps
if P.get('M1-prev'):
    rel = np.array([100.0 * P['M1'][i]['objective'] / P['M1-prev'][i]['objective'] for i in IDS])
    out['m1_vs_prev'] = dict(sb_index=float(np.mean([rel[strata[n]].mean() for n in SIZES])),
                             by_size={n: float(rel[strata[n]].mean()) for n in SIZES},
                             hpt_prev=float(np.mean([P['M1-prev'][i]['hpt'] for i in IDS])),
                             ontime_prev=100.0 * sum(P['M1-prev'][i]['hp_on_time'] for i in IDS) /
                             sum(len(P['M1-prev'][i]['hp_ids']) for i in IDS),
                             **{k: v for k, v in compare('M1', 'M1-prev', np.arange(len(IDS))).items()
                                if k in ('wins', 'losses', 'ties', 'hl_pct', 'hl_ci', 'median_pct')})
json.dump(out, open(sys.argv[-1], 'w'), indent=1)
for m, s in summary.items():
    print(m, f"index {s['sb_index']:.2f}", {n: round(v, 2) for n, v in s['index_by_size'].items()},
          f"hpt {s['mean_hpt']:.2f} on-time {s['ontime_pct']:.2f} drone {s['drone_share_pct']:.2f} rt {s['runtime']}")
for k, c in comps.items():
    print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in c.items() if x not in ('hl_ci',)})
print(out.get('effort'))
