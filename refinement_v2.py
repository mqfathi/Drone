"""Effect of the refinement rule: objective-guarded (primary) versus unguarded 2-opt, on all 720 instances.

Pairs M3/M3-U, M4/M4-U, M5/M5-U, M7/M7-U, M8/M8-U (the -U arms use the unguarded rule of the previous version).
For each pair: size-balanced indices (relative to M1), wins/losses/ties, share of plans equal to the backbone
(M1 objective) for the NILS variants, Hodges-Lehmann percentage improvement with a distribution-free interval,
two-sided Wilcoxon p (Holm-adjusted within this family), stratified bootstrap interval of the index difference;
plus the same quantities by size, and the architecture and ablation contrasts recomputed under the unguarded rule
(M5-U vs M4-U, M5-U vs M3-U, M5-U vs M6, M7-U vs M5-U) so that the sensitivity of each conclusion can be read off.

Usage: python3 -I refinement_v2.py METRICS.jsonl OUT.json
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import math
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

P = defaultdict(dict)
for line in open(sys.argv[1]):
    r = json.loads(line)
    P[r['method']][r['instance']] = r
IDS = sorted(P['M1'])
size = np.array([P['M1'][i]['n'] for i in IDS])
SIZES = tuple(n for n in (15, 50, 75, 100) if np.any(size == n))
strata = {n: np.where(size == n)[0] for n in SIZES}
TOL = 1e-9


def z(m):
    return np.array([P[m][i]['objective'] for i in IDS])


def index(m):
    return 100.0 * z(m) / z('M1')


def sb(v):
    return float(np.mean([v[strata[n]].mean() for n in SIZES]))


def hodges_lehmann(x):
    x = np.sort(np.asarray(x, float))
    walsh = np.add.outer(x, x)[np.triu_indices(len(x))] / 2.0
    walsh.sort()
    m, N = len(x), len(walsh)
    mu = m * (m + 1) / 4.0
    sd = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
    k = max(0, min(int(math.floor(mu - 1.959964 * sd)), N - 1))
    return float(np.median(walsh)), [float(walsh[k]), float(walsh[N - 1 - k])]


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, k in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[k])
        adj[k] = min(1.0, running)
    return adj


def compare(a, b, idx):
    za, zb = z(a)[idx], z(b)[idx]
    tol = TOL * np.maximum(1.0, np.abs(zb))
    pct = 100.0 * (zb - za) / zb
    d = za - zb
    nz = np.abs(d) > 1e-9
    p = float(wilcoxon(d[nz]).pvalue) if nz.sum() >= 1 else 1.0
    hl, ci = hodges_lehmann(pct)
    z1 = z('M1')[idx]
    return dict(pairs=int(len(idx)), wins=int(np.sum(za < zb - tol)), losses=int(np.sum(za > zb + tol)),
                ties=int(len(idx) - np.sum(za < zb - tol) - np.sum(za > zb + tol)), median_pct=float(np.median(pct)),
                hl_pct=hl, hl_ci=ci, p=p, mean_index_a=float(np.mean(100 * za / z1)), mean_index_b=float(np.mean(100 * zb / z1)),
                a_equal_backbone=int(np.sum(np.abs(za - z1) <= TOL * np.maximum(1.0, z1))),
                b_equal_backbone=int(np.sum(np.abs(zb - z1) <= TOL * np.maximum(1.0, z1))))


rng = np.random.default_rng(20261128)
PAIRS = [('M3', 'M3-U'), ('M4', 'M4-U'), ('M5', 'M5-U'), ('M7', 'M7-U'), ('M8', 'M8-U'),
         ('M5-U', 'M4-U'), ('M5-U', 'M3-U'), ('M4-U', 'M3-U'), ('M5-U', 'M6'), ('M5-U', 'M7-U'), ('M5-U', 'M8-U')]
PAIRS = [p for p in PAIRS if P.get(p[0]) and P.get(p[1])]
out, keys = {}, []
for a, b in PAIRS:
    for n in ('all',) + SIZES:
        idx = np.arange(len(IDS)) if n == 'all' else strata[n]
        key = f'{a}|{b}|{n}'
        out[key] = compare(a, b, idx)
        keys.append(key)
    ia, ib = index(a), index(b)
    B = 20000
    vals = np.empty(B)
    for k in range(B):
        res = [rng.choice(strata[n], size=len(strata[n]), replace=True) for n in SIZES]
        vals[k] = np.mean([ia[ix].mean() - ib[ix].mean() for ix in res])
    out[f'{a}|{b}|all'].update(sb_a=sb(ia), sb_b=sb(ib), sb_diff=sb(ia) - sb(ib),
                               sb_diff_ci=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))])
adj = holm([out[k]['p'] for k in keys])
for k, a_ in zip(keys, adj):
    out[k]['p_holm'] = float(a_)
summary = {m: dict(sb_index=sb(index(m)), by_size={n: float(index(m)[strata[n]].mean()) for n in SIZES},
                   equal_backbone=int(np.sum(np.abs(z(m) - z('M1')) <= TOL * np.maximum(1.0, z('M1')))),
                   mean_hpt=float(np.mean([P[m][i]['hpt'] for i in IDS])),
                   ontime_pct=100.0 * sum(P[m][i]['hp_on_time'] for i in IDS) / sum(len(P[m][i]['hp_ids']) for i in IDS),
                   drone_share_pct=100.0 * float(np.mean([P[m][i]['drone_share'] for i in IDS])),
                   runtime=float(np.mean([P[m][i]['runtime'] for i in IDS])))
           for m in ('M1', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M3-U', 'M4-U', 'M5-U', 'M7-U', 'M8-U') if P.get(m)}
json.dump(dict(summary=summary, comparisons=out), open(sys.argv[2], 'w'), indent=1)
for m, s in summary.items():
    print(m, f"index {s['sb_index']:.2f}", {n: round(v, 2) for n, v in s['by_size'].items()}, 'equal backbone', s['equal_backbone'],
          f"hpt {s['mean_hpt']:.2f} on-time {s['ontime_pct']:.2f} drone {s['drone_share_pct']:.2f} rt {s['runtime']:.2f}")
for k, c in out.items():
    if k.endswith('|all'):
        print(k, c['wins'], c['losses'], c['ties'], 'HL', round(c['hl_pct'], 3), [round(x, 3) for x in c['hl_ci']],
              'sb diff', round(c['sb_diff'], 2), [round(x, 2) for x in c['sb_diff_ci']], 'holm', round(c['p_holm'], 4))
