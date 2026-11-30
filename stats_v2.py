"""Instance-clustered uncertainty and multiplicity adjustments for Section 5.

1. High-priority on-time rates of M5 and M8 (pooled over customers): instance-clustered bootstrap
   (resampling instances within problem-size strata, B = 20,000) for the difference and the ratio, and an
   instance-level sign-flip randomization test of the pooled difference (paired within instances).
2. Holm-adjusted p-values for the size-specific paired comparisons of Tables 14-16.
3. Practical magnitude of M5 versus M4: stratified bootstrap of the difference in the size-balanced objective
   index and Hodges-Lehmann estimates of the paired percentage difference with distribution-free intervals.

Usage: python3 -I stats_rerun.py METRICS.jsonl TABLES.json OUT.json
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
rows = [json.loads(line) for line in open(sys.argv[1])]
T = json.load(open(sys.argv[2]))
P = defaultdict(dict)
for r in rows:
    P[r['method']][r['instance']] = r
IDS = sorted(P['M1'])
n_of = {i: P['M1'][i]['n'] for i in IDS}
SIZES = (15, 50, 75, 100)
out = {}

# 1. on-time rates
hp = np.array([len(P['M5'][i]['hp_ids']) for i in IDS], float)
o5 = np.array([P['M5'][i]['hp_on_time'] for i in IDS], float)
o8 = np.array([P['M8'][i]['hp_on_time'] for i in IDS], float)
size = np.array([n_of[i] for i in IDS])
strata = {n: np.where(size == n)[0] for n in SIZES}


def pooled(idx):
    h = hp[idx].sum()
    return 100.0 * (o5[idx].sum() - o8[idx].sum()) / h, o5[idx].sum() / o8[idx].sum() - 1.0


def boot(idx_by_stratum, B=20000):
    diffs, ratios = np.empty(B), np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_stratum])
        diffs[b], ratios[b] = pooled(idx)
    return diffs, ratios


def signflip(idx, B=20000):
    d = (o5[idx] - o8[idx])
    obs = d.sum()
    signs = rng.choice([-1.0, 1.0], size=(B, len(d)))
    null = (signs * d).sum(axis=1)
    return float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (B + 1))


all_idx = np.arange(len(IDS))
dp, rp = pooled(all_idx)
bd, br = boot([strata[n] for n in SIZES])
out['ontime'] = dict(
    hp_total=int(hp.sum()), ontime_m5=int(o5.sum()), ontime_m8=int(o8.sum()),
    rate_m5=100 * o5.sum() / hp.sum(), rate_m8=100 * o8.sum() / hp.sum(), diff_pp=dp, rel=100 * rp,
    diff_ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
    rel_ci=[float(100 * np.percentile(br, 2.5)), float(100 * np.percentile(br, 97.5))],
    signflip_p=signflip(all_idx),
    instances_with_hp=int((hp > 0).sum()),
    instance_wins=dict(m5=int(np.sum(o5 > o8)), m8=int(np.sum(o8 > o5)), ties=int(np.sum(o5 == o8))),
    wilcoxon_instance_p=float(wilcoxon(o5[hp > 0], o8[hp > 0], zero_method='wilcox').pvalue),
)
by = {}
pvals = []
for n in SIZES:
    ix = strata[n]
    d, r = pooled(ix)
    bd_n, br_n = boot([ix], B=10000)
    p = signflip(ix)
    pvals.append(p)
    by[n] = dict(hp=int(hp[ix].sum()), rate_m5=100 * o5[ix].sum() / hp[ix].sum(), rate_m8=100 * o8[ix].sum() / hp[ix].sum(),
                 diff_pp=d, diff_ci=[float(np.percentile(bd_n, 2.5)), float(np.percentile(bd_n, 97.5))], signflip_p=p)


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * ps[idx])
        adj[idx] = min(1.0, running)
    return [float(a) for a in adj]


for n, a in zip(SIZES, holm(pvals)):
    by[n]['signflip_p_holm'] = a
out['ontime_by_size'] = by

# earlier delivery shares (customer level), instance-clustered bootstrap of the difference in shares
ea = np.array([sum(1 for da, db in zip(P['M5'][i]['hp_delivery'], P['M8'][i]['hp_delivery']) if da < db - 1e-9) for i in IDS], float)
eb = np.array([sum(1 for da, db in zip(P['M5'][i]['hp_delivery'], P['M8'][i]['hp_delivery']) if db < da - 1e-9) for i in IDS], float)
B = 20000
vals = np.empty(B)
for b in range(B):
    idx = np.concatenate([rng.choice(strata[n], size=len(strata[n]), replace=True) for n in SIZES])
    vals[b] = 100.0 * (ea[idx].sum() - eb[idx].sum()) / hp[idx].sum()
out['earlier'] = dict(m5=int(ea.sum()), m8=int(eb.sum()), diff_pp=100.0 * (ea.sum() - eb.sum()) / hp.sum(),
                      diff_ci=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))])

# 2. Holm adjustments for Tables 14-16 (families as reported in each table)
fam14 = ['all|M4', 'all|M3', '15|M4', '50|M4', '75|M4', '100|M4']
out['holm_T14'] = dict(zip(fam14, holm([T['T14'][k]['p'] for k in fam14])))
fam15 = ['all', '15', '50', '75', '100']
out['holm_T15'] = dict(zip(fam15, holm([T['T15'][k]['p'] for k in fam15])))
fam16 = [f'{a}|{n}' for a in ('M6', 'M7') for n in ('all', '15', '50', '75', '100')]
out['holm_T16'] = dict(zip(fam16, holm([T['T16'][k]['p'] for k in fam16])))
out['raw_p'] = dict(T14={k: T['T14'][k]['p'] for k in fam14}, T15={k: T['T15'][k]['p'] for k in fam15},
                    T16={k: T['T16'][k]['p'] for k in fam16})


# 3. M5 versus M4: practical magnitude
def index(m, idx):
    return np.array([100.0 * P[m][IDS[j]]['objective'] / P['M1'][IDS[j]]['objective'] for j in idx])


def size_balanced(m, idx):
    vals = index(m, idx)
    sz = size[idx]
    return float(np.mean([vals[sz == n].mean() for n in SIZES if np.any(sz == n)]))


d_obs = size_balanced('M5', all_idx) - size_balanced('M4', all_idx)
I5, I4 = index('M5', all_idx), index('M4', all_idx)
vals = np.empty(B)
for b in range(B):
    idx = [rng.choice(strata[n], size=len(strata[n]), replace=True) for n in SIZES]
    vals[b] = np.mean([I5[ix].mean() - I4[ix].mean() for ix in idx])


def hodges_lehmann(x, alpha=0.05):
    x = np.sort(np.asarray(x, float))
    walsh = np.add.outer(x, x)[np.triu_indices(len(x))] / 2.0
    walsh.sort()
    m = len(x)
    N = len(walsh)
    mu = m * (m + 1) / 4.0
    sd = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
    k = int(math.floor(mu - 1.959964 * sd))
    k = max(0, min(k, N - 1))
    return float(np.median(walsh)), [float(walsh[k]), float(walsh[N - 1 - k])]


pct = {n: [100.0 * (P['M4'][i]['objective'] - P['M5'][i]['objective']) / P['M4'][i]['objective']
           for i in IDS if n_of[i] == n and P['M4'][i]['objective'] > 0] for n in SIZES}
all_pct = [v for n in SIZES for v in pct[n]]
hl_all, hl_all_ci = hodges_lehmann(all_pct)
out['m5_m4'] = dict(
    sb_index_m5=size_balanced('M5', all_idx), sb_index_m4=size_balanced('M4', all_idx), sb_diff=d_obs,
    sb_diff_ci=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
    hl_pct=hl_all, hl_pct_ci=hl_all_ci,
    by_size={n: dict(zip(('hl_pct', 'hl_pct_ci'), hodges_lehmann(pct[n])),
                     index_m5=float(I5[strata[n]].mean()), index_m4=float(I4[strata[n]].mean()),
                     index_diff=float(I5[strata[n]].mean() - I4[strata[n]].mean())) for n in SIZES},
)
json.dump(out, open(sys.argv[3], 'w'), indent=1)
print(json.dumps(out, indent=1)[:6000])
