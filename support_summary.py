"""Summary of the support-policy analyses for Table 17 and the text of Section 5.6.

Reads support_policy_sensitivity.csv (lazy G, eager E, optimized swap placement O),
support_full_optimization.csv (joint optimization A of swap placement and first-parcel source) and
parcel_initialization.csv (empty-departure alternative per drone).

Usage: python3 -I support_summary.py OUT.json
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import csv
import json
import statistics as st
import sys
from collections import defaultdict

from scipy.stats import wilcoxon

D = str(__import__('os').environ.get('V2_SENS', str(ROOT / 'outputs' / 'revision_v3' / 'analysis'))) + '/'
TOL = 1e-9
pol = list(csv.DictReader(open(D + 'support_policy_sensitivity.csv')))
full = {(r['instance'], r['method']): r for r in csv.DictReader(open(D + 'support_full_optimization.csv'))}
par = list(csv.DictReader(open(D + 'parcel_initialization.csv')))
f = float


def e_ok(r):
    return r['E_shift_ok'] == 'True' and r['E_phys_ok'] == 'True'


def block(sub):
    subE = [r for r in sub if e_ok(r)]
    G = [f(r['G_obj']) for r in sub]
    GE = [f(r['G_obj']) for r in subE]
    E = [f(r['E_obj']) for r in subE]
    O = [f(r['O_obj']) for r in sub]
    A = [f(full[(r['instance'], r['method'])]['A_obj']) for r in sub]
    eg = [100 * (e - g) / g for e, g in zip(E, GE) if g > 0]
    gains_o = [100 * (g - o) / g for o, g in zip(O, G) if o < g - TOL]
    gains_a = [100 * (g - a) / g for a, g in zip(A, G) if a < g - TOL]
    d = [e - g for e, g in zip(E, GE) if abs(e - g) > TOL]
    hp = sum(int(r['hp_customers']) for r in sub)
    return dict(
        plans=len(sub), rendezvous=sum(int(r['rendezvous']) for r in sub),
        plans_swap=sum(int(r['G_swaps']) > 0 for r in sub),
        lazy_swaps=sum(int(r['G_swaps']) for r in sub), eager_swaps=sum(int(r['E_swaps']) for r in subE),
        eager_infeasible=len(sub) - len(subE), eager_feasible=len(subE),
        meanZ_lazy=st.mean(G), meanZ_eager=st.mean(E), meanZ_O=st.mean(O), meanZ_opt=st.mean(A),
        eager_worse=sum(e > g + TOL for e, g in zip(E, GE)), eager_better=sum(e < g - TOL for e, g in zip(E, GE)),
        eager_median_pct=st.median(eg), eager_meanZ_change_pct=100 * (st.mean(E) - st.mean(GE)) / st.mean(GE),
        eager_max_pct=max(eg) if eg else 0.0,
        eager_p=(float(wilcoxon(d).pvalue) if len(d) > 10 else None),
        O_better=len(gains_o), O_gains=sorted(gains_o),
        opt_better=len(gains_a), opt_max_gain_pct=max(gains_a) if gains_a else 0.0, opt_gains=sorted(gains_a),
        opt_below_O=sum(a < o - TOL for a, o in zip(A, O)),
        A_empty_departures=sum(int(full[(r['instance'], r['method'])]['A_empty_departures']) for r in sub),
        A_moved_reloads=sum(int(full[(r['instance'], r['method'])]['A_moved_reloads']) for r in sub),
        hpt_lazy=st.mean(f(r['G_hpt']) for r in sub), hpt_eager=st.mean(f(r['E_hpt']) for r in subE),
        hpt_lazy_matched=st.mean(f(r['G_hpt']) for r in subE),
        hpt_opt=st.mean(f(full[(r['instance'], r['method'])]['A_hpt']) for r in sub),
        ontime_lazy=100 * sum(int(r['G_ontime']) for r in sub) / hp,
        ontime_eager=100 * sum(int(r['E_ontime']) for r in subE) / sum(int(r['hp_customers']) for r in subE),
        ontime_lazy_matched=100 * sum(int(r['G_ontime']) for r in subE) / sum(int(r['hp_customers']) for r in subE),
        ontime_opt=100 * sum(int(full[(r['instance'], r['method'])]['A_ontime']) for r in sub) / hp,
        ontime_cnt_lazy=sum(int(r['G_ontime']) for r in sub),
        ontime_cnt_opt=sum(int(full[(r['instance'], r['method'])]['A_ontime']) for r in sub),
        hp=hp,
        phys_ok=all(r['G_phys_ok'] == 'True' and r['E_phys_ok'] == 'True' and r['O_phys_ok'] == 'True' for r in sub),
        shift_ok_G=all(r['G_shift_ok'] == 'True' for r in sub), shift_ok_O=all(r['O_shift_ok'] == 'True' for r in sub),
        validator_G=sorted({r['G_validator'] for r in sub}), validator_E=sorted({r['E_validator'] for r in sub}),
        validator_O=sorted({r['O_validator'] for r in sub}),
        O_convention_findings=sum(r['O_validator'] != '' for r in sub),
        exhaustive=all(r['O_exhaustive'] == 'True' for r in sub),
    )


out = {'panelA': {}, 'panelB': []}
O_by_plan = {(r['instance'], r['method']): f(r['O_obj']) for r in pol}
for m in ('M3', 'M4', 'M5'):
    b = block([r for r in pol if r['method'] == m])
    sub = [r for r in par if r['method'] == m]
    feas = [r for r in sub if r['best_empty'] != '']
    b['empty_alternatives'] = len(sub)
    b['empty_feasible'] = len(feas)
    b['empty_worse'] = sum(f(r['best_empty']) > O_by_plan[(r['instance'], m)] + TOL for r in feas)
    b['empty_better'] = sum(f(r['best_empty']) < O_by_plan[(r['instance'], m)] - TOL for r in feas)
    b['empty_equal'] = len(feas) - b['empty_worse'] - b['empty_better']
    b['empty_worse_vs_lazy'] = sum(f(r['best_empty']) > f(r['G']) + TOL for r in feas)
    b['empty_better_vs_lazy'] = sum(f(r['best_empty']) < f(r['G']) - TOL for r in feas)
    out['panelA'][m] = b
s5 = [r for r in pol if r['method'] == 'M5']
for key, levels, labels in (
        ('n', ('15', '50', '75', '100'), ('$n=15$', '$n=50$', '$n=75$', '$n=100$')),
        ('handling', ('short', 'medium', 'long'), ('Short handling', 'Medium handling', 'Long handling')),
        ('endurance', ('low', 'medium', 'high'), ('Low endurance', 'Medium endurance', 'High endurance'))):
    group = []
    for lv, lab in zip(levels, labels):
        b = block([r for r in s5 if r[key] == lv])
        b['label'] = lab
        group.append(b)
    out['panelB'].append(group)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for m, b in out['panelA'].items():
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in b.items() if not isinstance(v, list)})
for g in out['panelB']:
    for b in g:
        print(b['label'], b['plans'], b['plans_swap'], b['lazy_swaps'], b['eager_worse'], round(b['eager_median_pct'], 2),
              b['opt_better'])
