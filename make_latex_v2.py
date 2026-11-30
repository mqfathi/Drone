"""Generate the LaTeX row blocks of Tables 6-18 from the computed result files and splice them into
the manuscript (rows between \\midrule and \\bottomrule of the tabular blocks that follow each label).

Usage: python3 -I make_latex_v2.py TABLES.json SMALLREAL.json SUPPORT.json MAIN.tex STATS.json [DECOMPOSITION.json]
(SMALLREAL.json is not used by the revised design; pass any JSON file.)
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import re
import sys


def num(x, d=2):
    s = f'{abs(x):,.{d}f}'
    return f'$-{s}$' if x < 0 and float(s.replace(',', '')) != 0 else s


def plain(x, d=2):
    s = f'{abs(x):.{d}f}'
    return f'$-{s}$' if x < 0 and float(s) != 0 else s


def pval(p):
    if p != p:  # nan: no nonzero paired difference
        return '--'
    if p < 0.001:
        return '$<0.001$'
    return f'{p:.3f}'


T = json.load(open(sys.argv[1]))
SR = json.load(open(sys.argv[2]))
SUP = json.load(open(sys.argv[3]))
ST = json.load(open(sys.argv[5]))


def pfmt(p):
    if p < 0.001:
        return '$<0.001$'
    return f'{p:.3f}' if p < 0.995 else '1.000'

blocks = {}

# Table 6: exact benchmark of the revised design (rows built by exact_table_v2.py)
EXACT_ROWS = str(ROOT / 'outputs' / 'revision_v3' / 'tables') + '/exact_v2.rows.json'
blocks[('tab:exact_benchmark', 0)] = json.load(open(EXACT_ROWS))

# Table 7
t7 = {m: v for m, v in T['T7'].items() if m in ('M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8')}
complete = [m for m in t7 if t7[m]['valid'] == 720]
order = sorted(complete, key=lambda m: t7[m]['index'])
rows = []
for r, m in enumerate(order, 1):
    e = t7[m]
    rows.append(f"{m} & {e['valid']}/720 & {num(e['mean_z'])} & {plain(e['index'])} & {plain(e['improvement'])} & {r} \\\\")
for m in sorted(set(t7) - set(complete)):
    e = t7[m]
    rows.append(f"{m} & {e['valid']}/720 & {num(e['mean_z'])} & {plain(e['index'])} & {plain(e['improvement'])} & -- \\\\")
blocks[('tab:method_performance', 0)] = rows

# Table 8
rows = []
for n in ('15', '50', '75', '100'):
    e = T['T8'][n]
    rows.append(f"{n:<3} & {e['runs']} & {num(e['mean_z'])} & {num(e['median_z'])} & {num(e['hpt'])} & {plain(e['index'])} & {plain(e['time'])} \\\\")
blocks[('tab:m5_size_stratified', 0)] = rows

# Table 9
rows = []
for m in ('M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8'):
    e = T['T9'][m]
    rows.append(f"{m} & {e['valid']}/720 & {plain(e['time'], 3)} & {plain(e['hpt'])} & {plain(e['drone_share'])} & "
                f"{plain(e['truck_km'])} & {plain(e['drone_km'])} & {plain(e['sync_wait'])} \\\\")
blocks[('tab:operational_indicators', 0)] = rows

# Tables 10-13 of the previous version are replaced by the operating-conditions table (below)

# Table 14
rows = []
for key, scope, comp in (('all|M4', 'All sizes', 'M4'), ('all|M3', 'All sizes', 'M3'), ('15|M4', '$n=15$   ', 'M4'),
                         ('50|M4', '$n=50$   ', 'M4'), ('75|M4', '$n=75$   ', 'M4'), ('100|M4', '$n=100$  ', 'M4')):
    e = T['T14'][key]
    rows.append(f"{scope} & {comp} & {e['wins_a']} & {e['wins_b']} & {e['ties']} & {plain(e['median_pct'])} & "
                f"{pfmt(ST['raw_p']['T14'][key])} & {pfmt(ST['holm_T14'][key])} \\\\")
blocks[('tab:value_full_unpairing', 0)] = rows

# Table 15
rows_a, rows_b = [], []
for key, lab_ in (('all', 'All'), ('15', '15 '), ('50', '50 '), ('75', '75 '), ('100', '100')):
    e = T['T15'][key]
    rows_a.append(f"{lab_} & {e['pairs']} & {e['wins_a']}/{e['wins_b']} & {num(e['mean_a'])} & {num(e['mean_b'])} & {plain(e['median_pct'])} \\\\")
    o = ST['ontime'] if key == 'all' else ST['ontime_by_size'][key]
    diff = f"{plain(o['diff_pp'])} [{plain(o['diff_ci'][0])}, {plain(o['diff_ci'][1])}]"
    rows_b.append(f"{lab_} & {e['hpt_a']:.2f}/{e['hpt_b']:.2f} & {e['hpt_wins_a']}/{e['hpt_wins_b']}/{e['hpt_ties']} & "
                  f"{e['earlier_a_pct']:.2f}/{e['earlier_b_pct']:.2f}/{e['tie_pct']:.2f} & {e['ontime_a_pct']:.2f}/{e['ontime_b_pct']:.2f} & "
                  f"{diff} & {e['only_a']}/{e['only_b']} \\\\")
blocks[('tab:nils_alns_comparison', 0)] = rows_a
blocks[('tab:nils_alns_comparison', 1)] = rows_b

# Table 16
rows = []
for abl in ('M6', 'M7'):
    for n in ('all', '15', '50', '75', '100'):
        e = T['T16'][f'{abl}|{n}']
        lab_ = 'All' if n == 'all' else n
        rows.append(f"{abl} & {lab_:<3} & {e['wins_a']} & {e['wins_b']} & {e['ties']} & {plain(e['median_pct'])} & "
                    f"{e['rank_biserial']:.3f} & {pval(e['p'])} \\\\")
    rows.append('\\midrule')
rows.pop()
blocks[('tab:nils_ablation', 0)] = rows

# Table 17
A = SUP['panelA']
rows = [
    f"Truck--drone rendezvous & {' & '.join(f'{A[m]['rendezvous']:,}' for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Plans with at least one swap (lazy rule) & {' & '.join(str(A[m]['plans_swap']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Battery swaps, lazy / eager & {' & '.join(f'{A[m]['lazy_swaps']:,} / {A[m]['eager_swaps']:,}' for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Mean $Z$, lazy (reported) & {' & '.join(num(A[m]['meanZ_lazy']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Mean $Z$, optimized support & {' & '.join(num(A[m]['meanZ_opt']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Eager: alternatives violating the route-duration limit & {' & '.join(str(A[m]['eager_infeasible']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Eager: plans worse / better than lazy & {' & '.join(f'{A[m]['eager_worse']} / {A[m]['eager_better']}' for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Eager: change in mean $Z$ (\\%) & {' & '.join(plain(A[m]['eager_meanZ_change_pct']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Eager: median change in $Z$ (\\%) & {' & '.join(plain(A[m]['eager_median_pct']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Optimized: plans better than lazy & {' & '.join(str(A[m]['opt_better']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Optimized: largest gain (\\%) & {' & '.join(plain(A[m]['opt_max_gain_pct']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Mean HPT, lazy / eager & {' & '.join(f'{A[m]['hpt_lazy_matched']:.2f} / {A[m]['hpt_eager']:.2f}' for m in ('M3', 'M4', 'M5'))} \\\\",
    f"High-priority on time (\\%), lazy / eager & {' & '.join(f'{A[m]['ontime_lazy_matched']:.2f} / {A[m]['ontime_eager']:.2f}' for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Drones with a feasible empty departure & {' & '.join(str(A[m]['empty_feasible']) for m in ('M3', 'M4', 'M5'))} \\\\",
    f"Empty departure: worse / better than best loaded plan & {' & '.join(f'{A[m]['empty_worse']} / {A[m]['empty_better']}' for m in ('M3', 'M4', 'M5'))} \\\\",
]
blocks[('tab:support_sensitivity', 0)] = rows
rows = []
for group in SUP['panelB']:
    for e in group:
        rows.append(f"{e['label']} & {e['plans']} & {e['plans_swap']} & {e['lazy_swaps']} & {e['eager_worse']} & "
                    f"{plain(e['eager_meanZ_change_pct'])} & {e['opt_better']} \\\\")
    rows.append('\\midrule')
rows.pop()
blocks[('tab:support_sensitivity', 1)] = rows

# Table 18 (real-data case) is generated and spliced by real_table_v2.py.

# Decomposition table (supplementary benchmarks M8-T and M8-E)
if len(sys.argv) > 6:
    DEC = json.load(open(sys.argv[6]))
    S = DEC['summary']
    roles = {'M1-prev': 'Truck-only reference of the previous version', 'M1': 'Priority-aware truck-only backbone',
             'M3': 'Paired NILS', 'M4': 'No-unpairing NILS',
             'M5': 'Full NILS', 'M8-T': 'Truck-only ALNS', 'M8': 'ALNS', 'M8-E': 'Effort-matched ALNS'}
    rows = []
    for m in ('M1', 'M3', 'M4', 'M5', 'M8-T', 'M8', 'M8-E'):
        if m not in S:
            continue
        s = S[m]
        rt = '--' if s['runtime'] is None else f"{s['runtime']:.2f}"
        rows.append(f"{m} & {roles[m]} & {plain(s['sb_index'])} & "
                    + ' & '.join(plain(s['index_by_size'][k]) for k in ('15', '50', '75', '100'))
                    + f" & {plain(s['mean_hpt'])} & {plain(s['ontime_pct'])} & {plain(s['drone_share_pct'])} & {rt} \\\\")
    blocks[('tab:decomposition', 0)] = rows
    C = DEC['comparisons']
    mech = {('M3', 'M1'): 'Paired drone service', ('M4', 'M3'): 'Unpaired same-truck/depot recovery',
            ('M5', 'M4'): 'Cross-truck recovery', ('M5', 'M1'): 'Unpaired coordination (total)',
            ('M8-T', 'M1'): 'Truck routing: ALNS vs.\\ backbone', ('M8', 'M8-T'): 'Drone service under ALNS',
            ('M8', 'M1'): 'ALNS vs.\\ backbone', ('M5', 'M8'): 'NILS vs.\\ ALNS',
            ('M5', 'M8-E'): 'NILS vs.\\ effort-matched ALNS', ('M8', 'M8-E'): 'ALNS budget: 120 s vs.\\ NILS effort'}
    rows = []
    for (a, b), label in mech.items():
        key = f'{a}|{b}|all'
        if key not in C:
            continue
        c = C[key]
        signs = []
        for n in ('15', '50', '75', '100'):
            cn = C.get(f'{a}|{b}|{n}')
            if cn is None:
                signs.append('--')
                continue
            signs.append('0' if cn['p_holm'] >= 0.05 else ('$+$' if cn['hl_pct'] > 0 or (cn['hl_pct'] == 0 and cn['wins'] > cn['losses']) else '$-$'))
        rows.append(f"{a} vs.\\ {b} & {label} & {plain(c['sb_diff'])} [{plain(c['sb_diff_ci'][0])}, {plain(c['sb_diff_ci'][1])}] & "
                    f"{c['wins']}/{c['losses']}/{c['ties']} & {pfmt(c['p_holm'])} & " + ' & '.join(signs) + ' \\\\')
    blocks[('tab:decomposition', 1)] = rows


# Operating-conditions table (replaces the factor tables of the previous version)
import os as _os
_COND = str(ROOT / 'outputs' / 'revision_v3' / 'tables') + '/conditions_M5.json'
if _os.path.exists(_COND):
    C = json.load(open(_COND))
    FL = [('n', 'Customers $n$', ('15', '50', '75', '100')), ('drones', 'Drones $|D|$', ('1', '2', '3')),
          ('eligible', 'Eligible share', ('0.25', '0.75')), ('endurance', 'Endurance', ('low', 'medium', 'high')),
          ('speed_ratio', 'Speed ratio $v^D/v^K$', ('1.25', '2.0')), ('handling', 'Handling time', ('short', 'medium', 'long')),
          ('spatial', 'Spatial pattern', ('clustered', 'uniform')),
          ('profile', 'Priority profile', ('flat', 'moderate', 'base', 'strict'))]
    rows = []
    o = C['overall']
    rows.append(f"All & -- & {o['instances']} & {o['incidence']:.1f} [{o['incidence_ci'][0]:.1f}, {o['incidence_ci'][1]:.1f}] & "
                f"{plain(o['mean_imp'])} [{plain(o['mean_imp_ci'][0])}, {plain(o['mean_imp_ci'][1])}] & {plain(o['mean_imp_improved'])} & "
                f"{o['ontime_m1']:.2f} / {o['ontime_m']:.2f} & {o['drone_share']:.2f} \\\\")
    rows.append('\\midrule')
    for key, label, levels in FL:
        first = True
        for lev in levels:
            s = C['factors'][key].get(lev)
            if s is None:
                continue
            name = {'low': 'Low', 'medium': 'Medium', 'high': 'High', 'short': 'Short', 'long': 'Long',
                    'clustered': 'Clustered', 'uniform': 'Uniform', 'flat': 'Flat $(1,1,1)$', 'moderate': 'Moderate $(20,5,1)$',
                    'base': 'Base $(100,20,1)$', 'strict': 'Strict $(200,40,1)$', '2.0': '2.00'}.get(lev, lev)
            rows.append(f"{label if first else ''} & {name} & {s['instances']} & {s['incidence']:.1f} [{s['incidence_ci'][0]:.1f}, {s['incidence_ci'][1]:.1f}] & "
                        f"{plain(s['mean_imp'])} [{plain(s['mean_imp_ci'][0])}, {plain(s['mean_imp_ci'][1])}] & {plain(s['mean_imp_improved'])} & "
                        f"{s['ontime_m1']:.2f} / {s['ontime_m']:.2f} & {s['drone_share']:.2f} \\\\")
            first = False
        rows.append('\\midrule')
    rows.pop()
    blocks[('tab:conditions', 0)] = rows

# Refinement-rule table
_REF = str(ROOT / 'outputs' / 'revision_v3' / 'tables') + '/refinement_v2.json'
if _os.path.exists(_REF):
    R = json.load(open(_REF))
    Sm, Cm = R['summary'], R['comparisons']
    rows = []
    for m in ('M3', 'M4', 'M5', 'M7', 'M8'):
        c = Cm[f'{m}|{m}-U|all']
        eq = (f"{Sm[m]['equal_backbone']} / {Sm[m + '-U']['equal_backbone']}" if m != 'M8' else '-- / --')
        rows.append(f"{m} & {plain(Sm[m]['sb_index'])} & {plain(Sm[m + '-U']['sb_index'])} & "
                    f"{plain(c['sb_diff'])} [{plain(c['sb_diff_ci'][0])}, {plain(c['sb_diff_ci'][1])}] & "
                    f"{c['wins']}/{c['losses']}/{c['ties']} & {eq} & {plain(c['hl_pct'])} [{plain(c['hl_ci'][0])}, {plain(c['hl_ci'][1])}] & "
                    f"{pfmt(c['p_holm'])} \\\\")
    blocks[('tab:refinement_rule', 0)] = rows


def splice(text, label, panel, rows):
    start = text.index('\\label{' + label + '}')
    end_table = min(i for i in (text.find('\\end{table}', start), text.find('\\end{table*}', start)) if i != -1)
    pos = start
    for _ in range(panel + 1):
        mid = text.index('\\midrule', pos)
        bot = text.index('\\bottomrule', mid)
        pos = bot
    if bot > end_table:
        raise ValueError(f'panel {panel} of {label} not found')
    head = text[:mid + len('\\midrule')]
    return head + '\n' + '\n'.join(rows) + '\n' + text[bot:]


tex = open(sys.argv[4]).read()
for (label, panel), rows in blocks.items():
    if '\\label{' + label + '}' not in tex:
        print('skipped (label not in manuscript):', label)
        continue
    tex = splice(tex, label, panel, rows)
open(sys.argv[4], 'w').write(tex)
print('spliced', len(blocks), 'blocks')
