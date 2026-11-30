"""Facts sheet of the revised design: every quantity quoted in the text of Section 5, printed from the result files.

Usage: python3 -I facts_v2.py DIR   (DIR holds tables_v2.json, stats_v2.json, decomposition_v2.json, refinement_v2.json,
                                     conditions_M5.json, conditions_M8.json, exact_v2.json; support results in V2_SENS)
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import os
import sys
from pathlib import Path

D = Path(sys.argv[1])
S = Path(os.environ.get('V2_SENS', str(ROOT / 'outputs' / 'revision_v3' / 'analysis')))


def load(p):
    return json.load(open(p)) if Path(p).exists() else None


T, ST, DEC, REF = (load(D / f) for f in ('tables_v2.json', 'stats_v2.json', 'decomposition_v2.json', 'refinement_v2.json'))
C5, C8, EX = load(D / 'conditions_M5.json'), load(D / 'conditions_M8.json'), load(D / 'exact_v2.json')


def p(*a):
    print(*a)


if T:
    t7 = T['T7']
    p('== Table 7 (index order)')
    for m in sorted(t7, key=lambda k: t7[k]['index']):
        p(f"  {m}: valid {t7[m]['valid']} meanZ {t7[m]['mean_z']:,.2f} index {t7[m]['index']:.2f} imp {t7[m]['improvement']:.2f}")
    p('== Table 8 (M5 by n)')
    for n, e in T['T8'].items():
        p(f"  n={n}: runs {e['runs']} meanZ {e['mean_z']:,.2f} median {e['median_z']:,.2f} hpt {e['hpt']:,.2f} index {e['index']:.2f} time {e['time']:.2f}")
    p('== Table 9')
    for m, e in T['T9'].items():
        p(f"  {m}: valid {e['valid']} time {e['time']:.3f} hpt {e['hpt']:.2f} share {e['drone_share']:.2f} (pooled {e['drone_share_pooled']:.2f}) "
          f"truck_km {e['truck_km']:.2f} drone_km {e['drone_km']:.2f} sync {e['sync_wait']:.2f}")
    p('== runtimes: max', {k: round(v, 2) for k, v in T['max_runtime'].items()}, 'over 120 s', T['over_budget'])
    for m, e in T['runtime_by_n'].items():
        p(f"  {m} by n: " + ', '.join(f'{n}: {v:.2f}' for n, v in e.items()))
    p('== Tables 10-13 (M5)')
    for key in ('T10', 'T11', 'T12', 'T13'):
        for g, e in T[key].items():
            p(f"  {key} {g}: runs {e['runs']} meanZ {e['mean_z']:,.2f} imp {e['improvement']:.2f} share {e['drone_share']:.2f} time {e['time']}")
    p('== Table 14')
    for k, e in T['T14'].items():
        p(f"  {k}: {e['wins_a']}/{e['wins_b']}/{e['ties']} median {e['median_pct']:.2f} mean {e['mean_pct']:.2f} p {e['p']:.4g} "
          f"rb {e['rank_biserial']:.3f} meanZ {e['mean_a']:,.2f} vs {e['mean_b']:,.2f} hpt {e['hpt_a']:.2f} vs {e['hpt_b']:.2f}")
    p('== Table 15')
    for k, e in T['T15'].items():
        p(f"  {k}: pairs {e['pairs']} wins {e['wins_a']}/{e['wins_b']} ties {e['ties']} meanZ {e['mean_a']:,.2f}/{e['mean_b']:,.2f} "
          f"median {e['median_pct']:.2f} p {e['p']:.3g} | HPT {e['hpt_a']:.2f}/{e['hpt_b']:.2f} wins {e['hpt_wins_a']}/{e['hpt_wins_b']}/{e['hpt_ties']} | "
          f"cust {e['total']}: earlier {e['earlier_a']}/{e['earlier_b']}/{e['tie']} ({e['earlier_a_pct']:.2f}/{e['earlier_b_pct']:.2f}/{e['tie_pct']:.2f}) "
          f"on-time {e['ontime_a']}/{e['ontime_b']} ({e['ontime_a_pct']:.2f}/{e['ontime_b_pct']:.2f}) only {e['only_a']}/{e['only_b']}")
    p('== Table 16')
    for k, e in T['T16'].items():
        p(f"  {k}: {e['wins_a']}/{e['wins_b']}/{e['ties']} median {e['median_pct']:.2f} mean {e['mean_pct']:.2f} rb {e['rank_biserial']:.3f} "
          f"p {e['p']:.4g} hpt {e['hpt_a']:.2f}/{e['hpt_b']:.2f}")
    p('== sorties')
    for m, e in T['sorties'].items():
        p(f"  {m}: {e}")
    p('== M1 hpt', round(T['m1_hpt'], 2), 'hp customers', T['hp_customers'])
if ST:
    p('== stats: on-time', {k: v for k, v in ST['ontime'].items()})
    for n, e in ST['ontime_by_size'].items():
        p(f"  n={n}: {e}")
    p('  earlier', ST['earlier'])
    p('  holm T14', ST['holm_T14'], '\n  holm T15', ST['holm_T15'], '\n  holm T16', ST['holm_T16'])
    p('  m5_m4', json.dumps(ST['m5_m4']))
if DEC:
    p('== decomposition summary')
    for m, s in DEC['summary'].items():
        p(f"  {m}: inst {s.get('instances')} index {s['sb_index']:.2f} by size {s['index_by_size']} hpt {s['mean_hpt']:.2f} "
          f"on-time {s['ontime_pct']:.2f} drone {s['drone_share_pct']:.2f} rt {s['runtime']}")
    p('== decomposition comparisons')
    for k, c in DEC['comparisons'].items():
        p(f"  {k}: {c['wins']}/{c['losses']}/{c['ties']} HL {c['hl_pct']:.3f} {c['hl_ci']} median {c['median_pct']:.3f} "
          f"holm {c['p_holm']:.4g} sb {c.get('sb_diff')} {c.get('sb_diff_ci')}")
    p('== effort', DEC.get('effort'))
if REF:
    p('== refinement summary')
    for m, s in REF['summary'].items():
        p(f"  {m}: {s}")
    p('== refinement comparisons (all sizes)')
    for k, c in REF['comparisons'].items():
        p(f"  {k}: {c}")
for tag, C in (('M5', C5), ('M8', C8)):
    if C:
        p(f'== conditions {tag}: overall', C['overall'])
        for f, levels in C['factors'].items():
            for lev, s in levels.items():
                p(f"  {f}={lev}: inst {s['instances']} incidence {s['incidence']:.1f} {s['incidence_ci']} mean {s['mean_imp']:.3f} "
                  f"{s['mean_imp_ci']} median {s['median_imp']:.3f} mean|imp {s['mean_imp_improved']:.2f} max {s['max_imp']:.2f} "
                  f"worse {s['worse']} on-time {s['ontime_m1']:.2f}->{s['ontime_m']:.2f} hpt {s['hpt_m1']:.2f}->{s['hpt_m']:.2f} "
                  f"drone {s['drone_share']:.2f}")
        p('  top classes', [(c['scenario'], c['n'], c['drones'], c['eligible_target'], c['endurance'], c['speed_ratio'],
                             c['handling'], c['spatial'], c['profile'], round(c['mean_imp'], 2), round(c['incidence'], 1))
                            for c in C['top_classes']])
        p('  classes with any improvement', C['classes_with_any_improvement'], 'of', C['classes'])
if EX:
    p('== exact')
    for k, e in EX.items():
        p(f"  {k}: {e['status']} {e['seconds']:.1f}s nodes {e['nodes']} Z {e['primal']} LB {e['bound']} gap {e['gap']} "
          f"M1 {e['m1']:.4f} M5 {e['m5']:.4f} ({e['m5_above_milp']}) M5u {e['m5_unguarded']:.4f} ({e['m5_unguarded_above_milp']}) "
          f"M8 {e['m8']:.4f} ({e['m8_above_milp']}) M8u {e['m8_unguarded']:.4f} ({e['m8_unguarded_above_milp']}) "
          f"highs {e['highs_primal']} drone deliveries {e['milp_drone_deliveries']} reloads {e['milp_reloads']} swaps {e['milp_swaps']}")
for name in ('support_summary.json', 'physical_checks.json', 'timing_shared.json', 'parcel_options.json', 'pass_through.json',
             'sequential_handling.json'):
    data = load(S / name)
    if data:
        p('==', name)
        if isinstance(data, dict):
            for k, v in (data.get('stats', data)).items():
                p(f"  {k}: {json.dumps(v, default=str)[:1500]}")
