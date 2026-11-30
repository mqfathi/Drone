"""Exact benchmark of the revised design (extended MILP with parcel-specific payloads).

Reads outputs/revision_v3/exact/{solve_scip,solve_highs,heur,validate}_{name}.json and writes
  OUT.json   per-instance summary used in the text and the response letter
  rows for Table tab:exact_benchmark (spliced by make_latex_v2.py)

Usage: python3 -I exact_table_v2.py OUT.json
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import json
import sys
from pathlib import Path

EX = ROOT / 'outputs' / 'revision_v3' / 'exact'
ORIGINAL = [f'small_{n}_01' for n in range(3, 10)]
BINDING = [f'binding_{n}_{k:02d}' for n in (4, 5, 6) for k in (1, 2)]


def load(prefix, name):
    p = EX / f'{prefix}_{name}.json'
    return json.load(open(p)) if p.exists() else None


def pct(a, b):
    return None if a is None or b in (None, 0) else 100.0 * (a - b) / b


def main():
    out = {}
    for name in ORIGINAL + BINDING:
        s, h, u, v = load('solve_scip', name), load('solve_highs', name), load('heur', name), load('validate', name)
        if s is None or u is None:
            continue
        prim, bound = s.get('primal'), s.get('dual_bound')
        ver = s.get('verification') or {}
        e = dict(instance=name, group='original' if name in ORIGINAL else 'binding', n=s['n'],
                 counts=s['counts'], status=s['status'], seconds=s['seconds'], nodes=s['nodes'], primal=prim,
                 bound=bound, gap=(100.0 * (prim - bound) / prim if prim and bound is not None else None),
                 evaluator=ver.get('evaluator_objective'), eval_errors=ver.get('errors'),
                 eval_abs_diff=(abs(ver['evaluator_objective'] - prim) if prim is not None and ver.get('evaluator_objective') is not None else None),
                 empty_departures=ver.get('empty_departure_drones'),
                 milp_drone_deliveries=len((s.get('plan') or {}).get('sD', [])) if s.get('plan') else None,
                 milp_reloads=len((s.get('plan') or {}).get('rho', [])) if s.get('plan') else None,
                 milp_swaps=len((s.get('plan') or {}).get('sig', [])) if s.get('plan') else None,
                 highs_status=(h or {}).get('status'), highs_primal=(h or {}).get('primal'),
                 highs_seconds=(h or {}).get('seconds'),
                 m1=u['m1_objective'], m5=u['m5g_best'], m5_distinct=len(u['m5g_distinct']), m5_valid=u['m5g_valid'],
                 m5_seconds=u['m5g_seconds_mean'], m8=u['m8g_objective'], m8_errors=u['m8g_errors'],
                 m8_seconds=u['m8g_seconds'], m5_unguarded=u['m5_best'], m5_unguarded_distinct=len(u['m5_distinct']),
                 m8_unguarded=u['m8_objective'], m8_unguarded_errors=u['m8_errors'],
                 fixed_plan_unguarded_abs_diff=((v or {}).get('unguarded') or {}).get('abs_diff'),
                 fixed_plan_status=(v or {}).get('milp_fixed_status'), fixed_plan_abs_diff=(v or {}).get('abs_diff'),
                 battery_max_abs_diff=(v or {}).get('battery_max_abs_diff_wh'))
        e['m5_above_milp'] = pct(e['m5'], prim)
        e['m5_above_bound'] = pct(e['m5'], bound)
        e['m8_above_milp'] = pct(e['m8'], prim)
        e['m1_above_milp'] = pct(e['m1'], prim)
        e['m5_unguarded_above_milp'] = pct(e['m5_unguarded'], prim)
        e['m8_unguarded_above_milp'] = pct(e['m8_unguarded'], prim)
        e['highs_abs_diff'] = (abs(e['highs_primal'] - prim) if e['highs_primal'] is not None and prim is not None else None)
        out[name] = e
    json.dump(out, open(sys.argv[1], 'w'), indent=1)

    def f4(x):
        return '--' if x is None else f'{x:,.2f}'

    def f2(x):
        return '--' if x is None else (f'$-{abs(x):.2f}$' if x < -0.005 else f'{abs(x):.2f}')

    rows = []
    for group in ('original', 'binding'):
        for name, e in out.items():
            if e['group'] != group:
                continue
            c = e['counts']
            status = {'optimal': 'Optimal', 'feasible': 'Time limit'}.get(e['status'], e['status'])
            hcol = ('--' if e['highs_status'] is None else (f"{e['highs_primal']:,.2f}" if e['highs_status'] == 'Optimal'
                                                           else e['highs_status']))
            label = name.replace('small_', 'S').replace('binding_', 'B').replace('_', '-')
            rows.append(f"{label} & {e['n']} & {c['variables']:,} & {c['constraints']:,} & {c['binaries']:,} & {status} & "
                        f"{f4(e['primal'])} & {f4(e['bound'])} & {f2(e['gap'])} & {e['seconds']:,.1f} & {hcol} & "
                        f"{f4(e['m1'])} & {f4(e['m5'])} & {f2(e['m5_above_milp'])} & {f2(e['m5_above_bound'])} & "
                        f"{f4(e['m8'])} & {f2(e['m8_above_milp'])} \\\\")
        rows.append('\\midrule')
    if rows and rows[-1] == '\\midrule':
        rows.pop()
    json.dump(rows, open(Path(sys.argv[1]).with_suffix('.rows.json'), 'w'), indent=1)
    for name, e in out.items():
        print(name, e['status'], round(e['seconds'], 1), e['primal'], e['bound'], 'M1', round(e['m1'], 3),
              'M5', round(e['m5'], 3), e['m5_above_milp'], 'M8', round(e['m8'], 3), e['m8_above_milp'],
              'fixed', e['fixed_plan_abs_diff'], 'eval', e['eval_abs_diff'], e['eval_errors'], 'highs', e['highs_primal'])


if __name__ == '__main__':
    main()
