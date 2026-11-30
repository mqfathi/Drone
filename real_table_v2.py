"""Table 18 (revised design on the real-data case) from the run_real_v2.py records.

Panel A: primary configuration (objective-guarded refinement for M3, M4, M5, M7, M8).
Panel B: unguarded refinement of the previous version (M3-U, M4-U, M5-U, M7-U, M8-U).
Cells are improvements over M1 in percent, 100 (Z_M1 - Z) / Z_M1; rows without a backbone report M8 alone.

Usage: python3 -I real_table_v2.py [--splice /path/to/main.tex]
"""
ROOT = __import__('pathlib').Path(__import__('os').environ.get('UTDRP_ROOT', __import__('os').getcwd()))
HERE_DIR = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import glob
import json
import sys

OUT = str(ROOT / 'outputs' / 'revision_v3' / 'real_case')
LAMS = ['0.075', '0.100', '0.115', '0.120', '0.125', '0.130', '0.150', '0.200']
PANEL_A = [('M2', 'M2'), ('M3', 'M3-G'), ('M4', 'M4-G'), ('M5', 'M5-G'), ('M6', 'M6'), ('M7', 'M7-G'), ('M8', 'M8-G')]
PANEL_B = [('M2', None), ('M3', 'M3'), ('M4', 'M4'), ('M5', 'M5'), ('M6', None), ('M7', 'M7'), ('M8', 'M8')]
ALL_CODES = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M3-G', 'M4-G', 'M5-G', 'M7-G', 'M8', 'M8-G']


def load():
    recs = {}
    for p in glob.glob(f'{OUT}/*.json'):
        r = json.load(open(p))
        recs.setdefault(f"{float(r['lambda']):.3f}", {})[r['code']] = r
    return recs


def z_of(r):
    if r is None or r.get('status') != 'complete' or not r.get('validators', {}).get('final_valid'):
        return None
    return float(r['metrics']['candidate_objective'])


def fmt_z(z):
    return f'{z:,.0f}'


def pct(z1, z):
    v = 100.0 * (z1 - z) / z1
    if abs(v) < 0.005:
        v = 0.0
    s = f'{v:.2f}'
    return f'${s}$' if v < 0 else s


def summary(recs):
    out = {}
    for lam in LAMS:
        row = recs.get(lam, {})
        out[lam] = {c: (z_of(row.get(c)), row.get(c, {}).get('status'), row.get(c, {}).get('elapsed_wall_seconds'))
                    for c in ALL_CODES}
    return out


def rows_for(recs, panel):
    rows = []
    for lam in LAMS:
        row = recs.get(lam, {})
        z1 = z_of(row.get('M1'))
        if z1 is None:
            cells = ['--'] * (len(panel) - 1)
            r8 = row.get(panel[-1][1])
            z8 = z_of(r8)
            if r8 is None:
                c8 = '--'
            elif z8 is None:
                c8 = 'Failed'
            else:
                c8 = f'[{fmt_z(z8)}]'
            rows.append(f'{lam} & None found & ' + ' & '.join(cells + [c8]) + r' \\')
            continue
        cells = []
        for _, code in panel:
            if code is None:
                cells.append('=')
                continue
            r = row.get(code)
            z = z_of(r)
            if r is None:
                cells.append('--')
            elif z is None:
                cells.append('Failed')
            else:
                cells.append(pct(z1, z))
        rows.append(f'{lam} & {fmt_z(z1)} & ' + ' & '.join(cells) + r' \\')
    return rows


def table(recs):
    head = ' & '.join(c for c, _ in PANEL_A)
    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{Data-derived illustrative case: improvement over the priority-aware truck-only plan M1 by distance scale $\phi$}',
        r'\label{tab:real_case_phi}',
        r'\small',
        r'\color{revcolor}',
        r'\begin{tabular}{rrrrrrrrr}',
        r'\toprule',
        r' & & \multicolumn{7}{c}{Improvement over M1 (\%)} \\',
        r'\cmidrule(lr){3-9}',
        r'$\phi$ & $Z_{\mathrm{M1}}$ & ' + head + r' \\',
        r'\midrule',
        r'\multicolumn{9}{l}{\textit{Panel A. Objective-guarded refinement (configuration of the synthetic study)}} \\',
    ]
    lines += rows_for(recs, PANEL_A)
    lines += [r'\midrule',
              r'\multicolumn{9}{l}{\textit{Panel B. Unguarded refinement}} \\']
    lines += rows_for(recs, PANEL_B)
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\begin{minipage}{0.96\linewidth}',
        r'\vspace{2pt}',
        r'\footnotesize',
        r"""\textit{Note:} Improvement is $100(Z_{\mathrm{M1}}-Z)/Z_{\mathrm{M1}}$; positive values indicate a lower objective than the priority-aware truck-only plan M1 (OR-Tools, 3-second limit), which is also the starting plan of M2--M7. M3--M7 use a 180-second budget and M8 the settings of the synthetic study with a 180-second budget. ``='': the method does not use the refinement, so its result is that of Panel~A. ``Failed'' indicates that the returned plan violates the 480-minute route-duration limit; it does not establish mathematical infeasibility of the instance. At $\phi=0.150$ and $0.200$, OR-Tools found no truck-only plan within the route-duration limit in its 3 seconds, so M1--M7 have no plan.""",
        r'\end{minipage}',
        r'\end{table}',
    ]
    return '\n'.join(lines)


def main():
    recs = load()
    done = sum(len(v) for v in recs.values())
    print(f'records: {done} of {len(LAMS) * len(ALL_CODES)}')
    for lam, row in summary(recs).items():
        print(lam, {c: (None if v[0] is None else round(v[0], 2)) for c, v in row.items() if v[1] is not None})
    tex = table(recs)
    print(tex)
    if '--splice' in sys.argv:
        path = sys.argv[sys.argv.index('--splice') + 1]
        if done < len(LAMS) * len(ALL_CODES):
            print('incomplete: not spliced')
            return
        t = open(path).read()
        s = t.index(r'\caption{Real-data sensitivity to distance normalization') if r'\caption{Real-data sensitivity to distance normalization' in t else t.index(r'\label{tab:real_case_phi}')
        s = t.rindex(r'\begin{table}[htbp]', 0, s)
        e = t.index(r'\end{table}', s) + len(r'\end{table}')
        t = t[:s] + tex + t[e:]
        open(path, 'w').write(t)
        print('spliced')


if __name__ == '__main__':
    main()
