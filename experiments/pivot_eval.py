# -*- coding: utf-8 -*-
"""Score the pivot study (results/final/protocol_pivot/PROTOCOL.md).

    python experiments/pivot_eval.py screen     # validation only -> selection.json, SCREENING.md
    python experiments/pivot_eval.py confirm    # hold-out, seeds 3-12 -> confirmation.json, CONFIRMATION.md

`screen` never reads the hold-out. `confirm` refuses to run before selection.json exists.
"""
import json
import math
import os
import sys
from itertools import product

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.conformal import predict_proba                       # noqa: E402
from src.evaluation.metrics import best_f1_threshold          # noqa: E402
from src.federated.simulation import load_global_model        # noqa: E402
from src.utils import load_holdout, load_partitions, pooled   # noqa: E402

PIV = os.path.join('results', 'final', 'protocol_pivot')
OLD = os.path.join('results', 'final', 'protocol_delta1e-7', 'federated')
P = json.load(open(os.path.join(PIV, 'protocol.json')))
DATA = P['data_dir']


def name(C, lam, eps):
    return f"{'A' if lam == 0 else 'B'}_C{C:g}_lam{lam:g}_eps{eps:g}"


def run_dir(cfg, seed, stage):
    C, lam, eps = cfg
    if stage == 'screening' and eps == 3.0 and C == 1.0 and lam in (0.0, 0.5):      # reused, identical settings
        return os.path.join(OLD, 'baseline_dp_fedavg' if lam == 0 else 'component1_only', f'seed_{seed}')
    return os.path.join(PIV, stage, name(*cfg), f'seed_{seed}')


def scores(rd, X):
    return predict_proba(load_global_model(rd, X.shape[1]), X)[:, 1]


def at_budget(p, y, border):
    k = int(math.floor(P['alert_fraction'] * len(y)))
    alerts = np.zeros(len(y), bool)
    alerts[np.argsort(-p, kind='stable')[:k]] = True
    return int((alerts & (y == 1)).sum()), int((alerts & border & (y == 1)).sum()), k


def sign_flip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    if obs == 0:
        return 1.0
    return float(np.mean([abs(np.mean(d * np.array(s))) >= obs - 1e-12 for s in product((1, -1), repeat=len(d))]))


def reference(Xv, yv):
    r = P['reference']
    rd = os.path.join(PIV, 'reference', name(r['C'], r['lambda'], r['epsilon']), f"seed_{r['seed']}")
    pv = scores(rd, Xv)
    tau, _ = best_f1_threshold(yv, pv)
    radius = float(np.quantile(np.abs(pv - tau), P['borderline_quantile']))
    return rd, float(tau), radius


def table(rows, head):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
                     + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows])


def screen():
    Xv, yv = pooled(load_partitions(DATA, mmap=True), 'validation')
    Xv = np.asarray(Xv)
    rd_ref, tau, radius = reference(Xv, yv)
    bv = np.abs(scores(rd_ref, Xv) - tau) <= radius
    grid = [tuple(c) for c in P['screen_grid_new']] + [tuple(c[:3]) for c in P['screen_grid_reused']]
    res = {}
    for cfg in grid:
        for s in P['screen_seeds']:
            rd = run_dir(cfg, s, 'screening')
            if not os.path.exists(os.path.join(rd, 'summary.json')):
                raise SystemExit(f'missing run {rd}')
            p = scores(rd, Xv)
            fr, bfr, k = at_budget(p, yv, bv)
            led = json.load(open(os.path.join(rd, 'privacy.json')))
            res.setdefault(cfg, []).append({'seed': s, 'ap': float(average_precision_score(yv, p)), 'frauds': fr,
                                            'border': bfr, 'eps': led['training_transactions']['epsilon_max_over_banks']})
    mean = {c: {m: float(np.mean([r[m] for r in v])) for m in ('ap', 'frauds', 'border', 'eps')} for c, v in res.items()}
    sel = {'reference': {'run': rd_ref, 'tau': tau, 'radius': radius, 'validation_rows': int(len(yv)),
                         'borderline_rows': int(bv.sum()), 'borderline_frauds': int((bv & (yv == 1)).sum())},
           'per_epsilon': {}}
    for eps in sorted({c[2] for c in grid}, reverse=True):
        base = [c for c in grid if c[2] == eps and c[1] == 0]
        best_ap = max(mean[c]['ap'] for c in base)
        a_star = max((c for c in base if mean[c]['ap'] >= best_ap - P['baseline_tie']), key=lambda c: c[0])
        meth = [c for c in grid if c[2] == eps and c[1] > 0]
        ok = [c for c in meth if mean[c]['ap'] >= mean[a_star]['ap'] - P['ap_guard']]
        m_star = max(ok, key=lambda c: mean[c]['border']) if ok else max(meth, key=lambda c: mean[c]['ap'])
        da = {r['seed']: r['border'] for r in res[a_star]}
        gain = float(np.mean([r['border'] - da[r['seed']] for r in res[m_star]]))
        sel['per_epsilon'][f'{eps:g}'] = {'baseline': list(a_star), 'method': list(m_star), 'gain': gain,
                                          'guard_passed': bool(ok)}
    choice = max(sel['per_epsilon'].items(), key=lambda kv: (kv[1]['gain'], kv[0] == '3'))
    sel.update(epsilon=float(choice[0]), baseline=choice[1]['baseline'], method=choice[1]['method'])
    sel['screen'] = {name(*c): {'config': list(c), 'mean': mean[c], 'runs': res[c]} for c in grid}
    with open(os.path.join(PIV, 'selection.json'), 'w') as f:
        json.dump(sel, f, indent=1)
    rows = []
    for c in sorted(grid, key=lambda c: (-c[2], -c[0], c[1])):
        m = mean[c]
        per = ', '.join(str(r['border']) for r in sorted(res[c], key=lambda r: r['seed']))
        rows.append([f'{c[2]:g}', f'{c[0]:g}', f'{c[1]:g}', f"{m['ap']:.4f}", f"{m['frauds']:.1f}", f"{m['border']:.1f}", per,
                     f"{m['eps']:.3f}"])
    L = ['# Pivot study: screening (validation only)', '',
         f"Pooled validation: {len(yv):,} rows, {int(yv.sum()):,} frauds; alert budget {int(math.floor(0.02 * len(yv))):,}. "
         f"Borderline set from the reference model (seed 99): {int(bv.sum()):,} rows, {int((bv & (yv == 1)).sum())} frauds "
         f"(threshold {tau:.5f}, radius {radius:.5f}).", '',
         table(rows, ['ε', 'C', 'λ', 'validation AP', 'frauds at budget', 'borderline frauds at budget',
                      'borderline per seed (0, 1, 2)', 'training ε (max)']), '',
         '## Selection (rule in PROTOCOL.md)', '']
    for e, v in sel['per_epsilon'].items():
        L.append(f"- ε = {e}: baseline A* = C {v['baseline'][0]:g}; method M* = C {v['method'][0]:g}, λ {v['method'][1]:g} "
                 f"(AP guard {'passed' if v['guard_passed'] else 'failed: chosen on AP'}); paired gain in borderline frauds "
                 f"{v['gain']:+.2f}")
    L += ['', f"Confirmation at ε = {sel['epsilon']:g}: M* (C {sel['method'][0]:g}, λ {sel['method'][1]:g}) against A* "
              f"(C {sel['baseline'][0]:g}), seeds 3-12."]
    with open(os.path.join(PIV, 'SCREENING.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def verify_run(rd, cfg, seed, chk):
    S = json.load(open(os.path.join(rd, 'summary.json')))
    L = json.load(open(os.path.join(rd, 'privacy.json')))
    H = json.load(open(os.path.join(rd, 'history.json')))
    pr = H['config'].get('protocol') or {}
    tag = f'{name(*cfg)}/seed_{seed}'
    chk.append((f'{tag}: code and fold hash', pr.get('code_sha256') == P['code_sha256'] and pr.get('folds_sha256') == P['folds_sha256']))
    chk.append((f'{tag}: delta, C, lambda, epsilon, 20 rounds, monitoring off',
                H['config']['dp']['delta'] == P['delta'] and H['config']['dp']['max_grad_norm'] == cfg[0]
                and float(H['config']['dp'].get('lambda_adapt', 0.0)) == cfg[1] and H['config']['dp']['target_epsilon'] == cfg[2]
                and len(H['history']) == 21 and S.get('federated_eval') is False))
    chk.append((f'{tag}: every bank epsilon <= target', all(c['epsilon'] <= cfg[2] + 1e-9 for c in L['per_client'])))
    return H['history'][0]['initial_sha256']


def confirm():
    sel = json.load(open(os.path.join(PIV, 'selection.json')))
    A, M = tuple(sel['baseline']), tuple(sel['method'])
    parts = load_partitions(DATA, mmap=True)
    Xv, yv = pooled(parts, 'validation')
    Xv = np.asarray(Xv)
    Xh, yh = load_holdout(DATA)
    Xh = np.asarray(Xh)
    rd_ref, tau, radius = reference(Xv, yv)
    bv = np.abs(scores(rd_ref, Xv) - tau) <= radius
    bh = np.abs(scores(rd_ref, Xh) - tau) <= radius
    chk, out = [], {}
    for cfg in (A, M):
        for s in P['confirm_seeds']:
            rd = run_dir(cfg, s, 'confirmation')
            init = verify_run(rd, cfg, s, chk)
            pv, ph = scores(rd, Xv), scores(rd, Xh)
            t, _ = best_f1_threshold(yv, pv)
            pred = ph >= t
            tp, fp, fn = int((pred & (yh == 1)).sum()), int((pred & (yh == 0)).sum()), int((~pred & (yh == 1)).sum())
            fr, bfr, k = at_budget(ph, yh, bh)
            _, bfr_v, _ = at_budget(pv, yv, bv)
            out.setdefault(name(*cfg), {})[s] = {'ap': float(average_precision_score(yh, ph)), 'frauds': fr, 'border': bfr,
                                                 'f1': 2 * tp / max(1, 2 * tp + fp + fn), 'border_val': bfr_v,
                                                 'init': init, 'budget': k}
    a, m = out[name(*A)], out[name(*M)]
    for s in P['confirm_seeds']:
        chk.append((f'seed {s}: identical initial weights in both arms', a[s]['init'] == m[s]['init']))
    chk.append(('initial weights differ between seeds', len({a[s]['init'] for s in a}) == len(a)))
    chk.append(('alert budget is 1,181', all(v['budget'] == 1181 for arm in out.values() for v in arm.values())))
    res = {}
    for met in ('border', 'ap', 'frauds', 'f1', 'border_val'):
        d = np.array([m[s][met] - a[s][met] for s in P['confirm_seeds']], float)
        res[met] = {'A_mean': float(np.mean([a[s][met] for s in a])), 'M_mean': float(np.mean([m[s][met] for s in m])),
                    'differences': d.tolist(), 'mean_difference': float(d.mean()), 'wins': int((d > 0).sum()),
                    'losses': int((d < 0).sum()), 'sign_flip_p': sign_flip_p(d)}
    ok = all(c[1] for c in chk)
    summary = {'epsilon': sel['epsilon'], 'baseline': list(A), 'method': list(M), 'checks_passed': sum(c[1] for c in chk),
               'checks': len(chk), 'failed': [c[0] for c in chk if not c[1]], 'borderline_holdout_rows': int(bh.sum()),
               'borderline_holdout_frauds': int((bh & (yh == 1)).sum()), 'results': res,
               'per_seed': {k: {str(s): {kk: vv for kk, vv in v.items() if kk != 'init'} for s, v in arm.items()} for k, arm in out.items()}}
    with open(os.path.join(PIV, 'confirmation.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    lab = {'border': 'borderline frauds at 1,181 alerts (PRIMARY)', 'ap': 'hold-out AP', 'frauds': 'all frauds at 1,181 alerts',
           'f1': 'F1 at validation-tuned threshold', 'border_val': 'borderline frauds at budget, validation'}
    rows = [[lab[k], f"{v['A_mean']:.4f}" if k in ('ap', 'f1') else f"{v['A_mean']:.1f}",
             f"{v['M_mean']:.4f}" if k in ('ap', 'f1') else f"{v['M_mean']:.1f}",
             f"{v['mean_difference']:+.4f}" if k in ('ap', 'f1') else f"{v['mean_difference']:+.1f}",
             f"{v['wins']}/{v['losses']}", f"{v['sign_flip_p']:.4f}"] for k, v in res.items()]
    seeds = [[s, a[s]['border'], m[s]['border'], m[s]['border'] - a[s]['border'], f"{a[s]['ap']:.4f}", f"{m[s]['ap']:.4f}",
              a[s]['frauds'], m[s]['frauds']] for s in P['confirm_seeds']]
    L = ['# Pivot study: confirmation (hold-out)', '',
         f"{summary['checks_passed']}/{summary['checks']} verification checks passed. ε = {sel['epsilon']:g}; "
         f"A* = C {A[0]:g} (λ 0); M* = C {M[0]:g}, λ {M[1]:g}. Seeds 3-12. Hold-out borderline set: {int(bh.sum()):,} rows, "
         f"{int((bh & (yh == 1)).sum())} frauds.", '',
         table(rows, ['outcome', 'A*', 'M*', 'M* − A*', 'wins/losses', 'sign-flip p']), '',
         '## Per seed', '',
         table(seeds, ['seed', 'A* borderline', 'M* borderline', 'difference', 'A* AP', 'M* AP', 'A* frauds', 'M* frauds'])]
    with open(os.path.join(PIV, 'CONFIRMATION.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    if not ok:
        print('FAILED CHECKS:', summary['failed'])


if __name__ == '__main__':
    {'screen': screen, 'confirm': confirm}[sys.argv[1]]()
