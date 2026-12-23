# -*- coding: utf-8 -*-
"""Apply the pre-declared selection rules (validation data only) and record them in results/final/selected.json.

    python experiments/select_config.py dataset    # representation  (after run_queue --plan dataset)
    python experiments/select_config.py clip       # clipping bound C (after run_queue --plan clip)
    python experiments/select_config.py lambda     # Component-1 strength lambda* (after --plan main and --plan lambda)
    python experiments/select_config.py system     # D vs D2 for the sweeps, and the EMA beta (after --plan d2)

Every rule ranks configurations by the mean FINAL-ROUND pooled-validation AP
(summary.json: final_validation_auc_pr). Hold-out numbers are never read here.
"""
import glob
import os
import sys

import numpy as np

from _common import RESULTS_ROOT, load_json, save_json

FED = os.path.join(RESULTS_ROOT, 'federated')
SELECTED = os.path.join(RESULTS_ROOT, 'selected.json')
TIE = 0.005


def val_aps(path_glob, seeds=None):
    out = []
    for p in sorted(glob.glob(os.path.join(path_glob, 'seed_*', 'summary.json'))):
        s = load_json(p)
        if seeds is None or int(s['seed']) in seeds:
            out.append(float(s['final_validation_auc_pr']))
    return out


def table(cands):
    rows = []
    for key, aps in cands.items():
        rows.append((key, len(aps), float(np.mean(aps)) if aps else float('nan'),
                     float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0))
    for k, n, m, sd in rows:
        print(f'  {str(k):28s} seeds={n}  mean val AP={m:.4f}  sd={sd:.4f}')
    return {str(k): {'seeds': n, 'mean_validation_auc_pr': m, 'sd': sd} for k, n, m, sd in rows}


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else ''
    sel = load_json(SELECTED) if os.path.exists(SELECTED) else {'evidence': {}}
    sel.setdefault('evidence', {})
    if step == 'dataset':
        dims = {'pca72': 72, 'pca128': 128, 'full': 480}
        cands = {r: val_aps(os.path.join(FED, 'dataset_selection', f'baseline_{r}')) for r in dims}
        if any(len(v) < 2 for v in cands.values()):
            raise SystemExit(f'incomplete: {cands}')
        ev = table(cands)
        best = max(ev[r]['mean_validation_auc_pr'] for r in dims)
        near = [r for r in dims if ev[r]['mean_validation_auc_pr'] >= best - TIE]
        choice = min(near, key=lambda r: dims[r])
        sel.update(representation=choice, data_dir=f'data/final/{choice}', input_dim=dims[choice])
        sel['evidence']['dataset'] = dict(candidates=ev, rule=f'max mean val AP; within {TIE} -> smallest dim', choice=choice)
    elif step == 'clip':
        rep = sel['representation']
        cands = {1.0: val_aps(os.path.join(FED, 'dataset_selection', f'baseline_{rep}'))}
        for c in (0.1, 0.3):
            cands[c] = val_aps(os.path.join(FED, 'clip_selection', f'baseline_C{c:g}'))
        if any(len(v) < 2 for v in cands.values()):
            raise SystemExit(f'incomplete: {cands}')
        ev = table(cands)
        best = max(v['mean_validation_auc_pr'] for v in ev.values())
        near = [c for c in cands if ev[str(c)]['mean_validation_auc_pr'] >= best - TIE]
        choice = max(near)
        sel['max_grad_norm'] = float(choice)
        sel['evidence']['clip'] = dict(candidates=ev, rule=f'max mean val AP; within {TIE} -> larger C', choice=choice)
    elif step == 'lambda':
        same = (0, 1, 2)            # every lambda compared on the same three seeds
        cands = {0.5: val_aps(os.path.join(FED, 'component1_only'), same)}
        for lam in (0.25, 0.75, 1.0):
            cands[lam] = val_aps(os.path.join(FED, f'lambda_{lam:g}'), same)
        cands_ref = {0.0: val_aps(os.path.join(FED, 'baseline_dp_fedavg'), same)}
        print('  reference lambda=0 (arm A):'); table(cands_ref)
        ev = table(cands)
        choice = max(cands, key=lambda k: ev[str(k)]['mean_validation_auc_pr'])
        sel['lambda_star'] = float(choice)
        sel['evidence']['lambda'] = dict(candidates=ev, reference_lambda0=table(cands_ref),
                                         rule='max mean val AP over lambda in {0.25, 0.5, 0.75, 1.0}', choice=choice)
    elif step == 'system':
        cands = {a: val_aps(os.path.join(FED, a)) for a in ('full_system', 'full_system_benign')}
        ev = table(cands)
        choice = max(cands, key=lambda k: ev[k]['mean_validation_auc_pr'])
        sel['best_system'] = choice
        # EMA beta: mean final validation AP of the EMA model over every main-plan arm and seed
        betas = {}
        for p in glob.glob(os.path.join(FED, '*', 'seed_*', 'summary.json')):
            s = load_json(p)
            for b, v in (s.get('ema_validation_auc_pr') or {}).items():
                betas.setdefault(b, []).append(v - s['final_validation_auc_pr'])
        ema_ev = {b: {'runs': len(v), 'mean_gain_vs_last_iterate': float(np.mean(v))} for b, v in betas.items()}
        for b, e in sorted(ema_ev.items()):
            print(f"  EMA beta={b}: mean validation AP gain over the last iterate {e['mean_gain_vs_last_iterate']:+.4f} ({e['runs']} runs)")
        if ema_ev:
            sel['ema_beta'] = float(max(ema_ev, key=lambda b: ema_ev[b]['mean_gain_vs_last_iterate']))
        sel['evidence']['system'] = dict(candidates=ev, rule='max mean val AP of D vs D2', choice=choice, ema=ema_ev)
    else:
        raise SystemExit(__doc__)
    save_json(sel, SELECTED)
    print({k: v for k, v in sel.items() if k != 'evidence'})


if __name__ == '__main__':
    main()
