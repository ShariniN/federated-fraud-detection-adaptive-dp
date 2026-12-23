# -*- coding: utf-8 -*-
"""Conformal prediction review tier on every trained federated arm and seed.

For each global model this script
  1. calibrates split-conformal thresholds on the pooled client CALIBRATION folds
     (never used in training or threshold selection), marginal and class-conditional
     (Mondrian), at alpha in {0.05, 0.10, 0.20};
  2. evaluates coverage (marginal / legitimate / fraud), set sizes and the three-way
     decision (auto-approve / auto-block / human review) on
       - the pooled client test folds (exchangeable with calibration: the validity check), and
       - the later chronological hold-out (deployment view; the coverage gap is the drift penalty);
  3. repeats the calibration per bank (own calibration fold -> own test fold);
  4. attaches the illustrative cost model to the review-tier rates.

    python experiments/run_conformal.py
    python experiments/run_conformal.py --models baseline_dp_fedavg full_system_benign --alphas 0.1
"""
import argparse
import glob
import os

import numpy as np

from _common import Logger, save_json, write_markdown_table, RESULTS_ROOT
from src.utils import load_partitions, load_holdout, pooled
from src.federated.simulation import load_global_model
from src.conformal import ConformalCalibrator, predict_proba, cost_model, lac_scores
from src.evaluation.uncertainty_metrics import uncertainty_allocation
from src.evaluation.plots import plot_review_tier

OUT = os.path.join(RESULTS_ROOT, 'conformal')
ARMS = ['baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system', 'component2_benign',
        'full_system_benign', 'fedavg_nonprivate', 'fedprox_dp']


def model_dirs(name):
    return sorted(d for d in glob.glob(os.path.join(RESULTS_ROOT, 'federated', name, 'seed_*'))
                  if os.path.exists(os.path.join(d, 'global_model.npz')))


def evaluate_model_seed(model, data, alphas, score):
    p_cal, p_ho, p_te = (predict_proba(model, data['X_cal']), predict_proba(model, data['X_ho']),
                         predict_proba(model, data['X_te']))
    out = {'settings': []}
    for alpha in alphas:
        for mondrian in (False, True):
            cal = ConformalCalibrator(alpha=alpha, score=score, mondrian=mondrian).fit(p_cal, data['y_cal'])
            ev_ho, ev_te = cal.evaluate(p_ho, data['y_ho']), cal.evaluate(p_te, data['y_te'])
            out['settings'].append({'alpha': alpha, 'mondrian': mondrian, 'holdout': ev_ho, 'client_tests': ev_te,
                                    'coverage_gap_fraud_drift': (ev_te['coverage_fraud'] or 0) - (ev_ho['coverage_fraud'] or 0),
                                    'cost_holdout': cost_model(ev_ho, len(data['y_ho']))})
    per_bank = []
    for p in data['parts']:
        cal = ConformalCalibrator(alpha=0.10, score=score, mondrian=True).fit(predict_proba(model, p['calibration'][0]),
                                                                            p['calibration'][1])
        ev = cal.evaluate(predict_proba(model, p['test'][0]), p['test'][1])
        per_bank.append({'client': int(p['client_id']), 'n_cal_fraud': int(p['calibration'][1].sum()),
                         **{k: ev[k] for k in ('coverage_fraud', 'coverage_benign', 'rate_auto_approve',
                                               'rate_auto_block', 'rate_human_review', 'thresholds')}})
    out['per_bank_mondrian_alpha0.1'] = per_bank
    out['mean_lac_uncertainty_holdout'] = {'fraud': float(lac_scores(p_ho, data['y_ho'])[data['y_ho'] == 1].mean()),
                                           'benign': float(lac_scores(p_ho, data['y_ho'])[data['y_ho'] == 0].mean())}
    return out


def mean_sd(v):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) if len(v) else (None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', default=ARMS)
    ap.add_argument('--alphas', type=float, nargs='+', default=[0.05, 0.10, 0.20])
    ap.add_argument('--score', default='lac', choices=['lac', 'raps'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log = Logger(os.path.join(OUT, 'conformal.log'))
    parts = load_partitions()
    X_ho, y_ho = load_holdout()
    data = {'parts': parts, 'X_ho': X_ho, 'y_ho': y_ho}
    data['X_cal'], data['y_cal'] = pooled(parts, 'calibration')
    data['X_te'], data['y_te'] = pooled(parts, 'test')
    log(f"calibration {len(data['y_cal']):,} rows ({int(data['y_cal'].sum())} fraud); client tests "
        f"{len(data['y_te']):,}; hold-out {len(y_ho):,}")

    results, tier_rows, rows = {}, [], []
    for name in args.models:
        dirs = model_dirs(name)
        if not dirs:
            log(f'{name}: no trained global models yet - skipped')
            continue
        per_seed = {}
        for d in dirs:
            model = load_global_model(d, X_ho.shape[1])
            per_seed[os.path.basename(d)] = evaluate_model_seed(model, data, args.alphas, args.score)
        if name in ('component1_only', 'full_system', 'full_system_benign'):
            model = load_global_model(dirs[0], X_ho.shape[1])
            per_seed[os.path.basename(dirs[0])]['uncertainty_allocation'] = uncertainty_allocation(model, X_ho, y_ho, 0.5)
        agg = []
        for i, s0 in enumerate(next(iter(per_seed.values()))['settings']):
            seeds = [ps['settings'][i] for ps in per_seed.values()]
            entry = {'alpha': s0['alpha'], 'mondrian': s0['mondrian'], 'seeds': len(seeds)}
            for view in ('holdout', 'client_tests'):
                for k in ('coverage_marginal', 'coverage_fraud', 'coverage_benign', 'mean_set_size', 'rate_auto_approve',
                          'rate_auto_block', 'rate_human_review', 'fraud_auto_approved_rate', 'benign_auto_blocked_rate',
                          'fraud_caught_or_reviewed_rate'):
                    entry[f'{view}.{k}'] = mean_sd([s[view][k] for s in seeds])
            entry['cost_total'] = mean_sd([s['cost_holdout']['cost_total'] for s in seeds])
            agg.append(entry)
            rows.append([name, s0['alpha'], 'Mondrian' if s0['mondrian'] else 'marginal', len(seeds),
                         entry['client_tests.coverage_fraud'][0], entry['holdout.coverage_fraud'][0],
                         entry['holdout.coverage_benign'][0], entry['holdout.rate_auto_approve'][0],
                         entry['holdout.rate_auto_block'][0], entry['holdout.rate_human_review'][0],
                         entry['holdout.fraud_auto_approved_rate'][0], entry['cost_total'][0]])
            if s0['mondrian'] and abs(s0['alpha'] - 0.10) < 1e-9:
                tier_rows.append({'name': name, **{k: entry[f'holdout.{k}'][0] for k in
                                                   ('rate_auto_approve', 'rate_auto_block', 'rate_human_review')}})
                log(f"{name} ({len(seeds)} seeds) Mondrian alpha=0.10: fraud coverage exch.="
                    f"{entry['client_tests.coverage_fraud'][0]:.3f} hold-out={entry['holdout.coverage_fraud'][0]:.3f} "
                    f"review rate={entry['holdout.rate_human_review'][0]:.3f}")
        results[name] = {'per_seed': per_seed, 'aggregate': agg}
        save_json(results, os.path.join(OUT, 'conformal_results.json'))

    table = write_markdown_table(rows, ['model', 'alpha', 'calibration', 'seeds', 'fraud coverage (exchangeable tests)',
                                        'fraud coverage (hold-out)', 'legit coverage (hold-out)', 'auto-approve',
                                        'auto-block', 'human review', 'missed fraud rate', 'cost (illustrative)'],
                                 os.path.join(OUT, 'table_conformal.md'))
    log('\n' + table)
    if tier_rows:
        plot_review_tier(tier_rows, os.path.join(OUT, 'review_tier.png'),
                         title='Review tier on the hold-out (Mondrian, alpha = 0.10, mean over seeds)')
    log('done')


if __name__ == '__main__':
    main()
