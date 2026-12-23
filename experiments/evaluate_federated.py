# -*- coding: utf-8 -*-
"""Final evaluation of the federated arms on the chronological hold-out (scored once, at the end).

For every arm and seed the global model is scored on the 59,054 hold-out transactions with
  * common metrics: average precision (primary), ROC-AUC, F1 / precision / recall at the
    F1-optimal threshold chosen on pooled VALIDATION folds, recall at 1% false-positive rate;
  * banking domain metrics: frauds caught and false alerts when analysts review a fixed 2% of
    transactions (1,181 alerts), the share of fraud DOLLARS caught at that budget (amounts joined
    back from the raw data), and an illustrative cost (missed fraud dollars + review time);
  * borderline frauds: transactions the reference DP-FedAvg model (seed 0) scores within the
    10th-percentile validation distance of its threshold - the same rows for every arm;
  * per-bank average precision on each bank's own test fold.

Paired comparisons against DP-FedAvg (arm A) use the matched initialisation seeds:
exact two-sided sign-flip test, Wilcoxon signed-rank test, and a transaction-level paired
bootstrap 95% CI for the AP difference (averaged over seeds).

Confirmatory family (declared in experiments/run_queue.py before any hold-out evaluation):
  primary   D vs A on hold-out AP (the proposal's hypothesis)
  secondary B vs A on hold-out AP (RQ3)
Holm-adjusted over these two sign-flip p-values. Everything else is exploratory.

The hold-out metrics are computed for every run (summary.json), but no selection step reads them.

    python experiments/evaluate_federated.py
"""
import argparse
import json
import os
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from _common import RESULTS_ROOT, Logger, save_json, write_markdown_table, selected
from src.conformal import predict_proba
from src.evaluation.metrics import best_f1_threshold
from src.federated.simulation import load_global_model
from src.utils import load_holdout, load_partitions, pooled

FED = os.path.join(RESULTS_ROOT, 'federated')
OUT = os.path.join(RESULTS_ROOT, 'evaluation')
REFERENCE = 'baseline_dp_fedavg'
ARMS = ['baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system', 'component2_benign',
        'full_system_benign', 'fedavg_nonprivate', 'fedprox_dp']
CONFIRMATORY = {'full_system': 'primary (D vs A)', 'component1_only': 'secondary, RQ3 (B vs A)'}
ALERT_FRACTION = 0.02
REVIEW_COST = 3.0          # 4 analyst-minutes at USD 45/h, as in src/conformal/prediction_sets.cost_model


def holdout_amounts(n_holdout):
    prepca = os.path.join('data', 'final', '_prepca')
    info = json.load(open(os.path.join(prepca, 'prepca.json')))
    meta = np.load(os.path.join(prepca, 'transaction_meta.npz'))
    y_all = np.load(os.path.join(prepca, 'y.npy'))
    n_fed = int(info['n_fed'])
    assert len(y_all) - n_fed == n_holdout, 'hold-out rows must be the sorted tail of the raw data'
    return np.asarray(meta['TransactionAmt'][n_fed:], dtype=np.float64), y_all[n_fed:]


def sign_flip_p(d):
    d = np.asarray(d, dtype=float)
    obs = abs(d.mean())
    stats = [abs(np.mean(d * np.array(s))) for s in product((1, -1), repeat=len(d))]
    return float(np.mean([s >= obs - 1e-12 for s in stats]))


def score_rows(p, y, amt, tau, borderline):
    budget = int(np.floor(ALERT_FRACTION * len(y)))
    alerts = np.zeros(len(y), bool)
    alerts[np.argsort(-p, kind='stable')[:budget]] = True        # ties keep transaction order for every arm
    fpr, tpr, _ = roc_curve(y, p)
    pred = p >= tau
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    bfraud = borderline & (y == 1)
    fraud_dollars = float(amt[y == 1].sum())
    caught_dollars = float(amt[alerts & (y == 1)].sum())
    return {
        'average_precision': float(average_precision_score(y, p)), 'auc_roc': float(roc_auc_score(y, p)),
        'threshold': tau, 'precision': tp / max(1, tp + fp), 'recall': tp / max(1, tp + fn),
        'f1': 2 * tp / max(1, 2 * tp + fp + fn),
        'recall_at_1pct_fpr': float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0,
        'alert_budget': budget, 'frauds_at_budget': int((alerts & (y == 1)).sum()),
        'false_alerts_at_budget': int((alerts & (y == 0)).sum()),
        'fraud_recall_at_budget': float((alerts & (y == 1)).sum() / max(1, (y == 1).sum())),
        'fraud_dollars_caught_at_budget': caught_dollars, 'fraud_dollar_share_at_budget': caught_dollars / max(1e-9, fraud_dollars),
        'cost_at_budget': (fraud_dollars - caught_dollars) + budget * REVIEW_COST,
        'borderline_frauds': int(bfraud.sum()), 'borderline_frauds_at_budget': int((alerts & bfraud).sum()),
        'borderline_recall': float(pred[bfraud].mean()) if bfraud.any() else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--bootstrap', type=int, default=500)
    ap.add_argument('--ema', action='store_true', help='score the EMA (noise-removal) models instead of the last iterate')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tag = '_ema' if args.ema else ''
    log = Logger(os.path.join(OUT, f'evaluate{tag}.log'))
    parts = load_partitions()
    xv, yv = pooled(parts, 'validation')
    X_ho, y_ho = load_holdout()
    amt, y_check = holdout_amounts(len(y_ho))
    assert np.array_equal(y_check, y_ho)
    dim = X_ho.shape[1]
    beta = selected('ema_beta', 0.8)
    model_file = f'ema_{beta}.npz' if args.ema else 'global_model.npz'

    ref = load_global_model(os.path.join(FED, REFERENCE, 'seed_0'), dim)
    ref_val = predict_proba(ref, xv)[:, 1]
    ref_tau, _ = best_f1_threshold(yv, ref_val)
    radius = float(np.quantile(np.abs(ref_val - ref_tau), 0.10))
    border_ho = np.abs(predict_proba(ref, X_ho)[:, 1] - ref_tau) <= radius
    log(f'reference {REFERENCE}/seed_0: tau={ref_tau:.5f}, borderline radius {radius:.5f}, '
        f'{int(border_ho.sum())} borderline hold-out rows ({int((border_ho & (y_ho == 1)).sum())} frauds)')

    records, scores, per_bank = [], {}, []
    for arm in ARMS:
        for seed in args.seeds:
            rd = os.path.join(FED, arm, f'seed_{seed}')
            if not os.path.exists(os.path.join(rd, model_file)):
                continue
            data = np.load(os.path.join(rd, model_file))
            from src.training import numpy_to_state
            from src.models.mlp import FraudMLP
            model = numpy_to_state(FraudMLP(dim), [data[f'arr_{i}'] for i in range(len(data.files))])
            tau, _ = best_f1_threshold(yv, predict_proba(model, xv)[:, 1])
            p = predict_proba(model, X_ho)[:, 1]
            scores[(arm, seed)] = p
            records.append(dict(arm=arm, seed=seed, **score_rows(p, y_ho, amt, tau, border_ho)))
            for b in parts:
                Xt, yt = b['test']
                per_bank.append(dict(arm=arm, seed=seed, bank=int(b['client_id']),
                                     average_precision=float(average_precision_score(yt, predict_proba(model, Xt)[:, 1]))))
    frame = pd.DataFrame(records)
    frame.to_csv(os.path.join(OUT, f'holdout_operating_points{tag}.csv'), index=False)
    pd.DataFrame(per_bank).to_csv(os.path.join(OUT, f'per_bank_ap{tag}.csv'), index=False)
    metrics = ['average_precision', 'auc_roc', 'f1', 'precision', 'recall', 'recall_at_1pct_fpr', 'frauds_at_budget',
               'false_alerts_at_budget', 'fraud_dollar_share_at_budget', 'cost_at_budget', 'borderline_frauds_at_budget',
               'borderline_recall']
    summary = {'reference': f'{REFERENCE}/seed_0', 'reference_threshold': ref_tau, 'borderline_radius': radius,
               'borderline_rows': int(border_ho.sum()), 'borderline_frauds': int((border_ho & (y_ho == 1)).sum()),
               'alert_fraction': ALERT_FRACTION, 'review_cost_usd': REVIEW_COST, 'holdout_rows': int(len(y_ho)),
               'holdout_frauds': int(y_ho.sum()), 'holdout_fraud_dollars': float(amt[y_ho == 1].sum()),
               'model_file': model_file, 'arms': {}, 'paired_vs_reference': {}}
    for arm, g in frame.groupby('arm', sort=False):
        summary['arms'][arm] = {'seeds': sorted(g.seed.tolist()),
                                **{m: {'mean': float(g[m].mean()), 'sd': float(g[m].std(ddof=1)) if len(g) > 1 else 0.0}
                                   for m in metrics}}

    base = frame[frame.arm == REFERENCE].set_index('seed')
    rng = np.random.default_rng(2026)
    n = len(y_ho)
    boot_idx = [rng.integers(0, n, n) for _ in range(args.bootstrap)]
    for arm in ARMS:
        if arm == REFERENCE or arm not in summary['arms']:
            continue
        g = frame[frame.arm == arm].set_index('seed')
        common = sorted(set(g.index) & set(base.index))
        if len(common) < 2:
            continue
        res = {'seeds': common}
        for m in ('average_precision', 'frauds_at_budget', 'borderline_frauds_at_budget', 'borderline_recall',
                  'fraud_dollar_share_at_budget', 'recall_at_1pct_fpr'):
            d = (g.loc[common, m] - base.loc[common, m]).astype(float).values
            try:
                w = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                w = 1.0
            res[m] = {'differences': d.tolist(), 'mean_difference': float(d.mean()),
                      'sign_flip_p': sign_flip_p(d), 'wilcoxon_p': w, 'wins': int((d > 0).sum()), 'losses': int((d < 0).sum())}
        # transaction-level paired bootstrap of the seed-averaged AP difference
        diffs = []
        for idx in boot_idx:
            yy = y_ho[idx]
            diffs.append(np.mean([average_precision_score(yy, scores[(arm, s)][idx]) -
                                  average_precision_score(yy, scores[(REFERENCE, s)][idx]) for s in common]))
        res['average_precision']['bootstrap_ci95'] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        res['role'] = CONFIRMATORY.get(arm, 'exploratory')
        summary['paired_vs_reference'][arm] = res
        r = res['average_precision']
        log(f"{arm} vs {REFERENCE}: mean AP diff {r['mean_difference']:+.4f} (wins {r['wins']}/{len(common)}), "
            f"sign-flip p={r['sign_flip_p']:.3f}, Wilcoxon p={r['wilcoxon_p']:.3f}, "
            f"bootstrap 95% CI [{r['bootstrap_ci95'][0]:+.4f}, {r['bootstrap_ci95'][1]:+.4f}]")
    # Holm adjustment over the pre-declared confirmatory family (sign-flip p on hold-out AP)
    fam = sorted(((summary['paired_vs_reference'][a]['average_precision']['sign_flip_p'], a)
                  for a in CONFIRMATORY if a in summary['paired_vs_reference']))
    running = 0.0
    for i, (pv, a) in enumerate(fam):
        running = max(running, min(1.0, (len(fam) - i) * pv))
        summary['paired_vs_reference'][a]['average_precision']['holm_p'] = running
    summary['confirmatory'] = {a: {'role': CONFIRMATORY[a], 'holm_p': summary['paired_vs_reference'][a]['average_precision'].get('holm_p')}
                               for a in CONFIRMATORY if a in summary['paired_vs_reference']}
    log(f"confirmatory family (Holm over {len(fam)}): {summary['confirmatory']}")
    save_json(summary, os.path.join(OUT, f'evaluation_summary{tag}.json'))

    rows = []
    for arm, s in summary['arms'].items():
        f = lambda m, d=4: f"{s[m]['mean']:.{d}f} +/- {s[m]['sd']:.{d}f}"
        rows.append([arm, len(s['seeds']), f('average_precision'), f('f1', 3), f('recall_at_1pct_fpr', 3),
                     f"{s['frauds_at_budget']['mean']:.1f}", f"{100 * s['fraud_dollar_share_at_budget']['mean']:.1f}%",
                     f"{s['borderline_frauds_at_budget']['mean']:.1f}", f('borderline_recall', 3)])
    table = write_markdown_table(rows, ['arm', 'seeds', 'hold-out AP', 'F1', 'recall @1% FPR', 'frauds in 2% alerts',
                                        'fraud $ caught in 2% alerts', 'borderline frauds in 2% alerts', 'borderline recall'],
                                 os.path.join(OUT, f'table_holdout{tag}.md'))
    log('\n' + table)


if __name__ == '__main__':
    main()
