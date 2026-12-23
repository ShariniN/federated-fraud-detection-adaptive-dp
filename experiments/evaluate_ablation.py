"""Compare four saved federated arms on identical transactions and alert budgets.

LEGACY (revision stage, in-process engine). The final results come from experiments/run_all.py (Flower). To re-run this script against the archived revision results, set FYP_RESULTS_ROOT=results/revised."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from _common import RESULTS_ROOT, save_json
from src.conformal import ConformalCalibrator, predict_proba
from src.evaluation.metrics import best_f1_threshold
from src.federated.simulation import load_global_model
from src.utils import load_holdout, load_partitions, pooled


ARMS = ('baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system')


def score_period(prob, y, borderline, threshold, calibrator):
    # Ties use the original transaction order, consistently across all arms.
    budget = int(np.floor(0.02 * len(y)))
    alerts = np.argsort(-prob[:, 1], kind='stable')[:budget]
    hits = int(y[alerts].sum())
    borderline_fraud = borderline & (y == 1)
    borderline_at_budget = int(borderline_fraud[alerts].sum())
    decision = prob[:, 1] >= threshold
    review = calibrator.evaluate(prob, y)
    return {
        'rows': len(y), 'frauds': int(y.sum()),
        'average_precision': float(average_precision_score(y, prob[:, 1])) if y.any() else None,
        'alert_budget': budget, 'frauds_at_budget': hits, 'false_alerts_at_budget': budget - hits,
        'borderline_frauds': int(borderline_fraud.sum()),
        'borderline_frauds_at_budget': borderline_at_budget,
        'borderline_recall_at_budget': (borderline_at_budget / int(borderline_fraud.sum())
                                        if borderline_fraud.any() else None),
        'borderline_detected': int(decision[borderline_fraud].sum()),
        'borderline_recall': float(decision[borderline_fraud].mean()) if borderline_fraud.any() else None,
        'fraud_coverage': review['coverage_fraud'], 'review_rate': review['rate_human_review'],
        'threshold': threshold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    args = parser.parse_args()
    root = Path(RESULTS_ROOT) / 'federated'
    parts = load_partitions()
    xv, yv = pooled(parts, 'validation')
    xc, yc = pooled(parts, 'calibration')
    datasets = {'holdout': load_holdout(), **{f"bank_{p['client_id']}": p['test'] for p in parts}}
    ref = load_global_model(root / ARMS[0] / 'seed_0', xv.shape[1])
    ref_val = predict_proba(ref, xv)[:, 1]
    ref_tau, _ = best_f1_threshold(yv, ref_val)
    radius = float(np.quantile(abs(ref_val - ref_tau), 0.10))
    masks = {k: abs(predict_proba(ref, x)[:, 1] - ref_tau) <= radius for k, (x, _) in datasets.items()}
    records = []
    for arm in ARMS:
        for seed in args.seeds:
            model = load_global_model(root / arm / f'seed_{seed}', xv.shape[1])
            tau, _ = best_f1_threshold(yv, predict_proba(model, xv)[:, 1])
            cal = ConformalCalibrator(alpha=0.10, mondrian=True).fit(predict_proba(model, xc), yc)
            for name, (x, y) in datasets.items():
                row = score_period(predict_proba(model, x), y, masks[name], tau, cal)
                records.append(dict(arm=arm, seed=seed, period=name, **row))
    frame = pd.DataFrame(records)
    frame.to_csv(root / 'operating_points.csv', index=False)
    holdout = frame[frame.period == 'holdout'].set_index('seed')
    metrics = ['average_precision', 'frauds_at_budget', 'borderline_frauds_at_budget',
               'borderline_recall_at_budget', 'borderline_recall', 'fraud_coverage', 'review_rate']
    baseline = holdout.loc[holdout.arm == ARMS[0], metrics]
    differences = []
    for arm in ARMS[1:]:
        delta = holdout.loc[holdout.arm == arm, metrics] - baseline
        differences.append(delta.assign(arm=arm).reset_index())
    pd.concat(differences).to_csv(root / 'paired_differences.csv', index=False)
    save_json({'reference': 'baseline_dp_fedavg/seed_0', 'reference_threshold': ref_tau,
               'validation_distance_quantile': 0.10, 'radius': radius, 'alert_fraction': 0.02},
              root / 'operating_protocol.json')
    print(holdout.groupby('arm')[metrics].agg(['mean', 'std']).to_string())


if __name__ == '__main__':
    main()
