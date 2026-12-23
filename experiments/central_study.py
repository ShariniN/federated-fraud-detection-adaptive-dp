# -*- coding: utf-8 -*-
"""Centralised studies requested at the midpoint review (development window only).

Data: the development window of the preprocessing study (experiments/feedback_study.py):
train-role rows of the earliest 81% of the timeline, validation-role rows for thresholds,
and the following 9% (still before the final hold-out) as the scored "dev window". The
chronological hold-out used by the federated benchmark is never read here.

Studies (one JSON per run in results/final/central/runs, resumable):
  models     >= 3 detection models: logistic regression, FraudMLP and TabularResNet, each with
             and without DP-SGD, plus two non-private references: HistGradientBoosting (trees -
             no per-sample gradients, so no DP-SGD) and an unsupervised Isolation Forest.
  imbalance  none / fixed class weight / random under-sampling / SMOTE / Borderline-SMOTE /
             ADASYN, FraudMLP with and without DP, plus adaptive clipping (Component 1) as the
             DP-compatible alternative. Per-epoch train-vs-dev curves expose overfitting to
             synthetic records.
  outliers   keep / drop the Isolation-Forest top 5% / drop rows with >= 20 features beyond
             |z| > 4 (training rows only; evaluation rows are never filtered).
  noise      noise ADDITION: Gaussian (the accounted DP-SGD mechanism), Laplace and Uniform at
             the same per-coordinate standard deviation; noise REMOVAL references: clipping
             without noise, and neither clipping nor noise.

Fixed settings (as the preprocessing study): noise multiplier 1.0, clipping bound 1.0,
batch 512, 15 epochs, Adam 1e-3, seeds 0-2. DP noise and Poisson sampling are seeded per
seed here (common random numbers across methods, research only).

    python experiments/central_study.py run --study noise imbalance models outliers
    python experiments/central_study.py report
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from opacus.accountants import RDPAccountant
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from _common import RESULTS_ROOT, Logger, save_json, load_json, write_markdown_table
from src.models.baselines import get_model
from src.training import train_epochs
from src.evaluation.metrics import predict_fraud_proba, best_f1_threshold
from src.evaluation import style
from src.evaluation.style import plt, SERIES, INK2, MUTED

OUT = os.path.join(RESULTS_ROOT, 'central')
RUNS = os.path.join(OUT, 'runs')
CACHE = os.path.join(OUT, 'cache')
FEEDBACK_CACHE = os.path.join('results', 'revised', 'feedback', 'cache')
VARIANT = {'pca72': 'base', 'pca128': 'pca_128', 'full': 'pca_none'}
PREPCA_BASE = 'prepca_temporal-median-flags-frequency-yj_std.npz'
SEEDS = (0, 1, 2)
DP = dict(sigma=1.0, max_grad_norm=1.0, batch_size=512, epochs=15, lr=1e-3, delta=1e-5)
FRAUD_WEIGHT = 10.0
log = Logger(os.path.join(OUT, 'central.log'))


# --------------------------------------------------------------------------- data

def representation():
    sel = os.path.join(RESULTS_ROOT, 'selected.json')
    return load_json(sel)['representation'] if os.path.exists(sel) else 'pca72'


_DATA = {}


def data(rep):
    if rep not in _DATA:
        d = np.load(os.path.join(FEEDBACK_CACHE, f'variant_{VARIANT[rep]}.npz'))
        _DATA.clear()
        _DATA[rep] = {k: np.ascontiguousarray(d[k]) for k in ('X_train', 'y_train', 'X_cal', 'y_cal', 'X_test', 'y_test')}
        rng = np.random.default_rng(123)
        _DATA[rep]['probe'] = rng.choice(len(_DATA[rep]['y_train']), 40_000, replace=False)
    return _DATA[rep]


def training_set(rep, how):
    """(X, y, n_original). Synthetic rows from imblearn are appended after the originals."""
    D = data(rep)
    X, y = D['X_train'], D['y_train']
    if how in ('none', 'class_weight'):
        return X, y, len(y)
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f'train_{rep}_{how}.npz')
    legacy = os.path.join(FEEDBACK_CACHE, f'train_base_{how}.npz')
    if rep == 'pca72' and os.path.exists(legacy) and how in ('smote', 'borderline', 'adasyn'):
        path = legacy                                      # identical settings (ratio 0.3, seed 42)
    if not os.path.exists(path):
        t0 = time.time()
        if how == 'borderline':
            from src.evaluation.train_utils import apply_borderline_smote
            Xr, yr = apply_borderline_smote(X, y)
        elif how in ('smote', 'adasyn'):
            from imblearn.over_sampling import ADASYN, SMOTE
            s = SMOTE(sampling_strategy=0.3, k_neighbors=5, random_state=42) if how == 'smote' \
                else ADASYN(sampling_strategy=0.3, n_neighbors=5, random_state=42)
            Xr, yr = s.fit_resample(X, y)
        elif how == 'undersample':
            from imblearn.under_sampling import RandomUnderSampler
            idx = RandomUnderSampler(sampling_strategy=0.1, random_state=42).fit_resample(
                np.arange(len(y)).reshape(-1, 1), y)[0].ravel()
            idx.sort()
            Xr, yr = X[idx], y[idx]
        elif how in ('drop_iforest5', 'drop_z4_20'):
            keep = outlier_keep_mask(rep, how)
            Xr, yr = X[keep], y[keep]
        else:
            raise ValueError(how)
        tmp = path[:-4] + '.partial.npz'                # atomic: an interrupted write never looks finished
        np.savez(tmp, X=np.asarray(Xr, dtype=np.float32), y=np.asarray(yr, dtype=np.int64))
        os.replace(tmp, path)
        log(f'  built training set {rep}/{how}: {len(yr):,} rows ({int(np.sum(yr)):,} fraud) in {time.time() - t0:.0f}s')
    d = np.load(path)
    n_orig = len(y) if how in ('smote', 'borderline', 'adasyn') else len(d['y'])
    return d['X'], d['y'], n_orig


def outlier_keep_mask(rep, how):
    D = data(rep)
    X = D['X_train']
    if how == 'drop_iforest5':
        from sklearn.ensemble import IsolationForest
        rng = np.random.default_rng(42)
        iso = IsolationForest(n_estimators=200, max_samples=4096, random_state=42, n_jobs=2)
        iso.fit(X[rng.choice(len(X), min(100_000, len(X)), replace=False)])
        s = -iso.score_samples(X)
        return s < np.quantile(s, 0.95)
    # rows with >= 20 of the 480 scaled features beyond |z| > 4 (the EDA's multi-feature outliers)
    if rep == 'full':
        Z = X
    else:
        Z = np.load(os.path.join(FEEDBACK_CACHE, PREPCA_BASE), mmap_mode='r')['X_fed']
        assert len(Z) == len(X), 'prepca rows must align with the variant training rows'
    counts = np.zeros(len(X), dtype=np.int32)
    for lo in range(0, len(X), 50_000):
        counts[lo:lo + 50_000] = (np.abs(np.asarray(Z[lo:lo + 50_000])) > 4).sum(axis=1)
    return counts < 20


# --------------------------------------------------------------------------- jobs

def jobs(studies):
    J = []
    add = lambda **k: J.append(k)
    for s in SEEDS:
        if 'noise' in studies:
            for kind in ('gaussian', 'laplace', 'uniform', 'none'):
                add(study='noise', method=kind, model='fraud_mlp', private=True, noise_kind=kind, data='none', seed=s)
            add(study='noise', method='no_dp', model='fraud_mlp', private=False, data='none', seed=s)
        if 'imbalance' in studies:
            for priv in (True, False):
                for how in ('none', 'class_weight', 'undersample', 'smote', 'borderline', 'adasyn'):
                    add(study='imbalance', method=how, model='fraud_mlp', private=priv, data=how, seed=s)
            for lam in (0.5, 1.0):
                add(study='imbalance', method=f'adaptive_clip_{lam:g}', model='fraud_mlp', private=True, data='none',
                    lambda_adapt=lam, seed=s)
        if 'models' in studies:
            for m in ('lr', 'fraud_mlp', 'resnet'):
                for priv in (True, False):
                    if m == 'resnet' and priv:
                        continue        # ~70 min per DP run here; DP ResNet results come from the preprocessing study
                    add(study='models', method=m, model=m, private=priv, data='none', seed=s)
            add(study='models', method='hist_gradient_boosting', model='hgb', private=False, data='none', seed=s)
            add(study='models', method='isolation_forest', model='iforest', private=False, data='none', seed=s)
        if 'outliers' in studies:
            for priv in (True, False):
                for how in ('none', 'drop_iforest5', 'drop_z4_20'):
                    add(study='outliers', method=how, model='fraud_mlp', private=priv, data=how, seed=s)
    return J


def job_id(j, rep):
    extra = '' if j.get('lambda_adapt') is None else f"_lam{j['lambda_adapt']:g}"
    return (f"{rep}__{j['model']}__{j['data']}__{'dp' if j['private'] else 'nodp'}__"
            f"{j.get('noise_kind', 'gaussian') if j['private'] else 'nonoise'}{extra}__s{j['seed']}")


# --------------------------------------------------------------------------- evaluation

def metrics_from_scores(y, p, y_val=None, p_val=None):
    out = {'auc_pr': float(average_precision_score(y, p)), 'auc_roc': float(roc_auc_score(y, p))}
    fpr, tpr, _ = roc_curve(y, p)
    out['recall_at_1pct_fpr'] = float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0
    budget = int(np.floor(0.02 * len(y)))
    top = np.argsort(-p, kind='stable')[:budget]
    out['frauds_in_top2pct'] = int(y[top].sum()); out['alerts_top2pct'] = budget
    out['recall_top2pct'] = float(y[top].sum() / max(1, y.sum()))
    if y_val is not None:
        tau, _ = best_f1_threshold(y_val, p_val)
        pred = p >= tau
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        out.update(tau=tau, recall=tp / max(1, tp + fn), precision=tp / max(1, tp + fp),
                   f1=2 * tp / max(1, 2 * tp + fp + fn), tp=tp, fp=fp, fn=fn)
    return out


def run_job(j, rep):
    path = os.path.join(RUNS, job_id(j, rep) + '.json')
    if os.path.exists(path):
        return load_json(path)
    D = data(rep)
    t0 = time.time()
    X, y, n_orig = training_set(rep, j['data'])
    rec = dict(j, representation=rep, n_train=int(len(y)), frauds_train=int(y.sum()), n_original=int(n_orig))
    probe = D['probe']
    curves = []
    if j['model'] in ('hgb', 'iforest'):
        if j['model'] == 'hgb':
            from sklearn.ensemble import HistGradientBoostingClassifier
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=63,
                                                 l2_regularization=1.0, random_state=j['seed'])
            clf.fit(X, y)
            score = lambda A: clf.predict_proba(A)[:, 1]
        else:
            from sklearn.ensemble import IsolationForest
            clf = IsolationForest(n_estimators=200, max_samples=4096, random_state=j['seed'], n_jobs=2)
            rng = np.random.default_rng(j['seed'])
            clf.fit(X[rng.choice(len(X), min(100_000, len(X)), replace=False)])
            score = lambda A: -clf.score_samples(A)
        p_dev, p_val, p_tr = score(D['X_test']), score(D['X_cal']), score(D['X_train'][probe])
        rec.update(params=None, epsilon=None)
    else:
        torch.manual_seed(j['seed'])
        model = get_model(j['model'], X.shape[1])
        acc = RDPAccountant() if j['private'] else None

        def cb(epoch, m):
            curves.append({'epoch': epoch,
                           'train_ap': float(average_precision_score(D['y_train'][probe], predict_fraud_proba(m, D['X_train'][probe]))),
                           'dev_ap': float(average_precision_score(D['y_test'], predict_fraud_proba(m, D['X_test'])))})

        g = torch.Generator().manual_seed(j['seed'])
        stats = train_epochs(model, X, y, epochs=DP['epochs'], batch_size=DP['batch_size'], lr=DP['lr'],
                             sigma=DP['sigma'] if j['private'] else None, max_grad_norm=DP['max_grad_norm'],
                             lambda_adapt=j.get('lambda_adapt') or 0.0, accountant=acc,
                             dp_fraud_weight=FRAUD_WEIGHT if j['data'] == 'class_weight' else 1.0,
                             generator=g, noise_kind=j.get('noise_kind', 'gaussian'),
                             noise_seed=j['seed'] if j['private'] else None, epoch_callback=cb)
        p_dev, p_val, p_tr = (predict_fraud_proba(model, D['X_test']), predict_fraud_proba(model, D['X_cal']),
                              predict_fraud_proba(model, D['X_train'][probe]))
        eps = float(acc.get_epsilon(DP['delta'])) if (acc is not None and j.get('noise_kind', 'gaussian') == 'gaussian') else None
        rec.update(params=int(sum(p.numel() for p in model.parameters() if p.requires_grad)), epsilon=eps,
                   train_stats={k: v for k, v in stats.items() if isinstance(v, (int, float, bool)) or v is None})
        if n_orig < len(y):                                    # synthetic rows appended by the over-sampler
            tau, _ = best_f1_threshold(D['y_cal'], p_val)
            p_syn = predict_fraud_proba(model, X[n_orig:])
            p_real_fraud = predict_fraud_proba(model, D['X_train'][D['y_train'] == 1])
            rec['synthetic_rows'] = int(len(y) - n_orig)
            rec['recall_synthetic_fraud'] = float((p_syn >= tau).mean())
            rec['recall_real_training_fraud'] = float((p_real_fraud >= tau).mean())
    m = metrics_from_scores(D['y_test'], p_dev, D['y_cal'], p_val)
    m['train_ap_real_rows'] = float(average_precision_score(D['y_train'][probe], p_tr))
    m['generalisation_gap_ap'] = m['train_ap_real_rows'] - m['auc_pr']
    rec.update(dev=m, validation_auc_pr=float(average_precision_score(D['y_cal'], p_val)), curves=curves,
               seconds=round(time.time() - t0, 1))
    os.makedirs(RUNS, exist_ok=True)
    save_json(rec, path)
    log(f"{job_id(j, rep)}: dev AP {m['auc_pr']:.4f} recall {m['recall']:.3f} precision {m['precision']:.3f} "
        f"gap {m['generalisation_gap_ap']:+.3f} eps {rec['epsilon']} ({rec['seconds']:.0f}s)")
    return rec


# --------------------------------------------------------------------------- report

LABELS = {
    'noise': {'gaussian': 'Gaussian (accounted DP-SGD)', 'laplace': 'Laplace, same std (not accounted)',
              'uniform': 'Uniform, same std (not accounted)', 'none': 'clipping only, no noise',
              'no_dp': 'no clipping, no noise'},
    'imbalance': {'none': 'no rebalancing', 'class_weight': f'fixed class weight x{FRAUD_WEIGHT:g}',
                  'undersample': 'random under-sampling 1:10', 'smote': 'SMOTE (0.3)',
                  'borderline': 'Borderline-SMOTE (0.3)', 'adasyn': 'ADASYN (0.3)',
                  'adaptive_clip_0.5': 'adaptive clipping, lambda 0.5', 'adaptive_clip_1': 'adaptive clipping, lambda 1.0'},
    'outliers': {'none': 'keep every training row', 'drop_iforest5': 'drop Isolation-Forest top 5%',
                 'drop_z4_20': 'drop rows with 20+ features |z|>4'},
    'models': {'lr': 'logistic regression', 'fraud_mlp': 'FraudMLP', 'resnet': 'TabularResNet',
               'hist_gradient_boosting': 'HistGradientBoosting (trees)', 'isolation_forest': 'Isolation Forest (unsupervised)'},
}


def aggregate(rows):
    keys = ('auc_pr', 'auc_roc', 'recall', 'precision', 'f1', 'recall_at_1pct_fpr', 'frauds_in_top2pct',
            'recall_top2pct', 'train_ap_real_rows', 'generalisation_gap_ap')
    out = {}
    for k in keys:
        v = np.array([r['dev'][k] for r in rows], dtype=float)
        out[k] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    eps = [r['epsilon'] for r in rows if r.get('epsilon') is not None]
    out['epsilon'] = float(np.mean(eps)) if eps else None
    out['n_train'] = rows[0]['n_train']; out['params'] = rows[0].get('params'); out['seeds'] = len(rows)
    out['seconds'] = float(np.mean([r['seconds'] for r in rows]))
    syn = [r['recall_synthetic_fraud'] for r in rows if 'recall_synthetic_fraud' in r]
    if syn:
        out['recall_synthetic_fraud'] = float(np.mean(syn))
        out['recall_real_training_fraud'] = float(np.mean([r['recall_real_training_fraud'] for r in rows]))
    return out


def report():
    rep = representation()
    if not glob.glob(os.path.join(RUNS, f'{rep}__*.json')):
        raise SystemExit('no runs yet')
    summary = {'representation': rep, 'settings': DP, 'fraud_weight': FRAUD_WEIGHT, 'studies': {}}
    md = [f'# Centralised studies (development window, representation {rep})', '',
          'Mean +/- sample standard deviation over seeds 0-2. Dev window = the 9% of the timeline before the hold-out.',
          'A configuration shared by several studies (e.g. FraudMLP, DP, no rebalancing, Gaussian noise) is trained once.', '']
    for study in ('models', 'imbalance', 'outliers', 'noise'):
        # Collect by job id: shared configurations carry the label of whichever study ran them first.
        rows, groups = [], {}
        for j in jobs([study]):
            p = os.path.join(RUNS, job_id(j, rep) + '.json')
            if os.path.exists(p):
                r = dict(load_json(p), study=study, method=j['method'])
                rows.append(r)
                groups.setdefault((j['method'], j['private']), []).append(r)
        if not groups:
            continue
        agg = {f"{m}|{'dp' if p else 'nodp'}": dict(method=m, private=p, label=LABELS[study].get(m, m), **aggregate(g))
               for (m, p), g in groups.items()}
        summary['studies'][study] = agg
        order = list(LABELS[study])
        items = sorted(agg.values(), key=lambda a: (not a['private'], order.index(a['method']) if a['method'] in order else 99))
        table = [[a['label'], 'DP-SGD' if a['private'] else 'non-private', a['seeds'],
                  f"{a['auc_pr'][0]:.4f} +/- {a['auc_pr'][1]:.4f}", f"{a['recall'][0]:.3f}", f"{a['precision'][0]:.3f}",
                  f"{a['recall_at_1pct_fpr'][0]:.3f}", f"{a['frauds_in_top2pct'][0]:.0f}",
                  f"{a['generalisation_gap_ap'][0]:+.3f}", '-' if a['epsilon'] is None else f"{a['epsilon']:.2f}"] for a in items]
        md += [f'## {study}', '', write_markdown_table(table, ['method', 'training', 'seeds', 'dev AP', 'recall', 'precision',
                                                               'recall @1% FPR', 'frauds in top 2%', 'train-dev AP gap', 'epsilon']), '']
        plot_study(study, items, rows)
    save_json(summary, os.path.join(OUT, 'central_summary.json'))
    with open(os.path.join(OUT, 'CENTRAL_STUDIES.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


def plot_study(study, items, rows):
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(items) + 1.4))
    names = [f"{a['label']} ({'DP' if a['private'] else 'non-private'})" for a in items]
    vals = [a['auc_pr'][0] for a in items]; err = [a['auc_pr'][1] for a in items]
    colors = [SERIES[0] if a['private'] else SERIES[2] for a in items]
    ax.barh(names, vals, xerr=err, color=colors, height=0.62, error_kw={'ecolor': INK2, 'elinewidth': 1, 'capsize': 2})
    ax.invert_yaxis(); ax.set_xlabel('average precision on the development window (mean of 3 seeds, sd bars)')
    titles = {'models': 'Detection models: DP-SGD (blue) and non-private (green)',
              'imbalance': 'Class rebalancing under DP-SGD (blue) and without DP (green)',
              'outliers': 'Removing outliers from training data', 'noise': 'Noise addition and removal at the same noise scale'}
    ax.set_title(titles[study])
    style.save(fig, os.path.join(OUT, f'central_{study}.png'))
    if study == 'imbalance':
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
        for ax, priv in zip(axes, (False, True)):
            for i, how in enumerate(('none', 'smote', 'borderline', 'adasyn')):
                rs = [r for r in rows if r['method'] == how and r['private'] == priv and r['curves']]
                if not rs:
                    continue
                ep = [c['epoch'] for c in rs[0]['curves']]
                tr = np.mean([[c['train_ap'] for c in r['curves']] for r in rs], axis=0)
                dv = np.mean([[c['dev_ap'] for c in r['curves']] for r in rs], axis=0)
                ax.plot(ep, tr, color=SERIES[i], lw=1.4, alpha=0.55)
                ax.plot(ep, dv, color=SERIES[i], lw=2.2, label=LABELS['imbalance'][how])
            ax.set_title('without DP' if not priv else 'with DP-SGD (noise multiplier 1)')
            ax.set_xlabel('epoch')
        axes[0].set_ylabel('average precision')
        axes[1].legend(loc='lower right')
        fig.suptitle('Overfitting check: thin lines = real training rows, thick = development window', x=0.01, ha='left',
                     fontsize=11.5, fontweight='semibold', color='#0b0b0b')
        style.save(fig, os.path.join(OUT, 'central_imbalance_curves.png'))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'report'])
    ap.add_argument('--study', nargs='+', default=['noise', 'imbalance', 'models', 'outliers'])
    ap.add_argument('--representation', default=None)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from keep_awake import keep_awake
    keep_awake()                       # no idle sleep while this runner lives
    if args.cmd == 'report':
        return report()
    rep = args.representation or representation()
    todo = jobs(args.study)
    log(f'{len(todo)} jobs on representation {rep} ({VARIANT[rep]})')
    for i, j in enumerate(todo, 1):
        try:
            run_job(j, rep)
        except Exception as e:                                   # keep the queue going; failures are logged
            log(f'FAILED {job_id(j, rep)}: {type(e).__name__}: {e}')
    report()


if __name__ == '__main__':
    main()
