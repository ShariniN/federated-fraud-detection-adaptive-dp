# -*- coding: utf-8 -*-
"""Exploratory data analysis of IEEE-CIS (the 'explore' step of explore-transform-load).

Every statistic that informs a preprocessing decision is computed on the DEVELOPMENT
period only (the earliest 90% of transactions, i.e. the federated pool). The latest 10%
(the chronological hold-out) appears only in the descriptive drift and time panels.

Outputs (results/final/eda/):
    eda_summary.json    numbers behind every figure + the findings -> decisions table
    findings.md         the same table as markdown, for the report
    *.png               figures

    python experiments/eda.py
"""
import gc
import json
import os
import time

import numpy as np
import pandas as pd

from _common import RESULTS_ROOT, Logger, save_json
from src.evaluation import style
from src.evaluation.style import plt, SERIES, INK2, MUTED, CLASS_COLORS, BANK_COLORS

OUT = os.path.join(RESULTS_ROOT, 'eda')
RAW = os.path.join('data', 'raw')
PREPCA = os.path.join('data', 'final', '_prepca')
CHUNK = 100_000
log = Logger(os.path.join(OUT, 'eda.log'))


def dev_boundary():
    """TransactionDT of the first hold-out transaction (from the preprocessing stage-1 record)."""
    with open(os.path.join(PREPCA, 'prepca.json')) as f:
        info = json.load(f)
    return info['time_bounds'], info['n_fed'], info['n_rows']


def read_identity():
    ident = pd.read_csv(os.path.join(RAW, 'train_identity.csv'))
    return ident


# --------------------------------------------------------------------------- pass 1

def pass_one(boundary_dt):
    """Streaming statistics over the development period (TransactionDT < boundary)."""
    ident = read_identity()
    id_ids = set(ident['TransactionID'].values)
    acc = {}
    keep = {k: [] for k in ('TransactionDT', 'TransactionAmt', 'isFraud', 'ProductCD', 'card4', 'card6',
                            'P_emaildomain', 'has_identity', 'DeviceType', 'card1', 'addr1')}
    cat_card = {}
    n_rows = 0
    hold_parts = {'dt': [], 'y': [], 'amt': []}
    for chunk in pd.read_csv(os.path.join(RAW, 'train_transaction.csv'), chunksize=CHUNK):
        chunk = chunk.merge(ident, on='TransactionID', how='left')
        hold = chunk[chunk['TransactionDT'] >= boundary_dt]
        if len(hold):
            hold_parts['dt'].append(hold['TransactionDT'].to_numpy())
            hold_parts['y'].append(hold['isFraud'].to_numpy())
            hold_parts['amt'].append(hold['TransactionAmt'].to_numpy())
        dev = chunk[chunk['TransactionDT'] < boundary_dt]
        del chunk
        if not len(dev):
            continue
        y = dev['isFraud'].to_numpy()
        n_rows += len(dev)
        for k in keep:
            if k == 'has_identity':
                keep[k].append(dev['TransactionID'].isin(id_ids).to_numpy())
            else:
                keep[k].append(dev[k].to_numpy())
        for c in dev.columns:
            if c in ('TransactionID', 'isFraud'):
                continue
            col = dev[c]
            miss = col.isna().to_numpy()
            a = acc.setdefault(c, {'n': 0, 'miss': 0, 'miss_fraud': 0, 'present_fraud': 0, 'numeric': True,
                                   's1': 0.0, 's2': 0.0, 's3': 0.0, 'n1': 0, 'sum1': 0.0, 'n0': 0, 'sum0': 0.0})
            a['n'] += len(col); a['miss'] += int(miss.sum())
            a['miss_fraud'] += int(y[miss].sum()); a['present_fraud'] += int(y[~miss].sum())
            if a['numeric'] and not pd.api.types.is_numeric_dtype(col) and (~miss).any():
                a['numeric'] = False                       # a text column (an all-empty chunk can look numeric)
            if a['numeric']:
                ok = ~miss
                x = col.to_numpy(dtype=np.float64)[ok]; yy = y[ok]
                a['s1'] += float(x.sum()); a['s2'] += float((x ** 2).sum()); a['s3'] += float((x ** 3).sum())
                a['n1'] += int(yy.sum()); a['sum1'] += float(x[yy == 1].sum())
                a['n0'] += int((yy == 0).sum()); a['sum0'] += float(x[yy == 0].sum())
            else:
                cat_card.setdefault(c, set()).update(col.dropna().astype(str).unique().tolist())
        del dev
        gc.collect()
    acc.update({f'_hold_{k}': v for k, v in hold_parts.items()})
    kept = {k: np.concatenate(v) for k, v in keep.items()}
    hold = {k: np.concatenate(acc.pop(f'_hold_{k}')) for k in ('dt', 'y', 'amt')}
    return acc, kept, hold, {c: len(s) for c, s in cat_card.items()}, n_rows


def moments(a):
    n = a['n'] - a['miss']
    if not a['numeric'] or n < 3:
        return None
    m = a['s1'] / n
    var = a['s2'] / n - m ** 2
    if var <= 1e-12:
        return {'mean': m, 'std': 0.0, 'skew': 0.0, 'r_label': 0.0}
    sd = np.sqrt(var)
    m3 = a['s3'] / n - 3 * m * a['s2'] / n + 2 * m ** 3
    p = a['n1'] / max(1, a['n1'] + a['n0'])
    r = 0.0
    if a['n1'] and a['n0']:
        r = ((a['sum1'] / a['n1']) - (a['sum0'] / a['n0'])) / sd * np.sqrt(p * (1 - p))
    return {'mean': m, 'std': sd, 'skew': float(m3 / sd ** 3), 'r_label': float(r)}


# --------------------------------------------------------------------------- pass 2

def pass_two(boundary_dt, stats, columns):
    """Per-row count of numeric features with |z| > 4 (development period)."""
    ident = read_identity()
    counts, labels = [], []
    mu = np.array([stats[c]['mean'] for c in columns]); sd = np.array([stats[c]['std'] for c in columns])
    sd[sd == 0] = np.inf
    for chunk in pd.read_csv(os.path.join(RAW, 'train_transaction.csv'), chunksize=CHUNK):
        chunk = chunk.merge(ident, on='TransactionID', how='left')
        dev = chunk[chunk['TransactionDT'] < boundary_dt]
        if not len(dev):
            continue
        X = dev[columns].to_numpy(dtype=np.float64)
        z = np.abs((X - mu) / sd)
        counts.append(np.nansum(z > 4.0, axis=1).astype(np.int32))
        labels.append(dev['isFraud'].to_numpy())
        del chunk, dev, X, z
        gc.collect()
    return np.concatenate(counts), np.concatenate(labels)


def rate_table(y, mask):
    mask = np.asarray(mask, bool)
    return {'rows': int(mask.sum()), 'share': float(mask.mean()),
            'fraud_rate_in': float(y[mask].mean()) if mask.any() else None,
            'fraud_rate_out': float(y[~mask].mean()) if (~mask).any() else None,
            'frauds_in': int(y[mask].sum()), 'fraud_share_captured': float(y[mask].sum() / max(1, y.sum()))}


# --------------------------------------------------------------------------- main

def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    (last_dev_dt, first_hold_dt), n_fed, n_all = dev_boundary()
    log(f'development period: TransactionDT < {first_hold_dt} ({n_fed:,} of {n_all:,} rows)')
    acc, kept, hold, cardinality, n_dev = pass_one(first_hold_dt)
    log(f'pass 1 done: {n_dev:,} development rows, {len(acc)} columns ({time.time() - t0:.0f}s)')
    y = kept['isFraud'].astype(int)
    S = {'rows_development': int(n_dev), 'rows_holdout': int(len(hold['y'])), 'columns_raw': len(acc) + 2,
         'fraud_development': int(y.sum()), 'fraud_rate_development': float(y.mean()),
         'fraud_rate_holdout': float(hold['y'].mean()), 'imbalance_ratio': float((y == 0).sum() / y.sum())}

    # ---- class balance per bank (from the finalised partition)
    meta = json.load(open(os.path.join('data', 'final', 'pca72', 'meta.json')))
    banks = [{'bank': b['bank'], 'train_rows': b['train']['rows'], 'train_frauds': b['train']['frauds'],
              'fraud_rate': b['train']['frauds'] / b['train']['rows']} for b in meta['banks']]
    S['banks'] = banks
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    names = [f"Bank {b['bank']}\n{b['train_rows']:,} rows" for b in banks]
    ax.barh(names, [100 * b['fraud_rate'] for b in banks], color=[BANK_COLORS[b['bank']] for b in banks], height=0.6)
    ax.axvline(100 * S['fraud_rate_development'], color=INK2, lw=1)
    ax.text(100 * S['fraud_rate_development'] + 0.2, 4.35, f"pool {100 * S['fraud_rate_development']:.2f}%",
            color=INK2, fontsize=9)
    for i, b in enumerate(banks):
        ax.text(100 * b['fraud_rate'] + 0.2, i, f"{100 * b['fraud_rate']:.1f}%", va='center', fontsize=9, color=INK2)
    ax.invert_yaxis(); ax.set_xlabel('fraud rate in the bank training fold (%)')
    ax.set_title(f"Fraud is rare: 1 in {S['imbalance_ratio']:.0f} transactions, and the banks differ 20-fold")
    style.save(fig, os.path.join(OUT, 'eda_class_balance.png'))

    # ---- fraud over time (two panels, shared x; no dual axis)
    day = np.floor(kept['TransactionDT'] / 86400).astype(int)
    hday = np.floor(hold['dt'] / 86400).astype(int)
    wk = np.concatenate([day, hday]) // 7
    yy = np.concatenate([y, hold['y']])
    weeks = np.arange(wk.min(), wk.max() + 1)
    vol = np.array([(wk == w).sum() for w in weeks]); fr = np.array([yy[wk == w].mean() if (wk == w).any() else np.nan for w in weeks])
    hold_week = int(np.floor(first_hold_dt / 86400) // 7)
    S['weekly'] = {'week': weeks.tolist(), 'transactions': vol.tolist(), 'fraud_rate': [None if np.isnan(v) else float(v) for v in fr],
                   'first_holdout_week': hold_week}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    a1.plot(weeks, 100 * fr, color=SERIES[1])
    a1.axvline(hold_week, color=INK2, lw=1); a1.text(hold_week + 0.3, np.nanmax(100 * fr) * 0.97, 'hold-out\nperiod', color=INK2, fontsize=9, va='top')
    a1.set_ylabel('fraud rate (%)'); a1.set_title('Weekly fraud rate drifts over the six months (temporal split, not random)')
    a2.bar(weeks, vol / 1000, color=SERIES[0], width=0.8); a2.set_ylabel('transactions (k)'); a2.set_xlabel('week since the reference date')
    style.save(fig, os.path.join(OUT, 'eda_fraud_over_time.png'))
    trend = np.polyfit(weeks[:hold_week - weeks[0]], fr[:hold_week - weeks[0]], 1)[0]
    S['fraud_rate_weekly_min'] = float(np.nanmin(fr)); S['fraud_rate_weekly_max'] = float(np.nanmax(fr))
    S['fraud_rate_trend_per_week'] = float(trend)

    # ---- missingness
    cols = [c for c in acc]
    miss = {c: acc[c]['miss'] / acc[c]['n'] for c in cols}
    S['missing'] = {'columns_with_any_missing': int(sum(v > 0 for v in miss.values())),
                    'columns_over_50pct_missing': int(sum(v > 0.5 for v in miss.values())),
                    'columns_over_90pct_missing': int(sum(v > 0.9 for v in miss.values())),
                    'cells_missing_share': float(sum(acc[c]['miss'] for c in cols) / sum(acc[c]['n'] for c in cols))}
    groups = {'V1-V339 (Vesta)': [c for c in cols if c.startswith('V')], 'id_01-id_38 (identity)': [c for c in cols if c.startswith('id_')],
              'D1-D15 (time deltas)': [c for c in cols if c[0] == 'D' and c[1:].isdigit()], 'M1-M9 (match flags)': [c for c in cols if c[0] == 'M' and c[1:].isdigit()],
              'C1-C14 (counts)': [c for c in cols if c[0] == 'C' and c[1:].isdigit()], 'card1-card6': [c for c in cols if c.startswith('card')],
              'addr, dist, email': [c for c in cols if c.startswith(('addr', 'dist', 'P_email', 'R_email'))]}
    S['missing']['by_group'] = {g: float(np.mean([miss[c] for c in cs])) for g, cs in groups.items() if cs}
    has_id = kept['has_identity']
    S['identity'] = {'share_with_identity': float(has_id.mean()), 'fraud_rate_with_identity': float(y[has_id].mean()),
                     'fraud_rate_without_identity': float(y[~has_id].mean())}
    informative = []
    for c in cols:
        a = acc[c]
        if 0.01 < miss[c] < 0.99:
            fm = a['miss_fraud'] / max(1, a['miss']); fp = a['present_fraud'] / max(1, a['n'] - a['miss'])
            informative.append((c, miss[c], fm, fp, fm / fp if fp > 0 else np.inf))
    informative.sort(key=lambda t: -abs(np.log(max(t[4], 1e-6))))
    S['missing']['most_informative'] = [{'column': c, 'missing_share': m, 'fraud_rate_if_missing': fm,
                                         'fraud_rate_if_present': fp, 'ratio': float(r)} for c, m, fm, fp, r in informative[:12]]
    S['missing']['columns_with_2x_rate_gap'] = int(sum(1 for t in informative if t[4] > 2 or t[4] < 0.5))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={'width_ratios': [1.1, 1]})
    a1.hist([100 * v for v in miss.values()], bins=20, color=SERIES[0], rwidth=0.9)
    a1.set_xlabel('share of rows missing (%)'); a1.set_ylabel('columns')
    a1.set_title(f"{S['missing']['columns_over_50pct_missing']} of {len(cols)} columns are over half empty")
    top = S['missing']['most_informative'][:8]
    ypos = np.arange(len(top))
    a2.barh(ypos - 0.2, [100 * t['fraud_rate_if_missing'] for t in top], height=0.38, color=SERIES[1], label='value missing')
    a2.barh(ypos + 0.2, [100 * t['fraud_rate_if_present'] for t in top], height=0.38, color=SERIES[0], label='value present')
    a2.set_yticks(ypos, [t['column'] for t in top]); a2.invert_yaxis(); a2.set_xlabel('fraud rate (%)')
    a2.set_title('Missingness itself predicts fraud', pad=24); a2.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
    style.save(fig, os.path.join(OUT, 'eda_missingness.png'))

    # ---- skewness and correlation (numeric columns)
    stats = {c: moments(acc[c]) for c in cols}
    stats = {c: s for c, s in stats.items() if s is not None}
    skews = np.array([s['skew'] for s in stats.values()])
    S['skewness'] = {'numeric_columns': len(skews), 'share_abs_skew_gt_1': float(np.mean(np.abs(skews) > 1)),
                     'share_abs_skew_gt_5': float(np.mean(np.abs(skews) > 5)), 'median_abs_skew': float(np.median(np.abs(skews))),
                     'TransactionAmt_skew': stats['TransactionAmt']['skew']}
    after = None
    try:
        Xf = np.load(os.path.join(PREPCA, 'X_fit.npy'), mmap_mode='r')
        rng = np.random.default_rng(0); idx = np.sort(rng.choice(len(Xf), 50_000, replace=False))
        sample = np.asarray(Xf[idx], dtype=np.float64)
        from scipy.stats import skew as _skew
        after = _skew(sample, axis=0)
        after = after[np.isfinite(after)]
        S['skewness']['after_yeo_johnson_share_abs_skew_gt_1'] = float(np.mean(np.abs(after) > 1))
        S['skewness']['after_yeo_johnson_median_abs_skew'] = float(np.median(np.abs(after)))
    except FileNotFoundError:
        pass
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    amt = kept['TransactionAmt']
    bins = np.linspace(np.log10(0.25), np.log10(35000), 50)
    a1.hist(np.log10(amt[y == 0]), bins=bins, density=True, histtype='step', lw=2, color=CLASS_COLORS['legitimate'], label='legitimate')
    a1.hist(np.log10(amt[y == 1]), bins=bins, density=True, histtype='step', lw=2, color=CLASS_COLORS['fraud'], label='fraud')
    a1.set_xlabel('transaction amount (log10 USD)'); a1.set_ylabel('density'); a1.legend()
    a1.set_title(f"Amounts are heavy-tailed (skew {S['skewness']['TransactionAmt_skew']:.0f})")
    clipped = np.clip(np.abs(skews), 0, 50)
    a2.hist(clipped, bins=25, color=SERIES[0], rwidth=0.9, label='raw columns')
    if after is not None:
        a2.hist(np.clip(np.abs(after), 0, 50), bins=25, color=SERIES[2], rwidth=0.9, alpha=0.85, label='after Yeo-Johnson + scaling')
    a2.set_xlabel('|skewness| (capped at 50)'); a2.set_ylabel('columns'); a2.legend()
    a2.set_title(f"{100 * S['skewness']['share_abs_skew_gt_1']:.0f}% of numeric columns have |skew| > 1")
    style.save(fig, os.path.join(OUT, 'eda_skewness.png'))

    corr = sorted(((c, s['r_label']) for c, s in stats.items()), key=lambda t: -abs(t[1]))
    S['correlation_top'] = [{'column': c, 'point_biserial_r': float(r)} for c, r in corr[:20]]
    S['correlation_max_abs'] = float(abs(corr[0][1]))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    top = corr[:15]
    ax.barh([c for c, _ in top], [r for _, r in top], color=[SERIES[1] if r > 0 else SERIES[0] for _, r in top], height=0.6)
    ax.invert_yaxis(); ax.axvline(0, color=MUTED, lw=0.8); ax.set_xlabel('point-biserial correlation with the fraud label')
    ax.set_title(f'No single feature separates fraud (largest |r| = {abs(corr[0][1]):.2f})')
    style.save(fig, os.path.join(OUT, 'eda_correlation.png'))

    # ---- categorical cardinality and rates
    card_num = {c: int(pd.Series(kept[c]).nunique()) for c in ('card1', 'addr1')}
    S['cardinality'] = dict(sorted({**cardinality, **card_num}.items(), key=lambda t: -t[1]))
    rates = {}
    for c in ('ProductCD', 'card6', 'DeviceType', 'card4'):
        s = pd.Series(kept[c]).fillna('missing').astype(str)
        g = pd.DataFrame({'v': s, 'y': y}).groupby('v')['y'].agg(['mean', 'size']).sort_values('size', ascending=False)
        g = g[g['size'] >= 500].head(6)
        rates[c] = [{'value': v, 'fraud_rate': float(r['mean']), 'rows': int(r['size'])} for v, r in g.iterrows()]
    S['categorical_fraud_rates'] = rates
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
    for ax, c in zip(axes, ('ProductCD', 'card6', 'DeviceType')):
        rows = rates[c]
        ax.barh([r['value'] for r in rows], [100 * r['fraud_rate'] for r in rows], color=SERIES[0], height=0.6)
        ax.axvline(100 * S['fraud_rate_development'], color=INK2, lw=1)
        ax.invert_yaxis(); ax.set_title(c); ax.set_xlabel('fraud rate (%)')
    fig.suptitle('Fraud rate varies several-fold across product and device categories', x=0.01, ha='left',
                 fontsize=11.5, fontweight='semibold', color='#0b0b0b')
    style.save(fig, os.path.join(OUT, 'eda_categorical.png'))

    # ---- univariate outliers: transaction amount (IQR rule) and |z| > 4 feature counts
    q1, q3 = np.percentile(amt, [25, 75]); fence = q3 + 1.5 * (q3 - q1)
    S['outliers'] = {'amount_iqr_upper_fence': float(fence), 'amount_iqr': rate_table(y, amt > fence),
                     'amount_top_1pct': rate_table(y, amt > np.percentile(amt, 99)),
                     'amount_top_0_1pct': rate_table(y, amt > np.percentile(amt, 99.9))}
    num_cols = [c for c in ['TransactionAmt'] + [f'C{i}' for i in range(1, 15)] + [f'D{i}' for i in range(1, 16)]
                + [f'V{i}' for i in range(1, 340)] if c in stats and stats[c]['std'] > 0]
    log(f'pass 2: |z|>4 counts over {len(num_cols)} numeric columns')
    zc, yz = pass_two(first_hold_dt, stats, num_cols)
    S['outliers']['z4_any'] = rate_table(yz, zc >= 1)
    S['outliers']['z4_ge5'] = rate_table(yz, zc >= 5)
    S['outliers']['z4_ge20'] = rate_table(yz, zc >= 20)
    buckets = [(0, 0), (1, 4), (5, 19), (20, 10_000)]
    S['outliers']['z4_buckets'] = [{'range': f'{lo}-{hi}' if hi < 10_000 else f'{lo}+', **rate_table(yz, (zc >= lo) & (zc <= hi))}
                                   for lo, hi in buckets]

    # ---- multivariate anomalies: Isolation Forest on the 72 PCA components (training folds only)
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score
    from src.utils import load_partitions, pooled
    parts = load_partitions('data/final/pca72', mmap=True)
    Xtr, ytr = pooled(parts, 'train'); Xva, yva = pooled(parts, 'validation')
    rng = np.random.default_rng(42)
    iso = IsolationForest(n_estimators=200, max_samples=4096, random_state=42, n_jobs=2)
    iso.fit(Xtr[rng.choice(len(Xtr), 100_000, replace=False)])
    s_tr = -iso.score_samples(Xtr); s_va = -iso.score_samples(Xva)
    S['outliers']['isolation_forest_top_1pct'] = rate_table(ytr, s_tr >= np.quantile(s_tr, 0.99))
    S['outliers']['isolation_forest_top_5pct'] = rate_table(ytr, s_tr >= np.quantile(s_tr, 0.95))
    S['outliers']['isolation_forest_validation_ap'] = float(average_precision_score(yva, s_va))
    S['outliers']['validation_prevalence'] = float(yva.mean())
    labels = ['amount > IQR fence', 'amount top 1%', 'any |z| > 4', '20+ features |z| > 4', 'Isolation Forest top 5%', 'Isolation Forest top 1%']
    keys = [('amount_iqr',), ('amount_top_1pct',), ('z4_any',), ('z4_ge20',), ('isolation_forest_top_5pct',), ('isolation_forest_top_1pct',)]
    vals_in = [S['outliers'][k[0]]['fraud_rate_in'] for k in keys]
    vals_out = [S['outliers'][k[0]]['fraud_rate_out'] for k in keys]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ypos = np.arange(len(labels))
    ax.barh(ypos - 0.2, [100 * v for v in vals_in], height=0.38, color=SERIES[1], label='flagged as outlier')
    ax.barh(ypos + 0.2, [100 * v for v in vals_out], height=0.38, color=SERIES[0], label='not flagged')
    ax.set_yticks(ypos, labels); ax.invert_yaxis(); ax.set_xlabel('fraud rate (%)')
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
    ax.set_title('Outliers are enriched for fraud - removing them would delete signal')
    style.save(fig, os.path.join(OUT, 'eda_outliers.png'))
    del Xtr, s_tr
    gc.collect()

    # ---- PCA explained variance (from a sample of the 480 scaled features)
    from sklearn.decomposition import PCA
    Xf = np.load(os.path.join(PREPCA, 'X_fit.npy'), mmap_mode='r')
    idx = np.sort(np.random.default_rng(1).choice(len(Xf), 60_000, replace=False))
    pca = PCA(svd_solver='full').fit(np.asarray(Xf[idx], dtype=np.float64))
    cum = np.cumsum(pca.explained_variance_ratio_)
    S['pca'] = {'features': int(Xf.shape[1]), 'cumulative_variance_at': {str(k): float(cum[k - 1]) for k in (16, 32, 72, 128, 256)},
                'components_for_90pct': int(np.searchsorted(cum, 0.90) + 1), 'components_for_95pct': int(np.searchsorted(cum, 0.95) + 1),
                'components_for_99pct': int(np.searchsorted(cum, 0.99) + 1)}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(np.arange(1, len(cum) + 1), 100 * cum, color=SERIES[0])
    for k, colr in ((72, SERIES[1]), (128, SERIES[2])):
        ax.plot([k], [100 * cum[k - 1]], 'o', color=colr, ms=8, markeredgecolor='#fcfcfb', markeredgewidth=2)
        ax.annotate(f'{k} PCs: {100 * cum[k - 1]:.1f}%', (k, 100 * cum[k - 1]), xytext=(10, -14), textcoords='offset points', color=INK2, fontsize=9)
    ax.set_xlabel('principal components'); ax.set_ylabel('cumulative variance explained (%)')
    ax.set_title(f"480 scaled features are highly redundant: {S['pca']['components_for_95pct']} PCs keep 95%")
    style.save(fig, os.path.join(OUT, 'eda_pca_variance.png'))

    # ---- covariate shift between the development pool and the hold-out (PCA space, unlabelled)
    from scipy.stats import ks_2samp
    from src.utils import load_holdout
    Xh, _ = load_holdout('data/final/pca72')
    Xp = pooled(parts, 'test')[0]
    ks = np.array([ks_2samp(Xp[:, j], Xh[:, j]).statistic for j in range(Xp.shape[1])])
    S['drift'] = {'ks_by_component': ks.tolist(), 'ks_max': float(ks.max()), 'ks_median': float(np.median(ks)),
                  'components_ks_gt_0_1': int((ks > 0.1).sum()),
                  'amount_median_development': float(np.median(amt)), 'amount_median_holdout': float(np.median(hold['amt']))}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(np.arange(1, len(ks) + 1), ks, color=SERIES[0], width=0.8)
    ax.set_xlabel('principal component'); ax.set_ylabel('KS statistic')
    ax.set_title(f"Feature drift into the hold-out period (max KS {ks.max():.2f}): later data is not exchangeable")
    style.save(fig, os.path.join(OUT, 'eda_drift.png'))

    # ---- findings -> decisions
    o = S['outliers']
    F = [
        dict(id='F1', area='Class imbalance', finding=f"{100 * S['fraud_rate_development']:.2f}% fraud (1 in {S['imbalance_ratio']:.0f}); bank rates 0.7%-14.6%.",
             decision='Average precision as primary metric; threshold chosen on validation; no oversampling in private arms (see imbalance study).',
             support='He & Garcia (2009) on imbalanced evaluation; accuracy is uninformative at this prevalence.'),
        dict(id='F2', area='Temporal drift', finding=f"Weekly fraud rate ranges {100 * S['fraud_rate_weekly_min']:.1f}%-{100 * S['fraud_rate_weekly_max']:.1f}%; hold-out features shift (max KS {S['drift']['ks_max']:.2f}).",
             decision='Chronological split: earliest 90% trains, latest 10% is the hold-out; conformal coverage reported as approximate under drift.',
             support='Dal Pozzolo et al. (2018) on concept drift and realistic fraud evaluation.'),
        dict(id='F3', area='Missing values', finding=f"{S['missing']['columns_over_50pct_missing']} columns over 50% missing; {S['missing']['columns_with_2x_rate_gap']} columns show a 2x fraud-rate gap between missing and present; identity present for {100 * S['identity']['share_with_identity']:.0f}% of rows (fraud {100 * S['identity']['fraud_rate_with_identity']:.1f}% vs {100 * S['identity']['fraud_rate_without_identity']:.1f}%).",
             decision='Keep every column; median imputation plus missing-indicator flags, so absence stays visible to the model.',
             support='Missing-not-at-random data (Little & Rubin, 2019); flags tested in the preprocessing study.'),
        dict(id='F4', area='Skew', finding=f"{100 * S['skewness']['share_abs_skew_gt_1']:.0f}% of numeric columns have |skew| > 1 (TransactionAmt {S['skewness']['TransactionAmt_skew']:.1f}); Yeo-Johnson cuts the median |skew| from {S['skewness']['median_abs_skew']:.1f} to {S['skewness'].get('after_yeo_johnson_median_abs_skew', float('nan')):.1f} (zero-inflated, mostly-imputed columns stay skewed).",
             decision='Yeo-Johnson (accepts zero/negative values, unlike Box-Cox) then standard scaling, which also makes one clipping bound meaningful across features.',
             support='Yeo & Johnson (2000); Abadi et al. (2016) on per-sample clipping.'),
        dict(id='F5', area='Outliers / anomalies', finding=f"Amount above the IQR fence: fraud {100 * o['amount_iqr']['fraud_rate_in']:.1f}% vs {100 * o['amount_iqr']['fraud_rate_out']:.1f}%; Isolation-Forest top 1%: {100 * o['isolation_forest_top_1pct']['fraud_rate_in']:.1f}% fraud vs {100 * o['isolation_forest_top_1pct']['fraud_rate_out']:.1f}%.",
             decision='Do not delete outliers: extreme records carry fraud signal. The removal ablation measures the cost; robust transforms and clipping bound their influence instead.',
             support='Bolton & Hand (2002): fraud detection is largely anomaly detection; Liu, Ting & Zhou (2008) Isolation Forest.'),
        dict(id='F6', area='High-cardinality categories', finding=f"card1 has {S['cardinality'].get('card1', 0):,} values, addr1 {S['cardinality'].get('addr1', 0):,}; ProductCD fraud rate ranges {min(r['fraud_rate'] for r in rates['ProductCD']) * 100:.1f}%-{max(r['fraud_rate'] for r in rates['ProductCD']) * 100:.1f}%.",
             decision='Frequency encoding (label-free, no leakage); ordinal codes for the 4 low-cardinality fields; target encoding rejected for label leakage under DP.',
             support='Micci-Barreca (2001) on high-cardinality attributes; Mireshghallah et al. (2022) on leakage outside the DP guarantee.'),
        dict(id='F7', area='Redundancy', finding=f"Largest single-feature |r| with the label is {S['correlation_max_abs']:.2f}; {S['pca']['components_for_95pct']} of 480 components hold 95% of variance (72 PCs: {100 * S['pca']['cumulative_variance_at']['72']:.1f}%).",
             decision='Representation chosen by experiment (72 / 128 / 480 features) on validation; fewer inputs mean fewer noisy DP-SGD coordinates.',
             support='Abadi et al. (2016): DP noise is added to every gradient coordinate.'),
    ]
    S['findings'] = F
    S['seconds'] = round(time.time() - t0, 1)
    save_json(S, os.path.join(OUT, 'eda_summary.json'))
    lines = ['| # | Area | Finding (development period) | Preprocessing decision | Support |', '|---|---|---|---|---|']
    lines += [f"| {f['id']} | {f['area']} | {f['finding']} | {f['decision']} | {f['support']} |" for f in F]
    with open(os.path.join(OUT, 'findings.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    log('\n'.join(lines))
    log(f'EDA done in {S["seconds"]:.0f}s')


if __name__ == '__main__':
    main()
