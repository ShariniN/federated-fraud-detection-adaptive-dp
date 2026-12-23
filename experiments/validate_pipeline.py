# -*- coding: utf-8 -*-
"""
Pipeline validation harness.

Checks the invariants the preprocessing pipeline is supposed to guarantee, so
that a silent regression in any preprocessing step is caught before it reaches
an experiment. Run after every pipeline execution:

    python experiments/validate_pipeline.py

Exits non-zero if any check fails, so it can be wired into CI later.
"""
import os, sys, pickle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np

PROCESSED = os.path.join('data', 'processed_clean')
N_CLIENTS = 5
EXPECTED_DIM = 72
MIN_FRAUD_PER_CLIENT = 25

_results = []


def check(name, condition, detail=''):
    _results.append((name, bool(condition), detail))
    status = 'PASS' if condition else 'FAIL'
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ''))
    return bool(condition)


def main():
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=None, help='processed directory (.npy layout or midpoint pickles)')
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
    from src.utils import load_partitions, load_holdout, is_npy_layout, load_meta
    data_dir = args.data
    if data_dir is None:
        sel = os.path.join('results', 'final', 'selected.json')
        data_dir = json.load(open(sel))['data_dir'] if os.path.exists(sel) else os.path.join('data', 'final', 'pca72')
    print('=' * 72)
    print(f'  PIPELINE VALIDATION  ({data_dir})')
    print('=' * 72)
    if not (is_npy_layout(data_dir) or os.path.exists(os.path.join(data_dir, 'public_holdout.pkl'))):
        print(f'ERROR: no processed data in {data_dir}. Run: python src/preprocessing/pipeline.py --stage represent')
        return 1
    clients = load_partitions(data_dir, N_CLIENTS)
    X_pub, y_pub = load_holdout(data_dir)
    meta = load_meta(data_dir)
    prepca = os.path.join('data', 'final', '_prepca')
    if is_npy_layout(data_dir):
        pub = {'fit_rows': np.load(os.path.join(prepca, 'fit_rows.npy')), 'time_bounds': meta['time_bounds']}
    else:
        import pickle
        with open(os.path.join(data_dir, 'public_holdout.pkl'), 'rb') as f:
            pub = pickle.load(f)
    expected_dim = int(meta.get('n_features', EXPECTED_DIM))

    print('\n-- Shape and dtype --')
    check(f'hold-out feature dimension is {expected_dim}', X_pub.shape[1] == expected_dim,
          f'got {X_pub.shape[1]}')
    check('hold-out features are float32', X_pub.dtype == np.float32, str(X_pub.dtype))
    dims = {d['train'][0].shape[1] for d in clients}
    check('all clients share the hold-out feature schema',
          dims == {expected_dim}, f'client dims {sorted(dims)}')

    print('\n-- Numerical health --')
    check('no NaN in hold-out features', not np.isnan(X_pub).any())
    check('no Inf in hold-out features', not np.isinf(X_pub).any())
    bad = [c for c, d in enumerate(clients)
           if np.isnan(d['train'][0]).any() or np.isinf(d['train'][0]).any()]
    check('no NaN/Inf in any client training fold', not bad, f'offenders {bad}')

    print('\n-- Split disjointness (per client, by row identity) --')
    # Asserted on original pool indices rather than on feature-vector equality:
    # the projected pool contains a few hundred genuine duplicate transactions,
    # so comparing vectors would report false overlaps.
    have_idx = all('indices' in d for d in clients)
    check('partitions carry original row indices', have_idx)
    if have_idx:
        all_rows = []
        for c, d in enumerate(clients):
            indices = d['indices']
            rows = np.concatenate([indices[k] for k in ('train','validation','calibration','test')])
            check(f'client {c}: all four folds disjoint', len(np.unique(rows)) == len(rows))
            all_rows.append(rows)
        rows = np.concatenate(all_rows)
        check('every earlier row assigned exactly once', np.array_equal(np.sort(rows), np.arange(len(rows))))
        fit_rows = np.sort(np.concatenate([d['indices']['train'] for d in clients]))
        check('transform fit used exactly training rows', np.array_equal(fit_rows, pub['fit_rows']))
        check('held-out period follows training period', pub['time_bounds'][0] <= pub['time_bounds'][1],
              str(pub['time_bounds']))


    if is_npy_layout(data_dir) and os.path.exists(os.path.join(prepca, 'y.npy')):
        print('\n-- Chronology and cross-representation consistency --')
        y_all = np.load(os.path.join(prepca, 'y.npy'))
        n_fed = int(meta['n_fed'])
        check('hold-out labels are the sorted tail of the raw data', np.array_equal(y_all[n_fed:], y_pub))
        for other in ('pca72', 'pca128', 'full'):
            od = os.path.join('data', 'final', other)
            if os.path.abspath(od) == os.path.abspath(data_dir) or not is_npy_layout(od):
                continue
            oc = load_partitions(od, N_CLIENTS, mmap=True)
            same = all(np.array_equal(a['indices'][f], b['indices'][f]) for a, b in zip(clients, oc)
                       for f in ('train', 'validation', 'calibration', 'test'))
            check(f'banks and folds identical to the {other} representation', same)

    print('\n-- Class balance discipline --')
    for c, d in enumerate(clients):
        ytr, ycal, yte = d['train'][1], d['calibration'][1], d['test'][1]
        # Calibration and test must retain the natural distribution. If the
        # training fold were resampled in-pipeline its rate would diverge sharply.
        tr, cal = ytr.mean(), ycal.mean()
        ratio = tr / cal if cal > 0 else float('inf')
        check(f'client {c}: training fold not pre-resampled',
              ratio < 2.0,
              f'train {tr*100:.2f}% vs cal {cal*100:.2f}% (ratio {ratio:.2f}x)')

    print('\n-- Minority floor --')
    for c, d in enumerate(clients):
        nf = int(d['train'][1].sum())
        check(f'client {c}: >= {MIN_FRAUD_PER_CLIENT} fraud in training fold',
              nf >= MIN_FRAUD_PER_CLIENT, f'{nf} fraud')

    print('\n-- Calibration folds usable for threshold selection --')
    for c, d in enumerate(clients):
        nf = int(d['calibration'][1].sum())
        check(f'client {c}: calibration fold contains fraud', nf > 0, f'{nf} fraud')
    pooled_cal_fraud = sum(int(d['calibration'][1].sum()) for d in clients)
    check('pooled calibration fold has enough positives to fit a threshold',
          pooled_cal_fraud >= 50, f'{pooled_cal_fraud} fraud')

    print('\n-- Dataset scale --')
    total = sum(len(d['train'][1]) for d in clients)
    fraud = sum(int(d['train'][1].sum()) for d in clients)
    check('full dataset used (pooled train > 300k rows)', total > 300_000,
          f'{total:,} rows')
    check('pooled training fraud rate is realistic (2-6%)',
          0.02 <= fraud / total <= 0.06, f'{fraud/total*100:.2f}% ({fraud:,} fraud)')
    check('hold-out is roughly 10% of the dataset',
          0.08 <= len(y_pub) / (len(y_pub) + total + 0.0) <= 0.20,
          f'{len(y_pub):,} hold-out rows')

    print('\n' + '=' * 72)
    failed = [n for n, ok, _ in _results if not ok]
    print(f'  {len(_results) - len(failed)}/{len(_results)} checks passed')
    if failed:
        print('  FAILED:')
        for n in failed:
            print(f'    - {n}')
    print('=' * 72)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
