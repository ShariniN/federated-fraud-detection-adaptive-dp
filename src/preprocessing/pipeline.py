"""Chronological IEEE-CIS preprocessing for the five-bank simulation.

The latest 10% is the global holdout. Assign the earlier rows independent train,
validation, conformal calibration and local test roles before fitting any transform.
The pooled training features fit a shared representation in this offline benchmark.
The label-stratified bank assignment and preprocessing are outside the DP accountant.

The pipeline runs in two stages so that several feature representations can be
compared on identical banks and folds:

    stage 1  (``build_prepca``)        steps 1-5: load, temporal split, fold roles,
                                       imputation, encoding, Yeo-Johnson + scaling.
                                       Saves the 480 scaled features once.
    stage 2  (``build_representation``) step 6-9: PCA to k components (or none),
                                       bank partitioning, and an .npy layout that
                                       Flower clients memory-map.

Usage::

    python src/preprocessing/pipeline.py                      # legacy: 72 PCs -> data/processed_clean (pickles)
    python src/preprocessing/pipeline.py --stage prepca       # stage 1 -> data/final/_prepca
    python src/preprocessing/pipeline.py --stage represent --components 72 --out data/final/pca72
    python src/preprocessing/pipeline.py --stage represent --components none --out data/final/full
"""

import argparse
import gc
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.preprocessing.imputation import impute_numerical, impute_categorical, apply_imputation
from src.preprocessing.encoding import frequency_encode, ordinal_encode, apply_frequency_encoding, apply_ordinal_encoding
from src.preprocessing.transforms import power_transform, standard_scale, apply_transforms
from src.preprocessing.pca import fit_pca, apply_pca
from src.preprocessing.smote import apply_borderline_smote
from src.preprocessing.partition import dirichlet_partition, save_partitions, fold_roles, FOLD_NAMES

CATEGORICAL_BASE = [
    'card1', 'card2', 'card3', 'card4', 'card5', 'card6',
    'addr1', 'addr2', 'P_emaildomain', 'R_emaildomain',
    'DeviceType', 'DeviceInfo', 'ProductCD',
]
ORDINAL_BASE = ['DeviceType', 'card4', 'card6', 'ProductCD']
META_COLS = ['TransactionID', 'TransactionDT', 'TransactionAmt', 'ProductCD']


def _downcast(df):
    """float64 -> float32 halves every downstream array."""
    for col in df.columns:
        if df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)
    return df


def _classify_columns(df_features):
    categorical_cols = list(CATEGORICAL_BASE)
    id_cat_cols = [f'id_{i:02d}' for i in range(12, 39)] + ['id_12']
    categorical_cols.extend([c for c in id_cat_cols if c in df_features.columns])
    categorical_cols.extend(
        df_features.select_dtypes(include=['object', 'category']).columns.tolist()
    )

    seen = set()
    categorical_cols = [
        c for c in categorical_cols
        if c in df_features.columns and not (c in seen or seen.add(c))
    ]

    ordinal_cols = [c for c in ORDINAL_BASE if c in df_features.columns]
    freq_encode_cols = [c for c in categorical_cols if c not in ordinal_cols]
    numerical_cols = [
        c for c in df_features.columns
        if c not in categorical_cols and c != 'TransactionDT'
    ]
    return categorical_cols, ordinal_cols, freq_encode_cols, numerical_cols


# --------------------------------------------------------------------------- stage 1

def _load_sorted(raw_dir, subsample_fraction=None, random_state=42):
    print("Step 1: Loading raw IEEE-CIS datasets...")
    tx_path = os.path.join(raw_dir, "train_transaction.csv")
    id_path = os.path.join(raw_dir, "train_identity.csv")
    if not os.path.exists(tx_path):
        raise FileNotFoundError(f"Missing transaction file: {tx_path}")
    df = _downcast(pd.read_csv(tx_path))
    print(f"  Loaded transactions: {df.shape}")
    if os.path.exists(id_path):
        df_id = _downcast(pd.read_csv(id_path))
        print(f"  Loaded identity: {df_id.shape}")
        df = pd.merge(df, df_id, on="TransactionID", how="left")
        print(f"  Merged dataset shape: {df.shape}")
        del df_id
        gc.collect()
    else:
        print("  WARNING: Identity file not found. Preprocessing with transaction data only.")
    if subsample_fraction is not None and subsample_fraction < 1.0:
        print(f"  Subsampling raw dataset to fraction: {subsample_fraction}")
        df = df.sample(frac=subsample_fraction, random_state=random_state).reset_index(drop=True)
    print("Step 2: Temporal sort and train/hold-out split...")
    return df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)


def _transform_features(df, holdout_fraction, random_state):
    """Steps 2-5. Returns the scaled training-role and apply-role frames plus bookkeeping."""
    y = df['isFraud'].values.astype(np.int64)
    meta = {c: (df[c].astype(str).to_numpy(dtype=str) if df[c].dtype == object else df[c].to_numpy())
            for c in META_COLS if c in df.columns}
    df_features = df.drop(columns=['isFraud', 'TransactionID'])
    del df
    gc.collect()

    categorical_cols, ordinal_cols, freq_encode_cols, numerical_cols = _classify_columns(df_features)
    print(f"  Features: {len(numerical_cols)} numerical, "
          f"{len(freq_encode_cols)} frequency-encode, {len(ordinal_cols)} ordinal")

    # Earliest (1 - holdout_fraction) trains; the most recent holdout_fraction
    # is held out, so evaluation measures forward-in-time generalisation.
    n = len(df_features)
    n_fed = int((1.0 - holdout_fraction) * n)
    y_fed = y[:n_fed]
    roles = fold_roles(y_fed, random_state)
    fit_rows = np.flatnonzero(roles == 0)
    other_rows = np.flatnonzero(roles != 0)
    apply_rows = np.concatenate([other_rows, np.arange(n_fed, n)])
    df_fed = df_features.iloc[fit_rows].copy()
    df_pub = df_features.iloc[apply_rows].copy()
    time_bounds = [int(df_features.TransactionDT.iloc[n_fed - 1]), int(df_features.TransactionDT.iloc[n_fed])]
    del df_features
    gc.collect()
    print(f"  Transform fit: {len(fit_rows)} training rows  |  Forward holdout: {n - n_fed} rows")

    print("Step 3: Imputing missing values (fitted on the training pool)...")
    df_fed, num_imputer = impute_numerical(df_fed, numerical_cols)
    df_fed, cat_imputer = impute_categorical(df_fed, categorical_cols)
    df_pub = apply_imputation(df_pub, num_imputer, cat_imputer, numerical_cols, categorical_cols)
    del num_imputer, cat_imputer
    gc.collect()

    missing_cols = [f'{c}_missing' for c in categorical_cols if f'{c}_missing' in df_fed.columns]
    numerical_cols_extended = numerical_cols + missing_cols

    print("Step 4: Encoding categorical variables (fitted on the training pool)...")
    df_fed, ord_maps = ordinal_encode(df_fed, ordinal_cols)
    df_pub = apply_ordinal_encoding(df_pub, ordinal_cols, ord_maps)
    df_fed, freq_maps = frequency_encode(df_fed, freq_encode_cols, df_fed)
    df_pub = apply_frequency_encoding(df_pub, freq_encode_cols, freq_maps)
    del ord_maps, freq_maps
    gc.collect()

    print("Step 5: Applying power transform and scaling...")
    all_scale_cols = numerical_cols_extended + freq_encode_cols + ordinal_cols
    df_fed, pt = power_transform(df_fed, all_scale_cols, random_state=random_state)
    df_fed, scaler = standard_scale(df_fed, all_scale_cols)
    df_pub = apply_transforms(df_pub, all_scale_cols, pt, scaler)
    del pt, scaler
    gc.collect()
    book = dict(y=y, n_fed=n_fed, fit_rows=fit_rows, other_rows=other_rows, time_bounds=time_bounds,
                columns=all_scale_cols, meta=meta)
    return df_fed, df_pub, book


def build_prepca(raw_dir='data/raw', prepca_dir='data/final/_prepca', holdout_fraction=0.10,
                 random_state=42, subsample_fraction=None):
    """Stage 1: steps 1-5, saved as float32 .npy so every representation shares them."""
    t0 = time.time()
    df = _load_sorted(raw_dir, subsample_fraction, random_state)
    df_fed, df_pub, book = _transform_features(df, holdout_fraction, random_state)
    os.makedirs(prepca_dir, exist_ok=True)
    cols = book['columns']
    np.save(os.path.join(prepca_dir, 'X_fit.npy'), df_fed[cols].to_numpy(dtype=np.float32))
    del df_fed
    gc.collect()
    np.save(os.path.join(prepca_dir, 'X_apply.npy'), df_pub[cols].to_numpy(dtype=np.float32))
    del df_pub
    gc.collect()
    np.save(os.path.join(prepca_dir, 'y.npy'), book['y'])
    np.save(os.path.join(prepca_dir, 'fit_rows.npy'), book['fit_rows'])
    np.save(os.path.join(prepca_dir, 'other_rows.npy'), book['other_rows'])
    np.savez(os.path.join(prepca_dir, 'transaction_meta.npz'), **book['meta'])
    info = {'n_rows': int(len(book['y'])), 'n_fed': int(book['n_fed']), 'holdout_fraction': holdout_fraction,
            'time_bounds': book['time_bounds'], 'random_state': random_state, 'columns': cols,
            'n_features': len(cols), 'seconds': round(time.time() - t0, 1)}
    with open(os.path.join(prepca_dir, 'prepca.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print(f"Stage 1 complete: {len(cols)} scaled features for {info['n_rows']:,} rows in {info['seconds']}s")
    return info


# --------------------------------------------------------------------------- stage 2

def _project(X, pca, chunk=50_000):
    out = np.empty((len(X), pca.n_components_), dtype=np.float32)
    for lo in range(0, len(X), chunk):
        out[lo:lo + chunk] = pca.transform(np.asarray(X[lo:lo + chunk], dtype=np.float32)).astype(np.float32)
    return out


def save_npy_layout(out_dir, partitions, X_hold, y_hold, info):
    """banks/bank_<k>/<fold>_{X,y,idx}.npy + holdout_{X,y}.npy + meta.json (memory-mappable)."""
    os.makedirs(out_dir, exist_ok=True)
    banks = []
    for p in partitions:
        k = int(p['client_id'])
        d = os.path.join(out_dir, 'banks', f'bank_{k}')
        os.makedirs(d, exist_ok=True)
        row = {'bank': k}
        for fold in FOLD_NAMES:
            X, y = p[fold]
            np.save(os.path.join(d, f'{fold}_X.npy'), np.ascontiguousarray(X, dtype=np.float32))
            np.save(os.path.join(d, f'{fold}_y.npy'), np.asarray(y, dtype=np.int64))
            np.save(os.path.join(d, f'{fold}_idx.npy'), np.asarray(p['indices'][fold], dtype=np.int64))
            row[fold] = {'rows': int(len(y)), 'frauds': int(np.sum(y))}
        banks.append(row)
    np.save(os.path.join(out_dir, 'holdout_X.npy'), np.ascontiguousarray(X_hold, dtype=np.float32))
    np.save(os.path.join(out_dir, 'holdout_y.npy'), np.asarray(y_hold, dtype=np.int64))
    info = dict(info, n_clients=len(partitions), banks=banks,
                holdout={'rows': int(len(y_hold)), 'frauds': int(np.sum(y_hold))})
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(info, f, indent=1)
    return info


def build_representation(prepca_dir='data/final/_prepca', out_dir='data/final/pca72', n_components=72,
                         n_clients=5, alpha=0.5, random_state=42, min_samples_per_client=25):
    """Stage 2: PCA (or the 480 scaled features), partition into banks, save the .npy layout."""
    t0 = time.time()
    with open(os.path.join(prepca_dir, 'prepca.json')) as f:
        pre = json.load(f)
    X_fit = np.load(os.path.join(prepca_dir, 'X_fit.npy'), mmap_mode='r')
    X_apply = np.load(os.path.join(prepca_dir, 'X_apply.npy'), mmap_mode='r')
    y = np.load(os.path.join(prepca_dir, 'y.npy'))
    fit_rows = np.load(os.path.join(prepca_dir, 'fit_rows.npy'))
    other_rows = np.load(os.path.join(prepca_dir, 'other_rows.npy'))
    n_fed = int(pre['n_fed'])
    y_fed = y[:n_fed]

    variance = None
    if n_components:
        from sklearn.decomposition import PCA
        print(f"Step 6: Performing PCA to {n_components} components...")
        # Same estimator, input dtype and column order as fit_pca(), without a DataFrame copy.
        pca = PCA(n_components=n_components, svd_solver='randomized', random_state=random_state)
        pca.fit(np.asarray(X_fit, dtype=np.float32))
        variance = float(np.sum(pca.explained_variance_ratio_))
        print(f"  PCA: {n_components} components explain {variance * 100:.1f}% of variance "
              f"(from {X_fit.shape[1]} features)")
        Z_fit, Z_apply = _project(X_fit, pca), _project(X_apply, pca)
        names = [f'PC_{i + 1:03d}' for i in range(n_components)]
    else:
        print("Step 6: No PCA - keeping all scaled features")
        Z_fit, Z_apply = X_fit, X_apply
        names = list(pre['columns'])
    pool = np.empty((n_fed, Z_fit.shape[1]), dtype=np.float32)
    pool[fit_rows] = Z_fit
    pool[other_rows] = Z_apply[:len(other_rows)]
    X_hold = np.array(Z_apply[len(other_rows):], dtype=np.float32)
    y_hold = y[n_fed:]
    del Z_fit, Z_apply
    gc.collect()

    print(f"Step 7: Partitioning federated data across {n_clients} clients (alpha={alpha}, floor={min_samples_per_client})...")
    partitions = dirichlet_partition(pool, y_fed, n_clients, alpha=alpha, random_state=random_state,
                                     min_samples_per_client=min_samples_per_client)
    del pool
    gc.collect()
    print(f"Step 8: Skipping SMOTE - saving raw partitions (each experiment resamples exactly once).")
    print(f"Step 9: Saving .npy layout to {out_dir}...")
    info = save_npy_layout(out_dir, partitions, X_hold, y_hold, {
        'representation': f'pca{n_components}' if n_components else 'full', 'n_features': len(names),
        'feature_names': names, 'pca_explained_variance': variance, 'alpha': alpha,
        'random_state': random_state, 'time_bounds': pre['time_bounds'], 'n_fed': n_fed,
        'prepca_dir': os.path.abspath(prepca_dir)})
    print(f"  Saved: {info['n_features']} features, hold-out {info['holdout']['rows']:,} rows "
          f"({y_hold.mean() * 100:.2f}% fraud) in {time.time() - t0:.0f}s")
    return info


# --------------------------------------------------------------------------- legacy one-shot entry point

def run_full_pipeline(raw_dir, output_dir, n_clients=5, alpha=0.5,
                      subsample_fraction=None, random_state=42,
                      apply_smote=False, n_components=72,
                      min_samples_per_client=25, holdout_fraction=0.10):
    """Midpoint entry point: one pass, pickled partitions in ``output_dir`` (kept for old scripts)."""
    df = _load_sorted(raw_dir, subsample_fraction, random_state)
    df_fed, df_pub, book = _transform_features(df, holdout_fraction, random_state)
    y, n_fed, fit_rows, other_rows = book['y'], book['n_fed'], book['fit_rows'], book['other_rows']
    cols = book['columns']
    y_fed, y_pub = y[:n_fed], y[n_fed:]

    print(f"Step 6: Performing PCA to {n_components} components...")
    pca, pca_features = fit_pca(df_fed, n_components=n_components, columns=cols, random_state=random_state)
    X_fed_pca = apply_pca(df_fed, pca, pca_features).to_numpy(dtype=np.float32)
    del df_fed
    gc.collect()
    X_pub_pca = apply_pca(df_pub, pca, pca_features).to_numpy(dtype=np.float32)
    del df_pub, pca
    gc.collect()
    pool = np.empty((n_fed, X_fed_pca.shape[1]), dtype=np.float32)
    pool[fit_rows] = X_fed_pca
    pool[other_rows] = X_pub_pca[:len(other_rows)]
    X_fed_pca = pool
    X_pub_pca = X_pub_pca[len(other_rows):].copy()

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "federated_pool.pkl"), 'wb') as f:
        pickle.dump({'X': X_fed_pca, 'y': y_fed}, f)
    print(f"  Saved federated pool: {X_fed_pca.shape[0]} rows")
    print(f"Step 7: Partitioning federated data across {n_clients} clients "
          f"(alpha={alpha}, floor={min_samples_per_client})...")
    partitions = dirichlet_partition(X_fed_pca, y_fed, n_clients, alpha=alpha, random_state=random_state,
                                     min_samples_per_client=min_samples_per_client)
    if apply_smote:
        print("Step 8: Applying local Borderline-SMOTE on training splits...")
        for client in partitions:
            X_train, y_train = client['train']
            client['train'] = apply_borderline_smote(X_train, y_train, sampling_strategy=0.2, k_neighbors=5,
                                                     random_state=random_state)
    else:
        print("Step 8: Skipping SMOTE - saving raw partitions (each experiment resamples exactly once).")
    print(f"Step 9: Saving partitions to {output_dir}...")
    save_partitions(partitions, os.path.join(output_dir, "partitions"))
    with open(os.path.join(output_dir, "public_holdout.pkl"), 'wb') as f:
        pickle.dump({'X': X_pub_pca, 'y': y_pub, 'fit_rows': fit_rows, 'time_bounds': book['time_bounds']}, f)
    print(f"  Saved public hold-out set: {X_pub_pca.shape[0]} rows, fraud rate {y_pub.mean() * 100:.2f}%")
    total = sum(len(p['train'][1]) for p in partitions)
    fraud = sum(int(p['train'][1].sum()) for p in partitions)
    print(f"  Pooled training set: {total} rows, {fraud} fraud ({fraud / max(1, total) * 100:.2f}%)")
    print("Preprocessing completed successfully!")
    return partitions


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=['legacy', 'prepca', 'represent'], default='legacy')
    ap.add_argument('--raw', default=os.path.join('data', 'raw'))
    ap.add_argument('--prepca', default=os.path.join('data', 'final', '_prepca'))
    ap.add_argument('--components', default='72', help="integer or 'none'")
    ap.add_argument('--out', default=None)
    ap.add_argument('--alpha', type=float, default=0.5)
    args = ap.parse_args()
    if args.stage == 'legacy':
        out = args.out or os.path.join('data', 'processed_clean')
        run_full_pipeline(raw_dir=args.raw, output_dir=out, n_clients=5, alpha=args.alpha, subsample_fraction=None,
                          random_state=42, apply_smote=False, min_samples_per_client=25)
    elif args.stage == 'prepca':
        build_prepca(args.raw, args.prepca)
    else:
        k = None if str(args.components).lower() in ('none', '0', 'full') else int(args.components)
        out = args.out or os.path.join('data', 'final', f'pca{k}' if k else 'full')
        build_representation(args.prepca, out, n_components=k, alpha=args.alpha)
