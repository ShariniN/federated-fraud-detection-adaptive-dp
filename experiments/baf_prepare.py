# -*- coding: utf-8 -*-
"""Bank Account Fraud (BAF, Jesus et al. 2022) -> five banks in the layout the federation reads.

    python experiments/baf_prepare.py [--csv data/baf/Base.csv] [--out data/baf]

Banks. One bank per value of `device_os` (five values). The column is the bank's identity, so it
is not a model input. Banks are numbered in alphabetical order of the value.

Time roles (the `month` column, 0 to 7):

    months 0-4   training fold
    month  5     validation fold
    months 6-7   the SEALED test window

The sealed window is written to a separate folder, features and labels in separate files:

    <out>/fed/banks/bank_k/{train,validation}_{X,y,idx}.npy     what every training script reads
    <out>/fed/banks/bank_k/{test,calibration}_{X,y,idx}.npy     zero rows: the federation code expects
                                                                the files, and there is nothing in them
    <out>/sealed/bank_k/eval_X.npy, eval_idx.npy                features of months 6-7
    <out>/sealed/labels/bank_k_eval_y.npy                       labels of months 6-7

This script never summarises a label from months 6-7: it only copies them to the sealed folder.
Preprocessing is fitted on the pooled training rows (months 0-4) of all banks, as in the IEEE-CIS
pipeline; that fit is outside every privacy guarantee and is disclosed as such.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

KEY = 'device_os'
LABEL = 'fraud_bool'
TRAIN_MONTHS, VAL_MONTHS, SEALED_MONTHS = (0, 1, 2, 3, 4), (5,), (6, 7)
DROP = ('device_fraud_count',)                      # constant in the file
# -1 marks a missing value in these columns; a negative intended_balcon_amount is missing too (datasheet)
MISSING_MINUS_ONE = ('prev_address_months_count', 'current_address_months_count', 'bank_months_count',
                     'session_length_in_minutes', 'device_distinct_emails_8w')
MISSING_NEGATIVE = ('intended_balcon_amount',)
CONTINUOUS = ('income', 'name_email_similarity', 'prev_address_months_count', 'current_address_months_count',
              'customer_age', 'days_since_request', 'intended_balcon_amount', 'zip_count_4w', 'velocity_6h',
              'velocity_24h', 'velocity_4w', 'bank_branch_count_8w', 'date_of_birth_distinct_emails_4w',
              'credit_risk_score', 'bank_months_count', 'proposed_credit_limit', 'session_length_in_minutes',
              'device_distinct_emails_8w')
BINARY = ('email_is_free', 'phone_home_valid', 'phone_mobile_valid', 'has_other_cards', 'foreign_request',
          'keep_alive_session')
CATEGORICAL = ('payment_type', 'employment_status', 'housing_status', 'source')
CLIP = 5.0


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def missing_mask(df, col):
    return (df[col] == -1) if col in MISSING_MINUS_ONE else (df[col] < 0)


def fit_preprocessing(train):
    """Everything learned from data, from training rows only."""
    medians, levels = {}, {}
    for c in MISSING_MINUS_ONE + MISSING_NEGATIVE:
        ok = train.loc[~missing_mask(train, c), c]
        medians[c] = float(ok.median())
    for c in CATEGORICAL:
        levels[c] = sorted(train[c].unique().tolist())
    power = PowerTransformer(method='yeo-johnson', standardize=True)
    power.fit(impute(train, medians)[list(CONTINUOUS)].to_numpy(dtype=np.float64))
    return {'medians': medians, 'levels': levels, 'power': power}


def impute(df, medians):
    out = df.copy()
    for c, m in medians.items():
        out.loc[missing_mask(df, c), c] = m
    return out


def transform(df, fitted):
    """(X float32, feature names). Unknown category levels map to all-zero one-hot columns."""
    cols, names = [], []
    num = fitted['power'].transform(impute(df, fitted['medians'])[list(CONTINUOUS)].to_numpy(dtype=np.float64))
    cols.append(np.clip(num, -CLIP, CLIP))
    names += list(CONTINUOUS)
    cols.append(df[list(BINARY)].to_numpy(dtype=np.float64))
    names += list(BINARY)
    for c in MISSING_MINUS_ONE + MISSING_NEGATIVE:
        cols.append(missing_mask(df, c).to_numpy(dtype=np.float64)[:, None])
        names.append(f'{c}__missing')
    for c in CATEGORICAL:
        for lv in fitted['levels'][c]:
            cols.append((df[c] == lv).to_numpy(dtype=np.float64)[:, None])
            names.append(f'{c}__{lv}')
    return np.hstack(cols).astype(np.float32), names


def save_fold(d, name, X, y, idx):
    np.save(os.path.join(d, f'{name}_X.npy'), X)
    np.save(os.path.join(d, f'{name}_y.npy'), y.astype(np.int64))
    np.save(os.path.join(d, f'{name}_idx.npy'), idx.astype(np.int64))


def prepare(csv, out):
    df = pd.read_csv(csv)
    assert df[KEY].nunique() == 5, 'the partition key must have five values'
    banks = sorted(df[KEY].unique().tolist())
    month = df['month'].to_numpy()
    is_train, is_val, is_sealed = (np.isin(month, m) for m in (TRAIN_MONTHS, VAL_MONTHS, SEALED_MONTHS))
    assert (is_train | is_val | is_sealed).all() and not (is_train & is_val).any()
    fitted = fit_preprocessing(df[is_train])
    feats = df.drop(columns=[LABEL, KEY, 'month', *DROP])
    y = df[LABEL].to_numpy()
    meta_banks, n_features, names = [], None, None
    for k, value in enumerate(banks):
        rows = (df[KEY] == value).to_numpy()
        d = os.path.join(out, 'fed', 'banks', f'bank_{k}')
        s = os.path.join(out, 'sealed', f'bank_{k}')
        for p in (d, s, os.path.join(out, 'sealed', 'labels')):
            os.makedirs(p, exist_ok=True)
        info = {'bank': k, KEY: value}
        for name, mask in (('train', is_train), ('validation', is_val)):
            idx = np.flatnonzero(rows & mask)
            X, names = transform(feats.iloc[idx], fitted)
            save_fold(d, name, X, y[idx], idx)
            info[name] = {'rows': int(len(idx)), 'frauds': int(y[idx].sum())}
            n_features = X.shape[1]
        for name in ('test', 'calibration'):            # present because the loaders expect them; empty
            save_fold(d, name, np.zeros((0, n_features), np.float32), np.zeros(0), np.zeros(0))
        idx = np.flatnonzero(rows & is_sealed)
        X, _ = transform(feats.iloc[idx], fitted)
        np.save(os.path.join(s, 'eval_X.npy'), X)
        np.save(os.path.join(s, 'eval_idx.npy'), idx.astype(np.int64))
        np.save(os.path.join(out, 'sealed', 'labels', f'bank_{k}_eval_y.npy'), y[idx].astype(np.int64))
        info['sealed'] = {'rows': int(len(idx))}        # the fraud count is deliberately not recorded
        meta_banks.append(info)
    meta = {'dataset': 'Bank Account Fraud (BAF) Base', 'source_file': os.path.basename(csv),
            'source_sha256': file_sha256(csv), 'representation': 'baf', 'n_features': int(n_features),
            'feature_names': names, 'n_clients': 5, 'partition_key': KEY,
            'months': {'train': TRAIN_MONTHS, 'validation': VAL_MONTHS, 'sealed': SEALED_MONTHS},
            'preprocessing': 'median imputation with missing indicators; Yeo-Johnson and standardisation of the '
                             f'continuous columns, clipped to +/-{CLIP}; one-hot categories; all fitted on the '
                             'pooled training rows (months 0-4)',
            'dropped': list(DROP) + [KEY, 'month'], 'banks': meta_banks}
    with open(os.path.join(out, 'fed', 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', default=os.path.join('data', 'baf', 'Base.csv'))
    ap.add_argument('--out', default=os.path.join('data', 'baf'))
    a = ap.parse_args()
    m = prepare(a.csv, a.out)
    print(f"{m['n_features']} features, partition key {m['partition_key']}")
    for b in m['banks']:
        print(f"  bank {b['bank']} ({b[KEY]}): train {b['train']['rows']:,} rows / {b['train']['frauds']} frauds; "
              f"validation {b['validation']['rows']:,} / {b['validation']['frauds']}; sealed {b['sealed']['rows']:,} rows")
