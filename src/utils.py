"""Small shared helpers: seeding, timing, JSON-safe conversion, data loading."""

import os
import json
import time
import random
import pickle

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so a run is repeatable on the same machine."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def torch_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def json_safe(obj):
    """Recursively convert numpy / torch scalars and arrays so json.dump accepts them."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, float) and (obj != obj):  # NaN
        return None
    return obj


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(json_safe(obj), f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0


# --------------------------------------------------------------------------- data

FOLDS = ('train', 'validation', 'calibration', 'test')
# The final-phase datasets live here (see src/preprocessing/pipeline.py). Override with FYP_DATA_DIR.
DEFAULT_DATA_DIR = os.environ.get('FYP_DATA_DIR', os.path.join('data', 'final', 'pca72'))


def is_npy_layout(processed_dir):
    return os.path.isdir(os.path.join(processed_dir, 'banks'))


def _npy(path, mmap):
    # 'c' = copy-on-write: pages are shared between processes until written, and the
    # array is writable, so torch.as_tensor wraps it without copying or warning.
    return np.load(path, mmap_mode='c' if mmap else None)


def load_bank(processed_dir, cid, mmap=True):
    """One bank's four folds from the .npy layout: {'client_id', fold: (X, y), 'indices': {fold: idx}}."""
    d = os.path.join(processed_dir, 'banks', f'bank_{cid}')
    if not os.path.isdir(d):
        raise FileNotFoundError(f'{d} not found - run src/preprocessing/pipeline.py --stage represent first')
    out = {'client_id': int(cid), 'indices': {}}
    for fold in FOLDS:
        out[fold] = (_npy(os.path.join(d, f'{fold}_X.npy'), mmap), np.load(os.path.join(d, f'{fold}_y.npy')))
        out['indices'][fold] = np.load(os.path.join(d, f'{fold}_idx.npy'))
    return out


def load_meta(processed_dir):
    path = os.path.join(processed_dir, 'meta.json')
    return load_json(path) if os.path.exists(path) else {}


def load_partitions(processed_dir=None, n_clients=5, mmap=False):
    """Load the per-client partitions written by the preprocessing pipeline.

    Returns a list of dicts with keys train / validation / calibration / test (each (X, y)),
    plus 'indices' (original pool row indices) and 'client_id'. Reads the final-phase
    .npy layout when present, otherwise the midpoint pickles.
    """
    processed_dir = processed_dir or DEFAULT_DATA_DIR
    if is_npy_layout(processed_dir):
        return [load_bank(processed_dir, cid, mmap=mmap) for cid in range(n_clients)]
    parts = []
    for cid in range(n_clients):
        path = os.path.join(processed_dir, 'partitions', f'client_{cid}.pkl')
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path} not found - run src/preprocessing/pipeline.py first')
        with open(path, 'rb') as f:
            d = pickle.load(f)
        if 'validation' not in d:
            raise ValueError(f'{path} predates independent validation folds. Rebuild it with pipeline.py.')
        for split in ('train', 'validation', 'calibration', 'test'):
            X, y = d[split]
            d[split] = (np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64))
        parts.append(d)
    return parts


def load_holdout(processed_dir=None, mmap=False):
    processed_dir = processed_dir or DEFAULT_DATA_DIR
    if is_npy_layout(processed_dir):
        return (_npy(os.path.join(processed_dir, 'holdout_X.npy'), mmap),
                np.load(os.path.join(processed_dir, 'holdout_y.npy')))
    with open(os.path.join(processed_dir, 'public_holdout.pkl'), 'rb') as f:
        pub = pickle.load(f)
    return np.asarray(pub['X'], dtype=np.float32), np.asarray(pub['y'], dtype=np.int64)


def load_pool(processed_dir=None):
    """The full pre-partition training pool (531,486 rows) - used for re-partitioning sweeps.

    With the .npy layout the pool is reassembled from the banks (every pool row lives in
    exactly one bank fold), so it is not stored twice on disk.
    """
    processed_dir = processed_dir or DEFAULT_DATA_DIR
    if is_npy_layout(processed_dir):
        meta = load_meta(processed_dir)
        n_fed, dim = int(meta['n_fed']), int(meta['n_features'])
        X = np.empty((n_fed, dim), dtype=np.float32)
        y = np.empty(n_fed, dtype=np.int64)
        for cid in range(int(meta.get('n_clients', 5))):
            b = load_bank(processed_dir, cid, mmap=True)
            for fold in FOLDS:
                idx = b['indices'][fold]
                X[idx] = b[fold][0]
                y[idx] = b[fold][1]
        return X, y
    with open(os.path.join(processed_dir, 'federated_pool.pkl'), 'rb') as f:
        pool = pickle.load(f)
    return np.asarray(pool['X'], dtype=np.float32), np.asarray(pool['y'], dtype=np.int64)


def pooled(parts, split):
    X = np.concatenate([p[split][0] for p in parts], axis=0)
    y = np.concatenate([p[split][1] for p in parts], axis=0)
    return X, y
