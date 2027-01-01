# -*- coding: utf-8 -*-
"""FedBin on two real fraud datasets, every setting frozen from the Bank Account Fraud studies.

Protocol: results/final/protocol_real_data/PROTOCOL.md (written before the first run).

    python experiments/real_data_check.py prepare --dataset ecc     # European Credit Card: five folds and the day split
    python experiments/real_data_check.py prepare --dataset ieee    # IEEE-CIS: the banks' training and validation folds only
    python experiments/real_data_check.py queue --dataset ecc       # all runs, one at a time, resumable
    python experiments/real_data_check.py score --dataset ecc       # stores scores; opens no label
    python experiments/real_data_check.py verify --dataset ecc
    python experiments/real_data_check.py analyse --dataset ecc     # opens the scoring labels, once

The IEEE-CIS chronological hold-out and the banks' test and calibration folds are never opened: this script builds its
own folders from the training and validation folds, and the federation runs from those.
"""
import argparse
import ast
import glob
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import baf_mlp_bins as mb                                                       # noqa: E402  (sets the working folder; mains check, weighted AP)
import baf_study as bs                                                          # noqa: E402

import numpy as np                                                              # noqa: E402
import pandas as pd                                                             # noqa: E402
import torch                                                                    # noqa: E402
from opacus.accountants import RDPAccountant                                    # noqa: E402
from sklearn.metrics import average_precision_score as AP, roc_auc_score        # noqa: E402
from sklearn.model_selection import StratifiedKFold                             # noqa: E402
from sklearn.preprocessing import PowerTransformer                              # noqa: E402

from src.federated.simulation import load_global_model                          # noqa: E402

OUT = os.environ.get('RDC_OUT', os.path.join('results', 'final', 'protocol_real_data'))
DATA = os.environ.get('RDC_DATA', 'data')                                       # new folders go to <DATA>/ecc and <DATA>/ieee_fedbin
ECC_CSV = os.environ.get('RDC_ECC_CSV', os.path.join('data', 'ecc', 'raw', 'creditcard.csv'))
IEEE_SRC = os.environ.get('RDC_IEEE_SRC', os.path.join('data', 'final', 'full'))
BANKS, BINS, LIMIT = (0, 1, 2, 3, 4), 32, 5.0
EPS, DELTA, CLIP = 3.0, 1e-7, 1.0
MIN_DISTINCT, MONITOR, SPLIT_SEED = 100, 400, 20270101
MIN_GAIN, ALPHA, LEVEL, N_BOOT = 0.02, 0.025, 0.975, int(os.environ.get('RDC_BOOT', 1000))
TIMEOUT, TRIES = 90 * 60, 5
TREE = dict(lr=0.05, leaves=7, min_leaf=100)
FOLDS = int(os.environ.get('RDC_FOLDS', 5))
CV = tuple(f'cv{k}' for k in range(FOLDS))
ECC_X = [f'V{i}' for i in range(1, 29)] + ['Amount']

LR, MLP = 'lr', 'fraud_mlp'
A = lambda model, view, lr, rounds, private=True, batch=1024: dict(model=model, view=view, lr=lr, rounds=rounds, batch=batch, private=private)
ARMS = {'fedbin': A(LR, 'bin', 0.003, 20), 'lr': A(LR, 'raw', 0.003, 20), 'mlp': A(MLP, 'raw', 0.003, 40)}   # frozen from BAF
ARMS.update(lr_003_40=A(LR, 'raw', 0.003, 40), lr_01_20=A(LR, 'raw', 0.01, 20), lr_4096_40=A(LR, 'raw', 0.003, 40, batch=4096),
            mlp_003_20=A(MLP, 'raw', 0.003, 20), mlp_01_20=A(MLP, 'raw', 0.01, 20), mlp_01_40=A(MLP, 'raw', 0.01, 40),
            fedbin_003_40=A(LR, 'bin', 0.003, 40), fedbin_01_20=A(LR, 'bin', 0.01, 20), lr_spike=A(LR, 'spike', 0.003, 20),
            ieee_bench=A(MLP, 'asis', 0.001, 20), mlp_asis=A(MLP, 'asis', 0.003, 40), lr_asis=A(LR, 'asis', 0.003, 20),
            fedbin_noprivacy=A(LR, 'bin', 0.003, 20, False), lr_noprivacy=A(LR, 'raw', 0.003, 20, False))
S = lambda key, default: tuple(int(x) for x in os.environ[key].split(',')) if key in os.environ else default
STUDY = {
    'ecc': dict(primary=('fedbin', 'lr', 'mlp'), seeds=S('RDC_SEEDS', tuple(range(3, 13))),
                alternatives=('lr_003_40', 'lr_01_20', 'lr_4096_40', 'mlp_003_20', 'mlp_01_20', 'mlp_01_40'),
                fedbin_alternatives=('fedbin_003_40', 'fedbin_01_20'), noprivacy=('fedbin_noprivacy', 'lr_noprivacy'),
                alt_seeds=S('RDC_ALT_SEEDS', (3, 4, 5)), np_seeds=S('RDC_ALT_SEEDS', (3, 4)), splits=CV, time_seeds=S('RDC_TIME_SEEDS', (3, 4, 5, 6, 7))),
    'ieee': dict(primary=('fedbin', 'lr', 'lr_spike', 'mlp', 'ieee_bench'), seeds=S('RDC_SEEDS', tuple(range(3, 8))),
                 alternatives=('lr_003_40', 'lr_01_20', 'lr_4096_40', 'lr_asis', 'mlp_asis'), fedbin_alternatives=(),
                 noprivacy=('fedbin_noprivacy', 'lr_noprivacy'), alt_seeds=S('RDC_ALT_SEEDS', (3, 4, 5)), np_seeds=S('RDC_ALT_SEEDS', (3, 4)),
                 splits=('val',), time_seeds=()),
}
load_json, save_json, log, logit, script_sha = bs.load_json, bs.save_json, bs.log, bs.logit, bs.script_sha


# --------------------------------------------------------------------------- folders

def root(ds):
    return os.path.join(DATA, {'ecc': 'ecc', 'ieee': 'ieee_fedbin'}[ds])


def view_dir(ds, split, view):
    return os.path.join(root(ds), split, view)


def sealed_dir(ds, split):
    return os.path.join(root(ds), split, 'sealed')


def sealed_labels_real(ds, split):
    """Labels of the scoring rows. Called by `analyse` only."""
    return np.load(os.path.join(sealed_dir(ds, split), 'labels', 'eval_y.npy'))


def splits(ds):
    return STUDY[ds]['splits'] + (('day',) if STUDY[ds]['time_seeds'] else ())


# --------------------------------------------------------------------------- the fixed bins

def binned(X, cols):
    """Each column in `cols` as 32 equal-width one-hot bins over [-5, 5]; the other columns follow unchanged."""
    X, cols = np.asarray(X), np.asarray(cols)
    rest = np.setdiff1d(np.arange(X.shape[1]), cols)
    idx = np.clip(((X[:, cols] + LIMIT) / (2 * LIMIT) * BINS).astype(np.int64), 0, BINS - 1)
    out = np.zeros((len(X), len(cols) * BINS + len(rest)), np.float32)
    out[np.repeat(np.arange(len(X)), len(cols)), (idx + np.arange(len(cols)) * BINS).ravel()] = 1.0
    out[:, len(cols) * BINS:] = X[:, rest]
    return out


def with_spikes(X, cols, modes):
    """The clipped inputs plus, per binned input, one flag for 'equals the most common training value'."""
    X = np.asarray(X, np.float32)
    return np.hstack([np.clip(X, -LIMIT, LIMIT), (X[:, cols] == np.asarray(modes, np.float32)).astype(np.float32)])


def write_rows(path, X, fn, width, step=5000):
    """A plain .npy file written in small flushed pieces: a mapped write would reserve the uncompressed size on disk."""
    with open(path, 'wb') as f:
        np.lib.format.write_array_header_1_0(f, {'descr': '<f4', 'fortran_order': False, 'shape': (len(X), width)})
        for lo in range(0, len(X), step):
            part = np.ascontiguousarray(fn(np.asarray(X[lo:lo + step])), dtype='<f4')
            assert part.shape[1] == width
            f.write(part.tobytes())
            f.flush()
            os.fsync(f.fileno())


def compress_folder(path):
    """One-hot files are almost all zeros; Windows folder compression keeps them about eight times smaller on disk."""
    os.makedirs(path, exist_ok=True)
    if os.name == 'nt':
        subprocess.run(['compact', '/c', '/q', os.path.abspath(path)], capture_output=True)


def write_bank(d, X, y, idx, fn, width, rng):
    """Training rows, a small monitoring copy of training rows, and the empty folds the loaders expect."""
    os.makedirs(d, exist_ok=True)
    write_rows(os.path.join(d, 'train_X.npy'), X, fn, width)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pick = np.sort(np.r_[rng.permutation(pos)[:MONITOR // 10], rng.permutation(neg)[:MONITOR - MONITOR // 10]])
    save = lambda name, Xs, ys, ii: [np.save(os.path.join(d, f'{name}_{k}.npy'), v) for k, v in (('X', Xs), ('y', ys), ('idx', ii))]
    np.save(os.path.join(d, 'train_y.npy'), y.astype(np.int64))
    np.save(os.path.join(d, 'train_idx.npy'), idx.astype(np.int64))
    save('validation', fn(np.asarray(X[pick])).astype(np.float32), y[pick].astype(np.int64), idx[pick].astype(np.int64))
    for name in ('test', 'calibration'):
        save(name, np.zeros((0, width), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64))


def write_sealed(ds, split, X, y, idx, bank):
    d = sealed_dir(ds, split)
    os.makedirs(os.path.join(d, 'labels'), exist_ok=True)
    for k, v in (('X', X.astype(np.float32)), ('idx', idx.astype(np.int64)), ('bank', bank.astype(np.int64))):
        np.save(os.path.join(d, f'eval_{k}.npy'), v)
    np.save(os.path.join(d, 'labels', 'eval_y.npy'), y.astype(np.int64))


def write_meta(d, width, **kw):
    with open(os.path.join(d, 'meta.json'), 'w') as f:
        json.dump(dict(n_features=int(width), n_clients=5, **kw), f, indent=1)


# --------------------------------------------------------------------------- prepare

def prepare_ecc():
    df = pd.read_csv(ECC_CSV)
    n_file = len(df)
    df = df.sort_values('Time', kind='stable')
    df = df[~df.duplicated(subset=ECC_X, keep='first')]
    idx, y, t = df.index.to_numpy(), df['Class'].to_numpy(), df['Time'].to_numpy()
    X = df[ECC_X].to_numpy(np.float64)
    cols = np.arange(len(ECC_X))
    roles = {}
    for k, (tr, ev) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SPLIT_SEED).split(X, y)):
        roles[f'cv{k}'] = (tr, ev)
    roles['day'] = (np.flatnonzero(t < 86400), np.flatnonzero(t >= 86400))
    rec = {'source_sha256': bs.bp.file_sha256(ECC_CSV), 'rows_in_file': n_file, 'rows_kept': len(df), 'frauds_kept': int(y.sum()),
           'binned_columns': ECC_X, 'widths': {'raw': len(ECC_X), 'bin': len(ECC_X) * BINS}, 'train': {}}
    for split, (tr, ev) in roles.items():
        power = PowerTransformer(method='yeo-johnson', standardize=True).fit(X[tr])
        f = lambda Z: np.clip(power.transform(Z), -LIMIT, LIMIT).astype(np.float32)
        Xtr, rng = f(X[tr]), np.random.default_rng([SPLIT_SEED, 7])
        bank = np.empty(len(tr), np.int64)                          # five equal random banks, stratified by class
        for c in (0, 1):
            at = rng.permutation(np.flatnonzero(y[tr] == c))
            bank[at] = np.arange(len(at)) % 5
        for view in ('raw', 'bin'):
            d = view_dir('ecc', split, view)
            compress_folder(d)
            for b in BANKS:
                m = np.flatnonzero(bank == b)
                write_bank(os.path.join(d, 'banks', f'bank_{b}'), Xtr[m], y[tr][m], idx[tr][m],
                           (lambda Z: binned(Z, cols)) if view == 'bin' else (lambda Z: Z), rec['widths'][view], np.random.default_rng([SPLIT_SEED, b]))
            write_meta(d, rec['widths'][view], dataset='European Credit Card (ULB)', split=split, view=view)
        write_sealed('ecc', split, f(X[ev]), y[ev], idx[ev], np.zeros(len(ev)))
        rec['train'][split] = {b: {'rows': int((bank == b).sum()), 'frauds': int(y[tr][bank == b].sum())} for b in BANKS}
        rec['train'][split]['scoring_rows'] = int(len(ev))
        log(f'ecc {split}: {len(tr):,} training rows, {len(ev):,} scoring rows')
    return rec


def prepare_ieee():
    """Reads each bank's training and validation fold and nothing else of the IEEE-CIS data."""
    src = lambda b, fold, k: os.path.join(IEEE_SRC, 'banks', f'bank_{b}', f'{fold}_{k}.npy')
    names = load_json(os.path.join(IEEE_SRC, 'meta.json'))['feature_names']
    Xs = {b: np.load(src(b, 'train', 'X'), mmap_mode='r') for b in BANKS}
    distinct = [set() for _ in names]                               # features only, no label
    for b in BANKS:
        for lo in range(0, len(Xs[b]), 40000):
            chunk = np.asarray(Xs[b][lo:lo + 40000])
            for j, seen in enumerate(distinct):
                if len(seen) <= MIN_DISTINCT:
                    seen.update(np.unique(chunk[:, j]).tolist())
    cols = np.array([j for j, seen in enumerate(distinct) if len(seen) > MIN_DISTINCT])
    modes, shares = [], []
    for j in cols:                                                  # most common stored value over the pooled training rows
        v, n = np.unique(np.concatenate([np.asarray(Xs[b][:, j]) for b in BANKS]), return_counts=True)
        modes.append(float(v[n.argmax()]))
        shares.append(float(n.max() / n.sum()))
    clip = lambda Z: np.clip(Z, -LIMIT, LIMIT)
    widths = {'asis': len(names), 'raw': len(names), 'spike': len(names) + len(cols), 'bin': len(names) - len(cols) + len(cols) * BINS}
    views = {'asis': lambda Z: Z, 'raw': clip, 'spike': lambda Z: with_spikes(Z, cols, modes), 'bin': lambda Z: binned(clip(Z), cols)}
    rec = {'binned_columns': [names[j] for j in cols], 'binned_index': cols.tolist(), 'modal_values': modes, 'modal_shares': shares, 'widths': widths, 'train': {'val': {}},
           'binned_with_missing_flag': [names[j] for j in cols if f'{names[j]}_missing' in names]}
    for view, fn in views.items():
        d = view_dir('ieee', 'val', view)
        compress_folder(d)
        for b in BANKS:
            y, idx = np.load(src(b, 'train', 'y')), np.load(src(b, 'train', 'idx'))
            write_bank(os.path.join(d, 'banks', f'bank_{b}'), Xs[b], y, idx, fn, widths[view], np.random.default_rng([SPLIT_SEED, b]))
            rec['train']['val'][b] = {'rows': int(len(y)), 'frauds': int(y.sum())}
        write_meta(d, widths[view], dataset='IEEE-CIS, training folds only', split='val', view=view)
        log(f'ieee {view}: {widths[view]} inputs')
    V = {k: [np.load(src(b, 'validation', k)) for b in BANKS] for k in ('X', 'y', 'idx')}
    write_sealed('ieee', 'val', np.concatenate(V['X']), np.concatenate(V['y']), np.concatenate(V['idx']),
                 np.concatenate([np.full(len(v), b) for b, v in zip(BANKS, V['y'])]))
    rec['train']['val']['scoring_rows'] = int(sum(len(v) for v in V['y']))
    return rec


def prepare(args):
    path = os.path.join(root(args.dataset), 'prepared.json')
    if os.path.exists(path):
        raise SystemExit(f'{path} exists: the folds are already built')
    save_json(path, {'ecc': prepare_ecc, 'ieee': prepare_ieee}[args.dataset]())
    log(f'{args.dataset}: prepared')


# --------------------------------------------------------------------------- federated runs

def jobs(ds):
    st, out = STUDY[ds], []
    for s in st['seeds']:
        arms = st['primary'] + ((st['alternatives'] + st['fedbin_alternatives']) if s in st['alt_seeds'] else ()) + (st['noprivacy'] if s in st['np_seeds'] else ())
        out += [(split, arm, s) for split in st['splits'] for arm in arms]
        out += [('day', arm, s) for arm in st['primary'] if s in st['time_seeds']]
    return out


def run_dir(ds, split, arm, seed):
    return os.path.join(OUT, ds, 'federated', split, arm, f'seed_{seed}')


def done(ds, split, arm, seed):
    return os.path.exists(os.path.join(run_dir(ds, split, arm, seed), 'summary.json'))


def one(args):
    """One federation, in its own process. Reads training rows only."""
    from _common import Logger
    from src.federated.flower_engine import run_flower
    logging.getLogger('flwr').setLevel(logging.WARNING)
    a, d = ARMS[args.arm], run_dir(args.dataset, args.split, args.arm, args.seed)
    cfg = bs.fed_cfg(dict(model=a['model'], batch=a['batch'], lr=a['lr'], rounds=a['rounds']), private=a['private'])
    cfg['name'], cfg['protocol'], cfg['data'] = args.arm, 'real_data', {'processed_dir': view_dir(args.dataset, args.split, a['view'])}
    assert cfg['dp']['target_epsilon'] == EPS and cfg['dp']['delta'] == DELTA and cfg['dp']['max_grad_norm'] == CLIP
    os.makedirs(d, exist_ok=True)
    run_flower(cfg, args.seed, os.path.dirname(os.path.dirname(d)), actors=3, threads=1, log=Logger(os.path.join(d, 'run.log')),
               federated_eval=False, secure_agg=True, audit=False, score_holdout=False)


def queue(args):
    ds = args.dataset
    write_protocol_json(ds)
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    env = dict(os.environ, PYTHONUTF8='1', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    todo = jobs(ds)
    for i, (split, arm, s) in enumerate(todo, 1):
        for attempt in range(TRIES):
            if done(ds, split, arm, s):
                break
            mb.wait_for_mains()
            t0 = time.time()
            with open(os.path.join(OUT, 'logs', f'{ds}_{split}_{arm}_s{s}.log'), 'a', encoding='utf-8') as out:
                p = subprocess.Popen([sys.executable, '-u', os.path.abspath(__file__), 'one', '--dataset', ds, '--split', split, '--arm', arm,
                                      '--seed', str(s)], env=env, stdout=out, stderr=subprocess.STDOUT)
                try:
                    p.wait(TIMEOUT)
                except subprocess.TimeoutExpired:
                    subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], capture_output=True)
                    p.wait()
            log(f'{ds} {i}/{len(todo)} {split} {arm} seed {s}: ' + (f'done in {time.time() - t0:.0f} s' if done(ds, split, arm, s)
                                                                    else f'attempt {attempt + 1} did not finish (exit {p.returncode})'))
        else:
            if not done(ds, split, arm, s):
                raise SystemExit(f'{split} {arm} seed {s} failed {TRIES} times')
    log(f'{ds}: all {len(todo)} runs finished')


# --------------------------------------------------------------------------- scores (no labels)

def score_path(ds, split, arm, seed):
    return os.path.join(OUT, ds, 'scores', split, f'{arm}_s{seed}.npy')


def eval_view(ds, split, view):
    X = np.load(os.path.join(sealed_dir(ds, split), 'eval_X.npy'))
    if view == 'asis':
        return X
    if view == 'spike':
        rec = load_json(os.path.join(root(ds), 'prepared.json'))
        return with_spikes(X, rec['binned_index'], rec['modal_values'])
    X = np.clip(X, -LIMIT, LIMIT)
    return X if view == 'raw' else binned(X, binned_index(ds))


def binned_index(ds):
    return np.arange(len(ECC_X)) if ds == 'ecc' else np.array(load_json(os.path.join(root(ds), 'prepared.json'))['binned_index'])


def score(args):
    """Every model's logits on the scoring rows. No label of those rows is opened."""
    ds = args.dataset
    for split in splits(ds):
        os.makedirs(os.path.join(OUT, ds, 'scores', split), exist_ok=True)
        todo = [(a, s) for sp, a, s in jobs(ds) if sp == split and not os.path.exists(score_path(ds, split, a, s))]
        for view in sorted({ARMS[a]['view'] for a, _ in todo}):
            X = eval_view(ds, split, view)
            for a, s in [j for j in todo if ARMS[j[0]]['view'] == view]:
                m = load_global_model(run_dir(ds, split, a, s), X.shape[1], model=ARMS[a]['model'])
                np.save(score_path(ds, split, a, s), logit(bs.fb.proba(m, X)).astype(np.float32))
        if not os.path.exists(score_path(ds, split, 'pooled_tree', 0)):         # the ceiling, no privacy
            d = [os.path.join(view_dir(ds, split, 'raw'), 'banks', f'bank_{b}') for b in BANKS]
            tree, _ = bs.train_np_tree(0, np.concatenate([np.load(os.path.join(p, 'train_X.npy')) for p in d]),
                                       np.concatenate([np.load(os.path.join(p, 'train_y.npy')) for p in d]), TREE)
            np.save(score_path(ds, split, 'pooled_tree', 0), logit(bs.fb.proba(tree, eval_view(ds, split, 'raw'))).astype(np.float32))
        log(f'{ds} {split}: scores stored')


# --------------------------------------------------------------------------- protocol record and checks

def folds_sha(ds):
    import hashlib
    h = hashlib.sha256()
    for split in splits(ds):
        for b in BANKS:
            h.update(np.load(os.path.join(view_dir(ds, split, 'raw'), 'banks', f'bank_{b}', 'train_idx.npy')).tobytes())
        h.update(np.load(os.path.join(sealed_dir(ds, split), 'eval_idx.npy')).tobytes())
    return h.hexdigest()


def record_path(ds):
    return os.path.join(OUT, ds, 'protocol.json')


def write_protocol_json(ds):
    if os.path.exists(record_path(ds)):
        return
    from _common import code_fingerprint
    os.makedirs(os.path.join(OUT, ds), exist_ok=True)
    save_json(record_path(ds), {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': script_sha(os.path.abspath(__file__)),
                                'protocol_sha256': script_sha(os.path.join('results', 'final', 'protocol_real_data', 'PROTOCOL.md')),
                                'helper_sha256': {m.__name__: script_sha(m.__file__) for m in (bs, mb, mb.bb)}, 'training_code_sha256': code_fingerprint()[0],
                                'folds_sha256': folds_sha(ds), 'arms': {a: ARMS[a] for a in sorted({j[1] for j in jobs(ds)})}, 'study': STUDY[ds],
                                'epsilon': EPS, 'delta': DELTA, 'max_grad_norm': CLIP, 'bins': BINS, 'range': LIMIT, 'min_gain': MIN_GAIN,
                                'interval_level': LEVEL, 'bootstrap': N_BOOT, 'tree': TREE})


def label_readers():
    """(functions that call the scoring-label accessor, functions that name the labels folder)."""
    tree = ast.parse(open(os.path.abspath(__file__), encoding='utf-8').read())
    callers, holders = set(), set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'sealed_labels_real':
                callers.add(fn.name)
            if isinstance(n, ast.Constant) and n.value == 'labels':
                holders.add(fn.name)
    return sorted(callers), sorted(holders)


def check_folds(ds, split):
    """(no scoring row among the training rows, empty folds empty, same rows in every view, bins equal the fixed transform)."""
    ev = np.load(os.path.join(sealed_dir(ds, split), 'eval_idx.npy'))
    views = ('raw', 'bin') + (('asis', 'spike') if ds == 'ieee' else ())
    path = lambda view, b, f: os.path.join(view_dir(ds, split, view), 'banks', f'bank_{b}', f)
    tr = np.concatenate([np.load(path('raw', b, 'train_idx.npy')) for b in BANKS])
    apart = len(np.intersect1d(tr, ev)) == 0 and len(np.unique(tr)) == len(tr) and len(np.unique(ev)) == len(ev)
    empty = all(len(np.load(path(v, b, f'{f}_y.npy'))) == 0 for v in views for b in BANKS for f in ('test', 'calibration'))
    empty &= not glob.glob(os.path.join(root(ds), '**', 'holdout*'), recursive=True)
    same = all(np.array_equal(np.load(path('raw', b, f'{f}_{k}.npy')), np.load(path(v, b, f'{f}_{k}.npy')))
               for v in views for b in BANKS for f in ('train', 'validation') for k in ('y', 'idx'))
    same &= all(np.isin(np.load(path('raw', b, 'validation_idx.npy')), np.load(path('raw', b, 'train_idx.npy'))).all() for b in BANKS)
    cols, ok = binned_index(ds), True
    for b in BANKS:
        raw, got = (np.load(path(v, b, 'train_X.npy'), mmap_mode='r') for v in ('raw', 'bin'))
        ok &= bool(np.abs(raw).max() <= LIMIT)
        for lo in range(0, len(raw), 20000):
            B = np.asarray(got[lo:lo + 20000])
            ok &= np.array_equal(B, binned(raw[lo:lo + 20000], cols)) and bool((B[:, :len(cols) * BINS].sum(1) == len(cols)).all())
    if ds == 'ieee':
        rec = load_json(os.path.join(root(ds), 'prepared.json'))
        for b in BANKS:
            asis, raw, sp = (np.load(path(v, b, 'train_X.npy'), mmap_mode='r') for v in ('asis', 'raw', 'spike'))
            for lo in range(0, len(asis), 20000):
                ok &= np.array_equal(np.asarray(sp[lo:lo + 20000]), with_spikes(asis[lo:lo + 20000], rec['binned_index'], rec['modal_values']))
                ok &= np.array_equal(np.asarray(raw[lo:lo + 20000]), np.clip(asis[lo:lo + 20000], -LIMIT, LIMIT))
    return apart, empty, same, ok


def check_run(ds, split, arm, s):
    d, a = run_dir(ds, split, arm, s), ARMS[arm]
    if not done(ds, split, arm, s):
        return False, 'missing'
    summ, priv, hist = (load_json(os.path.join(d, f)) for f in ('summary.json', 'privacy.json', 'history.json'))
    ok = summ['rounds'] == a['rounds'] and summ['model'] == a['model'] and summ.get('holdout_scored') is False and not os.path.exists(os.path.join(d, 'holdout.json'))
    ok &= os.path.normpath(summ['data_dir']) == os.path.normpath(view_dir(ds, split, a['view']))
    c = hist['config']
    ok &= c['fl']['lr'] == a['lr'] and c['fl']['batch_size'] == a['batch'] and bool(c['dp']['private']) == a['private']
    ok &= all(h.get('secure_aggregation') and int(h['secure_aggregation']['clipped_values']) == 0 for h in hist['history'][1:])
    e_max = float('nan')
    if a['private']:
        eps = []
        for pc in priv['per_client']:
            acc = RDPAccountant()
            acc.history = [(pc['sigma'], pc['q'], pc['steps'])]
            eps.append(float(acc.get_epsilon(delta=DELTA)))
            ok &= abs(eps[-1] - pc['epsilon']) < 1e-6
        e_max = max(eps)
        ok &= e_max <= EPS + 1e-9 and len(eps) == 5 and summ['max_grad_norm'] == CLIP and summ['delta'] == DELTA
    return bool(ok), e_max


def verify(args):
    ds, P, rows = args.dataset, load_json(record_path(args.dataset)), []

    def chk(name, ok, detail=''):
        rows.append({'check': name, 'ok': bool(ok), 'detail': str(detail)})
        if not ok or len(rows) <= 12:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail != '' else ''))

    from _common import code_fingerprint
    chk('script unchanged since the first run', script_sha(os.path.abspath(__file__)) == P['script_sha256'])
    chk('protocol text unchanged since the first run', script_sha(os.path.join('results', 'final', 'protocol_real_data', 'PROTOCOL.md')) == P['protocol_sha256'])
    chk('imported study code unchanged since the first run', all(script_sha(m.__file__) == P['helper_sha256'][m.__name__] for m in (bs, mb, mb.bb)))
    chk('training code unchanged since the first run', code_fingerprint()[0] == P['training_code_sha256'])
    chk('folds unchanged since the first run', folds_sha(ds) == P['folds_sha256'])
    sb = load_json(os.path.join('results', 'final', 'protocol_baf', 'selection.json'))['fed']['config']
    sf = load_json(os.path.join('results', 'final', 'protocol_baf_binned', 'selection.json'))['fedbin']['config']
    same = lambda arm, c: (ARMS[arm]['batch'], ARMS[arm]['lr'], ARMS[arm]['rounds']) == (c['batch'], c['lr'], c['rounds'])
    chk('frozen settings equal the BAF selections', same('mlp', sb) and same('fedbin', sf) and same('lr', sf) and sf['bins'] == BINS and sb['model'] == MLP)
    callers, holders = label_readers()
    chk('scoring labels are opened by the analysis only', callers == ['analyse'] and holders == ['label_readers', 'sealed_labels_real', 'write_sealed'], (callers, holders))
    chk('no scoring label had been opened and no result existed before this verification',
        not any(os.path.exists(os.path.join(OUT, ds, f)) for f in ('LABELS_READ.json', 'results.json')))
    for split in splits(ds):
        for name, ok in zip(('no scoring row is a training row, no row repeats', 'no test, calibration or hold-out rows in the federation folders',
                             'every view holds the same rows and labels', 'every encoding equals its fixed transform, one bin per binned input'), check_folds(ds, split)):
            chk(f'{split}: {name}', ok)
    if ds == 'ecc':
        ev = [np.load(os.path.join(sealed_dir(ds, sp), 'eval_idx.npy')) for sp in CV]
        rec = load_json(os.path.join(root(ds), 'prepared.json'))
        chk('every kept row is scored exactly once across the five folds', len(np.unique(np.concatenate(ev))) == sum(map(len, ev)) == rec['rows_kept'])
        df = pd.read_csv(ECC_CSV, usecols=ECC_X)
        chk('no two kept rows share their 29 inputs', not df.loc[np.concatenate(ev)].duplicated().any())
    with ThreadPoolExecutor(6) as pool:
        for (split, arm, s), (ok, e) in zip(jobs(ds), pool.map(lambda j: check_run(ds, *j), jobs(ds))):
            chk(f'{split} {arm} seed {s}: complete, stated settings, epsilon recomputed at most 3, secure aggregation without clipping, no hold-out', ok, e)
    chk('scores stored for every run and the ceiling', all(os.path.exists(score_path(ds, *j)) for j in jobs(ds) + [(sp, 'pooled_tree', 0) for sp in splits(ds)]))
    failed = [r for r in rows if not r['ok']]
    save_json(os.path.join(OUT, ds, 'VERIFICATION.json'), {'checks': rows, 'failed': failed})
    print(f'{len(rows) - len(failed)}/{len(rows)} checks passed')
    sys.exit(1 if failed else 0)


# --------------------------------------------------------------------------- analysis

def reading(C, above):
    """First row that applies, in the protocol's order. `above`: FedBin is above every alternative of that model family."""
    lo, hi = C['lr']['interval']
    b, m = C['lr']['passes'] and above['lr'], C['mlp']['passes'] and above['mlp']
    if b and m:
        return 'gain over the unbinned model and over the benchmark network'
    if b:
        return 'binning helps, but the benchmark network is not beaten'
    if m:
        return 'only the benchmark network is beaten, and the bins are not shown to be the reason'
    if C['lr']['passes']:
        return 'binning helps at the frozen schedule only; a better-scheduled unbinned model does as well'
    if hi < 0:
        return 'binning hurts'
    return 'no gain of 0.02 from binning' if hi < MIN_GAIN else 'inconclusive'


def analyse(args):
    ds, st = args.dataset, STUDY[args.dataset]
    V = load_json(os.path.join(OUT, ds, 'VERIFICATION.json'))
    if V['failed']:
        raise SystemExit('verification has failed checks; fix them before reading results')
    mark = os.path.join(OUT, ds, 'LABELS_READ.json')
    if os.path.exists(mark) or os.path.exists(os.path.join(OUT, ds, 'results.json')):
        raise SystemExit('the scoring labels have already been opened once; the analysis is not run again')
    save_json(mark, {'opened': time.strftime('%Y-%m-%d %H:%M:%S')})
    Y = {sp: sealed_labels_real(ds, sp) for sp in splits(ds)}
    bank = {sp: np.load(os.path.join(sealed_dir(ds, sp), 'eval_bank.npy')) for sp in splits(ds)}
    Z = lambda sp, arm, s: np.load(score_path(ds, sp, arm, s))
    cv, seeds = st['splits'], st['seeds']
    ap = {(arm, s): float(np.mean([AP(Y[sp], Z(sp, arm, s)) for sp in cv])) for sp0, arm, s in jobs(ds) if sp0 == cv[0]}
    mean = lambda arm, ss=seeds: float(np.mean([ap[arm, s] for s in ss]))
    strata = {sp: [np.flatnonzero((bank[sp] == b) & (Y[sp] == k)) for b in np.unique(bank[sp]) for k in (0, 1)] for sp in cv}
    fast = {(sp, arm, s): mb.weighted_ap(Y[sp], Z(sp, arm, s)) for sp in cv for arm in st['primary'] for s in seeds}

    def draw(i):                                                    # rows within fold (or bank) and class, nested over seeds
        rng = np.random.default_rng([SPLIT_SEED, i])
        pick, n = np.unique(rng.choice(seeds, len(seeds)), return_counts=True)
        W = {}
        for sp in cv:
            W[sp] = np.zeros(len(Y[sp]))
            for ix in strata[sp]:
                W[sp][ix] = np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix))
        return {a: np.average([np.mean([fast[sp, a, s](W[sp]) for sp in cv]) for s in pick], weights=n) for a in st['primary']}

    with ThreadPoolExecutor(6) as pool:
        boots = list(pool.map(draw, range(N_BOOT)))
    C = {}
    for k in st['primary'][1:]:
        d = np.array([ap['fedbin', s] - ap[k, s] for s in seeds])
        b = np.array([m['fedbin'] - m[k] for m in boots])
        r = {'mean': float(d.mean()), 'per_seed': d.tolist(), 'wins': int((d > 0).sum()), 'losses': int((d < 0).sum()), 'sign_flip_p': bs.fb.sign_flip_p(d),
             'interval': [float(np.quantile(b, (1 - LEVEL) / 2)), float(np.quantile(b, (1 + LEVEL) / 2))]}
        r['passes'] = bool(r['mean'] >= MIN_GAIN and r['sign_flip_p'] <= ALPHA and r['interval'][0] > 0) if ds == 'ecc' else None
        C[k] = r
    ss, fam = st['alt_seeds'], lambda a: 'mlp' if ARMS[a]['model'] == MLP else 'lr'
    fb_alt, alts = mean('fedbin', ss), {a: mean(a, ss) for a in st['alternatives']}          # alternatives and FedBin on the same seeds
    above = {f: all(fb_alt > v for a, v in alts.items() if fam(a) == f) for f in ('lr', 'mlp')}
    R = {'dataset': ds, 'contrasts': C, 'reading': reading(C, above) if ds == 'ecc' else 'exploratory: estimates only, no verdict',
         'alternatives_on_shared_seeds': {'seeds': ss, 'fedbin': fb_alt, **alts}, 'fedbin_above_every_alternative': above,
         'interval_level': LEVEL, 'min_gain': MIN_GAIN, 'scoring': {sp: {'rows': int(len(Y[sp])), 'frauds': int(Y[sp].sum())} for sp in splits(ds)}}

    def describe(arm, ss, sps):
        out = {'ap': [], 'auc': [], 'top0.2%': [], 'top2%': []}
        for s in ss:
            zs = {sp: Z(sp, arm, s) for sp in sps}
            out['ap'].append(np.mean([AP(Y[sp], zs[sp]) for sp in sps]))
            out['auc'].append(np.mean([roc_auc_score(Y[sp], zs[sp]) for sp in sps]))
            for frac, key in ((0.002, 'top0.2%'), (0.02, 'top2%')):
                out[key].append(sum(Y[sp][np.argsort(-zs[sp], kind='stable')[:int(frac * len(Y[sp]))]].sum() for sp in sps))
        return {k: float(np.mean(v)) for k, v in out.items()} | {'ap_sd': float(np.std(out['ap'], ddof=1)) if len(ss) > 1 else None, 'seeds': len(ss)}

    R['arms'] = {a: describe(a, seeds, cv) for a in st['primary']} | {a: describe(a, ss, cv) for a in st['alternatives'] + st['fedbin_alternatives']} | \
                {a: describe(a, st['np_seeds'], cv) for a in st['noprivacy']}
    R['arms']['pooled_tree'] = describe('pooled_tree', (0,), cv)
    gap = R['arms']['pooled_tree']['ap'] - R['arms']['lr']['ap']
    R['share_of_gap_to_trees_closed'] = (R['arms']['fedbin']['ap'] - R['arms']['lr']['ap']) / gap if gap > 0 else None
    if st['time_seeds']:
        R['time_check'] = {a: describe(a, st['time_seeds'], ('day',)) for a in st['primary']} | {'pooled_tree': describe('pooled_tree', (0,), ('day',))}
        R['time_check_agrees'] = bool(np.sign(R['time_check']['fedbin']['ap'] - R['time_check']['lr']['ap']) == np.sign(C['lr']['mean']))
    if ds == 'ieee':
        R['per_bank_ap'] = {a: {int(b): float(np.mean([AP(Y['val'][bank['val'] == b], Z('val', a, s)[bank['val'] == b]) for s in seeds])) for b in BANKS} for a in st['primary']}
    save_json(os.path.join(OUT, ds, 'results.json'), R)
    label = {'fedbin': '**FedBin** (binned logistic regression)', 'lr': 'Logistic regression, unbinned', 'mlp': 'Neural network (BAF benchmark setting)',
             'lr_spike': 'Logistic regression plus a most-common-value flag (spike control)',
             'ieee_bench': "Neural network (this project's IEEE-CIS setting, unclipped inputs)", 'pooled_tree': 'Pooled trees, no privacy (ceiling)'}
    title = {'ecc': 'European Credit Card (confirmatory)', 'ieee': 'IEEE-CIS validation folds (exploratory)'}[ds]
    tot = {k: sum(R['scoring'][sp][k] for sp in cv) for k in ('rows', 'frauds')}
    row = lambda a, v: f"| {label.get(a, a)} | {v['ap']:.4f} | {'' if v['ap_sd'] is None else format(v['ap_sd'], '.4f')} | {v['auc']:.4f} | {v['top0.2%']:.1f} | {v['top2%']:.1f} | {v['seeds']} |"
    head = ['| Model | AP | SD over seeds | ROC-AUC | Frauds in top 0.2% | Frauds in top 2% | Seeds |', '|---|---|---|---|---|---|---|']
    L = [f'# FedBin on real data: {title}', '', f"Protocol: `../PROTOCOL.md`. {len(V['checks'])}/{len(V['checks'])} checks passed before any scoring label was opened. "
         f"{tot['rows']:,} scoring rows, {tot['frauds']:,} frauds.", '', f"**Reading under the protocol: {R['reading']}.**" + ('' if R.get('time_check_agrees', True) else ' **The day-1 to day-2 check points the other way.**'), '',
         f'| FedBin minus | Mean AP | Wins / losses | Sign-flip p | {100 * LEVEL:.1f}% interval, rows and seeds | Passes (at least {MIN_GAIN}) |', '|---|---|---|---|---|---|']
    L += [f"| {label[k]} | {r['mean']:+.4f} | {r['wins']} / {r['losses']} | {format(r['sign_flip_p'], '.4f') if ds == 'ecc' else 'not tested'} | [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | {'not tested' if r['passes'] is None else 'yes' if r['passes'] else 'no'} |" for k, r in C.items()]
    L += ['', f"Against the unbinned alternatives, on the same seeds {ss}: FedBin {fb_alt:.4f}; " + ', '.join(f'{a} {v:.4f}' for a, v in alts.items()) +
          f". FedBin is {'above' if above['lr'] else 'not above'} every logistic regression alternative and {'above' if above['mlp'] else 'not above'} every network alternative.", '',
          'Share of the gap between the unbinned model and the non-private trees that FedBin closes: ' +
          ('not defined' if R['share_of_gap_to_trees_closed'] is None else f"{100 * R['share_of_gap_to_trees_closed']:.0f}%") + '.', '',
          '## All models', ''] + head + [row(a, v) for a, v in R['arms'].items()]
    if 'time_check' in R:
        L += ['', '## Time check: trained on day 1, scored on day 2 (descriptive)', ''] + head + [row(a, v) for a, v in R['time_check'].items()]
    if 'per_bank_ap' in R:
        L += ['', '## AP per bank (descriptive)', '', '| Model | ' + ' | '.join(f'Bank {b}' for b in BANKS) + ' |', '|---|' + '---|' * 5]
        L += [f'| {label[a]} | ' + ' | '.join(f'{v[b]:.4f}' for b in BANKS) + ' |' for a, v in R['per_bank_ap'].items()]
    with open(os.path.join(OUT, ds, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['prepare', 'queue', 'one', 'score', 'verify', 'analyse'])
    ap_.add_argument('--dataset', choices=list(STUDY), required=True)
    ap_.add_argument('--split')
    ap_.add_argument('--arm', choices=list(ARMS))
    ap_.add_argument('--seed', type=int)
    a_ = ap_.parse_args()
    torch.set_num_threads(1)
    if a_.command == 'queue':
        try:
            from keep_awake import keep_awake
            keep_awake()
        except Exception:
            pass
    globals()[a_.command](a_)
