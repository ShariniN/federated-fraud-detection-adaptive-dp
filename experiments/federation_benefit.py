# -*- coding: utf-8 -*-
"""Federation benefit: is a bank better off in the DP federation than alone?

Protocol: results/final/protocol_federation_benefit/PROTOCOL.md (recorded before any run).

    python experiments/federation_benefit.py select  [--shard k/n]   # seeds 0-2, validation folds only
    python experiments/federation_benefit.py choose                  # apply the selection rule
    python experiments/federation_benefit.py confirm [--shard k/n]   # seeds 3-12: train, store scores
    python experiments/federation_benefit.py verify                  # checks before results are read
    python experiments/federation_benefit.py analyse                 # the pre-declared analysis

The federated models are the stored DP-FedAvg checkpoints; this script trains only models that a
bank builds alone. It reads each bank's training and validation folds, and (in `confirm`,
`verify` and `analyse` only) the test and calibration folds. It never opens the frozen
chronological test period: FOLDS below is the complete list of files it can load.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from itertools import product

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from opacus.accountants import RDPAccountant                                   # noqa: E402
from src.dp.accountant import calibrate_sigma, opacus_sample_rate, steps_per_epoch   # noqa: E402
from src.evaluation.metrics import predict_fraud_proba                          # noqa: E402
from src.federated.common import arrays_sha256                                  # noqa: E402
from src.federated.simulation import load_global_model                          # noqa: E402
from src.models import get_model                                                # noqa: E402
from src.training import class_weights, state_to_numpy, train_epochs            # noqa: E402
from src.utils import set_seed                                                  # noqa: E402

DATA = os.path.join('data', 'final', 'full')
OUT = os.path.join('results', 'final', 'protocol_federation_benefit')
FOLDS = ('train', 'validation', 'test', 'calibration')
DIM = 480
BANKS = (0, 1, 2, 3, 4)
SMALL = (0, 2, 3)
BIG = 4
SEL_SEEDS = (0, 1, 2)
CONF_SEEDS = tuple(range(3, 13))
SWEEP_SIZES = (10_000, 30_000, 100_000)
EPS, DELTA, CLIP = 3.0, 1e-7, 1.0
MIN_GAIN = 0.03
N_BOOT = 2000
FOLD_HASH = 'cfc932094e5b6cf76907c6e225d74185fe03b35f2fcf60bee7f9553688cf8fc0'


def fed_dir(seed):
    if seed in SEL_SEEDS:
        return os.path.join('results', 'final', 'protocol_delta1e-7', 'federated', 'baseline_dp_fedavg', f'seed_{seed}')
    return os.path.join('results', 'final', 'protocol_pivot', 'confirmation', 'A_C1_lam0_eps3', f'seed_{seed}')


# Grids, fixed in the protocol.
NP_MLP_GRID = [dict(kind='np_mlp', batch=b, lr=lr, wd=wd, cw=cw)
               for b, lr, wd, cw in product((64, 256, 1024), (1e-3, 3e-3), (0.0, 1e-4), (False, True))]
NP_TREE_GRID = [dict(kind='np_tree', lr=0.1, leaves=31), dict(kind='np_tree', lr=0.05, leaves=15)]
DP_GRID = [dict(kind='dp', model=m, batch=b, epochs=e, lr=lr)
           for m, b, e, lr in product(('fraud_mlp', 'lr'), (256, 1024), (5, 10, 20), (1e-3, 3e-3))]
DP_SAME = dict(kind='dp', model='fraud_mlp', batch=1024, epochs=20, lr=1e-3)


def cfg_id(c):
    return '_'.join(f'{k}-{v}' for k, v in c.items())


# --------------------------------------------------------------------------- data

def fold(bank, name):
    assert name in FOLDS, name
    d = os.path.join(DATA, 'banks', f'bank_{bank}')
    return np.load(os.path.join(d, f'{name}_X.npy'), mmap_mode='r'), np.load(os.path.join(d, f'{name}_y.npy'))


def eval_rows(bank):
    """A bank's evaluation rows: its test fold followed by its calibration fold."""
    Xt, yt = fold(bank, 'test')
    Xc, yc = fold(bank, 'calibration')
    return np.concatenate([np.asarray(Xt), np.asarray(Xc)]), np.concatenate([yt, yc]), len(yt)


# --------------------------------------------------------------------------- training

def init_model(kind, seed):
    set_seed(seed)                    # the same seeded initial weights as the federated run of this seed
    return get_model(kind, DIM)


def train_np_mlp(seed, bank, X, y, Xv, yv, c, max_epochs=60, patience=5):
    model = init_model('fraud_mlp', seed)
    init_hash = arrays_sha256(state_to_numpy(model))
    torch.manual_seed(seed * 100003 + bank * 1009 + 17)
    gen = torch.Generator().manual_seed(seed * 100003 + bank * 1009 + 29)
    Xt, yt = torch.as_tensor(np.asarray(X), dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=c['lr'], weight_decay=c['wd'])
    crit = torch.nn.CrossEntropyLoss(weight=class_weights(y) if c['cw'] else None)
    n, best_ap, best_state, best_epoch, bad = len(yt), -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for lo in range(0, n, c['batch']):
            idx = perm[lo:lo + c['batch']]
            opt.zero_grad()
            crit(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        ap = float(average_precision_score(yv, predict_fraud_proba(model, Xv)))
        if ap > best_ap + 1e-6:
            best_ap, best_epoch, bad = ap, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {'validation_ap': best_ap, 'epochs': best_epoch, 'initial_sha256': init_hash}


def train_np_tree(seed, X, y, c):
    m = HistGradientBoostingClassifier(learning_rate=c['lr'], max_leaf_nodes=c['leaves'], max_iter=500,
                                       early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                       random_state=seed)
    m.fit(np.asarray(X), y)
    return m, {'iterations': int(m.n_iter_)}


def train_dp(seed, bank, X, y, c):
    n = len(y)
    sigma = calibrate_sigma(EPS, DELTA, n, c['batch'], c['epochs'])
    model = init_model(c['model'], seed)
    init_hash = arrays_sha256(state_to_numpy(model))
    acc = RDPAccountant()
    s = seed * 100003 + bank * 1009 + c['epochs'] * 31 + c['batch']
    torch.manual_seed(s)
    stats = train_epochs(model, np.asarray(X), y, epochs=c['epochs'], batch_size=c['batch'], lr=c['lr'], sigma=sigma,
                         max_grad_norm=CLIP, accountant=acc, generator=torch.Generator().manual_seed(s))
    return model, {'sigma': float(sigma), 'q': float(opacus_sample_rate(n, c['batch'])), 'steps': int(stats['steps']),
                   'expected_steps': int(steps_per_epoch(n, c['batch']) * c['epochs']), 'n_train': int(n),
                   'epsilon': float(acc.get_epsilon(delta=DELTA)), 'delta': DELTA, 'max_grad_norm': CLIP,
                   'initial_sha256': init_hash}


def proba(model, X):
    if isinstance(model, HistGradientBoostingClassifier):
        return model.predict_proba(np.asarray(X))[:, 1].astype(np.float32)
    return predict_fraud_proba(model, np.asarray(X))


def fit(c, seed, bank, X, y):
    """Train configuration c for one bank. Returns (model, info). Validation is used only for early stopping."""
    if c['kind'] == 'np_mlp':
        Xv, yv = fold(bank, 'validation')
        return train_np_mlp(seed, bank, X, y, np.asarray(Xv), yv, c)
    if c['kind'] == 'np_tree':
        return train_np_tree(seed, X, y, c)
    return train_dp(seed, bank, X, y, c)


# --------------------------------------------------------------------------- jobs

def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def shard(jobs, spec):
    if not spec:
        return jobs
    k, n = (int(x) for x in spec.split('/'))
    return jobs[k::n]


def select(args):
    """Seeds 0-2, small banks, every grid point. Reads training and validation folds only."""
    write_protocol_json()
    jobs = [(s, b, c) for s in SEL_SEEDS for b in SMALL for c in NP_TREE_GRID + NP_MLP_GRID + DP_GRID]
    for s, b, c in shard(jobs, args.shard):
        path = os.path.join(OUT, 'selection', f'{cfg_id(c)}__b{b}__s{s}.json')
        if os.path.exists(path):
            continue
        t0 = time.time()
        X, y = fold(b, 'train')
        model, info = fit(c, s, b, X, y)
        Xv, yv = fold(b, 'validation')
        ap = float(average_precision_score(yv, proba(model, Xv)))
        save_json(path, {'config': c, 'bank': b, 'seed': s, 'validation_ap': ap, 'info': info,
                         'seconds': round(time.time() - t0, 1)})
        log(f"select {cfg_id(c)} bank {b} seed {s}: validation AP {ap:.4f} ({time.time() - t0:.0f}s)")


def choose(args):
    """Selection rule: per arm, the configuration with the highest fraud-weighted mean validation AP
    over the three small banks, averaged over seeds 0-2."""
    w = {b: int(fold(b, 'validation')[1].sum()) for b in SMALL}
    table = {}
    for c in NP_TREE_GRID + NP_MLP_GRID + DP_GRID:
        per_seed = []
        for s in SEL_SEEDS:
            aps = {b: load_json(os.path.join(OUT, 'selection', f'{cfg_id(c)}__b{b}__s{s}.json'))['validation_ap'] for b in SMALL}
            per_seed.append(sum(w[b] * aps[b] for b in SMALL) / sum(w.values()))
        table[cfg_id(c)] = {'config': c, 'mean_validation_ap': float(np.mean(per_seed)), 'per_seed': per_seed}
    best = lambda kinds: max((v for v in table.values() if v['config']['kind'] in kinds), key=lambda v: v['mean_validation_ap'])
    sel = {'validation_fraud_weights': w, 'local_np': best(('np_mlp', 'np_tree')), 'local_dp': best(('dp',)),
           'local_dp_same': {'config': DP_SAME, 'mean_validation_ap': table[cfg_id(DP_SAME)]['mean_validation_ap']},
           'candidates': table}
    save_json(os.path.join(OUT, 'selection.json'), sel)
    for arm in ('local_np', 'local_dp', 'local_dp_same'):
        log(f"{arm}: {cfg_id(sel[arm]['config'])}  mean validation AP {sel[arm]['mean_validation_ap']:.4f}")


def confirm_jobs(sel):
    np_c, dp_c = sel['local_np']['config'], sel['local_dp']['config']
    jobs = []
    for s in CONF_SEEDS:
        jobs.append(('fed', None, None, s, None))
        for b in BANKS:
            jobs.append(('local_np', np_c, b, s, None))
            jobs.append(('local_dp_same', DP_SAME, b, s, None))
        for b in SMALL:
            jobs.append(('local_dp', dp_c, b, s, None))
        for size in SWEEP_SIZES:
            for arm, c in (('local_np', np_c), ('local_dp', dp_c), ('local_dp_same', DP_SAME)):
                jobs.append((arm, c, BIG, s, size))
    return jobs


def job_name(arm, bank, seed, size):
    return f"{arm}__b{bank}__s{seed}" + (f"__n{size}" if size else '') if arm != 'fed' else f"fed__s{seed}"


def confirm(args):
    """Seeds 3-12. Trains the selected local models and stores every model's scores on the evaluation
    rows. No evaluation metric is computed or printed here."""
    sel = load_json(os.path.join(OUT, 'selection.json'))
    for arm, c, b, s, size in shard(confirm_jobs(sel), args.shard):
        base = os.path.join(OUT, 'confirmation', job_name(arm, b, s, size))
        if os.path.exists(base + '.json'):
            continue
        t0 = time.time()
        scores, info = {}, {}
        if arm == 'fed':
            model = load_global_model(fed_dir(s), DIM)
            info = {'checkpoint': fed_dir(s).replace('\\', '/')}
            for k in BANKS:
                scores[f'b{k}'] = proba(model, eval_rows(k)[0])
        else:
            X, y = fold(b, 'train')
            if size:
                idx = np.sort(np.random.default_rng(s * 1000 + size).choice(len(y), size, replace=False))
                X, y = np.asarray(X)[idx], y[idx]
            model, info = fit(c, s, b, X, y)
            scores[f'b{b}'] = proba(model, eval_rows(b)[0])
            if arm == 'local_dp_same' and b == BIG and not size:          # BIG-DP: the largest bank's private model
                for k in SMALL:
                    scores[f'b{k}'] = proba(model, eval_rows(k)[0])
        os.makedirs(os.path.dirname(base), exist_ok=True)
        np.savez_compressed(base + '.npz', **scores)
        save_json(base + '.json', {'arm': arm, 'config': c, 'bank': b, 'seed': s, 'subsample': size, 'info': info,
                                   'n_train': None if arm == 'fed' else int(len(y)), 'seconds': round(time.time() - t0, 1)})
        log(f"confirm {job_name(arm, b, s, size)} done ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- protocol record and checks

def script_sha():
    with open(os.path.abspath(__file__), 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()


def write_protocol_json():
    path = os.path.join(OUT, 'protocol.json')
    if os.path.exists(path):
        return
    from _common import code_fingerprint, folds_fingerprint
    sha, n = code_fingerprint()
    save_json(path, {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': script_sha(), 'training_code_sha256': sha,
                     'training_code_files': n, 'folds_sha256': folds_fingerprint(DATA), 'data_dir': DATA.replace('\\', '/'),
                     'epsilon': EPS, 'delta': DELTA, 'max_grad_norm': CLIP, 'small_banks': SMALL, 'selection_seeds': SEL_SEEDS,
                     'confirmation_seeds': CONF_SEEDS, 'sweep_sizes': SWEEP_SIZES, 'min_gain': MIN_GAIN,
                     'grids': {'np_mlp': NP_MLP_GRID, 'np_tree': NP_TREE_GRID, 'dp': DP_GRID, 'dp_same': DP_SAME}})


def verify(args):
    from _common import folds_fingerprint
    P = load_json(os.path.join(OUT, 'protocol.json'))
    sel = load_json(os.path.join(OUT, 'selection.json'))
    rows = []

    def chk(name, ok, detail=''):
        rows.append({'check': name, 'ok': bool(ok), 'detail': str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))

    chk('fold hash equals the protocol', folds_fingerprint(DATA) == FOLD_HASH == P['folds_sha256'])
    chk('script unchanged since the first run', script_sha() == P['script_sha256'], script_sha()[:12])
    src = open(os.path.abspath(__file__), encoding='utf-8').read()
    banned = ('load_' + 'holdout', 'hold' + 'out_')
    chk('script cannot open the frozen test period', not any(t in src for t in banned) and FOLDS == ('train', 'validation', 'test', 'calibration'))
    jobs = confirm_jobs(sel)
    missing = [job_name(a, b, s, n) for a, c, b, s, n in jobs if not os.path.exists(os.path.join(OUT, 'confirmation', job_name(a, b, s, n) + '.json'))]
    chk(f'all {len(jobs)} confirmation jobs complete', not missing, missing[:5])
    for s in CONF_SEEDS:
        fed_init = load_json(os.path.join(fed_dir(s), 'history.json'))['history'][0]['initial_sha256']
        stored = {r['client']: r['auc_pr'] for r in load_json(os.path.join(fed_dir(s), 'local_eval.json'))}
        path = os.path.join(OUT, 'confirmation', f'fed__s{s}.npz')
        if os.path.exists(path):
            z = np.load(path)
            ok = True
            for k in BANKS:
                _, y, n_test = eval_rows(k)
                ok &= abs(average_precision_score(y[:n_test], z[f'b{k}'][:n_test]) - stored[k]) < 1e-6
            chk(f'seed {s}: re-scored federated test-fold AP equals local_eval.json', ok)
        for a, c, b, s2, n in jobs:
            if s2 != s or a == 'fed':
                continue
            p = os.path.join(OUT, 'confirmation', job_name(a, b, s, n) + '.json')
            if not os.path.exists(p):
                continue
            info = load_json(p)['info']
            if c['kind'] == 'dp':
                acc = RDPAccountant()
                acc.history = [(info['sigma'], info['q'], info['steps'])]
                eps = float(acc.get_epsilon(delta=DELTA))
                chk(f'{job_name(a, b, s, n)}: epsilon recomputed <= 3, C = 1, steps as planned',
                    abs(eps - info['epsilon']) < 1e-9 and eps <= EPS + 1e-9 and info['max_grad_norm'] == CLIP
                    and info['steps'] == info['expected_steps'], f'eps {eps:.4f}')
            if c['kind'] == 'np_mlp' or (c['kind'] == 'dp' and c['model'] == 'fraud_mlp'):
                chk(f'{job_name(a, b, s, n)}: initial weights equal the federated run', info['initial_sha256'] == fed_init)
    failed = [r for r in rows if not r['ok']]
    save_json(os.path.join(OUT, 'VERIFICATION.json'), {'checks': rows, 'failed': failed})
    print(f'{len(rows) - len(failed)}/{len(rows)} checks passed')
    sys.exit(1 if failed else 0)


# --------------------------------------------------------------------------- analysis

def sign_flip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    if obs == 0:
        return 1.0
    return float(np.mean([abs(np.mean(d * np.array(s))) >= obs - 1e-12 for s in product((1, -1), repeat=len(d))]))


def holm(ps):
    order = np.argsort(ps)
    out, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def weighted_gain(ap_a, ap_b, weights):
    """Fraud-weighted mean over banks of AP(a) - AP(b). ap_*: {bank: value}."""
    return sum(weights[k] * (ap_a[k] - ap_b[k]) for k in weights) / sum(weights.values())


def top_frauds(y, p, frac=0.02):
    k = int(np.floor(frac * len(y)))
    return int(y[np.argsort(-p, kind='stable')[:k]].sum())


def customer_free_mask():
    """Evaluation rows whose approximate customer key (card1 | addr1 | day - D1) appears in no OTHER bank's
    training fold. Keys are rebuilt from the raw file; row indices are positions in the time-sorted pool."""
    import pandas as pd
    df = pd.read_csv(os.path.join('data', 'raw', 'train_transaction.csv'), usecols=['TransactionID', 'TransactionDT', 'card1', 'addr1', 'D1'])
    df = df.sort_values(['TransactionDT', 'TransactionID']).reset_index(drop=True)
    key = (df.card1.astype(str) + '|' + df.addr1.astype(str) + '|' + (df.TransactionDT // 86400 - df.D1).astype(str)).to_numpy()
    idx = {b: {f: np.load(os.path.join(DATA, 'banks', f'bank_{b}', f'{f}_idx.npy')) for f in ('train', 'test', 'calibration')} for b in BANKS}
    out = {}
    for b in BANKS:
        others = np.unique(np.concatenate([key[idx[o]['train']] for o in BANKS if o != b]))
        rows = np.concatenate([idx[b]['test'], idx[b]['calibration']])
        out[b] = ~np.isin(key[rows], others)
    return out


def analyse(args):
    V = load_json(os.path.join(OUT, 'VERIFICATION.json'))
    if V['failed']:
        raise SystemExit('verification has failed checks; fix them before reading results')
    sel = load_json(os.path.join(OUT, 'selection.json'))
    Y = {b: eval_rows(b)[1] for b in BANKS}
    NT = {b: eval_rows(b)[2] for b in BANKS}
    W = {b: int(Y[b].sum()) for b in SMALL}
    load = lambda name: np.load(os.path.join(OUT, 'confirmation', name + '.npz'))
    S = {}                                             # scores[arm][seed][bank]
    for s in CONF_SEEDS:
        S.setdefault('fed', {})[s] = {b: load(f'fed__s{s}')[f'b{b}'] for b in BANKS}
        S.setdefault('local_np', {})[s] = {b: load(f'local_np__b{b}__s{s}')[f'b{b}'] for b in BANKS}
        S.setdefault('local_dp_same', {})[s] = {b: load(f'local_dp_same__b{b}__s{s}')[f'b{b}'] for b in BANKS}
        S.setdefault('local_dp', {})[s] = {b: load(f'local_dp__b{b}__s{s}')[f'b{b}'] for b in SMALL}
        S.setdefault('big_dp', {})[s] = {b: load(f'local_dp_same__b{BIG}__s{s}')[f'b{b}'] for b in SMALL}
    ap = lambda arm, s, b, m=None: float(average_precision_score(Y[b] if m is None else Y[b][m], S[arm][s][b] if m is None else S[arm][s][b][m]))

    def primary(arm, masks=None):
        # under a row mask, a bank with no fraud (or no legitimate row) left cannot be scored and gets no weight
        use = [b for b in SMALL if masks is None or (Y[b][masks[b]].sum() > 0 and (Y[b][masks[b]] == 0).any())]
        if not use:
            return {'error': 'no small bank has both classes left in this subset'}
        wts = {b: (W[b] if masks is None else int(Y[b][masks[b]].sum())) for b in use}
        d = [weighted_gain({b: ap('fed', s, b, None if masks is None else masks[b]) for b in use},
                           {b: ap(arm, s, b, None if masks is None else masks[b]) for b in use}, wts) for s in CONF_SEEDS]
        res = {'per_seed': d, 'mean': float(np.mean(d)), 'wins': int(np.sum(np.array(d) > 0)), 'losses': int(np.sum(np.array(d) < 0)),
               'sign_flip_p': sign_flip_p(d)}
        if masks is None:                              # rows resampled within bank and class, nested over seeds
            rng, boots = np.random.default_rng(20261223), []
            strata = {b: [np.flatnonzero(Y[b] == c) for c in (0, 1)] for b in SMALL}
            for _ in range(N_BOOT):
                seeds = rng.choice(CONF_SEEDS, len(CONF_SEEDS))
                rows = {b: np.concatenate([rng.choice(ix, len(ix)) for ix in strata[b]]) for b in SMALL}
                vals = []
                for s in seeds:
                    a = {b: average_precision_score(Y[b][rows[b]], S['fed'][s][b][rows[b]]) for b in SMALL}
                    c = {b: average_precision_score(Y[b][rows[b]], S[arm][s][b][rows[b]]) for b in SMALL}
                    vals.append(weighted_gain(a, c, W))
                boots.append(np.mean(vals))
            res['bootstrap_ci95'] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
            res['positive'] = bool(res['mean'] >= MIN_GAIN and res['sign_flip_p'] <= 0.05 and res['bootstrap_ci95'][0] > 0)
        return res

    R = {'evaluation_frauds': {b: int(Y[b].sum()) for b in BANKS}, 'evaluation_rows': {b: int(len(Y[b])) for b in BANKS},
         'selected': {a: sel[a]['config'] for a in ('local_np', 'local_dp', 'local_dp_same')}, 'min_gain': MIN_GAIN}
    R['H2_fed_vs_local_np'] = primary('local_np')
    R['H1_fed_vs_local_dp'] = primary('local_dp')
    R['headline'] = ('positive' if R['H2_fed_vs_local_np']['positive'] else
                     'null for the headline (H1 only)' if R['H1_fed_vs_local_dp']['positive'] else 'not supported')
    d_same = [weighted_gain({b: ap('fed', s, b) for b in SMALL}, {b: ap('local_dp_same', s, b) for b in SMALL}, W) for s in CONF_SEEDS]
    d_big = [weighted_gain({b: ap('fed', s, b) for b in SMALL}, {b: ap('big_dp', s, b) for b in SMALL}, W) for s in CONF_SEEDS]
    sec = {'fed_minus_local_dp_same_small': {'mean': float(np.mean(d_same)), 'sign_flip_p': sign_flip_p(d_same), 'per_seed': d_same},
           'fed_minus_big_dp_small': {'mean': float(np.mean(d_big)), 'sign_flip_p': sign_flip_p(d_big), 'per_seed': d_big}}
    per_bank = {}
    for arm in ('fed', 'local_np', 'local_dp_same', 'local_dp', 'big_dp'):
        per_bank[arm] = {b: {'mean_ap': float(np.mean([ap(arm, s, b) for s in CONF_SEEDS])),
                             'sd': float(np.std([ap(arm, s, b) for s in CONF_SEEDS], ddof=1)),
                             'mean_frauds_top2pct': float(np.mean([top_frauds(Y[b], S[arm][s][b]) for s in CONF_SEEDS]))}
                         for b in (BANKS if arm in ('fed', 'local_np', 'local_dp_same') else SMALL)}
    sec['per_bank'] = per_bank
    for arm in ('local_np', 'local_dp_same'):
        diffs = {b: [ap('fed', s, b) - ap(arm, s, b) for s in CONF_SEEDS] for b in BANKS}
        ps = [sign_flip_p(diffs[b]) for b in BANKS]
        sec[f'fed_minus_{arm}_per_bank'] = {b: {'mean': float(np.mean(diffs[b])), 'sign_flip_p': ps[i], 'holm_p': holm(ps)[i],
                                                'wins': int(np.sum(np.array(diffs[b]) > 0))} for i, b in enumerate(BANKS)}
    all5 = {b: int(Y[b].sum()) for b in BANKS}
    sec['unweighted_mean_all_banks_fed_minus_local_np'] = float(np.mean([np.mean([ap('fed', s, b) - ap('local_np', s, b) for b in BANKS]) for s in CONF_SEEDS]))
    sweep = {}
    fed_big = float(np.mean([ap('fed', s, BIG) for s in CONF_SEEDS]))
    for size in SWEEP_SIZES:
        sweep[size] = {arm: float(np.mean([average_precision_score(Y[BIG], load(f'{arm}__b{BIG}__s{s}__n{size}')[f'b{BIG}']) for s in CONF_SEEDS]))
                       for arm in ('local_np', 'local_dp', 'local_dp_same')}
    sec['size_sweep_bank4'] = {'fed': fed_big, 'full_size': {a: per_bank[a][BIG]['mean_ap'] for a in ('local_np', 'local_dp_same')}, 'subsamples': sweep}
    test_only = {b: np.arange(len(Y[b])) < NT[b] for b in BANKS}
    sec['test_fold_only'] = {'H2': primary('local_np', test_only), 'H1': primary('local_dp', test_only)}
    try:
        free = customer_free_mask()
        sec['customer_key_subset'] = {'frauds_left': {b: int(Y[b][free[b]].sum()) for b in SMALL},
                                      'H2': primary('local_np', free), 'H1': primary('local_dp', free)}
    except Exception as e:                              # a secondary analysis; a failure is recorded, not hidden
        sec['customer_key_subset'] = {'error': repr(e)}
    R['secondary'] = sec
    save_json(os.path.join(OUT, 'results.json'), R)
    f4 = lambda x: f'{x:.4f}'
    L = ['# Federation benefit: results', '',
         f"Confirmation seeds 3 to 12. Evaluation rows: each bank's test and calibration folds. {len(V['checks'])}/{len(V['checks'])} verification checks passed.", '',
         f"**Headline: {R['headline']}.**", '',
         '| Comparison (small banks, fraud-weighted) | Mean AP gain | Wins / losses | Sign-flip p | 95% row-level interval | Meets all three conditions |',
         '|---|---|---|---|---|---|']
    for key, lab in (('H2_fed_vs_local_np', 'H2: federation minus alone, no privacy noise'), ('H1_fed_vs_local_dp', 'H1: federation minus alone, same privacy budget')):
        r = R[key]
        L.append(f"| {lab} | {r['mean']:+.4f} | {r['wins']} / {r['losses']} | {r['sign_flip_p']:.4f} | [{r['bootstrap_ci95'][0]:+.4f}, {r['bootstrap_ci95'][1]:+.4f}] | {'yes' if r['positive'] else 'no'} |")
    L += ['', f"Minimum gain required: {MIN_GAIN} AP.", '', '## Selected configurations (validation only, seeds 0 to 2)', '']
    L += [f"- {a}: `{cfg_id(R['selected'][a])}`" for a in R['selected']]
    L += ['', '## Mean AP per bank (descriptive)', '', '| Bank | Evaluation frauds | Federation | Alone, no noise | Alone, same schedule and budget | Alone, tuned private | Largest bank\'s private model |', '|---|---|---|---|---|---|---|']
    for b in BANKS:
        g = lambda arm: f4(per_bank[arm][b]['mean_ap']) if b in per_bank[arm] else ''
        L.append(f"| {b} | {all5[b]} | {g('fed')} | {g('local_np')} | {g('local_dp_same')} | {g('local_dp')} | {g('big_dp')} |")
    L += ['', '## Size sweep on bank 4 (descriptive)', '', f"Federation AP on bank 4's evaluation rows: {f4(fed_big)}.", '',
          '| Training rows used alone | Alone, no noise | Alone, tuned private | Alone, same schedule and budget |', '|---|---|---|---|']
    for size in SWEEP_SIZES:
        L.append(f"| {size:,} | {f4(sweep[size]['local_np'])} | {f4(sweep[size]['local_dp'])} | {f4(sweep[size]['local_dp_same'])} |")
    L.append(f"| all | {f4(per_bank['local_np'][BIG]['mean_ap'])} |  | {f4(per_bank['local_dp_same'][BIG]['mean_ap'])} |")
    L += ['', '## Other secondary results (descriptive)', '',
          f"- Federation minus the largest bank's private model, small banks: {sec['fed_minus_big_dp_small']['mean']:+.4f} (sign-flip p {sec['fed_minus_big_dp_small']['sign_flip_p']:.4f}).",
          f"- Federation minus alone at the same schedule and budget, small banks: {sec['fed_minus_local_dp_same_small']['mean']:+.4f} (p {sec['fed_minus_local_dp_same_small']['sign_flip_p']:.4f}).",
          f"- Unweighted mean over all five banks, federation minus alone without noise: {sec['unweighted_mean_all_banks_fed_minus_local_np']:+.4f}.",
          f"- Test fold only: H2 {sec['test_fold_only']['H2']['mean']:+.4f} (p {sec['test_fold_only']['H2']['sign_flip_p']:.4f}); H1 {sec['test_fold_only']['H1']['mean']:+.4f} (p {sec['test_fold_only']['H1']['sign_flip_p']:.4f})."]
    ck = sec['customer_key_subset']
    bad = ck.get('error') or ck['H2'].get('error') or ck['H1'].get('error')
    L.append(f"- Rows of customers seen in no other bank's training fold: " + (f"not computed ({bad})." if bad else
             f"H2 {ck['H2']['mean']:+.4f} (p {ck['H2']['sign_flip_p']:.4f}); H1 {ck['H1']['mean']:+.4f} (p {ck['H1']['sign_flip_p']:.4f}); frauds left per small bank {ck['frauds_left']}."))
    L += ['', 'Per-bank differences with Holm-adjusted p-values and top-2% fraud counts are in `results.json`.']
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['select', 'choose', 'confirm', 'verify', 'analyse'])
    ap_.add_argument('--shard', default=None, help='k/n: run every n-th job starting at k')
    a = ap_.parse_args()
    torch.set_num_threads(1)
    {'select': select, 'choose': choose, 'confirm': confirm, 'verify': verify, 'analyse': analyse}[a.command](a)
