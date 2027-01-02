# -*- coding: utf-8 -*-
"""When is binning worth it in private federated fraud detection?

Plan: results/final/protocol_when_bins/PROTOCOL.md (written before the first run).

    python experiments/when_bins.py prepare      # made-label rules and the scoring halves; prints facts about them, trains nothing private
    python experiments/when_bins.py predict      # the signal-against-noise calculation for every stage 1 cell, before any run
    python experiments/when_bins.py run          # every stage 1 run, several at a time, resumable
    python experiments/when_bins.py report
    python experiments/when_bins.py noise        # repeated noise on the cells named in the plan, after `report`

Reads Bank Account Fraud's training folds (months 0 to 4) and validation folds (month 5). Opens no test window and nothing of
the European card data. Logistic regression only, on `fast_dp_logreg.py`. Stage 2 is added here, with a dated note in the plan,
before it runs.

WHEN_BINS_TEST_DIR is for practice on made-up folds only: it redirects every path, divides the cell sizes by 20 and cuts the seeds.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), ROOT]
import fast_dp_logreg as fl                                                     # noqa: E402

TEST = os.environ.get('WHEN_BINS_TEST_DIR')
OUT = os.path.join(TEST or ROOT, 'results', 'final', 'protocol_when_bins')
FOLDS = os.path.join(TEST or ROOT, 'data', 'baf', 'fed', 'banks')
CACHE = os.path.join(TEST or ROOT, 'data', 'baf', 'when_bins')                  # git-ignored
SCALE = 20 if TEST else 1

N_CONT, ROUNDS, N_DRAWS, SEED, SEEDS = 18, 20, 200, 20270102, 3 if TEST else 10
RATES, FROZEN = (0.001, 0.003, 0.01, 0.03, 0.1), 0.003
FRAUD_RATE, TRUE_AP, SHAPE = 0.01, 0.30, 0.21                                   # made labels on the real inputs
S_INPUTS, S_USED, S_AP, S_ROWS = 29, 10, 0.75, 750000                           # made-up inputs with a straight rule
PENALTIES = (1e-1, 1e0, 1e1, 1e2, 1e3)                                         # of the fits without privacy
NOISE_CELLS, NOISE_SEEDS, NOISE_REPS = ('R4', 'SH76', 'SL76'), 3, 10

BASE = dict(data='baf', labels='real', rows=44000, frauds=1300, banks=5, batch=1024, eps=3.0, clip=1.0, mode='private')
W32, W8, Q32 = ('width', 32), ('width', 8), ('frequency', 32)                   # encodings; None is no bins
FLAG = ('flag', 1)                                                              # no bins: one flag per input for its most common value
FLAG_CELLS = ('R1', 'R3', 'R4')


# --------------------------------------------------------------------------- cells

def cells():
    """{name: (settings, encodings to compare with no bins)} for stage 1."""
    c = {}
    for name, rows, frauds in (('R1', 133000, 1300), ('R2', 133000, 76), ('R3', 44000, 1300), ('R4', 44000, 76)):
        c[name] = dict(BASE, rows=rows, frauds=frauds)
    c['C1'] = dict(BASE, rows=133000, frauds=1300, batch=3094)                  # R3's sampling rate, steps and noise, more rows
    c['C2'] = dict(BASE, rows=44000, frauds=430)                                # C1's share of frauds, R3's size
    for frauds in (1300, 76):
        c[f'B{frauds}'] = dict(BASE, labels='made', frauds=frauds)
        c[f'SH{frauds}'] = dict(BASE, data='heavy', labels='made', frauds=frauds)
        c[f'SL{frauds}'] = dict(BASE, data='light', labels='made', frauds=frauds)
    for s in c.values():
        s['rows'], s['frauds'] = s['rows'] // SCALE, max(4, s['frauds'] // SCALE)
        s['batch'] = s['batch'] // (4 if TEST else 1)
    out = {k: (s, ((W32, W8, Q32) if k in NOISE_CELLS else (W32,)) + ((FLAG,) if k in FLAG_CELLS else ())) for k, s in c.items()}
    for k in NOISE_CELLS:
        out[k + '_clip'] = (dict(c[k], mode='clip'), (W32,))
    return out


def rates_of(name):
    """The plan's rule: 0.3 is added for both models in a cell where either of them picks 0.1 more than half of the time."""
    p = os.path.join(OUT, 'WIDER_RATES.json')
    return RATES + ((0.3,) if os.path.exists(p) and name in json.load(open(p)) else ())


def jobs():
    """(settings, encoding, learning rate or 'ridge', seed, noise repeat)."""
    out = []
    for name, (s, encs) in cells().items():
        for seed in range(SEEDS):
            for e in (None,) + encs:
                out += [(s, e, lr, seed, 0) for lr in rates_of(name)]
                if s['mode'] == 'private':
                    out.append((s, e, 'ridge', seed, 0))
    return out


def key(job):
    s, e, lr, seed, rep = job
    d = {**s, 'encoding': e, 'lr': lr, 'seed': seed, 'rep': rep}
    if lr == 'ridge':
        d.update(eps=None, clip=None, mode=None, batch=None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def path_of(job):
    return os.path.join(OUT, 'runs', key(job) + '.json')


# --------------------------------------------------------------------------- data

def load_pool():
    get = lambda f, k: np.concatenate([np.load(os.path.join(FOLDS, f'bank_{b}', f'{f}_{k}.npy')) for b in range(5)])
    return {'X': get('train', 'X'), 'y': get('train', 'y').astype(np.int8), 'Xv': get('validation', 'X'), 'yv': get('validation', 'y').astype(np.int8)}


sigmoid = lambda z: 1 / (1 + np.exp(-z))


def expected_ap(score, p):
    """Average precision of ranking by `score` when each row is a fraud with probability p."""
    p = p[np.argsort(-score, kind='stable')]
    return float((p * np.cumsum(p) / np.arange(1, len(p) + 1)).sum() / p.sum())


def solve(f, lo, hi, steps):
    """Root of an increasing f on [lo, hi]."""
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def strength(sub, sv, target):
    """Slope and offset: a 1% fraud rate on the training rows, and the wanted AP of the true rule on the scoring rows."""
    offset = lambda k: solve(lambda b: sigmoid(k * sub + b).mean() - FRAUD_RATE, -80.0, 20.0, 34)
    k = solve(lambda k: expected_ap(sv, sigmoid(k * sv + offset(k))) - target, 0.05, 30.0, 20)
    return k, offset(k)


def synthetic(df, rows, rng):
    """Uncorrelated inputs with unit variance, Student-t tails, limited to +/-5 as the project's inputs are. The score is the sum of ten."""
    X = np.empty((rows, S_INPUTS), np.float32)
    for a in range(0, rows, 50000):
        X[a:a + 50000] = np.clip(rng.standard_t(df, (min(50000, rows - a), S_INPUTS)) / math.sqrt(df / (df - 2)), -5, 5)
    return X, X[:, :S_USED].sum(1).astype(np.float64) / math.sqrt(S_USED)


TAILS = {'heavy': 3, 'light': 30}


def prepare(_):
    """Rules for made labels, and the two halves of the scoring rows. Uses training labels only, and no private training."""
    from scipy import sparse
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.preprocessing import SplineTransformer
    os.makedirs(CACHE, exist_ok=True)
    P, r = load_pool(), np.random.default_rng([SEED, 0])
    X, y, Xv = P['X'], P['y'], P['Xv']
    some = r.permutation(np.r_[np.flatnonzero(y == 1), r.choice(np.flatnonzero(y == 0), min(200000, int((y == 0).sum())), replace=False)])
    line = LogisticRegression(C=1.0, max_iter=300).fit(X[some].astype(np.float64), y[some])
    straight = [line.decision_function(Z) for Z in (X, Xv)]
    sp = SplineTransformer(degree=3, knots=np.repeat(np.linspace(-5, 5, 11)[:, None], N_CONT, 1), sparse_output=True).fit(X[some[:1000], :N_CONT].astype(np.float64))
    D = lambda Z: sparse.hstack([sp.transform(Z[:, :N_CONT].astype(np.float64)), sparse.csr_matrix(Z[:, N_CONT:].astype(np.float64))]).tocsr()
    bent = LogisticRegression(C=0.1, max_iter=300).fit(D(X[some]), y[some])
    full = [np.concatenate([bent.decision_function(D(Z[a:a + 50000])) for a in range(0, len(Z), 50000)]) for Z in (X, Xv)]
    part = r.choice(len(X), min(200000, len(X)), replace=False)
    ols = LinearRegression().fit(X[part].astype(np.float64), full[0][part])
    curved = [f - ols.predict(Z.astype(np.float64)) for f, Z in zip(full, (X, Xv))]
    std = lambda a, b: ((a - a.mean()) / a.std(), (b - a.mean()) / a.std())
    (st, stv), (cu, cuv) = std(*straight), std(*curved)
    sub = r.choice(len(X), min(60000, len(X)), replace=False)

    def worth(angle):
        """What the shape is worth under this mix: ln(AP of the true rule / AP of the straight score) on the scoring rows."""
        a = angle * np.pi / 2
        s, sv = np.cos(a) * st + np.sin(a) * cu, np.cos(a) * stv + np.sin(a) * cuv
        k, b = strength(s[sub], sv, TRUE_AP)
        pv = sigmoid(k * sv + b)
        return math.log(expected_ap(sv, pv) / expected_ap(stv, pv)), sigmoid(k * s + b), pv
    angle = solve(lambda a: worth(a)[0] - SHAPE, 0.0, 1.0, 9)
    w, p, pv = worth(angle)
    facts = {'made labels on real inputs': {'angle': angle, 'worth of the shape': w, 'fraud rate, training rows': float(p.mean()), 'fraud rate, scoring rows': float(pv.mean()),
                                            'correlation of the two scores': float(np.corrcoef(st, cu)[0, 1])}}
    out = {'p': p.astype(np.float32), 'pv': pv.astype(np.float32), 'half': np.random.default_rng(SEED).permutation(len(P['yv'])) % 2}
    for name, df in TAILS.items():
        _, s = synthetic(df, 400000, np.random.default_rng([SEED, 6, df]))
        k, b = strength(s, s, S_AP)
        out[name] = np.array([k, b])
        facts[f'made-up inputs, {name} tails'] = {'degrees of freedom': df, 'slope': k, 'offset': b, 'true rule AP': expected_ap(s, sigmoid(k * s + b)), 'fraud rate': float(sigmoid(k * s + b).mean())}
    np.savez(os.path.join(CACHE, 'made.npz'), **out)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'MADE_LABELS.json'), 'w') as f:
        json.dump(facts, f, indent=1)
    print(json.dumps(facts, indent=1))


_P, _LAST, _BOOT = None, (None, None), None


def pool():
    global _P
    if _P is None:
        _P = load_pool()
        with np.load(os.path.join(CACHE, 'made.npz')) as z:
            _P.update({k: z[k] for k in z.files})
    return _P


def draw(s, seed):
    """Training banks and scoring rows for one seed: the same for every model, encoding, rate and mode."""
    global _LAST
    k = (s['data'], s['labels'], s['rows'], s['frauds'], s['banks'], seed)
    if _LAST[0] == k:
        return _LAST[1]
    P, n_cont = pool(), N_CONT
    X, y, Xv, yv = P['X'], P['y'], P['Xv'], P['yv']
    if s['data'] in TAILS:                                                      # new inputs, labels and scoring rows for every seed
        g, (slope, offset), n_cont = np.random.default_rng([SEED, 7, TAILS[s['data']], seed]), P[s['data']], S_INPUTS
        X, t = synthetic(TAILS[s['data']], S_ROWS // (15 if TEST else 1), g)
        y = (g.random(len(t)) < sigmoid(slope * t + offset)).astype(np.int8)
        Xv, t = synthetic(TAILS[s['data']], len(P['yv']), g)
        yv = (g.random(len(t)) < sigmoid(slope * t + offset)).astype(np.int8)
    elif s['labels'] == 'made':
        g = np.random.default_rng([SEED, 1, seed])
        y, yv = (g.random(len(y)) < P['p']).astype(np.int8), (g.random(len(yv)) < P['pv']).astype(np.int8)
    r = np.random.default_rng([SEED, 2, seed])
    K, n, f = s['banks'], s['rows'], s['frauds']
    bad, good = r.permutation(np.flatnonzero(y == 1)), r.permutation(np.flatnonzero(y == 0))
    if len(bad) < K * f or len(good) < K * (n - f):
        raise SystemExit(f'not enough rows for {s}: {len(bad)} frauds and {len(good)} others')
    banks = []
    for b in range(K):
        i = np.r_[bad[b * f:(b + 1) * f], good[b * (n - f):(b + 1) * (n - f)]]
        i = i[r.permutation(len(i))]
        banks.append(fl.Table(X[i, :n_cont], X[i, n_cont:], y[i]))
    _LAST = (k, (banks, fl.Table(Xv[:, :n_cont], Xv[:, n_cont:], yv), yv))
    return _LAST[1]


def placed(banks, V, enc):
    """Tables and bin count for one encoding. Equal-frequency bins are written as the centres of the equal-width bins with the same
    number, so the training code is the same. Their edges come from the pooled training rows: for utility only, not private."""
    if enc is None:
        return banks, V, None
    kind, bins = enc
    if kind == 'width':
        return banks, V, bins
    C = torch.cat([b.cont for b in banks]).numpy()
    if kind == 'flag':                                                          # the values come from the pooled training rows: a control, not private
        modes = []
        for j in range(C.shape[1]):
            v, c = np.unique(C[:, j], return_counts=True)
            modes.append(v[c.argmax()])
        put = lambda t: fl.Table(t.cont, torch.cat([t.rest, (t.cont == torch.as_tensor(np.array(modes, np.float32))).float()], 1), t.y)
        return [put(b) for b in banks], put(V), None
    edges = [np.unique(np.quantile(C[:, j], np.arange(1, bins) / bins)) for j in range(C.shape[1])]
    width = (fl.HI - fl.LO) / bins
    move = lambda t: fl.Table(np.stack([fl.LO + (np.searchsorted(e, t.cont[:, j].numpy(), side='right') + 0.5) * width for j, e in enumerate(edges)], 1), t.rest, t.y)
    return [move(b) for b in banks], move(V), bins


def together(banks):
    return fl.Table(torch.cat([b.cont for b in banks]), torch.cat([b.rest for b in banks]), torch.cat([b.y for b in banks]))


# --------------------------------------------------------------------------- without privacy

def design(table, bins):
    from scipy import sparse
    if bins is None:
        return np.hstack([table.cont.numpy(), table.rest.numpy()]).astype(np.float64)
    e = table.encode(bins)
    n, m = e.pos.shape
    hot = sparse.csr_matrix((np.ones(n * m), e.pos.numpy().ravel(), np.arange(0, n * m + 1, m)), shape=(n, e.hot))
    return sparse.hstack([hot, sparse.csr_matrix(table.rest.numpy().astype(np.float64))]).tocsr()


def ridge(table, bins, seed):
    """Logistic regression without privacy. The penalty is the best of five by 3-fold cross-validated AP on the training rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score as AP
    from sklearn.model_selection import StratifiedKFold
    X, y = design(table, bins), table.y.numpy()
    new = lambda: LogisticRegression(max_iter=1000, tol=1e-6, warm_start=True)
    got = {p: [] for p in PENALTIES}
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(y, y):
        Xa, Xb, m = X[a], X[b], new()
        for p in sorted(PENALTIES, reverse=True):                               # from stiff to loose, each from the last solution
            got[p].append(float(AP(y[b], m.set_params(C=1 / p).fit(Xa, y[a]).decision_function(Xb))))
    best = max(got, key=lambda p: np.mean(got[p]))
    m = new().set_params(C=1 / best).fit(X, y)
    return m, {'penalty': best, 'cross_validated_ap': {p: float(np.mean(v)) for p, v in got.items()}, 'iterations': int(m.n_iter_[0])}


# --------------------------------------------------------------------------- one run

def weighted_ap(y, z):
    """Average precision under row weights, with ties handled as scikit-learn does."""
    o = np.argsort(-z, kind='stable')
    ys, last = y[o].astype(np.float64), np.r_[np.flatnonzero(np.diff(z[o])), len(z) - 1]

    def ap(w):
        w = w[o]
        tp, al = np.cumsum(w * ys)[last], np.cumsum(w, dtype=np.float64)[last]
        return float((np.diff(np.r_[0.0, tp]) * tp / np.maximum(al, 1e-12)).sum() / tp[-1])
    return ap


def measures(yv, z):
    """AP on all scoring rows, on each half, and on each half for 200 resamplings of the rows that every run shares."""
    global _BOOT
    if _BOOT is None:
        g = np.random.default_rng([SEED, 4])
        _BOOT = [g.poisson(1.0, len(yv)).astype(np.uint8) for _ in range(N_DRAWS)]
    half, ap = pool()['half'], weighted_ap(yv, z)
    return {'ap': ap(np.ones(len(yv))), 'ap_half': [ap((half == h).astype(np.float64)) for h in (0, 1)],
            'boot_half': [[round(ap(w * (half == h)), 6) for w in _BOOT] for h in (0, 1)]}


def one(job):
    s, enc, lr, seed, rep = job
    if os.path.exists(path_of(job)):
        return 0.0
    torch.set_num_threads(1)
    t0 = time.time()
    banks, V, yv = draw(s, seed)
    banks, V, bins = placed(banks, V, enc)
    if lr == 'ridge':
        m, info = ridge(together(banks), bins, seed)
        z = m.decision_function(design(V, bins))
    else:
        W, info = fl.federate(banks, bins=bins, lr=lr, rounds=ROUNDS, seed=seed, eps=s['eps'], batch=s['batch'], clip=s['clip'], mode=s['mode'])
        z = fl.score(W, V, bins)
    rec = {'settings': s, 'encoding': enc, 'lr': lr, 'seed': seed, 'rep': rep, 'info': info, 'scoring_frauds': int(yv.sum()), 'scoring_rows': len(yv), **measures(yv, z)}
    if rep:
        os.makedirs(os.path.join(CACHE, 'noise'), exist_ok=True)
        np.save(os.path.join(CACHE, 'noise', key(job) + '.npy'), z.astype(np.float32))
    rec['seconds'] = time.time() - t0
    with open(path_of(job) + '.tmp', 'w') as f:
        json.dump(rec, f)
    os.replace(path_of(job) + '.tmp', path_of(job))
    return rec['seconds']


def work(todo, workers, label):
    import baf_mlp_bins as mb                                                   # the check for mains power only
    todo = list({key(j): j for j in todo if not os.path.exists(path_of(j))}.values())
    print(f'{time.strftime("%d %b %H:%M:%S")} {label}: {len(todo)} runs to do, {workers} at a time', flush=True)
    if not todo:
        return
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        it, live = iter(todo), set()
        while True:
            while len(live) < workers:
                j = next(it, None)
                if j is None:
                    break
                if not TEST:
                    mb.wait_for_mains()
                live.add(ex.submit(one, j))
            if not live:
                break
            f = next(as_completed(live))
            live.remove(f)
            f.result()
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f'{time.strftime("%H:%M:%S")} {done}/{len(todo)}, {(time.time() - t0) / done:.1f} s a run overall', flush=True)


def run(args):
    os.makedirs(os.path.join(OUT, 'runs'), exist_ok=True)
    if not os.path.exists(os.path.join(OUT, 'PREDICTIONS.json')):
        raise SystemExit('write the predictions first: when_bins.py predict')
    todo = sorted(jobs(), key=lambda j: (-j[0]['rows'], j[0]['data'], j[0]['labels'], j[0]['frauds'], j[3]))   # runs on the same rows follow each other
    work([j for j in todo if j[2] != 'ridge'], args.workers, 'private and clip-only runs')
    work([j for j in todo if j[2] == 'ridge'], min(args.workers, 3), 'runs without privacy')


# --------------------------------------------------------------------------- the calculation made before any run

def calculated_ap(banks, V, yv, s, bins, seed, draws=8):
    """Early training, seen as: weights = rounds * frauds per bank * w + noise, where w is the mean clipped gradient of a fraud minus the
    legitimate rows' balance, and the noise has sd sigma * sqrt(steps / banks) per weight. Nothing is trained. It uses labels."""
    t = together(banks)
    e, f = t.encode(bins), t.y == 1
    inv = 1 / torch.sqrt(e.sq + 1)
    R = torch.zeros(t.n, 2)
    R[f, 1], R[~f, 1] = inv[f] / int(f.sum()), -inv[f].mean() / int((~f).sum())
    w = e.batch(torch.arange(t.n)).grad(R)
    steps = ROUNDS * fl.steps_per_epoch(s['rows'], s['batch'])
    sd = fl.sigma_for(s['eps'], 1e-7, s['rows'], s['batch'], ROUNDS) * math.sqrt(steps / s['banks'])
    v, g = V.encode(bins), torch.Generator().manual_seed(seed)
    signal = v.logits(ROUNDS * s['frauds'] * w)[:, 1].numpy()
    ap = lambda z: weighted_ap(yv, z)(np.ones(len(yv)))
    noisy = [ap(signal + v.logits(torch.normal(0.0, sd, tuple(w.shape), generator=g))[:, 1].numpy()) for _ in range(draws)]
    return ap(signal), float(np.mean(noisy))


def predict(_):
    if os.path.isdir(os.path.join(OUT, 'runs')) and os.listdir(os.path.join(OUT, 'runs')):
        raise SystemExit('runs exist: predictions can only be written before the first run')
    torch.set_num_threads(2)
    R = {}
    for name, (s, encs) in cells().items():
        if s['mode'] != 'private':
            continue
        got = {}
        for seed in range(3):
            banks, V, yv = draw(s, seed)
            for e in (None,) + encs:
                b, v, bins = placed(banks, V, e)
                got.setdefault(label(e), []).append(calculated_ap(b, v, yv, s, bins, seed))
        m = {k: np.mean(v, 0).tolist() for k, v in got.items()}
        R[name] = {'calculated_ap_without_and_with_noise': m, 'predicted_log_ratio': {k: math.log(v[1] / m['none'][1]) for k, v in m.items() if k != 'none'}}
        print(name, {k: round(v, 2) for k, v in R[name]['predicted_log_ratio'].items()}, {k: [round(a, 3) for a in v] for k, v in m.items()}, flush=True)
    with open(os.path.join(OUT, 'PREDICTIONS.json'), 'w') as f:
        json.dump(R, f, indent=1)


# --------------------------------------------------------------------------- report

label = lambda e: 'none' if e is None else f'{e[0]}-{e[1]}'


def load(*job):
    with open(path_of(job)) as f:
        return json.load(f)


def tuned(s, enc, rates, seeds=range(SEEDS)):
    """For each seed the rate is the best on one half of the scoring rows over the OTHER seeds, and is scored on the other half, both ways
    round. Returns per-seed values, their resamplings and how often each rate was chosen."""
    R = {lr: [load(s, enc, lr, k, 0) for k in seeds] for lr in rates}
    n = len(seeds)
    val, boot, chosen = np.zeros(n), np.zeros((n, N_DRAWS)), {}
    for pick, use in ((0, 1), (1, 0)):
        H = {lr: np.array([x['ap_half'][pick] for x in R[lr]]) for lr in rates}
        for i in range(n):
            lr = max(rates, key=lambda r: np.delete(H[r], i).mean())
            chosen[lr] = chosen.get(lr, 0) + 1
            val[i] += R[lr][i]['ap_half'][use] / 2
            boot[i] += np.array(R[lr][i]['boot_half'][use]) / 2
    return val, boot, chosen


def fixed(s, enc, lr, seeds):
    R = [load(s, enc, lr, k, 0) for k in seeds]
    return np.array([np.mean(x['ap_half']) for x in R]), np.array([np.mean(x['boot_half'], 0) for x in R])


Q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def means(m):
    """Mean AP for each resampling of rows and seeds. The draws are the same for every model and cell."""
    S = len(m[0])
    r = np.random.default_rng([SEED, 5, S])
    return np.array([m[1][r.integers(0, S, S), d].mean() for d in range(N_DRAWS)])


def compare(a, b):
    A, B = means(a), means(b)
    return {'with_bins': float(a[0].mean()), 'without': float(b[0].mean()), 'gain': float(a[0].mean() - b[0].mean()), 'gain_interval': Q(A - B),
            'log_ratio': float(np.log(a[0].mean() / b[0].mean())), 'log_ratio_interval': Q(np.log(A / B)), 'log_ratio_draws': np.log(A / B).tolist(),
            'seeds_won': int((a[0] > b[0]).sum()), 'seeds': len(a[0])}


def sign(r):
    lo, hi = r['gain_interval']
    return 'bins win' if lo > 0 else 'bins lose' if hi < 0 else 'unclear'


def reading(R):
    """The main reading, as fixed in the plan."""
    big, small = R['R3', 'width-32'], R['R4', 'width-32']
    d = np.array(big['tuned']['log_ratio_draws']) - np.array(small['tuned']['log_ratio_draws'])
    a, b = sign(big['tuned']), sign(small['tuned'])
    word = ('none: a cell is uninformative' if big.get('uninformative') or small.get('uninformative')
            else 'not reproduced: bins do not win on R3' if a != 'bins win' else 'crossover' if b == 'bins lose'
            else 'shrinks without crossover' if Q(d)[0] > 0 else 'no change shown')
    return {'R3': a, 'R4': b, 'difference in log ratio, R3 minus R4': [big['tuned']['log_ratio'] - small['tuned']['log_ratio'], *Q(d)], 'reading': word}


def report(_):
    from src.dp.accountant import epsilon_after_steps
    R, pred = {}, json.load(open(os.path.join(OUT, 'PREDICTIONS.json')))
    for name, (s, encs) in cells().items():
        b, kept = tuned(s, None, rates_of(name)), {}
        for e in encs:
            a = kept[e] = tuned(s, e, rates_of(name))
            r = R[name, label(e)] = {'settings': s, 'tuned': compare(a[:2], b[:2]), 'rates': {'with_bins': a[2], 'without': b[2]},
                                     'frozen_rate': compare(fixed(s, e, FROZEN, range(SEEDS)), fixed(s, None, FROZEN, range(SEEDS)))}
            x = load(s, None, FROZEN, 0, 0)
            r['uninformative'] = bool(b[0].mean() < 1.5 * x['scoring_frauds'] / x['scoring_rows'])
            if s['mode'] == 'private':
                r['no_privacy'] = compare(fixed(s, e, 'ridge', range(SEEDS)), fixed(s, None, 'ridge', range(SEEDS)))
                r['predicted_log_ratio'] = pred[name]['predicted_log_ratio'][label(e)]
        if FLAG in encs:
            R[name, 'width-32']['against_flags'] = compare(kept[W32][:2], kept[FLAG][:2])
    edge = sorted({k for (k, e), r in R.items() for c in r['rates'].values() if c.get(0.1, 0) > SEEDS} - {k for k in cells() if len(rates_of(k)) > len(RATES)})
    if edge:                                                                    # 2 x SEEDS picks for each model
        have = [k for k in cells() if len(rates_of(k)) > len(RATES)]
        with open(os.path.join(OUT, 'WIDER_RATES.json'), 'w') as f:
            json.dump(have + edge, f)
        raise SystemExit(f'0.1 is the best rate at the edge of the grid in {edge}: 0.3 was added there for both models. Use `run`, then `report` again.')
    eps = [epsilon_after_steps(sg, q, st, 1e-7) for s, e, lr, k, rep in {key(j): j for j in jobs() if j[2] == FROZEN and j[3] == 0 and j[0]['mode'] == 'private'}.values()
           for i in [load(s, e, lr, k, rep)['info']] for sg, q, st in zip(i['sigma'], i['q'], i['steps'])]
    main = reading(R)
    with open(os.path.join(OUT, 'stage1.json'), 'w') as f:
        json.dump({'main_reading': main, 'largest_epsilon': max(eps), 'cells': {' | '.join(k): v for k, v in R.items()}}, f, indent=1)
    with open(os.path.join(OUT, 'STAGE1_RUNS.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow('data labels rows frauds banks batch eps clip mode encoding rate seed ap ap_half_a ap_half_b sigma scoring_frauds seconds'.split())
        for j in {key(j): j for j in jobs()}.values():
            x = load(*j)
            w.writerow([*(j[0][k] for k in 'data labels rows frauds banks batch eps clip'.split()), 'none' if j[2] == 'ridge' else j[0]['mode'], label(j[1]), j[2], j[3],
                        *(round(v, 6) for v in (x['ap'], *x['ap_half'])), round(x['info'].get('sigma', [0])[0], 4), x['scoring_frauds'], round(x['seconds'], 1)])
    f4, L = '{:+.4f}'.format, ['| Cell | Bins | AP without | AP with | Gain | 95% interval | Log ratio | Sign | Seeds won | Gain at 0.003 | Log ratio, no privacy (interval) | Log ratio calculated beforehand | Rates with / without |', '|' + '---|' * 13]
    for (k, e), r in R.items():
        t, n = r['tuned'], r.get('no_privacy')
        L.append(f"| {k} | {e} | {t['without']:.4f} | {t['with_bins']:.4f} | {f4(t['gain'])} | {f4(t['gain_interval'][0])} to {f4(t['gain_interval'][1])} | {t['log_ratio']:+.2f} | "
                 f"{'uninformative' if r['uninformative'] else sign(t)} | {t['seeds_won']}/{t['seeds']} | {f4(r['frozen_rate']['gain'])} | "
                 + (f"{n['log_ratio']:+.2f} ({n['log_ratio_interval'][0]:+.2f} to {n['log_ratio_interval'][1]:+.2f}) | {r['predicted_log_ratio']:+.2f}" if n else ' | ')
                 + f" | {r['rates']['with_bins']} / {r['rates']['without']} |")
    text = (f'# When is binning worth it? Stage 1\n\nPlan: `PROTOCOL.md`. Exploratory. {SEEDS} seeds. Largest ε of the private runs, recomputed: {max(eps):.4f}.\n\n'
            f"**Main reading: {main['reading']}.** R3: {main['R3']}. R4: {main['R4']}. Difference in log ratio, R3 minus R4: "
            + '{:+.2f} ({:+.2f} to {:+.2f})'.format(*main['difference in log ratio, R3 minus R4']) + '.\n\n' + '\n'.join(L) + '\n\n'
            + '32 equal-width bins against flags for the most common values: '
            + '; '.join('{} gain {:+.4f} ({:+.4f} to {:+.4f})'.format(k, g['gain'], *g['gain_interval']) for (k, e), r in R.items() if (g := r.get('against_flags'))) + '.\n')
    with open(os.path.join(OUT, 'STAGE1.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    sys.stdout.buffer.write(text.encode('utf-8'))


# --------------------------------------------------------------------------- random noise, or learning slowed by noise?

def noise(args):
    """Same rows and starting weights, ten draws of the noise, at the rate each model chose most often. Averaging the scores removes the
    random part of the noise and keeps its effect on the learning."""
    res = json.load(open(os.path.join(OUT, 'stage1.json')))['cells']
    plan = []
    for name in NOISE_CELLS:
        s, r = cells()[name][0], res[f'{name} | width-32']['rates']
        for e, k in ((W32, 'with_bins'), (None, 'without')):
            plan.append((name, s, e, float(max(r[k], key=r[k].get))))
    work([(s, e, lr, seed, rep) for _, s, e, lr in plan for seed in range(NOISE_SEEDS) for rep in range(1, NOISE_REPS + 1)], args.workers, 'repeated noise')
    out = {}
    for name, s, e, lr in plan:
        for seed in range(NOISE_SEEDS):
            yv = draw(s, seed)[2]
            Z = [np.load(os.path.join(CACHE, 'noise', key((s, e, lr, seed, rep)) + '.npy')).astype(np.float64) for rep in range(1, NOISE_REPS + 1)]
            ap = lambda z: weighted_ap(yv, z)(np.ones(len(yv)))
            out.setdefault(name, {}).setdefault(label(e), {'rate': lr, 'single': [], 'averaged': []})
            out[name][label(e)]['single'].append(float(np.mean([ap(z) for z in Z])))
            out[name][label(e)]['averaged'].append(ap(np.mean(Z, 0)))
    L = ['| Cell | AP without bins: one draw, ten averaged | AP with bins: one draw, ten averaged | Log ratio: one draw, ten averaged |', '|---|---|---|---|']
    for name, r in out.items():
        m = {k: [float(np.mean(v[w])) for w in ('single', 'averaged')] for k, v in r.items()}
        a, b = m['width-32'], m['none']
        L.append(f'| {name} | {b[0]:.4f}, {b[1]:.4f} | {a[0]:.4f}, {a[1]:.4f} | {math.log(a[0] / b[0]):+.2f}, {math.log(a[1] / b[1]):+.2f} |')
    with open(os.path.join(OUT, 'noise.json'), 'w') as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(OUT, 'NOISE.md'), 'w', encoding='utf-8') as f:
        f.write(f'# Random noise, or learning slowed by noise?\n\nPlan: `PROTOCOL.md`. {NOISE_SEEDS} draws of the rows, {NOISE_REPS} draws of the noise each.\n\n' + '\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['prepare', 'predict', 'run', 'report', 'noise'])
    ap_.add_argument('--workers', type=int, default=5)
    a_ = ap_.parse_args()
    if TEST:
        print('PRACTICE on made-up folds in', TEST)
    globals()[a_.command](a_)
