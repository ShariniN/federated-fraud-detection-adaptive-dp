# -*- coding: utf-8 -*-
"""Is FedBin fair to older customers, and can its uncertainty be trusted?

Plan: results/final/protocol_fair_reliable/PROTOCOL.md (written before the first run).

    python experiments/fair_reliable.py facts       # checks the link between model rows and customer age; counts only
    python experiments/fair_reliable.py run         # resumable
    python experiments/fair_reliable.py report

The five banks of the FedBin study (`device_os`), trained on months 0 to 4 and scored on month 5 of Bank Account Fraud Base. Opens no test window.
Reads `customer_age` and `month` from the original file, for month 5 rows only. WHEN_BINS_TEST_DIR is for practice on made-up folds only.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), ROOT]
import when_bins as wb                                                          # noqa: E402  (also limits the threads)
import both_bins as bb                                                          # noqa: E402
import fast_dp_logreg as fl                                                     # noqa: E402
import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402

OUT = os.path.join(wb.TEST or ROOT, 'results', 'final', 'protocol_fair_reliable')
LR, ROUNDS, BATCH, SEEDS = 0.003, 20, 1024 // (4 if wb.TEST else 1), 3 if wb.TEST else 10
OLD, FLAGGED, ALPHA, AGE = 50, 0.05, 0.1, 4                                      # AGE: position of customer_age among the 18 continuous inputs
ENC = {'none': None, 'bins': wb.W32, 'both': bb.BOTH}
ARMS = ('none private', 'bins private', 'both private', 'none plain', 'bins plain', 'bins private, no age')
PAIRS = (('bins private', 'none private'), ('bins private', 'bins plain'), ('none private', 'none plain'), ('both private', 'none private'), ('bins private, no age', 'bins private'))


def age_of_rows():
    """Customer age for the scoring rows, in the order of the pooled folds."""
    if wb.TEST:
        return np.round(45 + 12 * wb.pool()['Xv'][:, AGE]), np.repeat(np.arange(5), len(wb.pool()['yv']) // 5)
    import pandas as pd
    idx = [np.load(os.path.join(wb.FOLDS, f'bank_{b}', 'validation_idx.npy')) for b in range(5)]
    f = pd.read_csv(os.path.join(ROOT, 'data', 'baf', 'Base.csv'), usecols=['customer_age', 'month']).iloc[np.concatenate(idx)]
    if not (f['month'] == 5).all():
        raise SystemExit('these rows are not all from month 5')
    return f['customer_age'].to_numpy(float), np.repeat(np.arange(5), [len(i) for i in idx])


def facts(_):
    os.makedirs(OUT, exist_ok=True)
    P = wb.pool()
    age, bank = age_of_rows()
    x = P['Xv'][:, AGE]
    o = np.lexsort((x, age))                                                    # the model's input must rise with age and be the same for equal ages
    if (np.diff(x[o]) < -1e-5).any() or (not wb.TEST and max(np.ptp(x[age == a]) for a in np.unique(age)) > 1e-5):
        raise SystemExit('the rows do not match the original file')
    old = age > OLD
    out = {'rows': len(age), 'over 50': int(old.sum()), 'frauds over 50': int(P['yv'][old].sum()), 'frauds 50 or under': int(P['yv'][~old].sum()),
           'ages': sorted(set(age.astype(int).tolist())) if not wb.TEST else None, 'rows per bank': np.bincount(bank).tolist()}
    np.savez(os.path.join(wb.CACHE, 'age.npz'), old=old, bank=bank)
    with open(os.path.join(OUT, 'FACTS.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def name_of(arm, seed):
    return os.path.join(OUT, 'runs', f'{ARMS.index(arm)}_{seed}.npz')


def one(job):
    arm, seed = job
    if os.path.exists(name_of(*job)):
        return
    torch.set_num_threads(1)
    enc, mode = arm.split(',')[0].split()
    keep = [j for j in range(wb.N_CONT) if not (arm.endswith('no age') and j == AGE)]
    T = lambda X, y: fl.Table(X[:, keep], X[:, wb.N_CONT:], y)
    banks = [T(np.load(os.path.join(wb.FOLDS, f'bank_{b}', 'train_X.npy')), np.load(os.path.join(wb.FOLDS, f'bank_{b}', 'train_y.npy'))) for b in range(5)]
    V = T(*(np.concatenate([np.load(os.path.join(wb.FOLDS, f'bank_{b}', f'validation_{k}.npy')) for b in range(5)]) for k in 'Xy'))
    banks, V, bins = bb.place(banks, V, ENC[enc])
    W, info = fl.federate(banks, bins=bins, lr=LR, rounds=ROUNDS, seed=seed, batch=BATCH, mode=mode)
    np.savez(name_of(*job)[:-4] + '.tmp.npz', z=fl.score(W, V, bins).astype(np.float32), **{k: info[k] for k in ('sigma', 'q', 'steps', 'n')})
    os.replace(name_of(*job)[:-4] + '.tmp.npz', name_of(*job))


def run(args):
    import baf_mlp_bins as mb                                                   # the check for mains power only
    if not os.path.exists(os.path.join(OUT, 'FACTS.json')):
        raise SystemExit('run `facts` first')
    os.makedirs(os.path.join(OUT, 'runs'), exist_ok=True)
    bb.same_code(OUT, __file__)
    todo = [(a, s) for s in range(SEEDS) for a in ARMS if not os.path.exists(name_of(a, s))]
    print(f'{time.strftime("%d %b %H:%M:%S")} {len(todo)} runs to do, {args.workers} at a time', flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        it, live, done = iter(todo), set(), 0
        while True:
            while len(live) < args.workers and (j := next(it, None)) is not None:
                if not wb.TEST:
                    mb.wait_for_mains()
                live.add(ex.submit(one, j))
            if not live:
                break
            f = next(as_completed(live))
            live.remove(f)
            f.result()
            done += 1
            if done % 10 == 0 or done == len(todo):
                print(f'{time.strftime("%H:%M:%S")} {done}/{len(todo)}', flush=True)


# --------------------------------------------------------------------------- measures

MEASURES = ('gap', 'fpr over 50', 'fpr 50 or under', 'caught', 'caught over 50', 'caught 50 or under', 'caught, one limit per age group')


def threshold(z, w, share=FLAGGED):
    """The score above which a share of the (weighted) honest customers is flagged. Flag with `>`."""
    o = np.argsort(-z, kind='stable')
    c = np.cumsum(w[o], dtype=np.float64)
    return z[o][min(np.searchsorted(c, share * c[-1]), len(o) - 1)]


def fairness(z, y, old, half, w):
    """MEASURES, averaged over the two ways round: the limit is set on one half of month 5 and used on the other."""
    out, legit = np.zeros(len(MEASURES)), y == 0
    for cal, use in ((0, 1), (1, 0)):
        c, u = half == cal, half == use
        flag = z > threshold(z[c & legit], w[c & legit])
        own = np.zeros(len(z), bool)
        for g in (old, ~old):
            own[g] = z[g] > threshold(z[c & legit & g], w[c & legit & g])
        rate = lambda f, m: float((w[m] * f[m]).sum() / w[m].sum())
        a, b = rate(flag, u & legit & old), rate(flag, u & legit & ~old)
        out += np.array([math.log(a / b), a, b, rate(flag, u & ~legit), rate(flag, u & ~legit & old), rate(flag, u & ~legit & ~old), rate(own, u & ~legit)]) / 2
    return out


def reliability(z, y, old, bank, half):
    """Coverage of class-conditional conformal sets at 90%, and how close the probabilities are to what happens."""
    from src.conformal.calibration import ConformalCalibrator
    p = 1 / (1 + np.exp(-z.astype(np.float64)))
    P2, out = np.stack([1 - p, p], 1), {}
    for cal, use in ((0, 1), (1, 0)):
        c, u = half == cal, half == use
        k = ConformalCalibrator(alpha=ALPHA).fit(P2[c], y[c])
        S = k.prediction_sets(P2[u])
        cov = S[np.arange(u.sum()), y[u]]
        sub = {'frauds': y[u] == 1, 'honest': y[u] == 0, 'frauds over 50': (y[u] == 1) & old[u], 'frauds 50 or under': (y[u] == 1) & ~old[u],
               'honest over 50': (y[u] == 0) & old[u], 'honest 50 or under': (y[u] == 0) & ~old[u], **{f'frauds, bank {b}': (y[u] == 1) & (bank[u] == b) for b in range(5)}}
        got = {f'coverage, {n}': float(cov[m].mean()) for n, m in sub.items() if m.any()}
        got['sent to review'] = float((S.sum(1) != 1).mean())
        e = np.array_split(np.argsort(p[u], kind='stable'), 15)
        got['calibration error'] = float(sum(len(i) * abs(p[u][i].mean() - y[u][i].mean()) for i in e) / u.sum())
        got['mean probability over fraud rate'] = float(p[u].mean() / y[u].mean())
        for n, v in got.items():
            out[n] = out.get(n, 0) + v / 2
    return out


def read_run(job):
    P = wb.pool()
    with np.load(os.path.join(wb.CACHE, 'age.npz')) as a:
        old, bank = a['old'], a['bank']
    with np.load(name_of(*job)) as r:
        z, info = r['z'].astype(np.float64), {k: r[k] for k in ('sigma', 'q', 'steps')}
    y, half, g = P['yv'].astype(int), P['half'], np.random.default_rng([wb.SEED, 4])
    draws = [g.poisson(1.0, len(y)).astype(np.float64) for _ in range(wb.N_DRAWS)]
    ap = wb.weighted_ap(y, z)(np.ones(len(y)))
    o = np.argsort(-z, kind='stable')                                           # sorted once, so the sorts inside are cheap
    s = (z[o], y[o], old[o], half[o])
    return job, fairness(*s, np.ones(len(y))), np.array([fairness(*s, w[o]) for w in draws]), {**reliability(z, y, old, bank, half), 'average precision': ap}, info


def report(args):
    from src.dp.accountant import epsilon_after_steps
    V, B, L, eps = {a: np.zeros((SEEDS, len(MEASURES))) for a in ARMS}, {a: np.zeros((SEEDS, wb.N_DRAWS, len(MEASURES))) for a in ARMS}, {a: [None] * SEEDS for a in ARMS}, []
    with ProcessPoolExecutor(args.workers) as ex:
        for (a, s), v, b, rel, i in ex.map(read_run, [(a, s) for a in ARMS for s in range(SEEDS)]):
            V[a][s], B[a][s], L[a][s] = v, b, rel
            if 'private' in a:
                eps += [epsilon_after_steps(float(x), float(q), int(t), 1e-7) for x, q, t in zip(i['sigma'], i['q'], i['steps'])]
    M = {a: {m: wb.means((V[a][:, k], B[a][:, :, k])) for k, m in enumerate(MEASURES)} for a in ARMS}
    fair = {a: {m: [float(V[a][:, k].mean()), *wb.Q(M[a][m])] for k, m in enumerate(MEASURES)} for a in ARMS}
    diff = {}
    for a, b in PAIRS:
        diff[f'{a} against {b}'] = {m: [float((V[a][:, k] - V[b][:, k]).mean()), *wb.Q(M[a][m] - M[b][m])] for k, m in enumerate(MEASURES)}
        wider = np.abs(M[a]['gap']) - np.abs(M[b]['gap'])
        diff[f'{a} against {b}']['size of the gap'] = [abs(fair[a]['gap'][0]) - abs(fair[b]['gap'][0]), *wb.Q(wider)]
    word = lambda d: 'wider' if d[1] > 0 else 'narrower' if d[2] < 0 else 'no clear change'
    main = {'FedBin flags honest customers over 50 this many times as often as others': [math.exp(x) for x in fair['bins private']['gap']],
            'unequal (interval leaves out equality)': not fair['bins private']['gap'][1] <= 0 <= fair['bins private']['gap'][2],
            'bins make the gap': word(diff['bins private against none private']['size of the gap']), 'privacy makes the gap, with bins': word(diff['bins private against bins plain']['size of the gap']),
            'privacy makes the gap, without bins': word(diff['none private against none plain']['size of the gap']),
            'removing age makes the gap': word(diff['bins private, no age against bins private']['size of the gap']), 'largest epsilon': max(eps)}
    rel = {a: {k: [float(np.mean([r[k] for r in L[a]])), float(np.std([r[k] for r in L[a]], ddof=1))] for k in L[a][0]} for a in ARMS}
    c = rel['bins private']
    main['FedBin coverage of frauds and honest customers within 2 points of 90%'] = all(abs(c[f'coverage, {k}'][0] - 0.9) <= 0.02 for k in ('frauds', 'honest'))
    main['groups of frauds covered below 85%'] = [k for k, v in c.items() if k.startswith('coverage, frauds') and v[0] < 0.85]
    f3 = lambda v: f'{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})'
    T = ['| Model | ' + ' | '.join(('log of the flag ratio, over 50 to others',) + MEASURES[1:]) + ' |', '|' + '---|' * (len(MEASURES) + 1)] + [f'| {a} | ' + ' | '.join(f3(fair[a][m]) for m in MEASURES) + ' |' for a in ARMS]
    D = ['| Comparison | Size of the gap | ' + ' | '.join(MEASURES) + ' |', '|' + '---|' * (len(MEASURES) + 2)] + [f'| {k} | {f3(d["size of the gap"])} | ' + ' | '.join(f3(d[m]) for m in MEASURES) + ' |' for k, d in diff.items()]
    R = ['| Measure | ' + ' | '.join(ARMS) + ' |', '|' + '---|' * (len(ARMS) + 1)] + [f'| {k} | ' + ' | '.join(f'{rel[a][k][0]:.3f} ± {rel[a][k][1]:.3f}' for a in ARMS) + ' |' for k in rel[ARMS[0]]]
    text = (f'# Fairness by age, and reliability\n\nPlan: `PROTOCOL.md`. Month 5, {SEEDS} seeds.\n\n' + '\n'.join(f'- {k}: {v}' for k, v in main.items())
            + '\n\n## Fairness: 5% of honest customers flagged overall\n\n' + '\n'.join(T) + '\n\n' + '\n'.join(D) + '\n\n## Reliability: mean and spread over seeds\n\n' + '\n'.join(R) + '\n')
    with open(os.path.join(OUT, 'results.json'), 'w') as f:
        json.dump({'main': main, 'fairness': fair, 'differences': diff, 'reliability': rel}, f, indent=1)
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    sys.stdout.buffer.write(text.encode('utf-8'))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['facts', 'run', 'report'])
    ap_.add_argument('--workers', type=int, default=4)
    a_ = ap_.parse_args()
    if wb.TEST:
        print('PRACTICE on made-up folds in', wb.TEST)
    globals()[a_.command](a_)
