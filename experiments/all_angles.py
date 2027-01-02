# -*- coding: utf-8 -*-
"""Does the gain from bins on Bank Account Fraud survive other reasonable choices of cleaning, scaling, balancing, training and banks?

Plan: results/final/protocol_all_angles/PROTOCOL.md (written before the first run).

    python experiments/all_angles.py prepare     # every version of the inputs, from months 0 to 5 of the original file; trains nothing private
    python experiments/all_angles.py run         # resumable
    python experiments/all_angles.py report

One choice is changed at a time, for every model alike. Months 6 and 7 are dropped as soon as the file is read. Nothing of the European card
or IEEE-CIS data is opened. WHEN_BINS_TEST_DIR is for practice on a made-up file only.
"""
import argparse
import csv
import hashlib
import json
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

DATA = os.path.join(wb.TEST or ROOT, 'data', 'baf')
CACHE = os.path.join(DATA, 'angles')
OUT = os.path.join(wb.TEST or ROOT, 'results', 'final', 'protocol_all_angles')
SEEDS, ROUNDS, BATCH = 3 if wb.TEST else 5, 20, 1024 // (4 if wb.TEST else 1)
MODELS = {'none': None, 'bins': wb.W32, 'both': bb.BOTH, 'flags': wb.FLAG}
LEAST = 0.02                                                                    # fixed in the plan
SEED = 20270103

# The published range of every binned input, from the dataset's datasheet. Codes that the datasheet calls missing are left out of the range.
RANGES = {'income': (0.1, 0.9), 'name_email_similarity': (0, 1), 'prev_address_months_count': (0, 380), 'current_address_months_count': (0, 429),
          'customer_age': (10, 90), 'days_since_request': (0, 79), 'intended_balcon_amount': (0, 114), 'zip_count_4w': (1, 6830),
          'velocity_6h': (-175, 16818), 'velocity_24h': (1297, 9586), 'velocity_4w': (2825, 7020), 'bank_branch_count_8w': (0, 2404),
          'date_of_birth_distinct_emails_4w': (0, 39), 'credit_risk_score': (-191, 389), 'bank_months_count': (0, 32),
          'proposed_credit_limit': (200, 2000), 'session_length_in_minutes': (0, 107), 'device_distinct_emails_8w': (0, 2)}
COUNTS = ('prev_address_months_count', 'current_address_months_count', 'days_since_request', 'zip_count_4w', 'bank_branch_count_8w',
          'date_of_birth_distinct_emails_4w', 'bank_months_count', 'session_length_in_minutes', 'device_distinct_emails_8w')   # counts and durations
NARROW = ('minmax', 'public', 'public log')                                     # spread over [-5, 5] for the bins; plain values are used on [-1, 1]

NOW = dict(prep='now', flags=True, drop=False, banks='device', batch=BATCH, clip=1.0, weights=None, keep=1.0, train=5)


def changes():
    """{name: (settings, encodings)}. Everything not named stays as it is now."""
    c = {'as it is now': {}, 'missing values: mean': {'prep': 'mean'}, 'missing values: no flags': {'flags': False}, 'outliers: 1% of rows dropped': {'drop': True},
         'scaling: standardised only': {'prep': 'standard'}, 'scaling: min-max': {'prep': 'minmax'}, 'scaling: by rank': {'prep': 'rank'},
         'scaling: each bank fits its own': {'prep': 'each bank'}, 'scaling: published ranges': {'prep': 'public'},
         'scaling: published ranges, log of counts': {'prep': 'public log'}, 'balance: class weights': {'weights': (0.505, 50.0)},
         'balance: one in ten honest rows kept': {'keep': 0.1}, 'training: clipping 0.5': {'clip': 0.5}, 'training: clipping 2': {'clip': 2.0},
         'training: batch 4096': {'batch': 4 * BATCH}, 'banks: 5 equal random': {'banks': 5}, 'banks: 10 equal random': {'banks': 10},
         'time: months 0-2, scored on 3': {'prep': 'months 0-2', 'train': 3}, 'time: months 0-3, scored on 4': {'prep': 'months 0-3', 'train': 4}}
    out = {k: (dict(NOW, **v), {m: e for m, e in MODELS.items() if m != 'flags' or not v}) for k, v in c.items()}   # flags: on the present choice only
    for name, e in (('8', ('width', 8)), ('16', ('width', 16)), ('64', ('width', 64)), ('128', ('width', 128)), ('32 of equal frequency', ('frequency', 32))):
        out[f'bins: {name}'] = (dict(NOW), {'bins': e})
    return out


# --------------------------------------------------------------------------- the versions of the inputs

def spread(x, lo, hi):
    return np.clip((x - lo) / (hi - lo) * 10 - 5, -5, 5)


def published(df, log):
    """Scaling by the published ranges only. Missing values take the bottom of the range; their flag is a separate input."""
    import baf_prepare as bp
    cols = []
    for c in bp.CONTINUOUS:
        (lo, hi), x = RANGES[c], df[c].to_numpy(np.float64)
        if c in bp.MISSING_MINUS_ONE + bp.MISSING_NEGATIVE:
            x = np.where(bp.missing_mask(df, c), lo, x)
        f = np.log1p if log and c in COUNTS else (lambda v: v)
        cols.append(spread(f(np.clip(x, lo, hi)), f(lo), f(hi)))
    return np.stack(cols, 1)


def prepare(_):
    """Every fit uses the pooled training months only, except `each bank` (that bank's training months) and the published ranges (no fit)."""
    import baf_prepare as bp
    import pandas as pd
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import QuantileTransformer
    os.makedirs(CACHE, exist_ok=True)
    df = pd.read_csv(os.path.join(DATA, 'Base.csv'))
    df = df[df['month'] <= 5]                                                   # the rows of months 6 and 7 go no further than this line
    names = sorted(df[bp.KEY].unique().tolist())
    bank = df[bp.KEY].map({v: k for k, v in enumerate(names)}).to_numpy(np.int8)
    month, y, cont = df['month'].to_numpy(np.int8), df[bp.LABEL].to_numpy(np.int8), list(bp.CONTINUOUS)
    tr, n_cont = month <= 4, len(cont)
    save = lambda name, X: np.save(os.path.join(CACHE, name + '.npy'), np.clip(X, -5, 5).astype(np.float32))

    def power(fit, use):
        f = bp.fit_preprocessing(df[fit])
        return bp.transform(df[use], f)
    X, cols = power(tr, slice(None))
    if not wb.TEST or os.path.isdir(wb.FOLDS):                                  # the version in use must be the one already on disk
        for b in range(5):
            for fold, m in (('train', tr), ('validation', ~tr)):
                if not np.array_equal(np.load(os.path.join(wb.FOLDS, f'bank_{b}', f'{fold}_X.npy')), X[(bank == b) & m]):
                    raise SystemExit(f'bank {b} {fold}: not the rows the other studies use')
    save('now', X[:, :n_cont])
    rest = X[:, n_cont:]
    if set(np.unique(rest)) - {0.0, 1.0}:
        raise SystemExit('the other inputs should be zeros and ones')
    forest = IsolationForest(n_estimators=100, max_samples=256, contamination=0.01, random_state=SEED, n_jobs=1).fit(X[tr])
    odd = np.zeros(len(X), bool)
    odd[tr] = forest.predict(X[tr]) == -1
    np.savez(os.path.join(CACHE, 'common.npz'), rest=rest.astype(np.uint8), missing=np.array([c.endswith('__missing') for c in cols[n_cont:]]), y=y, month=month, bank=bank, odd=odd)
    for last in (2, 3):                                                         # the other inputs are the same in every version: nothing is fitted there but the list of categories
        save(f'months 0-{last}', power(month <= last, slice(None))[0][:, :n_cont])
    own = np.empty((len(X), n_cont), np.float32)
    for b in range(5):
        own[bank == b] = power(tr & (bank == b), bank == b)[0][:, :n_cont]
    save('each bank', own)
    means, medians = {}, {}
    for c in bp.MISSING_MINUS_ONE + bp.MISSING_NEGATIVE:
        v = df.loc[tr & ~bp.missing_mask(df, c).to_numpy(), c]
        means[c], medians[c] = float(v.mean()), float(v.median())
    from sklearn.preprocessing import PowerTransformer
    M = bp.impute(df, means)[cont].to_numpy(np.float64)
    save('mean', PowerTransformer(method='yeo-johnson', standardize=True).fit(M[tr]).transform(M))
    Z = bp.impute(df, medians)[cont].to_numpy(np.float64)
    save('standard', (Z - Z[tr].mean(0)) / Z[tr].std(0))
    save('minmax', spread(Z, Z[tr].min(0), Z[tr].max(0)))
    save('rank', QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=200000, random_state=SEED).fit(Z[tr]).transform(Z))
    save('public', published(df, False))
    save('public log', published(df, True))
    facts = {'rows': len(df), 'frauds by month': {int(m): int(y[month == m].sum()) for m in range(6)}, 'rows by month': {int(m): int((month == m).sum()) for m in range(6)},
             'outliers dropped': int(odd.sum()), 'frauds among them': int(y[odd].sum()),
             'busiest of 32 bins, share of training rows, mean over inputs': {p: round(busiest(np.load(os.path.join(CACHE, p + '.npy'))[tr]), 3) for p in
                                                                              ('now', 'standard', 'minmax', 'rank', 'public', 'public log')}}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'FACTS.json'), 'w') as f:
        json.dump(facts, f, indent=1)
    print(json.dumps(facts, indent=1))


def busiest(X):
    idx = np.clip(((X + 5) / 10 * 32).astype(int), 0, 31)
    return float(np.mean([np.bincount(idx[:, j]).max() / len(X) for j in range(X.shape[1])]))


# --------------------------------------------------------------------------- class weights

class WeightedBatch:
    """A batch whose rows' losses are multiplied by w before clipping: each row's gradient, and so its norm, is w times as large."""

    def __init__(self, b, w):
        self.b, self.w, self.sq = b, w, w * w * (b.sq + 1.0) - 1.0

    def logits(self, W):
        return self.b.logits(W)

    def grad(self, R):
        return self.b.grad(self.w[:, None] * R)


class Weighted(fl.Table):
    def __init__(self, t, weights):
        self.cont, self.rest, self.y, self.n = t.cont, t.rest, t.y, t.n
        self.w = torch.tensor(weights, dtype=torch.float32)[t.y]

    def encode(self, bins):
        enc, w = super().encode(bins), self.w
        inner = enc.batch
        enc.batch = lambda i: WeightedBatch(inner(i), w[i])
        return enc


# --------------------------------------------------------------------------- one run

_LAST = (None, None)


def draw(s, seed):
    """Training banks (continuous inputs on the scale of the bins) and scoring rows: the same for every model and learning rate."""
    global _LAST
    k = json.dumps([s, seed if s['banks'] != 'device' or s['keep'] < 1 else 0], sort_keys=True)
    if _LAST[0] == k:
        return _LAST[1]
    C = np.load(os.path.join(CACHE, s['prep'] + '.npy'), mmap_mode='r')
    with np.load(os.path.join(CACHE, 'common.npz')) as z:
        D = {n: z[n] for n in z.files}
    rest = D['rest'] if s['flags'] else D['rest'][:, ~D['missing']]
    r = np.random.default_rng([SEED, 1, seed])
    use = D['month'] < s['train']
    if s['drop']:
        use &= ~D['odd']
    if s['keep'] < 1:                                                           # one coin per honest row, so no row affects whether another is kept
        use &= (D['y'] == 1) | (r.random(len(use)) < s['keep'])
    rows = np.flatnonzero(use)
    groups = [rows[D['bank'][rows] == b] for b in range(5)] if s['banks'] == 'device' else np.array_split(r.permutation(rows), s['banks'])
    table = lambda i: fl.Table(np.asarray(C[np.sort(i)]), rest[np.sort(i)], D['y'][np.sort(i)])
    score = np.flatnonzero(D['month'] == s['train'])
    _LAST = (k, ([table(i) for i in groups], table(score), D['y'][score]))
    return _LAST[1]


def place(banks, V, enc, plain):
    """Tables and bin count for one encoding. `plain` is the scale of the plain values next to the scale that is binned."""
    small = lambda t: t if plain == 1 else fl.Table(t.cont * plain, t.rest, t.y)
    if enc is None:
        return [small(b) for b in banks], small(V), None
    if enc == wb.FLAG:
        return wb.placed([small(b) for b in banks], small(V), enc)
    if enc == bb.BOTH:
        add = lambda t: fl.Table(t.cont, torch.cat([t.rest, t.cont * plain], 1), t.y)
        return [add(b) for b in banks], add(V), enc[1]
    return wb.placed(banks, V, enc)


_BOOT = {}


def measures(yv, z):
    """AP on all scoring rows, on each half, and on each half for the same 200 resamplings in every run that is scored on the same month."""
    n = len(yv)
    if n not in _BOOT:
        g = np.random.default_rng([SEED, 2, n])
        _BOOT.clear()
        _BOOT[n] = (g.permutation(n) % 2, [g.poisson(1.0, n).astype(np.uint8) for _ in range(wb.N_DRAWS)])
    (half, draws), ap = _BOOT[n], wb.weighted_ap(yv, z)
    return {'ap': ap(np.ones(n)), 'ap_half': [ap((half == h).astype(np.float64)) for h in (0, 1)],
            'boot_half': [[round(ap(w * (half == h)), 6) for w in draws] for h in (0, 1)]}


def path_of(s, enc, lr, seed, rep=0):
    d = json.dumps({**s, 'encoding': enc, 'lr': lr, 'seed': seed}, sort_keys=True)
    return os.path.join(OUT, 'runs', hashlib.sha256(d.encode()).hexdigest()[:16] + '.json')


def one(job):
    if os.path.exists(path_of(*job)):
        return 0.0
    s, enc, lr, seed = job
    torch.set_num_threads(1)
    t0 = time.time()
    banks, V, yv = draw(s, seed)
    banks, V, bins = place(banks, V, enc, 0.2 if s['prep'] in NARROW else 1)
    if s['weights']:
        banks = [Weighted(b, s['weights']) for b in banks]
    W, info = fl.federate(banks, bins=bins, lr=lr, rounds=ROUNDS, seed=seed, batch=s['batch'], clip=s['clip'])
    rec = {'settings': s, 'encoding': enc, 'lr': lr, 'seed': seed, 'info': info, 'scoring_frauds': int(yv.sum()), 'scoring_rows': len(yv), **measures(yv, fl.score(W, V, bins)),
           'seconds': time.time() - t0}
    with open(path_of(*job) + '.tmp', 'w') as f:
        json.dump(rec, f)
    os.replace(path_of(*job) + '.tmp', path_of(*job))
    return rec['seconds']


def rates(name):
    p = os.path.join(OUT, 'WIDER_RATES.json')
    return wb.RATES + ((0.3,) if os.path.exists(p) and name in json.load(open(p)) else ())


shares_baseline = lambda name: name == 'as it is now' or name.startswith('bins: ')


def jobs():
    return [(s, e, lr, seed) for name, (s, encs) in changes().items() for seed in range(SEEDS) for e in encs.values() for lr in rates(name)]


def run(args):
    import baf_mlp_bins as mb                                                   # the check for mains power only
    if not os.path.exists(os.path.join(OUT, 'FACTS.json')):
        raise SystemExit('run `prepare` first')
    os.makedirs(os.path.join(OUT, 'runs'), exist_ok=True)
    bb.same_code(OUT, __file__, os.path.join(ROOT, 'experiments', 'baf_prepare.py'))
    todo = list({path_of(*j): j for j in jobs() if not os.path.exists(path_of(*j))}.values())
    print(f'{time.strftime("%d %b %H:%M:%S")} {len(todo)} runs to do, {args.workers} at a time', flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(args.workers) as ex:
        it, live = iter(todo), set()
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
            if done % 25 == 0 or done == len(todo):
                print(f'{time.strftime("%H:%M:%S")} {done}/{len(todo)}, {(time.time() - t0) / done:.1f} s a run overall', flush=True)


# --------------------------------------------------------------------------- report

def load(*job):
    with open(path_of(*job)) as f:
        return json.load(f)


def ours(f, *a):
    """wb.tuned or wb.fixed on this study's runs."""
    old, wb.load = wb.load, load
    try:
        return f(*a)
    finally:
        wb.load = old


def reading(c):
    """As fixed in the plan, for bins (or another model) against no bins."""
    if c['gain_interval'][1] < 0:
        return 'bins lose'
    if c['gain_interval'][0] <= 0:
        return 'no clear gain'
    return 'holds' if c['gain'] >= LEAST else 'smaller'


def report(_):
    from src.dp.accountant import epsilon_after_steps
    seeds, table, edge, eps = range(SEEDS), {}, [], 0.0
    base = NOW, None
    for name, (s, encs) in changes().items():
        T = {m: ours(wb.tuned, s, e, rates(name), seeds) for m, e in encs.items()}
        Z = {m: ours(wb.fixed, s, e, wb.FROZEN, seeds) for m, e in encs.items()}
        if 'none' not in T:                                                     # only the bins change, so the unbinned model is the one in use now
            T['none'], Z['none'] = ours(wb.tuned, *base, rates('as it is now'), seeds), ours(wb.fixed, *base, wb.FROZEN, seeds)
        if len(rates(name)) == len(wb.RATES) and any(T[m][2].get(0.1, 0) > SEEDS for m in encs):
            edge.append(name)
        for m, e in encs.items():
            i = load(s, e, wb.FROZEN, 0)['info']
            eps = max([eps] + [epsilon_after_steps(sg, q, st, 1e-7) for sg, q, st in zip(i['sigma'], i['q'], i['steps'])])
        pairs = [(a, b) for a, b in (('bins', 'none'), ('both', 'none'), ('both', 'bins'), ('flags', 'none'), ('bins', 'flags')) if a in T and b in T]
        row = {'ap': {m: float(v[0].mean()) for m, v in T.items()}, 'rates': {m: v[2] for m, v in T.items()},
               'compare': {f'{a} - {b}': wb.compare(T[a][:2], T[b][:2]) for a, b in pairs}, 'frozen rate': {f'{a} - {b}': wb.compare(Z[a], Z[b]) for a, b in pairs}}
        for c in (*row['compare'].values(), *row['frozen rate'].values()):
            c.pop('log_ratio_draws')
        table[name] = {**row, 'reading': {m: reading(row['compare'][f'{m} - none']) for m in ('bins', 'both', 'flags') if m in T}}
    if any(shares_baseline(k) for k in edge):                                   # the rows on bins use the unbinned model of the present choice: same rates for all of them
        edge = [k for k in table if k in edge or (shares_baseline(k) and len(rates(k)) == len(wb.RATES))]
    if edge:
        p = os.path.join(OUT, 'WIDER_RATES.json')
        have = json.load(open(p)) if os.path.exists(p) else []
        with open(p, 'w') as f:
            json.dump(have + edge, f)
        raise SystemExit(f'0.1 is the best rate at the edge of the grid in {edge}: 0.3 was added there for every model. Use `run`, then `report` again.')
    first = table['as it is now']['reading']['bins']
    other = {k: v['reading']['bins'] for k, v in table.items() if k != 'as it is now' and v['reading']['bins'] != 'holds'}
    main = {'as it is now': first, 'every change holds': first == 'holds' and not other, 'changes that do not hold': other, 'changes tested': len(table) - 1, 'seeds': SEEDS, 'largest epsilon': eps}
    g = lambda c: f"{c['gain']:+.4f} ({c['gain_interval'][0]:+.4f} to {c['gain_interval'][1]:+.4f})" if c else ''
    a = lambda r, m: f"{r['ap'][m]:.4f}" if m in r['ap'] else ''
    L = ['| Change | No bins | Bins | Both | Flags | Bins minus no bins | Reading | Seeds won | Bins minus no bins, rate 0.003 | Both minus no bins | Bins minus flags |', '|' + '---|' * 11]
    for k, r in table.items():
        c = r['compare']
        L.append(f"| {k} | {a(r, 'none')} | {a(r, 'bins')} | {a(r, 'both')} | {a(r, 'flags')} | {g(c['bins - none'])} | {r['reading']['bins']} | {c['bins - none']['seeds_won']}/{SEEDS} | "
                 f"{g(r['frozen rate']['bins - none'])} | {g(c.get('both - none'))} | {g(c.get('bins - flags'))} |")
    text = '# The gain from bins under other choices\n\nPlan: `PROTOCOL.md`. Exploratory; describes, does not test.\n\n' + '\n'.join(f'- {k}: {v}' for k, v in main.items()) + '\n\n' + '\n'.join(L) + '\n'
    with open(os.path.join(OUT, 'results.json'), 'w') as f:
        json.dump({'main': main, 'changes': table}, f, indent=1)
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    with open(os.path.join(OUT, 'RUNS.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow('change model rate seed ap ap_half_a ap_half_b'.split())
        for name, (s, encs) in changes().items():
            for m, e in encs.items():
                for lr in rates(name):
                    for k in seeds:
                        x = load(s, e, lr, k)
                        w.writerow([name, m, lr, k, *(round(v, 6) for v in (x['ap'], *x['ap_half']))])
    sys.stdout.buffer.write(text.encode('utf-8'))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['prepare', 'run', 'report'])
    ap_.add_argument('--workers', type=int, default=5)
    a_ = ap_.parse_args()
    if wb.TEST:
        print('PRACTICE on a made-up file in', wb.TEST)
    globals()[a_.command](a_)
