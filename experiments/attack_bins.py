# -*- coding: utf-8 -*-
"""Can someone who sees the model tell whose transaction it was trained on, and do bins make that easier?

Plan: results/final/protocol_attack_bins/PROTOCOL.md (written before the first run).

    python experiments/attack_bins.py facts       # how many rows of each kind are attacked; trains nothing
    python experiments/attack_bins.py run         # resumable
    python experiments/attack_bins.py report
    python experiments/attack_bins.py rebuild     # part 3: rebuild a transaction from what its bank sends; trains nothing, about a minute

Reads Bank Account Fraud's training folds (months 0 to 4) and, for usefulness only, its validation fold (month 5). Opens no test window.
Logistic regression only, on `fast_dp_logreg.py`. WHEN_BINS_TEST_DIR is for practice on made-up folds only.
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

OUT = os.path.join(wb.TEST or ROOT, 'results', 'final', 'protocol_attack_bins')
S, LR, ROUNDS, EPS, DELTA = 20270103, 0.003, 20, 3.0, 1e-7
ENC = {'none': None, 'bins': wb.W32, 'both': bb.BOTH}
GROUPS = ('ordinary', 'fraud', 'rare', 'planted', 'worst')
REAL = GROUPS[:3]
# part 1: five banks. part 2: one small bank, more repeats, to check the noise itself
PARTS = {1: dict(banks=5, rows=44000 // wb.SCALE, fixed=43300 // wb.SCALE, frauds=76 if not wb.TEST else 8, batch=1024 // (4 if wb.TEST else 1), models=128 if not wb.TEST else 12),
         2: dict(banks=1, rows=4092 // (4 if wb.TEST else 1), fixed=4092 // (4 if wb.TEST else 1), frauds=76 if not wb.TEST else 8, batch=1024 // (4 if wb.TEST else 1), models=3000 if not wb.TEST else 40)}
ARMS = {1: (('none', 'plain', 1.0), ('bins', 'plain', 1.0), ('both', 'plain', 1.0), ('bins', 'clip', 1.0), ('none', 'private', 1.0), ('bins', 'private', 1.0), ('both', 'private', 1.0)),
        2: (('bins', 'private', 1.0), ('bins', 'private', 0.5), ('bins', 'private', 0.125))}    # the last two are broken on purpose: too little noise
SIZES = {'ordinary': 400, 'fraud': 150, 'rare': 100, 'planted': 40, 'worst': 4} if not wb.TEST else {'ordinary': 10, 'fraud': 6, 'rare': 6, 'planted': 6, 'worst': 2}
STATS = ('final, margin', 'final, own bins', 'uploads, margin', 'uploads, own bins')
_C = {}


def position(cont):
    return np.clip(((cont + 5) / 10 * 32).astype(int), 0, 31)


def setup(part):
    """The fixed rows of every bank, and the rows under attack (each is in bank 0's data or not, by a fair coin for every model)."""
    if part in _C:
        return _C[part]
    P, p, r = wb.pool(), PARTS[part], np.random.default_rng([S, part])
    X, y, m = P['X'], P['y'], wb.N_CONT
    bad, good = r.permutation(np.flatnonzero(y == 1)), r.permutation(np.flatnonzero(y == 0))
    take = lambda a, n: (a[:n], a[n:])
    banks = []
    for b in range(p['banks']):                                                 # in part 1 bank 0's frauds are the attacked ones
        f = 0 if b == 0 and part == 1 else p['frauds']
        i, bad = take(bad, f)
        j, good = take(good, (p['fixed'] if b == 0 else p['rows']) - f)
        banks.append(np.r_[i, j])
    fixed = np.concatenate(banks)
    count = np.stack([np.bincount(c, minlength=32) for c in position(X[fixed, :m]).T])
    whole = np.stack([np.bincount(c, minlength=32) for c in position(X[:, :m]).T])
    kinds, idx = [], []
    if part == 1:
        left = np.r_[bad, good]
        few = left[(count[np.arange(m), position(X[left, :m])] <= 5).any(1)]
        few = r.permutation(few)[:SIZES['rare']]
        rest = np.setdiff1d(good, few)
        for k, a in (('ordinary', r.permutation(rest)), ('fraud', np.setdiff1d(bad, few)), ('rare', few)):
            a = r.permutation(a)[:SIZES[k]]
            kinds += [k] * len(a)
            idx.append(a)
    A, ya = (X[np.concatenate(idx)], y[np.concatenate(idx)]) if idx else (X[:0], y[:0])
    empty = [list(r.permutation(np.flatnonzero(w == 0))) for w in whole]         # bins no real row falls in
    centre = lambda b: -5 + (b + 0.5) * 10 / 32
    made = []
    for k in range(SIZES['worst']):                                             # every input in an empty bin of its own, where there is one
        row = X[good[-1 - k]].copy()
        for j in range(m):
            if empty[j]:
                row[j] = centre(empty[j].pop())
        made.append(row)
        kinds.append('worst')
    spare = [(j, b) for j in range(m) for b in empty[j]]
    for k, s in enumerate(r.permutation(len(spare))[:SIZES['planted'] if part == 1 else 0]):   # one input in an empty bin of its own
        row = X[good[-100 - k]].copy()
        row[spare[s][0]] = centre(spare[s][1])
        made.append(row)
        kinds.append('planted')
    A, ya = np.concatenate([A, np.array(made, np.float32)]), np.r_[ya, np.ones(len(made), np.int8)].astype(np.int8)
    _C[part] = dict(banks=[(X[i], y[i]) for i in banks], A=A, ya=ya, kinds=np.array(kinds), share=1 / (1 + count[np.arange(m), position(A[:, :m])]))
    return _C[part]


def coins(part, model):
    return np.random.default_rng([S, part, 1, model]).random(len(setup(part)['ya'])) < 0.5


def train(banks, bins, mode, lr, batch, seed, noise=1.0, fixed_seed=None):
    """`fl.federate`, also returning the initial model and the sum of bank 0's own updates."""
    enc = [b.encode(bins) for b in banks]
    n = np.array([b.n for b in banks], float)
    sigma = [fl.sigma_for(EPS, DELTA, int(k), batch, ROUNDS) * noise if mode == 'private' else 0.0 for k in n]
    first = W = fl.init_weights(enc[0].dim, seed)
    rs, rn = torch.Generator(), torch.Generator()
    if fixed_seed is None:
        rs.seed(), rn.seed()
    else:
        rs.manual_seed(fixed_seed * 7919 + 1), rn.manual_seed(fixed_seed * 7919 + 2)
    up = torch.zeros_like(W)
    for _ in range(ROUNDS):
        parts = [fl.local_epoch(W, e, b.y, lr=lr, batch=batch, sigma=s, clip=1.0, mode=mode, rng_sample=rs, rng_noise=rn) for e, b, s in zip(enc, banks, sigma)]
        up += parts[0] - W
        W = sum(float(k) * p for k, p in zip(n / n.sum(), parts))
    return W, first, up, sigma


def statistics(D, targets, bins, share):
    """What a change D of the weights says about each attacked row: its margin, and its own bins weighted by how few fixed rows use them."""
    enc, d = targets.encode(bins), D[1] - D[0]
    z = enc.logits(D)
    own = (d[enc.pos.long()] * torch.as_tensor(share, dtype=torch.float32)).sum(1) if bins else torch.full((targets.n,), float('nan'))
    return [(z[:, 1] - z[:, 0]).numpy(), own.numpy()]


def name_of(part, arm, model):
    return os.path.join(OUT, 'runs', f'part{part}_{arm[0]}_{arm[1]}_{arm[2]}_{model}.npz')


def one(job):
    part, arm, model = job
    if os.path.exists(name_of(*job)):
        return
    torch.set_num_threads(1)
    c, m, inside = setup(part), wb.N_CONT, coins(part, model)
    T = lambda X, y: fl.Table(X[:, :m], X[:, m:], y)
    X0, y0 = c['banks'][0]
    banks = [T(np.concatenate([X0, c['A'][inside]]), np.r_[y0, c['ya'][inside]])] + [T(*b) for b in c['banks'][1:]]
    P = wb.pool()
    V = T(P['Xv'], P['yv'])
    both = T(np.concatenate([c['A'], P['Xv']]), np.r_[c['ya'], P['yv']])
    banks, both, bins = bb.place(banks, both, ENC[arm[0]])
    targets = fl.Table(both.cont[:len(inside)], both.rest[:len(inside)], both.y[:len(inside)])
    V = fl.Table(both.cont[len(inside):], both.rest[len(inside):], both.y[len(inside):])
    W, first, up, sigma = train(banks, bins, arm[1], LR, PARTS[part]['batch'], 0, arm[2])
    got = np.stack(statistics(W - first, targets, bins, c['share']) + statistics(up, targets, bins, c['share']), 1).astype(np.float32)
    ap = wb.weighted_ap(P['yv'], fl.score(W, V, bins))(np.ones(V.n)) if part == 1 else float('nan')
    np.savez(name_of(*job)[:-4] + '.tmp.npz', stats=got, ap=ap, n=[b.n for b in banks], sigma=sigma)
    os.replace(name_of(*job)[:-4] + '.tmp.npz', name_of(*job))


def jobs():
    return [(part, arm, k) for part in PARTS for k in range(PARTS[part]['models']) for arm in ARMS[part]]


def facts(_):
    os.makedirs(OUT, exist_ok=True)
    c = setup(1)
    out = {'rows attacked': {g: int((c['kinds'] == g).sum()) for g in GROUPS}, 'frauds among the rare rows': int(c['ya'][c['kinds'] == 'rare'].sum()),
           'rare rows with a bin no fixed row uses': int((c['share'][c['kinds'] == 'rare'].max(1) == 1).sum()),
           'inputs of the worst-case rows in an empty bin': (c['share'][c['kinds'] == 'worst'] == 1).sum(1).tolist(), 'part 2': {'worst': int((setup(2)['kinds'] == 'worst').sum())},
           'bank 0 rows, fewest and most': [len(c['banks'][0][1]), len(c['banks'][0][1]) + len(c['ya'])]}
    with open(os.path.join(OUT, 'FACTS.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def run(args):
    import baf_mlp_bins as mb                                                   # the check for mains power only
    os.makedirs(os.path.join(OUT, 'runs'), exist_ok=True)
    bb.same_code(OUT, __file__)
    todo = [j for j in jobs() if not os.path.exists(name_of(*j))]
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
            if done % 100 == 0 or done == len(todo):
                print(f'{time.strftime("%H:%M:%S")} {done}/{len(todo)}, {(time.time() - t0) / done:.1f} s a run overall', flush=True)


# --------------------------------------------------------------------------- reading the attack

def ratios(x, inside, folds=None):
    """Log likelihood ratio of "was in" against "was not", from Gaussians fitted to each row on other models. folds=None: fitted on the first
    half and returned for the second. Otherwise every fold is attacked with what was fitted on the rest, and all models are returned."""
    K = len(x)
    if folds:
        out = np.zeros(x.shape)
        for f in range(folds):
            use = np.arange(K) % folds == f
            order = np.r_[np.flatnonzero(~use), np.flatnonzero(use)]
            out[use] = _ratios(x[order], inside[order], int((~use).sum()))
        return out, inside
    return _ratios(x, inside, K // 2), inside[K // 2:]


def _ratios(x, inside, h):
    a, i = x[:h].astype(np.float64), inside[:h]
    mean = lambda w: (a * w).sum(0) / np.maximum(w.sum(0), 1)
    mi, mo = mean(i), mean(~i)
    v = ((a - np.where(i, mi, mo)) ** 2).sum(0) / max(h - 2, 1)
    v = np.maximum(v, 1e-12 + 1e-6 * (mi - mo) ** 2)
    b = x[h:].astype(np.float64)
    return ((b - mo) ** 2 - (b - mi) ** 2) / (2 * v)


def ceiling(q, sigma, steps, n=40000):
    """The highest AUC any attack on one row can have against `steps` Poisson-sampled Gaussian steps: the AUC of the exact likelihood ratio between
    the dominating pair N(0, s^2) and (1 - q) N(0, s^2) + q N(1, s^2), composed (Zhu, Dong and Wang 2022, theorems 10 and 11). By simulation."""
    g, L = np.random.default_rng([S, 11]), np.zeros((2, n))
    for _ in range(steps):
        for w in (0, 1):
            x = g.normal(0, sigma, n) + w * (g.random(n) < q)
            L[w] += np.log1p(q * np.expm1((2 * x - 1) / (2 * sigma ** 2)))
    return auc(L.ravel(), np.repeat([False, True], n))


def auc(score, inside):
    from scipy.stats import rankdata
    s, i = score.ravel(), inside.ravel()
    n1, n0 = i.sum(), (~i).sum()
    return float((rankdata(s)[i].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def caught(score, inside, false=0.01):
    """Share of the rows that were in which are caught when 1% of the others are wrongly accused."""
    s, i = score.ravel(), inside.ravel()
    return float((s[i] > np.quantile(s[~i], 1 - false)).mean())


def least_epsilon(score, inside, share=0.1):
    """95% lower bound on the privacy loss (Steinke et al. 2023, guesses on a fixed share of the clearest cases; delta is ignored)."""
    from scipy.stats import binom
    s, i = score.ravel(), inside.ravel()
    top = np.argsort(-np.abs(s), kind='stable')[:max(1, int(len(s) * share))]
    right, r = int(((s[top] > 0) == i[top]).sum()), len(top)
    ok = lambda e: binom.sf(right - 1, r, 1 / (1 + math.exp(-e))) <= 0.05
    if not ok(0.0):
        return 0.0, right, r
    lo, hi = 0.0, 30.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo, right, r


def interval(f, n, draws=400):
    g = np.random.default_rng([S, 9])
    v = [f(g.integers(0, n, n)) for _ in range(draws)]
    return [float(q) for q in np.quantile(v, (0.025, 0.975))]


def read_arm(job):
    """Every attack on one model type. Returns the table entries, the attack scores and the accounted epsilons."""
    from src.dp.accountant import epsilon_after_steps, steps_per_epoch
    part, arm = job
    c, K, L, eps = setup(part), PARTS[part]['models'], {}, []
    inside = np.stack([coins(part, k) for k in range(K)])
    D = []
    for k in range(K):
        with np.load(name_of(part, arm, k)) as z:
            D.append({q: z[q] for q in z.files})
    x, tag = np.stack([d['stats'] for d in D]), ' '.join(map(str, arm))
    E = {'ap': float(np.mean([d['ap'] for d in D])), 'models': K, 'groups': {}}
    if arm[1] == 'private':                                                     # of the noise that was accounted for, also where less was added
        k = steps_per_epoch(int(D[0]['n'][0]), PARTS[part]['batch'])
        E['ceiling'] = ceiling(1 / k, float(D[0]['sigma'][0]) / arm[2], k * ROUNDS)
    if arm[1] == 'private' and arm[2] == 1.0:
        for s, n in {(float(s), int(n)) for d in D for s, n in zip(d['sigma'], d['n'])}:
            k = steps_per_epoch(n, PARTS[part]['batch'])
            eps.append(epsilon_after_steps(s, 1 / k, k * ROUNDS, DELTA))
    for s, stat in enumerate(STATS):
        if np.isnan(x[..., s]).any():
            continue
        score, i = ratios(x[..., s], inside, 8 if part == 1 else None)
        for g in GROUPS:
            w = c['kinds'] == g
            if not w.any():
                continue
            a, b = score[:, w], i[:, w]
            L[part, tag, stat, g] = (a, b)
            e = least_epsilon(a, b) if part == 2 else (None, None, None)         # its proof needs fitting and attacked models to be separate
            E['groups'][f'{g} | {stat}'] = {'auc': auc(a, b), 'auc_interval': interval(lambda j: auc(a[j], b[j]), len(a)), 'caught_at_1pct': caught(a, b), 'caught_at_0.1pct': caught(a, b, 0.001) if (~b).sum() >= 4000 else None,
                                            'least_epsilon': e[0], 'guesses_right': e[1], 'guesses': e[2]}
    return part, tag, E, L, eps


def report(args):
    R, L, eps = {1: {}, 2: {}}, {}, []
    with ProcessPoolExecutor(args.workers) as ex:
        for part, tag, E, l, e in ex.map(read_arm, [(p, a) for p in PARTS for a in ARMS[p]]):
            R[part][tag] = E
            L.update(l)
            eps += e
    get = lambda tag, g, stat, part=1: R[part][tag]['groups'][f'{g} | {stat}']
    works = get('bins plain 1.0', 'planted', 'uploads, own bins')['auc_interval'][0] > 0.9
    (a, b), (a2, b2) = L[1, 'bins plain 1.0', 'uploads, margin', 'rare'], L[1, 'none plain 1.0', 'uploads, margin', 'rare']
    more = [auc(a, b) - auc(a2, b2), interval(lambda j: auc(a[j], b[j]) - auc(a2[j], b2[j]), len(a))]
    open_ = {t: [f'{g}, {s}' for g in REAL for s in STATS if f'{g} | {s}' in R[1][t]['groups'] and get(t, g, s)['auc_interval'][1] >= 0.55] for t in R[1] if 'private' in t}
    audit = {k: {**get(f'bins private {k}', 'worst', 'uploads, margin', 2), 'ceiling': R[2][f'bins private {k}']['ceiling']} for k in (1.0, 0.5, 0.125)}
    over = {k: v['auc_interval'][0] > v['ceiling'] for k, v in audit.items()}
    planted = {e: get(f'{e} plain 1.0', 'planted', 'uploads, margin')['auc'] for e in ENC}
    main = {'the attack works where it should': works, 'planted rows, no privacy, same signal for every input (AUC)': planted,
            'bins minus no bins, rare rows, no privacy': more, 'bins give away more on rare rows': more[1][0] > 0,
            'private arms with a real group not close to guessing': open_, 'highest AUC the accounted noise allows, part 1': {t: E['ceiling'] for t, E in R[1].items() if 'ceiling' in E},
            'highest AUC the accounted noise allows, part 2': audit[1.0]['ceiling'],
            'audit, by share of the right noise (AUC interval, least epsilon)': {k: [v['auc_interval'], v['least_epsilon']] for k, v in audit.items()},
            'the audit can see half the noise': over[0.5], 'the audit can see an eighth of the noise': over[0.125] and audit[0.125]['least_epsilon'] > EPS,
            'the private engine passes': not over[1.0] and audit[1.0]['least_epsilon'] <= EPS, 'largest accounted epsilon': max(eps)}
    T = ['| Part | Model | Rows | What is seen | AUC (95% interval) | Caught at 1% false alarms | At 0.1% | Least ε |', '|' + '---|' * 8]
    for part in R:
        for t, E in R[part].items():
            for k, v in E['groups'].items():
                g, s = k.split(' | ')
                T.append(f"| {part} | {t} | {g} | {s} | {v['auc']:.3f} ({v['auc_interval'][0]:.3f} to {v['auc_interval'][1]:.3f}) | {v['caught_at_1pct']:.1%} | {'' if v['caught_at_0.1pct'] is None else format(v['caught_at_0.1pct'], '.1%')} | {'' if v['least_epsilon'] is None else format(v['least_epsilon'], '.2f')} |")
    text = ('# Attack on the binned model\n\nPlan: `PROTOCOL.md`.\n\n' + '\n'.join(f'- {k}: {v}' for k, v in main.items()) + '\n\nAverage precision on month 5: '
            + ', '.join(f"{t} {E['ap']:.3f}" for t, E in R[1].items()) + '\n\n' + '\n'.join(T) + '\n')
    with open(os.path.join(OUT, 'results.json'), 'w') as f:
        json.dump({'main': main, 'all': R}, f, indent=1)
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    sys.stdout.buffer.write(text.encode('utf-8'))


# --------------------------------------------------------------------------- part 3: rebuilding a transaction

def likely_bins(G, size, sd, prior, bins):
    """The attacker's best guess of every input's bin from G, an (inputs, bins) or (inputs,) array of gradient differences. `size` is how strongly the
    row enters G, which the attacker is told; `sd` is the noise; `prior` is how common each bin is. sd = 0 means no noise."""
    sd = max(sd, 1e-3 * size)
    if bins:
        fit = G * size / sd ** 2
    else:
        fit = -(G[:, None] - size * (-5 + (np.arange(32) + 0.5) * 10 / 32)) ** 2 / (2 * sd ** 2)
    return (fit + np.log(prior)).argmax(1)


def rebuild(_):
    """One clipped gradient step on 1,024 rows at the starting weights. The attacker sees the sum and must say which bin each of the target's 18 inputs is in."""
    P, r, m = wb.pool(), np.random.default_rng([S, 3]), wb.N_CONT
    X, y = P['X'], P['y']
    prior = np.stack([np.bincount(c, minlength=32) + 1.0 for c in position(X[:, :m]).T])
    prior /= prior.sum(1, keepdims=True)
    size_of_bank, k = PARTS[1]['rows'], fl.steps_per_epoch(PARTS[1]['rows'], PARTS[1]['batch'])
    sigma = fl.sigma_for(EPS, DELTA, size_of_bank, PARTS[1]['batch'], ROUNDS)
    T = lambda i: fl.Table(X[i, :m], X[i, m:], y[i])
    N, B = 250 if not wb.TEST else 30, PARTS[1]['batch']
    targets = np.r_[r.choice(np.flatnonzero(y == 1), N, replace=False), r.choice(np.flatnonzero(y == 0), N, replace=False)]
    true = position(X[targets, :m])
    views = ('alone, no privacy', 'among 1,024 rows nobody knows, no noise', 'among 1,024 known rows, no noise', 'among 1,024 known rows, private, one step', 'known rows, private, the whole training')
    share = {'always the most common bin': (prior.argmax(1) == true).mean(1)}
    for name in ('none', 'bins'):
        bins = ENC[name]
        got = {v: [] for v in views}
        W = None
        for i in targets:
            others = r.choice(len(X), B - 1, replace=False)
            e, o = T(np.array([i])).encode(bins and bins[1]), T(others).encode(bins and bins[1])
            W = fl.init_weights(e.dim, 0) if W is None else W

            def grad(enc, lab, clip):
                b = enc.batch(torch.arange(len(lab)))
                R = torch.softmax(b.logits(W), 1)
                R[torch.arange(len(lab)), lab] -= 1.0
                if clip:
                    R = R * (1.0 / (R.norm(dim=1) * torch.sqrt(b.sq + 1.0) + 1e-6)).clamp(max=1.0)[:, None]
                G = b.grad(R)
                d = (G[1] - G[0]).numpy().astype(np.float64)
                return (d[:m * 32].reshape(m, 32) if bins else d[:m]), float(R[0, 1] - R[0, 0])
            lab = torch.as_tensor(y[[i]].astype(np.int64))
            free, s0 = grad(e, lab, False)
            own, s1 = grad(e, lab, True)
            crowd, _ = grad(o, torch.as_tensor(y[others].astype(np.int64)), True)
            noise = lambda scale: r.normal(0, scale * sigma * math.sqrt(2), own.shape)   # the difference of two noisy rows of the gradient
            for v, G, s, sd in ((views[0], free, s0, 0.0), (views[1], own + crowd, s1, 0.0), (views[2], own, s1, 0.0), (views[3], own + noise(1.0), s1, sigma * math.sqrt(2)),
                                (views[4], ROUNDS * own + noise(math.sqrt(k * ROUNDS)), ROUNDS * s1, sigma * math.sqrt(2 * k * ROUNDS))):
                guess = likely_bins(G * np.sign(s), abs(s), sd, prior, bins)
                got[v].append((guess == true[np.flatnonzero(targets == i)[0]]).mean())
        share.update({f'{name}: {v}': np.array(a) for v, a in got.items()})
    base, g = share['always the most common bin'], np.random.default_rng([S, 12])
    J = [g.integers(0, len(base), len(base)) for _ in range(1000)]
    R = {k2: {'inputs right': float(v.mean()), 'better than the most common bin': [float((v - base).mean()), *(float(q) for q in np.quantile([(v - base)[j].mean() for j in J], (0.025, 0.975)))]} for k2, v in share.items()}
    works = min(R[f'{n}: {v}']['inputs right'] for n in ('none', 'bins') for v in (views[0], views[2])) > 0.99
    left = [k2 for k2, v in R.items() if 'private' in k2 and 'no privacy' not in k2 and v['better than the most common bin'][1] > 0]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'rebuild.json'), 'w') as f:
        json.dump({'works where it should': works, 'private views that give something away': left, 'sigma': sigma, 'all': R}, f, indent=1)
    text = (f'# Rebuilding a transaction\n\nPlan: `PROTOCOL.md`, part 3. {len(targets)} transactions, 18 inputs each, 32 possible bins.\n\n- works where it should: {works}\n'
            f'- private views that do better than always guessing the most common bin: {left or "none"}\n\n| What the attacker sees | Inputs placed in the right bin | Better than the most common bin (95% interval) |\n|---|---|---|\n'
            + '\n'.join(f"| {k2} | {v['inputs right']:.1%} | {v['better than the most common bin'][0]:+.1%} ({v['better than the most common bin'][1]:+.1%} to {v['better than the most common bin'][2]:+.1%}) |" for k2, v in R.items()) + '\n')
    with open(os.path.join(OUT, 'REBUILD.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    sys.stdout.buffer.write(text.encode('utf-8'))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['facts', 'run', 'report', 'rebuild'])
    ap_.add_argument('--workers', type=int, default=5)
    a_ = ap_.parse_args()
    if wb.TEST:
        print('PRACTICE on made-up folds in', wb.TEST)
    globals()[a_.command](a_)
