# -*- coding: utf-8 -*-
"""Plain inputs next to their bins: does that limit the loss where bins hurt, and how much of the gain does it keep?

Plan: results/final/protocol_both_bins/PROTOCOL.md (written before the first run, and before stage 1 of protocol_when_bins was read).

    python experiments/both_bins.py predict     # the signal-against-noise calculation, before any run
    python experiments/both_bins.py run         # resumable; starts only after stage 1 of when_bins.py is complete
    python experiments/both_bins.py report

Uses the cells, seeds, rows, learning rates and scoring of experiments/when_bins.py, and its stored runs for the other models.
Opens no test window and nothing of the European card data. WHEN_BINS_TEST_DIR is for practice on made-up folds only.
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), ROOT]
import when_bins as wb                                                          # noqa: E402  (also limits the threads)
import fast_dp_logreg as fl                                                     # noqa: E402
import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402

OUT = os.path.join(wb.TEST or ROOT, 'results', 'final', 'protocol_both_bins')
BOTH = ('both', 32)                                                             # 32 equal-width bins and the plain inputs, at scale 1
CELLS = ('R1', 'R3', 'R4', 'B1300', 'B76', 'SH1300', 'SH76', 'SL1300', 'SL76')
STRAIGHT = ('SH1300', 'SH76', 'SL1300', 'SL76')
LIMIT = STRAIGHT + ('R4', 'B76')                                                # where "limits the loss" is read
MOST_LOST, WORST, KEPT = -0.05, -0.10, 0.5                                      # fixed in the plan


def same_code(out, *more):
    """Records the code of the first run, and stops if it has changed since."""
    now = {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in (wb.__file__, fl.__file__, __file__, *more)}
    p = os.path.join(out, 'CODE.json')
    if not os.path.exists(p):
        with open(p, 'w') as f:
            json.dump(now, f, indent=1)
    if json.load(open(p)) != now:
        raise SystemExit('the code has changed since the first run')


def place(banks, V, enc):
    if enc != BOTH:
        return wb.placed(banks, V, enc)
    add = lambda t: fl.Table(t.cont, torch.cat([t.rest, t.cont], 1), t.y)
    return [add(b) for b in banks], add(V), BOTH[1]


def models(name):
    return (None, wb.W32) + ((wb.FLAG,) if name in wb.FLAG_CELLS else ()) + (BOTH,)


def rates(name):
    """Stage 1's rates for the cell, and 0.3 for every model where `both` picks 0.1 more than half of the time."""
    p = os.path.join(OUT, 'WIDER_RATES.json')
    return wb.rates_of(name) if len(wb.rates_of(name)) > len(wb.RATES) or not os.path.exists(p) or name not in json.load(open(p)) else wb.RATES + (0.3,)


def path_of(job):
    """Stage 1's run where there is one, otherwise this study's own."""
    first = wb.path_of(job)
    return first if os.path.exists(first) else os.path.join(OUT, 'runs', wb.key(job) + '.json')


def jobs():
    return [(wb.cells()[n][0], e, lr, seed, 0) for n in CELLS for seed in range(wb.SEEDS) for e in models(n) for lr in rates(n) + ('ridge',)]


def one(job):
    s, enc, lr, seed, rep = job
    if os.path.exists(path_of(job)):
        return 0.0
    torch.set_num_threads(1)
    t0 = time.time()
    banks, V, yv = wb.draw(s, seed)
    banks, V, bins = place(banks, V, enc)
    if lr == 'ridge':
        m, info = wb.ridge(wb.together(banks), bins, seed)
        z = m.decision_function(wb.design(V, bins))
    else:
        W, info = fl.federate(banks, bins=bins, lr=lr, rounds=wb.ROUNDS, seed=seed, eps=s['eps'], batch=s['batch'], clip=s['clip'], mode=s['mode'])
        z = fl.score(W, V, bins)
    rec = {'settings': s, 'encoding': enc, 'lr': lr, 'seed': seed, 'rep': rep, 'info': info, 'scoring_frauds': int(yv.sum()), 'scoring_rows': len(yv),
           **wb.measures(yv, z), 'seconds': time.time() - t0}
    with open(path_of(job) + '.tmp', 'w') as f:
        json.dump(rec, f)
    os.replace(path_of(job) + '.tmp', path_of(job))
    return rec['seconds']


def work(todo, workers, label):
    import baf_mlp_bins as mb                                                   # the check for mains power only
    print(f'{time.strftime("%d %b %H:%M:%S")} {label}: {len(todo)} runs to do, {workers} at a time', flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        it, live = iter(todo), set()
        while True:
            while len(live) < workers and (j := next(it, None)) is not None:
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


def run(args):
    if not os.path.exists(os.path.join(wb.OUT, 'stage1.json')):
        raise SystemExit('stage 1 of when_bins.py must be complete first')
    if not os.path.exists(os.path.join(OUT, 'PREDICTIONS.json')):
        raise SystemExit('write the predictions first: both_bins.py predict')
    os.makedirs(os.path.join(OUT, 'runs'), exist_ok=True)
    same_code(OUT)
    todo = list({wb.key(j): j for j in jobs() if not os.path.exists(path_of(j))}.values())
    todo.sort(key=lambda j: (-j[0]['rows'], j[0]['data'], j[0]['labels'], j[0]['frauds'], j[3]))
    work([j for j in todo if j[2] != 'ridge'], args.workers, 'private runs')
    work([j for j in todo if j[2] == 'ridge'], min(args.workers, 3), 'runs without privacy')


def predict(_):
    if os.path.isdir(os.path.join(OUT, 'runs')) and os.listdir(os.path.join(OUT, 'runs')):
        raise SystemExit('runs exist: predictions can only be written before the first run')
    os.makedirs(OUT, exist_ok=True)
    R = {}
    for name in CELLS:
        s, got = wb.cells()[name][0], {}
        for seed in range(2):
            banks, V, yv = wb.draw(s, seed)
            for e in (None, wb.W32, BOTH):
                b, v, bins = place(banks, V, e)
                got.setdefault(wb.label(e), []).append(wb.calculated_ap(b, v, yv, s, bins, seed)[1])
        m = {k: float(np.mean(v)) for k, v in got.items()}
        R[name] = {'calculated_ap': m, 'log_ratio_to_no_bins': {k: math.log(v / m['none']) for k, v in m.items() if k != 'none'}}
        print(name, {k: round(v, 2) for k, v in R[name]['log_ratio_to_no_bins'].items()}, flush=True)
    with open(os.path.join(OUT, 'PREDICTIONS.json'), 'w') as f:
        json.dump(R, f, indent=1)


def load(*job):
    with open(path_of(job)) as f:
        return json.load(f)


def both_folders(f, *a):
    """wb.tuned or wb.fixed, finding each run in either folder."""
    old, wb.load = wb.load, load
    try:
        return f(*a)
    finally:
        wb.load = old


def best_of(s, encs, rates_, seeds):
    """wb.tuned, but choosing the encoding together with the rate: what picking "bins or no bins" by validation score would give."""
    n, pairs = len(seeds), [(e, lr) for e in encs for lr in rates_]
    R = {p: [load(s, *p, k, 0) for k in seeds] for p in pairs}
    val, boot, chosen = np.zeros(n), np.zeros((n, wb.N_DRAWS)), {}
    for pick, use in ((0, 1), (1, 0)):
        H = {p: np.array([x['ap_half'][pick] for x in R[p]]) for p in pairs}
        for i in range(n):
            p = max(pairs, key=lambda q: np.delete(H[q], i).mean())
            chosen[wb.label(p[0])] = chosen.get(wb.label(p[0]), 0) + 1
            val[i] += R[p][i]['ap_half'][use] / 2
            boot[i] += np.array(R[p][i]['boot_half'][use]) / 2
    return val, boot, chosen


def limits(C, informative):
    """Does "both" limit the loss? None: cannot be read, because there is no loss to limit in one of the two cells that can show it."""
    there = {n: informative[n] and C[n, 'bins', 'none']['gain_interval'][1] < 0 for n in STRAIGHT}
    held = {n: C[n, 'both', 'none']['log_ratio'] >= MOST_LOST and C[n, 'both', 'none']['log_ratio_interval'][0] >= WORST
            for n in LIMIT if informative[n] and there.get(n, True)}
    return (None if not (there['SH76'] and there['SL76']) else all(held.values())), held


def read(C, frozen, informative):
    """The readings, as fixed in the plan. C and frozen: {(cell, a, b): comparison of a with b}, at the chosen rates and at the frozen one."""
    limit, held = limits(C, informative)
    limit2, held2 = limits(frozen, informative)
    r3, bins3 = C['R3', 'both', 'none'], C['R3', 'bins', 'none']
    share = r3['gain'] / bins3['gain'] if bins3['gain_interval'][0] > 0 else None
    keeps = None if share is None else r3['gain_interval'][0] > 0 and share >= KEPT
    flags = C['R3', 'both', 'flags']['gain_interval'][0] > 0
    return {'limits the loss': limit, 'limits the loss at the frozen rate': limit2, 'keeps the gain': keeps, 'beats flags on R3': flags,
            'candidate': all(x is True for x in (limit, limit2, keeps, flags)), 'cells within the limit': held, 'cells within the limit at the frozen rate': held2,
            'share of the bins gain kept on R3': share}


def report(_):
    from src.dp.accountant import epsilon_after_steps
    seeds, C, F, L, picks, informative = range(wb.SEEDS), {}, {}, [], {}, {}
    names = {None: 'none', wb.W32: 'bins', wb.FLAG: 'flags', BOTH: 'both'}
    share = None
    for n in CELLS:
        s = wb.cells()[n][0]
        T = {names[e]: both_folders(wb.tuned, s, e, rates(n), seeds) for e in models(n)}
        Z = {names[e]: both_folders(wb.fixed, s, e, wb.FROZEN, seeds) for e in models(n)}
        T['pick'] = best_of(s, (None, wb.W32), rates(n), seeds)
        picks[n] = {k: v[2] for k, v in T.items()}
        x = load(s, None, wb.FROZEN, 0, 0)
        informative[n] = bool(T['none'][0].mean() >= 1.5 * x['scoring_frauds'] / x['scoring_rows'])
        for a, b in [('both', 'none'), ('both', 'bins'), ('bins', 'none'), ('both', 'pick')] + ([('both', 'flags'), ('flags', 'none')] if 'flags' in T else []):
            C[n, a, b] = wb.compare(T[a][:2], T[b][:2])
            if 'pick' not in (a, b):
                F[n, a, b] = wb.compare(Z[a], Z[b])
        C[n, 'no privacy', ''] = wb.compare(both_folders(wb.fixed, s, BOTH, 'ridge', seeds), both_folders(wb.fixed, s, None, 'ridge', seeds))
        if n == 'R3':
            m = {k: wb.means(T[k][:2]) for k in ('none', 'bins', 'both')}
            share = wb.Q((m['both'] - m['none']) / (m['bins'] - m['none']))
        L.append((n, {k: float(v[0].mean()) for k, v in T.items()}))
    edge = [n for n in CELLS if picks[n]['both'].get(0.1, 0) > wb.SEEDS and len(rates(n)) == len(wb.RATES)]
    if edge:
        p = os.path.join(OUT, 'WIDER_RATES.json')
        have = json.load(open(p)) if os.path.exists(p) else []
        with open(p, 'w') as f:
            json.dump(have + edge, f)
        raise SystemExit(f'0.1 is the best rate at the edge of the grid in {edge}: 0.3 was added there for every model. Use `run`, then `report` again.')
    eps = max(epsilon_after_steps(sg, q, st, 1e-7) for n in CELLS for i in [load(wb.cells()[n][0], BOTH, wb.FROZEN, 0, 0)['info']] for sg, q, st in zip(i['sigma'], i['q'], i['steps']))
    main, pred = read(C, F, informative), json.load(open(os.path.join(OUT, 'PREDICTIONS.json')))
    main['interval of that share'] = share
    main['share of the bins loss avoided'] = {n: 1 - C[n, 'both', 'none']['log_ratio'] / C[n, 'bins', 'none']['log_ratio'] for n in STRAIGHT}
    first = json.load(open(os.path.join(wb.OUT, 'stage1.json')))['cells']
    main['8 bins instead, log ratio to no bins (stage 1)'] = {n: first[f'{n} | width-8']['tuned']['log_ratio'] for n in wb.NOISE_CELLS}
    main['informative'], main['largest epsilon'] = informative, eps
    g = lambda c: f"{c['gain']:+.4f} ({c['gain_interval'][0]:+.4f} to {c['gain_interval'][1]:+.4f})"
    lr = lambda c: f"{c['log_ratio']:+.2f} ({c['log_ratio_interval'][0]:+.2f} to {c['log_ratio_interval'][1]:+.2f})"
    T = ['| Cell | No bins | Bins | Flags | Picked by score | Both | Both minus no bins | Both minus bins | Both minus flags | Log ratio, both to no bins | The same at rate 0.003 | The same without privacy '
         '| Calculated beforehand | Rates chosen for both |', '|' + '---|' * 14]
    for n, m in L:
        T.append(f"| {n} | {m['none']:.4f} | {m['bins']:.4f} | {format(m['flags'], '.4f') if 'flags' in m else ''} | {m['pick']:.4f} | {m['both']:.4f} | {g(C[n, 'both', 'none'])} | {g(C[n, 'both', 'bins'])} | "
                 f"{g(C[n, 'both', 'flags']) if 'flags' in m else ''} | {lr(C[n, 'both', 'none'])} | {lr(F[n, 'both', 'none'])} | {C[n, 'no privacy', '']['log_ratio']:+.2f} | "
                 f"{pred[n]['log_ratio_to_no_bins']['both-32']:+.2f} | {picks[n]['both']} |")
    text = f'# Plain inputs next to their bins\n\nPlan: `PROTOCOL.md`. Exploratory. {wb.SEEDS} seeds.\n\n' + '\n'.join(f'- {k}: {v}' for k, v in main.items()) + '\n\n' + '\n'.join(T) + '\n'
    with open(os.path.join(OUT, 'results.json'), 'w') as f:
        json.dump({'main': main, 'picks': picks, 'comparisons': {' '.join(k).strip(): v for k, v in C.items()}, 'at the frozen rate': {' '.join(k): v for k, v in F.items()}}, f, indent=1)
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    with open(os.path.join(OUT, 'RUNS.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow('data labels rows frauds encoding rate seed ap ap_half_a ap_half_b'.split())
        for j in {wb.key(j): j for j in jobs() if j[1] == BOTH}.values():
            x = json.load(open(path_of(j)))
            w.writerow([j[0]['data'], j[0]['labels'], j[0]['rows'], j[0]['frauds'], wb.label(j[1]), j[2], j[3], *(round(v, 6) for v in (x['ap'], *x['ap_half']))])
    sys.stdout.buffer.write(text.encode('utf-8'))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['predict', 'run', 'report'])
    ap_.add_argument('--workers', type=int, default=5)
    a_ = ap_.parse_args()
    if wb.TEST:
        print('PRACTICE on made-up folds in', wb.TEST)
    globals()[a_.command](a_)
