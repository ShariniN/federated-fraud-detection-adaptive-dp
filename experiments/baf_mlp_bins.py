# -*- coding: utf-8 -*-
"""Does the neural network gain from FedBin's bins? Exploratory, validation data only.

Plan: results/final/baf_mlp_bins/PLAN.md (written before the first run).

    python experiments/baf_mlp_bins.py run        # tuning (seeds 0-2), choice, comparison runs (seeds 3-12); resumable
    python experiments/baf_mlp_bins.py report     # checks, the two-by-two table and the reading

Reads the training and validation folds of data/baf/fed_bin{16,32,64} and the stored runs of
experiments/baf_study.py and experiments/baf_binned.py. It never reads a sealed row or label, and writes
only to results/final/baf_mlp_bins.
"""
import argparse
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import baf_binned as bb                                                         # noqa: E402  (sets the working folder)
import baf_study as bs                                                          # noqa: E402

import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402
from opacus.accountants import RDPAccountant                                    # noqa: E402
from sklearn.metrics import average_precision_score as AP                       # noqa: E402

from src.federated.simulation import load_global_model                          # noqa: E402

OUT = os.path.join('results', 'final', 'baf_mlp_bins')
GRID = sorted(bb.GRID, key=lambda c: (c['bins'] != 32, c['bins']))               # FedBin's own 12 settings, 32 bins first
MARGIN, N_BOOT, TIMEOUT, TRIES = 0.01, 400, 90 * 60, 5
load_json, save_json, log = bs.load_json, bs.save_json, bs.log


def name(c):
    return f"mlpbin{c['bins']}_b{c['batch']}_lr{c['lr']:g}_r{c['rounds']}"


def run_dir(c, s):
    return os.path.join(OUT, 'federated', name(c), f'seed_{s}')


def done(c, s):
    return os.path.exists(os.path.join(run_dir(c, s), 'summary.json'))


def one(args):
    """One federation, in its own process."""
    from _common import Logger
    from src.federated.flower_engine import run_flower
    logging.getLogger('flwr').setLevel(logging.WARNING)
    c, s = GRID[args.config], args.seed
    cfg = bs.fed_cfg(dict(model='fraud_mlp', batch=c['batch'], lr=c['lr'], rounds=c['rounds']))
    cfg['name'], cfg['protocol'], cfg['data'] = name(c), 'baf_mlp_bins', {'processed_dir': bb.data_dir(c['bins'])}
    os.makedirs(run_dir(c, s), exist_ok=True)
    run_flower(cfg, s, os.path.join(OUT, 'federated'), actors=args.actors, threads=1,
               log=Logger(os.path.join(run_dir(c, s), 'run.log')), federated_eval=False, secure_agg=True, audit=False,
               score_holdout=False)


def on_mains():
    """True when the laptop is on mains power, or when the power state cannot be read."""
    try:
        import ctypes
        state = (ctypes.c_ubyte * 12)()
        return not ctypes.windll.kernel32.GetSystemPowerStatus(state) or state[0] != 0
    except Exception:
        return True


def wait_for_mains():
    """On battery the processor runs at under half speed and the battery would not last one setting."""
    if not on_mains():
        log('on battery: waiting for the charger before the next run')
        while not on_mains():
            time.sleep(20)
        log('on mains power: continuing')


def launch(c, s, actors):
    """Run one federation at a time; stop and retry it if it stalls. Console output goes to the ignored logs folder."""
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    for attempt in range(TRIES):
        if done(c, s):
            return
        wait_for_mains()
        t0 = time.time()
        with open(os.path.join(OUT, 'logs', f'{name(c)}_s{s}.log'), 'a', encoding='utf-8') as out:
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), 'one', '--config', str(GRID.index(c)), '--seed', str(s),
                                  '--actors', str(actors)], stdout=out, stderr=subprocess.STDOUT)
            try:
                p.wait(TIMEOUT)
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], capture_output=True)
                p.wait()
        if done(c, s):
            log(f"{name(c)} seed {s}: validation AP {load_json(os.path.join(run_dir(c, s), 'summary.json'))['final_validation_auc_pr']:.4f}"
                f' ({time.time() - t0:.0f} s)')
            return
        log(f'{name(c)} seed {s}: attempt {attempt + 1} did not finish (exit {p.returncode}, {time.time() - t0:.0f} s)')
    raise SystemExit(f'{name(c)} seed {s} failed {TRIES} times')


def probs(model, bins, val):
    return {b: bs.fb.proba(model, np.asarray(val[b][0]) if bins is None else bb.binned(val[b][0], bins)) for b in bb.BANKS}


def small_ap(p, val):
    w = bs.small_weights()
    return sum(w[b] * float(AP(val[b][1], p[b])) for b in bb.SMALL) / sum(w.values())


def mlp(c, s):
    return load_global_model(run_dir(c, s), bb.dim(c['bins']), model='fraud_mlp')


def weighted_ap(y, score):
    """Average precision as a function of row weights, with the sort done once (equal to scikit-learn's)."""
    order = np.argsort(-score, kind='stable')
    ys, last = y[order], np.flatnonzero(np.append(np.diff(score[order]) != 0, True))

    def ap(w):
        ws = w[order]
        tp, flagged = np.cumsum(ws * ys)[last], np.cumsum(ws)[last]
        return float(np.sum(np.diff(tp, prepend=0.0) * tp / np.maximum(flagged, 1e-12)) / tp[-1])
    return ap


def choose():
    path = os.path.join(OUT, 'selection.json')
    if os.path.exists(path):
        return load_json(path)['chosen']['config']
    val, table = {b: bs.fold(b, 'validation') for b in bb.BANKS}, {}
    for c in GRID:
        per = [small_ap(probs(mlp(c, s), c['bins'], val), val) for s in bb.SEL_SEEDS]
        pooled = [load_json(os.path.join(run_dir(c, s), 'summary.json'))['final_validation_auc_pr'] for s in bb.SEL_SEEDS]
        table[name(c)] = {'config': c, 'mean_validation_ap': float(np.mean(per)), 'per_seed': per, 'mean_pooled_validation_ap': float(np.mean(pooled))}
    best = max(table.values(), key=lambda v: v['mean_validation_ap'])
    save_json(path, {'rule': 'fraud-weighted mean validation AP over the small banks, seeds 0-2', 'chosen': best, 'candidates': table})
    log(f"chosen: {name(best['config'])}, small-bank validation AP {best['mean_validation_ap']:.4f}")
    return best['config']


def run(args):
    path = os.path.join(OUT, 'plan.json')
    if not os.path.exists(path):
        from _common import code_fingerprint
        save_json(path, {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': bb.script_sha(os.path.abspath(__file__)),
                         'training_code_sha256': code_fingerprint()[0], 'folds_sha256': bs.folds_fingerprint(), 'grid': GRID,
                         'selection_seeds': bb.SEL_SEEDS, 'comparison_seeds': bb.CONF_SEEDS, 'margin': MARGIN, 'epsilon': bb.EPS,
                         'delta': bb.DELTA, 'max_grad_norm': bb.CLIP})
    for c in GRID:
        for s in bb.SEL_SEEDS:
            launch(c, s, args.actors)
    c = choose()
    for s in bb.CONF_SEEDS:
        launch(c, s, args.actors)
    log('all runs finished')


def report(args):
    from _common import code_fingerprint
    P, c = load_json(os.path.join(OUT, 'plan.json')), load_json(os.path.join(OUT, 'selection.json'))['chosen']['config']
    jobs = [(g, s) for g in GRID for s in bb.SEL_SEEDS] + [(c, s) for s in bb.CONF_SEEDS]
    checks = {'every run finished': all(done(*j) for j in jobs),
              'training code unchanged since the first run': code_fingerprint()[0] == P['training_code_sha256'],
              'folds unchanged': bs.folds_fingerprint() == P['folds_sha256'],
              'script unchanged since the first run': bb.script_sha(os.path.abspath(__file__)) == P['script_sha256']}
    eps, clipped, scored = [], 0, False
    for j in jobs:
        d = run_dir(*j)
        for pc in load_json(os.path.join(d, 'privacy.json'))['per_client']:
            acc = RDPAccountant()
            acc.history = [(pc['sigma'], pc['q'], pc['steps'])]
            eps.append(float(acc.get_epsilon(delta=bb.DELTA)))
        clipped += sum(int(h['secure_aggregation']['clipped_values']) for h in load_json(os.path.join(d, 'history.json'))['history'][1:])
        scored |= load_json(os.path.join(d, 'summary.json')).get('holdout_scored') is not False or os.path.exists(os.path.join(d, 'holdout.json'))
    checks.update({'epsilon recomputed at most 3 at every bank': max(eps) <= bb.EPS + 1e-9, 'no value clipped by secure aggregation': clipped == 0,
                   'no run scored a test period': not scored})
    val = {b: bs.fold(b, 'validation') for b in bb.BANKS}
    y = np.concatenate([val[b][1] for b in bb.BANKS])
    sel_fb, sel_b = bb.selection()['fedbin']['config'], bs.selection()['fed']['config']
    cells = {'lr_raw': (lambda s: bb.model_of(sel_fb, s, 'raw'), None), 'lr_bins': (lambda s: bb.model_of(sel_fb, s), sel_fb['bins']),
             'mlp_raw': (lambda s: bs.fed_model(sel_b, s), None), 'mlp_bins': (lambda s: mlp(c, s), c['bins'])}
    S, pooled, small = {}, {}, {}
    for k, (model, bins) in cells.items():
        for s in bb.CONF_SEEDS:
            p = probs(model(s), bins, val)
            S[k, s] = np.concatenate([p[b] for b in bb.BANKS])
            pooled.setdefault(k, []).append(float(AP(y, S[k, s])))
            small.setdefault(k, []).append(small_ap(p, val))
    stored = [load_json(os.path.join(run_dir(c, s), 'summary.json'))['final_validation_auc_pr'] for s in bb.CONF_SEEDS]
    checks['stored pooled validation AP reproduced by re-scoring'] = bool(np.allclose(stored, pooled['mlp_bins'], atol=1e-5))
    start = np.cumsum([0] + [len(val[b][1]) for b in bb.BANKS])
    groups = [np.flatnonzero(val[b][1] == k) + start[i] for i, b in enumerate(bb.BANKS) for k in (0, 1)]
    W = {ks: weighted_ap(y, v) for ks, v in S.items()}
    boots, n = {'d': [], 'g': []}, len(bb.CONF_SEEDS)

    def draw(i):                                            # rows within bank and class, nested over the 10 seeds
        rng, w = np.random.default_rng([20270101, i]), np.zeros(len(y))
        seeds, counts = np.unique(rng.choice(bb.CONF_SEEDS, n), return_counts=True)
        for ix in groups:
            w[ix] = np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix))
        return {k: np.average([W[k, s](w) for s in seeds], weights=counts) for k in ('mlp_bins', 'lr_bins', 'mlp_raw')}

    with ThreadPoolExecutor(6) as pool:
        for m in pool.map(draw, range(N_BOOT)):
            boots['d'].append(m['mlp_bins'] - m['lr_bins'])
            boots['g'].append(m['mlp_bins'] - m['mlp_raw'])

    def contrast(a, b, key=None):
        diff = np.array(pooled[a]) - np.array(pooled[b])
        out = {'mean': float(diff.mean()), 'wins': int((diff > 0).sum()), 'losses': int((diff < 0).sum()), 'per_seed': diff.tolist(),
               'small_bank_mean': float(np.mean(np.array(small[a]) - np.array(small[b])))}
        if key:
            out['interval_95_rows_and_seeds'] = [float(np.quantile(boots[key], q)) for q in (0.025, 0.975)]
        return out

    C = {'binned_network_minus_fedbin': contrast('mlp_bins', 'lr_bins', 'd'), 'binned_network_minus_unbinned_network': contrast('mlp_bins', 'mlp_raw', 'g'),
         'binned_lr_minus_unbinned_lr': contrast('lr_bins', 'lr_raw')}
    d, g = C['binned_network_minus_fedbin']['mean'], C['binned_network_minus_unbinned_network']['mean']
    reading = ('the binned network is better than FedBin' if d > MARGIN else 'the bins explain the gain; the two models are about equal on them'
               if d >= -MARGIN else 'the bins help both models, and logistic regression uses them better at this privacy budget' if g > MARGIN
               else 'the gain from binning holds for logistic regression only')
    R = {'chosen': c, 'checks': checks, 'epsilon_max': max(eps), 'pooled_validation_ap': {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)), 'per_seed': v} for k, v in pooled.items()},
         'small_bank_validation_ap': {k: float(np.mean(v)) for k, v in small.items()}, 'contrasts': C, 'margin': MARGIN, 'reading': reading}
    save_json(os.path.join(OUT, 'results.json'), R)
    f = lambda k: f"{np.mean(pooled[k]):.4f} (sd {np.std(pooled[k], ddof=1):.4f})"
    row = lambda t, v: f"| {t} | {v['mean']:+.4f} | {v['wins']} / {v['losses']} | " + ('[{:+.4f}, {:+.4f}]'.format(*v['interval_95_rows_and_seeds']) if 'interval_95_rows_and_seeds' in v else 'not computed') + f" | {v['small_bank_mean']:+.4f} |"
    L = ['# Does the neural network gain from the same bins? Results', '',
         f'Exploratory. Validation month only, seeds 3-12, no test data. {sum(checks.values())}/{len(checks)} checks passed. Largest recomputed epsilon {max(eps):.4f}.',
         f'Chosen network setting: {name(c)}.', '', '## Pooled validation AP, mean over 10 seeds', '',
         '| | Unbinned inputs | Binned inputs |', '|---|---|---|', f"| Logistic regression | {f('lr_raw')} | {f('lr_bins')} (FedBin) |",
         f"| Neural network | {f('mlp_raw')} (benchmark) | {f('mlp_bins')} |", '',
         '| Difference | Mean AP | Wins / losses over seeds | 95% interval, rows and seeds | Small banks, mean AP |', '|---|---|---|---|---|',
         row('Binned network minus FedBin', C['binned_network_minus_fedbin']), row('Binned network minus unbinned network', C['binned_network_minus_unbinned_network']),
         row('Binned minus unbinned logistic regression', C['binned_lr_minus_unbinned_lr']), '',
         f'**Reading under the plan (margin {MARGIN}): {reading}.**', '',
         'Both models were tuned on this same validation month, so these values are optimistic and no significance is claimed.', '',
         '## Checks', ''] + [f"- {'pass' if v else 'FAIL'}: {k}" for k, v in checks.items()]
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['run', 'one', 'report'])
    ap.add_argument('--config', type=int)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--actors', type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    try:
        from keep_awake import keep_awake
        keep_awake()
    except Exception:
        pass
    {'run': run, 'one': one, 'report': report}[a.command](a)
