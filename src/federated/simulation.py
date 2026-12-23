"""In-process reference engine (sequential, single process).

The final-phase experiments run through Flower (``flower_engine.py``). This engine
runs the same ``BankClient`` training code and the same ``server.aggregate`` rules
in one process. It is kept for the unit tests and for the Flower equivalence check
(identical privacy ledger, utility within the seed spread).

A run writes to ``<out_dir>/<name>/seed_<s>/``:
    history.json     per-round global metrics, per-client epsilon/uncertainty/weights
    privacy.json     per-client (n_k, q, sigma, steps, epsilon) table + ledger
    local_eval.json  global model evaluated on each bank's own test fold
    holdout.json     final global model (and EMA variants) on the chronological hold-out
    global_model.npz final global weights
"""

import os
import time

import numpy as np

from ..training import state_to_numpy, numpy_to_state
from ..utils import set_seed, save_json
from ..models.baselines import get_model
from .client import BankClient
from .server import aggregate
from .common import (DEFAULT_CFG, merge_cfg, client_cfg, EvalData, EMATracker, build_model,
                     validation_metrics, finalize_run, arrays_sha256)

__all__ = ['run_federated', 'merge_cfg', 'client_cfg', 'load_global_model', 'DEFAULT_CFG']


def run_federated(cfg, seed, out_dir, parts=None, holdout=None, device='cpu', log=print):
    cfg = merge_cfg(cfg)
    fl, dp = cfg['fl'], cfg['dp']
    run_dir = os.path.join(out_dir, cfg['name'], f'seed_{seed}')
    os.makedirs(run_dir, exist_ok=True)
    set_seed(seed)

    ev = EvalData(cfg['data']['processed_dir'], fl['n_clients'], parts=parts, holdout=holdout)
    ccfg = client_cfg(cfg)
    bad = set(cfg['attack'].get('malicious_clients') or [])
    clients = [BankClient(p['client_id'] if 'client_id' in p else i, p, ccfg, seed=seed, device=device,
                          malicious=(cfg['attack']['type'] if i in bad else None))
               for i, p in enumerate(ev.parts)]

    global_arrays = state_to_numpy(build_model(cfg, ev.input_dim))
    ema = EMATracker()
    history = [{'round': 0, 'global': validation_metrics(cfg, ev, global_arrays),
                'epsilon_max': 0.0, 'epsilon_mean': 0.0, 'initial_sha256': arrays_sha256(global_arrays)}]
    log(f"[{cfg['name']} seed {seed}] in-process engine, clients: " +
        ', '.join(f"c{c.cid} n={c.n} sigma={c.sigma:.3f}" if c.sigma else f"c{c.cid} n={c.n} (non-private)"
                  for c in clients))

    t_start = time.time()
    for rnd in range(1, fl['n_rounds'] + 1):
        t0 = time.time()
        arrays_list, n_list, metrics_list = [], [], []
        for c in clients:
            arrs, n, m = c.fit(global_arrays, rnd)
            c.write_diagnostics(os.path.join(run_dir, 'bank_diagnostics'))
            arrays_list.append(arrs); n_list.append(n); metrics_list.append(m)
        u_list = [m['uncertainty'] for m in metrics_list] if ccfg['eps_uncertainty'] else None
        global_arrays, weights = aggregate(fl['weighting'], arrays_list, n_list, u_list,
                                           u_floor=fl['u_floor'], clip_lo=fl['clip_lo'],
                                           clip_hi=fl['clip_hi'], trim_ratio=fl['trim_ratio'])
        ema.update(global_arrays)
        g = validation_metrics(cfg, ev, global_arrays)
        eps = [m['epsilon'] for m in metrics_list]
        rec = {'round': rnd, 'global': g, 'clients': metrics_list,
               'weights': None if weights is None else [float(w) for w in weights],
               'size_weights': [float(x) for x in np.asarray(n_list) / np.sum(n_list)],
               'epsilon_max': float(max(eps)), 'epsilon_mean': float(np.mean(eps)),
               'epsilon_uncertainty_total': (rnd * ccfg['eps_uncertainty']) if ccfg['eps_uncertainty'] else 0.0,
               'seconds': time.time() - t0}
        history.append(rec)
        save_json({'config': cfg, 'seed': seed, 'engine': 'inprocess', 'history': history},
                  os.path.join(run_dir, 'history.json'))
        wtxt = '' if weights is None else ' w=' + '/'.join(f'{w:.2f}' for w in weights)
        log(f"  r{rnd:02d} val AUC-PR={g['auc_pr']:.4f} AUC-ROC={g['auc_roc']:.4f} "
            f"eps_max={rec['epsilon_max']:.3f}{wtxt} ({rec['seconds']:.0f}s)")

    return finalize_run(run_dir, cfg, seed, history, [c.privacy_row() for c in clients], global_arrays, ev,
                        ema=ema, engine='inprocess', t_start=t_start, log=log)


def load_global_model(run_dir, input_dim=72, model='fraud_mlp', file='global_model.npz'):
    data = np.load(os.path.join(run_dir, file))
    arrays = [data[f'arr_{i}'] for i in range(len(data.files))]
    return numpy_to_state(get_model(model, input_dim), arrays)
