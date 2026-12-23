"""Pieces shared by the Flower engine and the in-process reference engine.

* configuration defaults and the flat client configuration,
* the offline research evaluator's data (pooled validation, hold-out, bank folds),
* server-side exponential moving averages of the global model ("noise removal"),
* the final artefacts every run writes (history, privacy ledger, evaluations, model).

NOISE REMOVAL BY POST-PROCESSING
--------------------------------
Every global model the server forms is a function of DP-released client updates,
so any further computation on those models is covered by the post-processing
property of differential privacy and costs no extra privacy. The server keeps
exponential moving averages (EMA) of the global weights,
    theta_ema <- beta * theta_ema + (1 - beta) * theta_t,
which average out part of the Gaussian noise injected in different rounds
(De et al., 2022, used parameter averaging the same way for DP-SGD). The EMA is
never sent back to the clients, so training is unchanged; it is only evaluated.
"""

import os
import time

import numpy as np

from ..models.baselines import get_model
from ..training import numpy_to_state
from ..evaluation.metrics import evaluate_model
from ..utils import save_json, load_partitions, load_holdout, pooled, load_meta, DEFAULT_DATA_DIR

EMA_BETAS = (0.5, 0.8, 0.9)

DEFAULT_CFG = {
    'name': 'run',
    'model': 'fraud_mlp',
    'fl': {'n_clients': 5, 'n_rounds': 20, 'local_epochs': 1, 'batch_size': 1024, 'lr': 1e-3,
           'weighting': 'size', 'mu': 0.0, 'u_floor': 0.05, 'clip_lo': 0.5, 'clip_hi': 2.0,
           'trim_ratio': 0.2},
    'dp': {'private': True, 'target_epsilon': 3.0, 'delta': 1e-5, 'max_grad_norm': 1.0,
           'lambda_adapt': 0.0, 'min_scale': 0.1, 'eps_uncertainty': 0.05, 'sigma': None,
           'uncertainty_stat': 'marginal', 'dp_fraud_weight': 1.0},
    'data': {'processed_dir': DEFAULT_DATA_DIR},
    'attack': {'malicious_clients': [], 'type': None, 'replacement_boost': 5.0},
}


def merge_cfg(cfg):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_CFG.items()}
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def client_cfg(cfg):
    fl, dp = cfg['fl'], cfg['dp']
    uw = fl['weighting'].startswith('uncertainty')
    if uw and not (0 < dp['eps_uncertainty'] < float('inf')):
        raise ValueError('Uncertainty weighting requires a finite positive release budget')
    return {'batch_size': fl['batch_size'], 'local_epochs': fl['local_epochs'], 'lr': fl['lr'],
            'n_rounds': fl['n_rounds'], 'mu': fl.get('mu', 0.0), 'private': dp['private'],
            'target_epsilon': dp['target_epsilon'], 'delta': dp['delta'], 'sigma': dp.get('sigma'),
            'max_grad_norm': dp['max_grad_norm'], 'lambda_adapt': dp['lambda_adapt'],
            'min_scale': dp['min_scale'],
            'eps_uncertainty': dp['eps_uncertainty'] if uw else 0.0,
            'uncertainty_stat': dp.get('uncertainty_stat', 'marginal'),
            'dp_fraud_weight': dp.get('dp_fraud_weight', 1.0),
            'replacement_boost': cfg['attack'].get('replacement_boost', 5.0),
            'use_class_weights': False, 'model': cfg.get('model', 'fraud_mlp')}


class EvalData:
    """What the offline research evaluator holds. None of it is visible to the training federation."""

    def __init__(self, processed_dir, n_clients=5, parts=None, holdout=None):
        self.processed_dir = processed_dir
        self.parts = parts if parts is not None else load_partitions(processed_dir, n_clients, mmap=True)
        self.X_val, self.y_val = pooled(self.parts, 'validation')
        if holdout is False:                    # hold-out-free runs: the chronological hold-out is never loaded
            self.X_ho, self.y_ho = None, None
            self.input_dim = int(self.X_val.shape[1])
        else:
            self.X_ho, self.y_ho = holdout if holdout is not None else load_holdout(processed_dir)
            self.input_dim = int(self.X_ho.shape[1])
        self.meta = load_meta(processed_dir)


class EMATracker:
    """Exponential moving averages of the global weights (post-processing; never sent to clients)."""

    def __init__(self, betas=EMA_BETAS):
        self.betas = tuple(betas)
        self.state = {}

    def update(self, arrays):
        for b in self.betas:
            if b not in self.state:
                self.state[b] = [np.array(a, dtype=np.float64) for a in arrays]
            else:
                self.state[b] = [b * e + (1.0 - b) * a for e, a in zip(self.state[b], arrays)]

    def arrays(self, beta, like):
        return [e.astype(a.dtype) for e, a in zip(self.state[beta], like)]


def build_model(cfg, input_dim, arrays=None):
    model = get_model(cfg.get('model', 'fraud_mlp'), input_dim)
    return numpy_to_state(model, arrays) if arrays is not None else model


def validation_metrics(cfg, ev, arrays):
    """Per-round monitoring on the pooled validation folds (tau = 0.5; AP is threshold-free)."""
    return evaluate_model(build_model(cfg, ev.input_dim, arrays), ev.X_val, ev.y_val, tau=0.5)


LEDGER_VERSION = 2


def privacy_ledger(cfg, per_client, history, federated_eval=False):
    """What each bank releases to the server, with one guarantee per data role.

    Ledger version 2 (6 Dec 2026). Version 1 reported a single ``per_transaction_epsilon``
    and a parallel-composition sentence that ignored federated monitoring; see
    results/final/federated/dataset_selection/ERRATUM.md. Guarantees are not combined into one
    number because the two mechanisms use different neighbouring relations.

    * Training transactions: DP-SGD, Opacus RDP accountant per bank over every local step and
      round; add/remove adjacency of one transformed training transaction.
    * Validation transactions: only if the arm uses uncertainty weighting, a Laplace mean of LAC
      scores per round (pure DP, basic composition over rounds); replacement adjacency with the
      fold size m treated as public. With federated monitoring on, banks also send un-noised
      validation AP / ROC-AUC, and validation transactions then have no guarantee.
    * Calibration and test transactions, and the hold-out: never sent to the server by a bank;
      read only by the offline research evaluator.
    """
    dp = cfg['dp']
    eps_sgd = float(history[-1]['epsilon_max'])
    eps_u_total = float(history[-1].get('epsilon_uncertainty_total', 0.0))
    stat = dp.get('uncertainty_stat', 'marginal')
    if federated_eval:
        validation = {'guarantee': 'none',
                      'reason': 'federated monitoring sends un-noised validation AP and ROC-AUC every round'}
    elif eps_u_total > 0:
        validation = {'guarantee': 'pure epsilon-DP', 'epsilon_total': eps_u_total, 'delta': 0.0,
                      'mechanism': 'Laplace mean of LAC scores, scale 1/(m * eps_u) per round, basic composition '
                                   'over rounds',
                      'adjacency': 'replace one validation transaction; m = '
                                   + ('legitimate validation rows' if stat == 'benign' else 'validation rows')
                                   + ', treated as public'}
    else:
        validation = {'guarantee': 'not released', 'epsilon_total': 0.0,
                      'note': 'no bank sends anything computed from its validation fold'}
    return {
        'ledger_version': LEDGER_VERSION,
        'training_transactions': {'guarantee': '(epsilon, delta)-DP', 'epsilon_max_over_banks': eps_sgd,
                                  'delta': dp['delta'],
                                  'mechanism': 'DP-SGD: per-sample clipping (bound <= C), Gaussian noise sigma_k * C, '
                                               'Poisson sampling, Opacus RDP accountant per bank over all rounds',
                                  'adjacency': 'add or remove one transformed training transaction'},
        'validation_transactions': validation,
        'federated_monitoring': 'enabled (un-noised validation AP and ROC-AUC per bank per round)' if federated_eval
        else 'disabled',
        'unit': 'one transaction in the stated role; not a customer-level guarantee (a customer may have many '
                'transactions, possibly at several banks)',
        'conditional_on': ['preprocessing (imputer medians, frequency maps, Yeo-Johnson, scaler, optional PCA) '
                           'fitted centrally on the pooled training rows of all banks',
                           'the fixed bank assignment and fold roles',
                           'public shard sizes and validation-fold sizes'],
        'offline_evaluator_reads': ['every bank\'s validation fold (per-round monitoring, thresholds)',
                                    'every bank\'s test fold (local_eval.json)',
                                    'the chronological hold-out (holdout.json, summary.json)'],
        'unaccounted': ['central preprocessing fit', 'offline evaluator outputs (metrics, thresholds, checkpoints)',
                        'conformal quantiles (calibration folds)'] + (
                           ['federated monitoring scores'] if federated_eval else []),
        # flat fields kept for older readers (dashboard, reports)
        'dp_sgd_epsilon_max': eps_sgd, 'dp_sgd_delta': dp['delta'],
        'uncertainty_release_epsilon_total': eps_u_total,
        'per_client': per_client,
    }


def arrays_sha256(arrays):
    """Fingerprint of a list of weight arrays (used to prove matched initialisation across arms)."""
    import hashlib
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def finalize_run(run_dir, cfg, seed, history, per_client_privacy, global_arrays, ev, ema=None,
                 engine='inprocess', extra=None, t_start=None, log=print, federated_eval=False):
    """Write privacy.json, local_eval.json, global_model.npz, holdout.json and summary.json."""
    os.makedirs(run_dir, exist_ok=True)
    save_json(privacy_ledger(cfg, per_client_privacy, history, federated_eval=federated_eval),
              os.path.join(run_dir, 'privacy.json'))
    model = build_model(cfg, ev.input_dim, global_arrays)
    local_eval = []
    for p in ev.parts:
        (Xt, yt), (Xv, yv) = p['test'], p['validation']
        local_eval.append(dict(client=int(p['client_id']), n_test=int(len(yt)), fraud_rate_test=float(yt.mean()),
                               **evaluate_model(model, Xt, yt, Xv, yv)))
    save_json(local_eval, os.path.join(run_dir, 'local_eval.json'))
    np.savez(os.path.join(run_dir, 'global_model.npz'), *global_arrays)

    final = evaluate_model(model, ev.X_ho, ev.y_ho, ev.X_val, ev.y_val)
    ema_eval = {}
    if ema is not None and ema.state:
        for b in ema.betas:
            arrs = ema.arrays(b, global_arrays)
            m = build_model(cfg, ev.input_dim, arrs)
            ema_eval[str(b)] = {'validation_auc_pr': evaluate_model(m, ev.X_val, ev.y_val, tau=0.5)['auc_pr'],
                                'holdout': evaluate_model(m, ev.X_ho, ev.y_ho, ev.X_val, ev.y_val)}
            np.savez(os.path.join(run_dir, f'ema_{b}.npz'), *arrs)
    save_json(dict(final, ema=ema_eval), os.path.join(run_dir, 'holdout.json'))
    summary = {'name': cfg['name'], 'seed': seed, 'engine': engine, 'model': cfg.get('model', 'fraud_mlp'),
               'auc_pr': final['auc_pr'], 'auc_roc': final['auc_roc'],
               'f1': final['f1'], 'recall': final['recall'], 'precision': final['precision'],
               'epsilon_max': history[-1]['epsilon_max'],
               'epsilon_uncertainty_total': history[-1].get('epsilon_uncertainty_total', 0.0),
               'rounds': cfg['fl']['n_rounds'],
               'final_validation_auc_pr': history[-1]['global']['auc_pr'],
               'best_validation_auc_pr': max(h['global']['auc_pr'] for h in history),
               'ema_validation_auc_pr': {k: v['validation_auc_pr'] for k, v in ema_eval.items()},
               'ema_holdout_auc_pr': {k: v['holdout']['auc_pr'] for k, v in ema_eval.items()},
               'seconds': (time.time() - t_start) if t_start else None, 'run_dir': run_dir,
               'data_dir': ev.processed_dir, 'input_dim': ev.input_dim, 'federated_eval': bool(federated_eval),
               'delta': cfg['dp']['delta'], 'max_grad_norm': cfg['dp']['max_grad_norm'],
               'initial_sha256': history[0].get('initial_sha256'), 'final_sha256': arrays_sha256(global_arrays),
               'protocol': cfg.get('protocol')}
    if extra:
        summary.update(extra)
    save_json(summary, os.path.join(run_dir, 'summary.json'))
    log(f"[{cfg['name']} seed {seed}] done ({engine}): hold-out AUC-PR={final['auc_pr']:.4f} "
        f"eps_max={summary['epsilon_max']:.3f}" + (f" in {summary['seconds'] / 60:.1f} min" if t_start else ''))
    return summary


def finalize_run_validation_only(run_dir, cfg, seed, history, per_client_privacy, global_arrays, ev, ema=None,
                                 engine='flower', extra=None, t_start=None, log=print, federated_eval=False):
    """Write privacy.json, global_model.npz and summary.json from the pooled validation folds only.

    Used by hold-out-free runs: no bank's test fold and no file of the chronological hold-out is read."""
    assert ev.X_ho is None, 'validation-only finalisation must run without a loaded hold-out'
    os.makedirs(run_dir, exist_ok=True)
    save_json(privacy_ledger(cfg, per_client_privacy, history, federated_eval=federated_eval),
              os.path.join(run_dir, 'privacy.json'))
    np.savez(os.path.join(run_dir, 'global_model.npz'), *global_arrays)
    ema_val = {}
    if ema is not None and ema.state:
        for b in ema.betas:
            arrs = ema.arrays(b, global_arrays)
            ema_val[str(b)] = evaluate_model(build_model(cfg, ev.input_dim, arrs), ev.X_val, ev.y_val, tau=0.5)['auc_pr']
            np.savez(os.path.join(run_dir, f'ema_{b}.npz'), *arrs)
    summary = {'name': cfg['name'], 'seed': seed, 'engine': engine, 'model': cfg.get('model', 'fraud_mlp'),
               'holdout_scored': False, 'epsilon_max': history[-1]['epsilon_max'],
               'epsilon_uncertainty_total': history[-1].get('epsilon_uncertainty_total', 0.0),
               'rounds': cfg['fl']['n_rounds'], 'final_validation_auc_pr': history[-1]['global']['auc_pr'],
               'best_validation_auc_pr': max(h['global']['auc_pr'] for h in history),
               'ema_validation_auc_pr': ema_val, 'seconds': (time.time() - t_start) if t_start else None,
               'run_dir': run_dir, 'data_dir': ev.processed_dir, 'input_dim': ev.input_dim,
               'federated_eval': bool(federated_eval), 'delta': cfg['dp']['delta'],
               'max_grad_norm': cfg['dp']['max_grad_norm'], 'initial_sha256': history[0].get('initial_sha256'),
               'final_sha256': arrays_sha256(global_arrays), 'protocol': cfg.get('protocol')}
    if extra:
        summary.update(extra)
    save_json(summary, os.path.join(run_dir, 'summary.json'))
    log(f"[{cfg['name']} seed {seed}] done ({engine}): validation AUC-PR={summary['final_validation_auc_pr']:.4f} "
        f"eps_max={summary['epsilon_max']:.3f}" + (f" in {summary['seconds'] / 60:.1f} min" if t_start else ''))
    return summary
