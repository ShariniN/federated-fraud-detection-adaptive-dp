"""A simulated bank: local data, local DP training, local conformal statistics.

Each client owns
* its train / validation / calibration / test folds (never leave the object),
* one ``RDPAccountant`` for the whole federation (epsilon composes over rounds),
* its own noise multiplier sigma_k, solved budget-first from its sampling rate,
* an optional adversarial behaviour for the robustness experiments.

``fit`` returns the locally trained weights, the number of training rows and
a metrics dict that includes the client's *noised* uncertainty statistic
(Component 2 input), its cumulative epsilon and clipping diagnostics.

The same class is used by the in-process engine (``simulation.py``) and by the
Flower ClientApp (``flower_engine.py``). Flower re-creates client objects every
round, so the accountant history is exported with ``dp_state()`` and restored
with ``load_dp_state()`` from the node's persistent ``context.state``.

UNCERTAINTY STATISTIC (Component 2)
-----------------------------------
``uncertainty_stat='marginal'`` (pre-specified in the proposal): mean LAC score
over the whole validation fold. Because LAC is close to 1 for most frauds, this
mean rises with the bank's fraud prevalence, so the bank holding the most fraud
looks the most "uncertain" and loses weight.

``uncertainty_stat='benign'`` (corrective variant, declared before it was run):
mean LAC over the validation fold's legitimate transactions only. It measures how
confidently the global model clears the bank's normal traffic and does not grow
with fraud prevalence. Its sensitivity is 1/m_benign, so the Laplace noise stays
small even for the smallest bank (a fraud-class mean would rest on 9 records there).
"""

import time

import numpy as np
import torch
from opacus.accountants import RDPAccountant

from ..models.baselines import get_model
from ..training import train_epochs, state_to_numpy, numpy_to_state
from ..dp.accountant import calibrate_sigma, noisy_mean_bounded, opacus_sample_rate
from ..conformal.scores import predict_proba, lac_scores
from ..evaluation.metrics import evaluate_model

UNCERTAINTY_STATS = ('marginal', 'benign')

# What a bank sends to the aggregator: identifiers, public accounting metadata (shard size,
# sigma, steps, epsilon), wall time, and - for uncertainty-weighted arms - the noised statistic.
# Everything else ``fit`` computes (training loss, clipping and gradient diagnostics, the number of
# legitimate validation rows) describes private data without a privacy guarantee. It stays at the
# bank and is appended to a bank-side research log that only the offline evaluator reads.
TRANSMITTED = ('client', 'round', 'n_train', 'epsilon', 'sigma', 'steps', 'uncertainty', 'seconds')


class BankClient:
    def __init__(self, cid, partition, cfg, *, seed=0, device='cpu', malicious=None):
        """
        cfg keys used: batch_size, local_epochs, lr, max_grad_norm, target_epsilon, delta,
                       private (bool), sigma (optional fixed), lambda_adapt, min_scale,
                       mu (FedProx), eps_uncertainty, uncertainty_stat, n_rounds,
                       use_class_weights, dp_fraud_weight, model
        malicious: None | 'label_flip' | 'model_replacement'
        """
        self.cid = int(cid)
        self.X_train, self.y_train = partition['train']
        self.X_cal, self.y_cal = partition['validation']
        self.X_test, self.y_test = partition['test']
        self.cfg = cfg
        self.device = device
        self.seed = seed
        self.malicious = malicious
        self.n = len(self.y_train)
        self.input_dim = self.X_train.shape[1]
        self.model_name = cfg.get('model', 'fraud_mlp')
        self.uncertainty_stat = cfg.get('uncertainty_stat', 'marginal')
        if self.uncertainty_stat not in UNCERTAINTY_STATS:
            raise ValueError(f'unknown uncertainty statistic {self.uncertainty_stat!r}')

        self.private = bool(cfg.get('private', True))
        self.accountant = RDPAccountant() if self.private else None
        self.sigma = None
        if self.private:
            if cfg.get('sigma') is not None:
                self.sigma = float(cfg['sigma'])
            else:
                self.sigma = calibrate_sigma(cfg['target_epsilon'], cfg['delta'], self.n,
                                             cfg['batch_size'], cfg['local_epochs'] * cfg['n_rounds'])
        self.prev_epsilon = 0.0
        self.round_log = []

        if self.malicious == 'label_flip':
            self.y_train = 1 - self.y_train

    def make_model(self):
        return get_model(self.model_name, self.input_dim)

    # ------------------------------------------------------------------ privacy
    def epsilon(self):
        if not self.private or not self.accountant.history:
            return 0.0 if self.private else float('inf')
        return float(self.accountant.get_epsilon(delta=self.cfg['delta']))

    def dp_state(self):
        """Everything needed to resume this client's privacy accounting in a new process."""
        hist = self.accountant.history if self.private else []
        return {'sigma': float(self.sigma) if self.sigma else 0.0,
                'hist_sigma': [float(h[0]) for h in hist], 'hist_q': [float(h[1]) for h in hist],
                'hist_steps': [int(h[2]) for h in hist], 'prev_epsilon': float(self.prev_epsilon)}

    def load_dp_state(self, state):
        if not self.private or not state:
            return
        if state.get('sigma'):
            self.sigma = float(state['sigma'])
        self.accountant.history = [(float(s), float(q), int(k)) for s, q, k in
                                   zip(state.get('hist_sigma', []), state.get('hist_q', []), state.get('hist_steps', []))]
        self.prev_epsilon = float(state.get('prev_epsilon', 0.0))

    def release_uncertainty(self, model, eps_u, rng=None):
        """Laplace release of the bounded mean LAC score on the validation fold (sensitivity 1/m)."""
        scores = lac_scores(predict_proba(model, self.X_cal, self.device), self.y_cal)
        if self.uncertainty_stat == 'benign':
            scores = scores[self.y_cal == 0]
        # Independent draws even when Flower constructs a fresh client each round.
        return noisy_mean_bounded(scores, eps_u, rng or np.random.default_rng()), int(len(scores))

    # ------------------------------------------------------------------ training
    def fit(self, global_arrays, rnd):
        cfg = self.cfg
        t0 = time.time()
        model = numpy_to_state(self.make_model(), global_arrays).to(self.device)
        global_model = numpy_to_state(self.make_model(), global_arrays).to(self.device)
        gen = torch.Generator().manual_seed(self.seed * 100003 + self.cid * 1009 + rnd)
        torch.manual_seed(self.seed * 100003 + self.cid * 1009 + rnd)   # dropout masks

        stats = train_epochs(
            model, self.X_train, self.y_train,
            epochs=cfg['local_epochs'], batch_size=cfg['batch_size'], lr=cfg['lr'],
            sigma=self.sigma if self.private else None, max_grad_norm=cfg.get('max_grad_norm', 1.0),
            lambda_adapt=cfg.get('lambda_adapt', 0.0), min_scale=cfg.get('min_scale', 0.1),
            accountant=self.accountant, global_params=list(global_model.parameters()),
            mu=cfg.get('mu', 0.0), use_class_weights=cfg.get('use_class_weights', False),
            dp_fraud_weight=cfg.get('dp_fraud_weight', 1.0), generator=gen, device=self.device)

        eps = self.epsilon()
        if self.private:
            assert eps > self.prev_epsilon - 1e-9, f'accountant reset detected on client {self.cid}'
            self.prev_epsilon = eps

        # Component 2 input: noised mean conformal (LAC) nonconformity on the local validation fold.
        eps_u = cfg.get('eps_uncertainty', 0.0)
        u_noisy, m_u = None, None
        if eps_u > 0:
            u_noisy, m_u = self.release_uncertainty(model, eps_u)

        arrays = state_to_numpy(model)
        if self.malicious == 'model_replacement':
            boost = float(cfg.get('replacement_boost', 5.0))
            arrays = [g + boost * (a - g) for a, g in zip(arrays, global_arrays)]
            if u_noisy is not None:
                u_noisy = 0.0                              # claims perfect confidence to capture the aggregate
        metrics = {'client': self.cid, 'round': rnd, 'n_train': self.n, 'epsilon': eps,
                   'sigma': float(self.sigma) if self.sigma else None,
                   'steps': int(sum(k for _, _, k in self.accountant.history)) if self.private else stats['steps'],
                   'train_loss': stats['train_loss'], 'mean_clip_scale': stats['mean_clip_scale'],
                   'seconds': time.time() - t0}
        for k in ('clip_frac', 'clip_frac_uniform', 'adapt_affected_frac', 'mean_grad_norm',
                  'mean_grad_norm_fraud', 'mean_grad_norm_benign', 'fraud_signal_share',
                  'fraud_signal_share_uniform', 'fraud_row_share', 'mean_scale_fraud', 'mean_scale_benign'):
            if k in stats:
                metrics[k] = stats[k]
        if u_noisy is not None:
            metrics['uncertainty'] = u_noisy
            metrics['uncertainty_rows'] = m_u
        self.round_log.append(metrics)
        self.last_diagnostics = metrics
        return arrays, self.n, {k: metrics[k] for k in TRANSMITTED if k in metrics}

    def write_diagnostics(self, diag_dir, run_tag=''):
        """Append this round's local diagnostics to <diag_dir>/bank_<k>.jsonl (bank-side research log)."""
        if not diag_dir or not getattr(self, 'last_diagnostics', None):
            return
        import json
        import os
        os.makedirs(diag_dir, exist_ok=True)
        row = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in self.last_diagnostics.items()}
        row['run'] = run_tag
        with open(os.path.join(diag_dir, f'bank_{self.cid}.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + chr(10))

    # ------------------------------------------------------------------ evaluation
    def evaluate_local(self, global_arrays, per_bank_threshold=True, fold='test'):
        """Global model on this bank's own fold, with the bank's own validation threshold."""
        model = numpy_to_state(self.make_model(), global_arrays).to(self.device)
        X, y = (self.X_test, self.y_test) if fold == 'test' else (self.X_cal, self.y_cal)
        if per_bank_threshold:
            return evaluate_model(model, X, y, self.X_cal, self.y_cal, self.device)
        return evaluate_model(model, X, y, device=self.device, tau=0.5)

    def privacy_row(self):
        return {'client': self.cid, 'n_train': self.n,
                'batch': self.cfg['batch_size'], 'q': opacus_sample_rate(self.n, self.cfg['batch_size']),
                'sigma': self.sigma, 'steps': int(sum(k for _, _, k in self.accountant.history)) if self.private else None,
                'epsilon': self.epsilon(), 'delta': self.cfg['delta'],
                'validation_rows': int(len(self.y_cal)),
                'uncertainty_rows': int((self.y_cal == 0).sum()) if self.uncertainty_stat == 'benign' else int(len(self.y_cal))}
