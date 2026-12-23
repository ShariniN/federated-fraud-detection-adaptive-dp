"""One training routine shared by the centralised baselines and every federated client.

Modes
-----
* non-private:   plain Adam on cross-entropy (sigma is None).
* DP-SGD:        Opacus per-sample clipping + Gaussian noise, Poisson sampling,
                 through ``AdaptiveDPOptimizer`` so the same code path handles
                 uniform (lambda_adapt = 0) and uncertainty-adaptive clipping.
* FedProx:       optional proximal pull towards the global weights applied
                 AFTER the (noised) optimiser step. The proximal term is
                 data-independent, so adding it outside the clipped/noised
                 gradient costs no privacy and does not waste clipping budget.

Private training uses the mean of individual unweighted losses. Interpolative
oversampling (SMOTE) is deliberately absent from every private arm because it
inflates DP-SGD sensitivity (arXiv:2411.05733); the resampling experiment in
results/smote_comparison shows it buys <= +0.03 AUC-PR anyway.
"""

import copy
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .dp.adaptive_optimizer import make_private_adaptive
from .dp.noise_adaptation import uncertainty_to_clip_scale
from .conformal.scores import lac_scores_torch

warnings.filterwarnings('ignore', message='.*Full backward hook.*')
warnings.filterwarnings('ignore', message='.*Secure RNG.*')
warnings.filterwarnings('ignore', message='.*drop_last.*')


class BatchTensorDataset(TensorDataset):
    """TensorDataset that serves a whole batch with one tensor index (torch's ``__getitems__`` protocol).

    The default fetch calls ``__getitem__`` once per row and then stacks the rows, which was
    over half of every DP-SGD epoch on the 278k-row bank. Batches are identical (same
    sampler, same rows); only the indexing is vectorised. Pair with ``identity_collate``.
    """

    def __getitems__(self, indices):
        idx = torch.as_tensor(indices, dtype=torch.long)
        return tuple(t[idx] for t in self.tensors)


def identity_collate(batch):
    return batch


def class_weights(y, device='cpu'):
    n_fraud = int(y.sum())
    n_benign = len(y) - n_fraud
    if n_fraud == 0 or n_benign == 0:
        return None
    return torch.tensor([1.0, n_benign / n_fraud], dtype=torch.float32, device=device)


def train_epochs(model, X, y, *, epochs, batch_size, lr, sigma=None, max_grad_norm=1.0,
                 lambda_adapt=0.0, min_scale=0.1, accountant=None, global_params=None, mu=0.0,
                 use_class_weights=False, dp_fraud_weight=1.0, generator=None, device='cpu', log=None,
                 noise_kind='gaussian', noise_seed=None, epoch_callback=None):
    """Train ``model`` in place for ``epochs`` and return a dict of training statistics.

    sigma=None -> non-private. Otherwise DP-SGD with the given noise multiplier;
    ``accountant`` (opacus RDPAccountant) must be supplied and is stepped once
    per optimiser step so it can persist across federated rounds.

    ``dp_fraud_weight`` is a fixed, public loss weight for fraud rows under DP-SGD. It is
    applied per sample (reduction='none' then mean), so a record's gradient never depends
    on the other records in its batch and the clipping bound still caps every record at C.
    (CrossEntropyLoss(weight=...) normalises by the batch's weight sum, which couples
    records and would break the per-sample sensitivity argument.)

    ``noise_kind`` / ``noise_seed`` are for the centralised noise-mechanism study (see
    ``AdaptiveDPOptimizer.add_noise``); ``epoch_callback(epoch, model)`` is called after every
    epoch (used for overfitting curves) and must not modify the model.
    """
    model = model.to(device)
    model.train()
    X_t = torch.as_tensor(X, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.long)
    n = len(y_t)
    bs = int(min(batch_size, n))
    loader = DataLoader(BatchTensorDataset(X_t, y_t), batch_size=bs, shuffle=True, generator=generator,
                        collate_fn=identity_collate)
    if sigma is not None and (not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("Private training requires a positive finite sigma")
    weights = class_weights(y, device) if sigma is None and use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    per_sample_ce = nn.CrossEntropyLoss(reduction='none')
    fraud_w = float(dp_fraud_weight)

    private = sigma is not None and sigma > 0
    if private:
        assert accountant is not None, 'DP training needs an accountant'
        net, opt, loader, sample_rate = make_private_adaptive(
            model, loader, noise_multiplier=sigma, max_grad_norm=max_grad_norm,
            accountant=accountant, lr=lr, generator=generator, noise_kind=noise_kind, noise_seed=noise_seed)
    else:
        net = model
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sample_rate = bs / n

    if global_params is not None and mu > 0:
        g_params = [p.detach().clone().to(device) for p in global_params]
    else:
        g_params = None

    steps = 0
    losses = []
    scale_log = []
    diag = dict(n=0.0, n_fraud=0.0, clip_adapt=0.0, clip_unif=0.0, affected=0.0, norm_sum=0.0,
                norm_fraud=0.0, ca_fraud=0.0, ca_all=0.0, cu_fraud=0.0, cu_all=0.0, scale_fraud=0.0, scale_benign=0.0)
    C = float(max_grad_norm)
    for epoch in range(int(epochs)):
        for xb, yb in loader:
            if len(yb) == 0:
                # A Poisson draw still incurs a Gaussian step for an empty batch.
                opt.zero_grad()
                net(xb).sum().backward()
                opt.step()
                steps += 1
                continue
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = net(xb)
            if fraud_w != 1.0:                          # fixed public weight, per-sample (DP-safe)
                w = torch.ones(len(yb), dtype=logits.dtype, device=logits.device)
                w[yb == 1] = fraud_w
                loss = (w * per_sample_ce(logits, yb)).mean()
            else:
                loss = criterion(logits, yb)
            if private and lambda_adapt > 0:
                with torch.no_grad():
                    u = lac_scores_torch(torch.softmax(logits, dim=1), yb)
                    opt.set_sample_scales(uncertainty_to_clip_scale(u, lambda_adapt, min_scale))
            loss.backward()
            opt.step()
            if private:
                scale_log.append(opt.last_mean_scale)
                if getattr(opt, 'last_norms', None) is not None and len(opt.last_norms) == len(yb):
                    with torch.no_grad():
                        nrm, bd = opt.last_norms, opt.last_bounds
                        fr = yb == 1
                        ca, cu = torch.minimum(nrm, bd), torch.clamp(nrm, max=C)
                        diag['n'] += len(nrm); diag['n_fraud'] += float(fr.sum())
                        diag['clip_adapt'] += float((nrm > bd).sum()); diag['clip_unif'] += float((nrm > C).sum())
                        diag['affected'] += float(((nrm > bd) & (bd < C * (1 - 1e-9))).sum())
                        diag['norm_sum'] += float(nrm.sum()); diag['norm_fraud'] += float(nrm[fr].sum())
                        diag['ca_fraud'] += float(ca[fr].sum()); diag['ca_all'] += float(ca.sum())
                        diag['cu_fraud'] += float(cu[fr].sum()); diag['cu_all'] += float(cu.sum())
                        diag['scale_fraud'] += float((bd[fr] / C).sum()); diag['scale_benign'] += float((bd[~fr] / C).sum())
            if g_params is not None:                       # FedProx pull, post-noise
                with torch.no_grad():
                    for p, g in zip(model.parameters(), g_params):
                        p.sub_(lr * mu * (p - g))
            losses.append(float(loss.item()))
            steps += 1
        if epoch_callback is not None:
            epoch_callback(epoch + 1, model)
            net.train()

    if private:
        net.remove_hooks() if hasattr(net, 'remove_hooks') else None
    stats = {
        'steps': steps, 'sample_rate': float(sample_rate),
        'train_loss': float(np.mean(losses)) if losses else None,
        'mean_clip_scale': float(np.mean(scale_log)) if scale_log else 1.0,
        'private': private, 'sigma': float(sigma) if private else None,
    }
    if private and diag['n'] > 0:
        nb = max(1.0, diag['n'] - diag['n_fraud'])
        stats.update({
            # share of per-sample gradients that hit the bound (adaptive) vs the uniform bound C
            'clip_frac': diag['clip_adapt'] / diag['n'], 'clip_frac_uniform': diag['clip_unif'] / diag['n'],
            # share whose contribution the adaptive bound actually reduced relative to uniform clipping
            'adapt_affected_frac': diag['affected'] / diag['n'],
            'mean_grad_norm': diag['norm_sum'] / diag['n'],
            'mean_grad_norm_fraud': diag['norm_fraud'] / max(1.0, diag['n_fraud']),
            'mean_grad_norm_benign': (diag['norm_sum'] - diag['norm_fraud']) / nb,
            # fraction of the clipped gradient mass contributed by fraud rows (the noise is fixed at sigma*C,
            # so a larger share means fraud gets a larger signal-to-noise ratio)
            'fraud_signal_share': diag['ca_fraud'] / max(1e-12, diag['ca_all']),
            'fraud_signal_share_uniform': diag['cu_fraud'] / max(1e-12, diag['cu_all']),
            'fraud_row_share': diag['n_fraud'] / diag['n'],
            'mean_scale_fraud': diag['scale_fraud'] / max(1.0, diag['n_fraud']),
            'mean_scale_benign': diag['scale_benign'] / nb,
        })
    return stats


def state_to_numpy(model):
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]


def numpy_to_state(model, arrays):
    sd = model.state_dict()
    new = {k: torch.as_tensor(a, dtype=v.dtype) for (k, v), a in zip(sd.items(), arrays)}
    model.load_state_dict(new, strict=True)
    return model


def clone_model(model):
    return copy.deepcopy(model)
