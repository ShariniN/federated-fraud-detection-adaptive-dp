# -*- coding: utf-8 -*-
"""Private federated logistic regression without per-row gradient storage.

For a linear layer with softmax cross-entropy, one row's gradient is r x^T with r = p - onehot(y), so its norm is
|r| * sqrt(|x|^2 + 1) and the clipped sum over a batch is a single matrix product. This gives the same DP-SGD step as the
project's Opacus optimiser (`src/training.py`) at a fraction of the cost, which makes studies with hundreds of settings
possible on a laptop. It covers logistic regression only. The federation is the project's: size-weighted FedAvg, one local
epoch a round, a fresh Adam per bank and round, Poisson sampling at q = 1 / ceil(n / B), noise sigma * C on the clipped sum,
and sigma solved for the target epsilon from (q, steps) with the RDP accountant. Secure aggregation is not simulated: it
returns the same weighted sum (F-0016 in the project notes).

Modes: 'private' (clip and noise), 'clip' (clip only), 'noise' (noise only, which is NOT private because rows are unbounded)
and 'plain' (neither). Only 'private' has an epsilon.
"""
import math
import os
import sys
from functools import lru_cache

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from src.dp.accountant import calibrate_sigma, steps_per_epoch                 # noqa: E402

LO, HI = -5.0, 5.0
MODES = ('private', 'clip', 'noise', 'plain')
sigma_for = lru_cache(maxsize=None)(calibrate_sigma)


class Table:
    """Rows of one bank. `cont` columns may be binned; `rest` columns are used as they are."""

    def __init__(self, cont, rest, y):
        self.cont, self.rest = torch.as_tensor(cont, dtype=torch.float32), torch.as_tensor(rest, dtype=torch.float32)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        self.n = len(self.y)

    def encode(self, bins):
        """bins = None: the unbinned inputs. Otherwise equal-width bins over [LO, HI], stored as integer positions."""
        if bins is None:
            return Raw(torch.cat([self.cont, self.rest], 1))
        idx = ((self.cont - LO) / (HI - LO) * bins).long().clamp_(0, bins - 1)
        return Binned(idx, self.rest, bins)


class Raw:
    def __init__(self, X):
        self.X, self.dim = X, X.shape[1]
        self.sq = (X * X).sum(1)

    def batch(self, i):
        return Raw_batch(self.X[i], self.sq[i])

    def logits(self, W):
        return self.X @ W[:, :-1].T + W[:, -1]


class Raw_batch:
    def __init__(self, X, sq):
        self.X, self.sq = X, sq

    def logits(self, W):
        return self.X @ W[:, :-1].T + W[:, -1]

    def grad(self, R):
        return torch.cat([R.T @ self.X, R.sum(0, keepdim=True).T], 1)


class Binned:
    """One-hot bins kept as positions: same layout as the project's `binned()` (all bins first, then the other columns)."""

    def __init__(self, idx, rest, bins):
        m = idx.shape[1]
        self.pos = (idx + torch.arange(m) * bins).to(torch.int32)
        self.rest, self.hot = rest, m * bins
        self.dim = self.hot + rest.shape[1]
        self.sq = m + (rest * rest).sum(1)

    def batch(self, i):
        return Binned_batch(self.pos[i], self.rest[i], self.hot, self.sq[i])

    def logits(self, W, step=20000):
        return torch.cat([Binned_batch(self.pos[a:a + step], self.rest[a:a + step], self.hot, None).logits(W) for a in range(0, len(self.pos), step)])


class Binned_batch:
    def __init__(self, pos, rest, hot, sq):
        self.pos, self.rest, self.hot, self.sq = pos.long(), rest, hot, sq

    def logits(self, W):
        return W[:, :self.hot].T[self.pos].sum(1) + self.rest @ W[:, self.hot:-1].T + W[:, -1]

    def grad(self, R):
        G = torch.zeros(self.hot, 2).index_add_(0, self.pos.reshape(-1), R.repeat_interleave(self.pos.shape[1], 0))
        return torch.cat([G.T, R.T @ self.rest, R.sum(0, keepdim=True).T], 1)


def init_weights(dim, seed):
    """The project's initial model for this seed: weight (2, dim) and bias, as one (2, dim + 1) tensor."""
    torch.manual_seed(seed)
    layer = torch.nn.Linear(dim, 2)
    return torch.cat([layer.weight.detach(), layer.bias.detach()[:, None]], 1)


def local_epoch(W, enc, y, *, lr, batch, sigma, clip, mode, rng_sample, rng_noise):
    """One bank's local epoch: a fresh Adam, Poisson batches, one noisy clipped step per batch."""
    W = W.clone()
    n = len(y)
    steps = steps_per_epoch(n, min(batch, n))
    q = 1.0 / steps
    expected = int(q * n)
    m1, m2 = torch.zeros_like(W), torch.zeros_like(W)
    for t in range(1, steps + 1):
        i = torch.nonzero(torch.rand(n, generator=rng_sample) < q).squeeze(1)
        if len(i):
            b, yb = enc.batch(i), y[i]
            R = torch.softmax(b.logits(W), 1)
            R[torch.arange(len(i)), yb] -= 1.0
            if mode in ('private', 'clip'):
                norm = R.norm(dim=1) * torch.sqrt(b.sq + 1.0)
                R = R * (clip / (norm + 1e-6)).clamp(max=1.0)[:, None]
            G = b.grad(R)
        else:
            G = torch.zeros_like(W)
        if mode in ('private', 'noise'):                                       # weight first, then bias: the order Opacus draws in
            std = sigma * clip
            G = G + torch.cat([torch.normal(0.0, std, (2, W.shape[1] - 1), generator=rng_noise),
                               torch.normal(0.0, std, (2,), generator=rng_noise)[:, None]], 1)
        G = G / expected
        m1.mul_(0.9).add_(G, alpha=0.1)
        m2.mul_(0.999).addcmul_(G, G, value=0.001)
        W -= lr * (m1 / (1 - 0.9 ** t)) / ((m2 / (1 - 0.999 ** t)).sqrt() + 1e-8)
    return W


def federate(banks, *, bins, lr, rounds, seed, eps=3.0, delta=1e-7, batch=1024, clip=1.0, mode='private', noise_seed=None):
    """Train over `banks` (list of Table). Returns (weights, info). `noise_seed` is for tests only; otherwise fresh entropy."""
    assert mode in MODES
    enc = [b.encode(bins) for b in banks]
    n = np.array([b.n for b in banks], float)
    sigma = [sigma_for(eps, delta, int(k), batch, rounds) if mode in ('private', 'noise') else 0.0 for k in n]
    W = init_weights(enc[0].dim, seed)
    rs, rn = torch.Generator(), torch.Generator()
    if noise_seed is None:
        rs.seed(), rn.seed()
    else:
        rs.manual_seed(noise_seed * 7919 + 1), rn.manual_seed(noise_seed * 7919 + 2)
    for _ in range(rounds):
        parts = [local_epoch(W, e, b.y, lr=lr, batch=batch, sigma=s, clip=clip, mode=mode, rng_sample=rs, rng_noise=rn)
                 for e, b, s in zip(enc, banks, sigma)]
        W = sum(float(k) * P for k, P in zip(n / n.sum(), parts))
    info = {'dim': enc[0].dim, 'sigma': sigma, 'n': [int(k) for k in n], 'frauds': [int(b.y.sum()) for b in banks], 'mode': mode,
            'steps': [rounds * steps_per_epoch(int(k), batch) for k in n], 'q': [1.0 / steps_per_epoch(int(k), batch) for k in n]}
    return W, info


def score(W, table, bins):
    """Fraud logit for every row of `table`."""
    z = table.encode(bins).logits(W)
    return (z[:, 1] - z[:, 0]).numpy()
