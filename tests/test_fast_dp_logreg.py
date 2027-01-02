# -*- coding: utf-8 -*-
"""The fast private logistic regression must take the same steps as the project's Opacus training loop.

With the same random numbers (sampling and noise), one local epoch has to give the same weights, on unbinned and on binned
inputs, with and without noise. Fixed seeds are used here only to compare the two; real runs draw fresh noise.
"""
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'experiments')]
import fast_dp_logreg as fl                                                     # noqa: E402
from opacus.accountants import RDPAccountant                                    # noqa: E402
from src.models.baselines import LogisticRegressionModel                        # noqa: E402
from src.training import train_epochs                                           # noqa: E402


def one_hot(cont, rest, bins):
    idx = np.clip(((cont - fl.LO) / (fl.HI - fl.LO) * bins).astype(np.int64), 0, bins - 1)
    out = np.zeros((len(cont), cont.shape[1] * bins), np.float32)
    out[np.repeat(np.arange(len(cont)), cont.shape[1]), (idx + np.arange(cont.shape[1]) * bins).ravel()] = 1
    return np.hstack([out, rest])


class FastMatchesOpacus(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.cont = np.clip(r.standard_t(3, (3000, 6)), -5, 5).astype(np.float32)
        self.cont[:5] = [[-5.0] * 6, [5.0] * 6, [0.0] * 6, [4.9999] * 6, [-4.6875] * 6]
        self.rest = (r.random((3000, 4)) < 0.3).astype(np.float32)
        self.y = (r.random(3000) < 0.05).astype(np.int64)

    def compare(self, bins, sigma, clip=1.0):
        X = np.hstack([self.cont, self.rest]) if bins is None else one_hot(self.cont, self.rest, bins)
        torch.manual_seed(7)
        model = LogisticRegressionModel(X.shape[1])
        W0 = fl.init_weights(X.shape[1], 7)
        torch.testing.assert_close(W0[:, :-1], model.linear.weight.detach())
        acc = RDPAccountant()
        train_epochs(model, X, self.y, epochs=1, batch_size=256, lr=0.003, sigma=sigma, max_grad_norm=clip, accountant=acc, noise_seed=11)
        rs, rn = torch.Generator().manual_seed(11 * 7919 + 1), torch.Generator().manual_seed(11 * 7919 + 2)
        torch.empty((), dtype=torch.int64).random_(generator=rs)                # PyTorch's DataLoader draws one seed before sampling
        t = fl.Table(self.cont, self.rest, self.y)
        W = fl.local_epoch(W0, t.encode(bins), t.y, lr=0.003, batch=256, sigma=sigma, clip=clip, mode='private', rng_sample=rs, rng_noise=rn)
        want = torch.cat([model.linear.weight.detach(), model.linear.bias.detach()[:, None]], 1)
        self.assertLess(float((W - want).abs().max()), 2e-5)
        self.assertGreater(float((W - W0).abs().max()), 1e-3)                   # it did train
        self.assertEqual(acc.history[0][2], fl.steps_per_epoch(3000, 256))

    def test_unbinned(self):
        self.compare(None, 1.0)

    def test_unbinned_almost_no_noise(self):
        self.compare(None, 1e-6)

    def test_unbinned_tight_clipping(self):
        self.compare(None, 0.7, clip=0.1)

    def test_binned(self):
        for bins in (4, 32):
            self.compare(bins, 1.0)

    def test_binned_almost_no_noise(self):
        self.compare(32, 1e-6)

    def test_scores_match_dense_encoding(self):
        t = fl.Table(self.cont, self.rest, self.y)
        W = torch.randn(2, 6 * 16 + 4 + 1)
        X = torch.as_tensor(one_hot(self.cont, self.rest, 16))
        z = X @ W[:, :-1].T + W[:, -1]
        np.testing.assert_allclose(fl.score(W, t, 16), (z[:, 1] - z[:, 0]).numpy(), atol=1e-4)

    def test_epsilon_is_met(self):
        t = [fl.Table(self.cont, self.rest, self.y)] * 2
        _, info = fl.federate(t, bins=None, lr=0.003, rounds=3, seed=0, eps=3.0, batch=256)
        for s, q, k in zip(info['sigma'], info['q'], info['steps']):
            a = RDPAccountant()
            a.history = [(s, q, k)]
            self.assertLessEqual(a.get_epsilon(delta=1e-7), 3.0)

    def test_federated_average_weights_by_size(self):
        a = fl.Table(self.cont[:1000], self.rest[:1000], self.y[:1000])
        b = fl.Table(self.cont[1000:], self.rest[1000:], self.y[1000:])
        W, info = fl.federate([a, b], bins=None, lr=0.003, rounds=1, seed=3, mode='plain', batch=256, noise_seed=5)
        rs = torch.Generator().manual_seed(5 * 7919 + 1)
        W0 = fl.init_weights(10, 3)
        kw = dict(lr=0.003, batch=256, sigma=0.0, clip=1.0, mode='plain', rng_noise=None)
        P = [fl.local_epoch(W0, t.encode(None), t.y, rng_sample=rs, **kw) for t in (a, b)]
        torch.testing.assert_close(W, P[0] / 3 + P[1] * 2 / 3)


if __name__ == '__main__':
    unittest.main()
