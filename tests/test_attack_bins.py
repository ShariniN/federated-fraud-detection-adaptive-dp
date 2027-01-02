# -*- coding: utf-8 -*-
"""Checks of experiments/attack_bins.py that need no dataset."""
import math
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), ROOT]
import attack_bins as ab                                                        # noqa: E402
import fast_dp_logreg as fl                                                     # noqa: E402


def table(seed, n=300):
    g = np.random.default_rng(seed)
    return fl.Table(g.normal(size=(n, 3)).astype(np.float32), g.random((n, 2)).astype(np.float32), (g.random(n) < 0.2).astype(int))


class TestAttack(unittest.TestCase):
    def test_training_is_the_engine_the_study_uses(self):
        banks = [table(0), table(1, 200)]
        for mode in ('private', 'clip', 'plain'):
            for bins in (None, 32):
                W, first, up, sigma = ab.train(banks, bins, mode, 0.003, 100, seed=4, fixed_seed=9)
                W2, info = fl.federate(banks, bins=bins, lr=0.003, rounds=ab.ROUNDS, seed=4, eps=ab.EPS, delta=ab.DELTA, batch=100, mode=mode, noise_seed=9)
                torch.testing.assert_close(W, W2, atol=0, rtol=0)
                self.assertEqual(sigma, info['sigma'])
                torch.testing.assert_close(first, fl.init_weights(first.shape[1] - 1, 4), atol=0, rtol=0)

    def test_one_bank_uploads_add_up_to_the_change_of_the_model(self):
        W, first, up, _ = ab.train([table(0)], 32, 'private', 0.003, 100, seed=4)
        torch.testing.assert_close(up, W - first, atol=1e-5, rtol=1e-4)

    def test_own_bins_statistic(self):
        t = fl.Table(np.array([[0.0, 4.9]], np.float32), np.zeros((1, 1), np.float32), [1])
        D = torch.zeros(2, 2 * 32 + 1 + 1)
        D[1, 16], D[1, 32 + 31] = 2.0, 10.0
        z, own = ab.statistics(D, t, 32, np.array([[0.5, 1.0]]))
        self.assertAlmostEqual(float(z[0]), 12.0, places=5)
        self.assertAlmostEqual(float(own[0]), 11.0, places=5)
        self.assertTrue(np.isnan(ab.statistics(torch.zeros(2, 4), t, None, None)[1]).all())

    def test_attack_finds_a_planted_signal_and_nothing_in_noise(self):
        g = np.random.default_rng(0)
        inside = g.random((400, 20)) < 0.5
        noise = g.normal(size=inside.shape)
        s, i = ab.ratios(noise, inside)
        self.assertLess(abs(ab.auc(s, i) - 0.5), 0.03)
        s, i = ab.ratios(noise + 2 * inside, inside)                            # two standard deviations apart: AUC = Phi(2 / sqrt 2) = 0.921
        self.assertLess(abs(ab.auc(s, i) - 0.921), 0.02)
        s, i = ab.ratios(inside * 1.0, inside)                                  # no spread at all
        self.assertEqual(ab.auc(s, i), 1.0)

    def test_every_model_is_attacked_with_fits_from_other_models(self):
        g = np.random.default_rng(3)
        inside = g.random((80, 5)) < 0.5
        x = g.normal(size=inside.shape) + inside
        s, i = ab.ratios(x, inside, 8)
        self.assertEqual(s.shape, x.shape)
        x2 = x.copy()
        x2[0] += 100                                                            # model 0 is in fold 0: its own fold-mates' scores must not move
        s2 = ab.ratios(x2, inside, 8)[0]
        np.testing.assert_allclose(s[8:80:8], s2[8:80:8])
        self.assertFalse(np.allclose(s[1], s2[1]))
        order = np.r_[np.arange(80)[np.arange(80) % 8 != 3], np.arange(3, 80, 8)]
        np.testing.assert_allclose(s[3::8], ab._ratios(x[order], inside[order], 70))

    def test_rebuilding(self):
        prior = np.full((3, 32), 1 / 32)
        true = np.array([0, 15, 31])
        G = np.zeros((3, 32))
        G[np.arange(3), true] = 0.3
        np.testing.assert_array_equal(ab.likely_bins(G, 0.3, 0.0, prior, True), true)
        x = -5 + (true + 0.5) * 10 / 32
        np.testing.assert_array_equal(ab.likely_bins(0.3 * x, 0.3, 0.0, prior, None), true)
        prior[:, 7] = 0.5                                                       # with a lot of noise the best guess is the common bin
        np.testing.assert_array_equal(ab.likely_bins(G, 0.3, 50.0, prior, True), [7, 7, 7])

    def test_ceiling(self):
        from scipy.stats import norm
        self.assertAlmostEqual(ab.ceiling(1.0, 4.0, 16), norm.cdf(1 / math.sqrt(2)), delta=0.006)   # without sampling: mu = sqrt(steps) / sigma = 1
        self.assertGreater(ab.ceiling(0.25, 2.12, 80), ab.ceiling(0.25, 4.24, 80) + 0.05)

    def test_least_epsilon_is_a_lower_bound(self):
        g, e, over = np.random.default_rng(1), 1.0, 0
        for _ in range(200):                                                    # randomised response with epsilon 1 is the worst case of the theorem
            i = g.random(900) < 0.5
            say = np.where(g.random(900) < 1 / (1 + math.exp(-e)), i, ~i)
            over += ab.least_epsilon(np.where(say, 1.0, -1.0), i)[0] > e
        self.assertLessEqual(over / 200, 0.09)
        i = g.random(900) < 0.5
        p = 0.05 ** (1 / 90)                                                    # 90 guesses, all right
        self.assertAlmostEqual(ab.least_epsilon(np.where(i, 1.0, -1.0), i)[0], math.log(p / (1 - p)), places=4)
        self.assertEqual(ab.least_epsilon(g.normal(size=900), i)[0] > 0.6, False)


if __name__ == '__main__':
    unittest.main()
