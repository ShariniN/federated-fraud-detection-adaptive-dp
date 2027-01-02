# -*- coding: utf-8 -*-
"""Checks of experiments/all_angles.py that need no dataset."""
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), ROOT]
import all_angles as aa                                                         # noqa: E402
import baf_prepare as bp                                                        # noqa: E402
import both_bins as bb                                                          # noqa: E402
import fast_dp_logreg as fl                                                     # noqa: E402
import when_bins as wb                                                          # noqa: E402


def some(n=40, seed=0):
    g = np.random.default_rng(seed)
    return fl.Table(2 * g.normal(size=(n, 3)).astype(np.float32), g.integers(0, 2, (n, 2)).astype(np.float32), g.integers(0, 2, n))


class TestAllAngles(unittest.TestCase):
    def test_class_weights_multiply_each_gradient_before_clipping(self):
        t, weights, clip = some(), (0.5, 50.0), 1.0
        for bins in (None, 32):
            enc = aa.Weighted(t, weights).encode(bins)
            W = torch.randn(2, enc.dim + 1, generator=torch.Generator().manual_seed(1)) / 5
            i = torch.arange(t.n)
            b = enc.batch(i)
            R = torch.softmax(b.logits(W), 1)
            R[i, t.y] -= 1.0
            norm = R.norm(dim=1) * torch.sqrt(b.sq + 1.0)
            got = b.grad(R * (clip / (norm + 1e-6)).clamp(max=1.0)[:, None])
            want, plain = torch.zeros_like(W), t.encode(bins)
            for k in range(t.n):                                                # one row at a time, by autograd
                w = W.clone().requires_grad_()
                loss = weights[int(t.y[k])] * torch.nn.functional.cross_entropy(plain.batch(i[k:k + 1]).logits(w), t.y[k:k + 1])
                one = torch.autograd.grad(loss, w)[0]
                want += one * min(1.0, clip / (float(one.norm()) + 1e-6))
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)

    def test_weights_of_one_change_nothing(self):
        t = some(200)
        kw = dict(bins=32, lr=0.01, rounds=2, seed=0, batch=50, noise_seed=3)
        torch.testing.assert_close(fl.federate([aa.Weighted(t, (1.0, 1.0))], **kw)[0], fl.federate([t], **kw)[0], atol=1e-6, rtol=1e-6)

    def test_plain_values_take_the_narrow_scale_and_bins_do_not_move(self):
        t = some()
        none, _, _ = aa.place([t], t, None, 0.2)
        torch.testing.assert_close(none[0].cont, t.cont * 0.2)
        bins, _, n = aa.place([t], t, wb.W32, 0.2)
        self.assertTrue(torch.equal(bins[0].encode(n).pos, t.encode(32).pos))
        both, _, n = aa.place([t], t, bb.BOTH, 0.2)
        self.assertTrue(torch.equal(both[0].encode(n).pos, t.encode(32).pos))
        torch.testing.assert_close(both[0].rest[:, 2:], t.cont * 0.2)

    def test_published_ranges_use_no_fitted_number(self):
        import pandas as pd
        self.assertEqual(set(aa.RANGES), set(bp.CONTINUOUS))
        self.assertTrue(all(aa.RANGES[c][0] >= 0 for c in aa.COUNTS))
        rows = [{c: aa.RANGES[c][k] for c in bp.CONTINUOUS} for k in (0, 1)] + [{c: -1 for c in bp.CONTINUOUS}]
        df = pd.DataFrame(rows).astype(float)
        for log in (False, True):
            X = aa.published(df, log)
            np.testing.assert_allclose(X[0], -5, atol=1e-9)
            np.testing.assert_allclose(X[1], 5, atol=1e-9)
            missing = [j for j, c in enumerate(bp.CONTINUOUS) if c in bp.MISSING_MINUS_ONE + bp.MISSING_NEGATIVE]
            np.testing.assert_allclose(X[2, missing], -5, atol=1e-9)
            np.testing.assert_allclose(aa.published(df.iloc[:1], log), X[:1])   # the other rows make no difference

    def test_readings(self):
        c = lambda gain, lo, hi: {'gain': gain, 'gain_interval': [lo, hi]}
        self.assertEqual([aa.reading(c(*v)) for v in ((0.03, 0.01, 0.05), (0.015, 0.01, 0.02), (0.03, -0.01, 0.05), (-0.03, -0.05, -0.01))],
                         ['holds', 'smaller', 'no clear gain', 'bins lose'])

    def test_every_change_differs_from_the_present_choice_in_one_thing(self):
        for name, (s, encs) in aa.changes().items():
            moved = [k for k in s if s[k] != aa.NOW[k]]
            self.assertLessEqual(len(moved), 2 if name.startswith('time') else 1, name)
            self.assertEqual(moved == [], name == 'as it is now' or name.startswith('bins'), name)


if __name__ == '__main__':
    unittest.main()
