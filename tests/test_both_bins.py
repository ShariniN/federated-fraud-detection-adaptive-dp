# -*- coding: utf-8 -*-
"""Checks of experiments/both_bins.py that need no dataset."""
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), ROOT]
import both_bins as bb                                                          # noqa: E402
import fast_dp_logreg as fl                                                     # noqa: E402
import when_bins as wb                                                          # noqa: E402


def comparison(lr, lo, gain=0.03, glo=0.01, ghi=0.1):
    return {'log_ratio': lr, 'log_ratio_interval': [lo, 1.0], 'gain': gain, 'gain_interval': [glo, ghi]}


class TestBothBins(unittest.TestCase):
    def test_the_model_sees_the_bins_the_other_inputs_and_the_plain_inputs(self):
        g = np.random.default_rng(0)
        t = fl.Table(g.normal(size=(50, 3)).astype(np.float32), g.random((50, 2)).astype(np.float32), g.integers(0, 2, 50))
        banks, V, bins = bb.place([t], t, bb.BOTH)
        enc = banks[0].encode(bins)
        self.assertEqual((bins, enc.dim), (32, 3 * 32 + 2 + 3))
        W = torch.randn(2, enc.dim + 1, generator=torch.Generator().manual_seed(1))
        H = np.zeros((50, 96), np.float32)
        idx = np.clip(((t.cont.numpy() + 5) / 10 * 32).astype(int), 0, 31)
        H[np.arange(50)[:, None], idx + np.arange(3) * 32] = 1
        X = torch.tensor(np.hstack([H, t.rest.numpy(), t.cont.numpy(), np.ones((50, 1), np.float32)]))
        torch.testing.assert_close(enc.logits(W), X @ W.T, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(enc.sq + 1, (X * X).sum(1), atol=1e-4, rtol=1e-5)   # the clipping norm covers the whole row

    def test_every_gradient_stays_within_the_clipping_bound(self):
        g = np.random.default_rng(1)
        t = fl.Table(5 * g.normal(size=(1, 4)).astype(np.float32), g.random((1, 2)).astype(np.float32), [1])
        enc = bb.place([t], t, bb.BOTH)[0][0].encode(32)
        b = enc.batch(torch.tensor([0]))
        R = torch.tensor([[0.9, -0.9]])
        norm = R.norm(dim=1) * torch.sqrt(b.sq + 1.0)
        G = b.grad(R * (1.0 / (norm + 1e-6)).clamp(max=1.0)[:, None])
        self.assertLessEqual(float(G.norm()), 1.0 + 1e-5)

    def test_other_models_are_exactly_those_of_stage_one(self):
        for n in bb.CELLS:
            s, encs = wb.cells()[n]
            self.assertTrue(set(bb.models(n)) - {None, bb.BOTH} <= set(encs))
        keys = {wb.key(j) for j in bb.jobs()} & {wb.key(j) for j in wb.jobs()}
        self.assertEqual({wb.key(j) for j in bb.jobs() if j[1] != bb.BOTH}, keys)   # nothing is repeated under another name

    def test_readings(self):
        loses, wins = comparison(-1, -2, -.3, -.4, -.2), comparison(.3, .2, .04, .02)

        def read(limit, both, bins=wins, flags=comparison(.1, .05), straight=loses, frozen=None, informative=True):
            def cells(x):
                d = {(n, 'both', 'none'): x for n in bb.LIMIT}
                d.update({(n, 'bins', 'none'): straight for n in bb.STRAIGHT})
                return d
            C = cells(limit)
            C.update({('R3', 'both', 'none'): both, ('R3', 'bins', 'none'): bins, ('R3', 'both', 'flags'): flags})
            r = bb.read(C, cells(frozen or limit), {n: informative for n in bb.CELLS})
            return r['limits the loss'], r['keeps the gain'], r['candidate']
        ok, bad, thin = comparison(-.02, -.08), comparison(-.2, -.3), comparison(-.02, -.2)
        keeps, half = comparison(.2, .1, .03, .01), comparison(.1, .01, .01, .005)
        self.assertEqual(read(ok, keeps), (True, True, True))
        self.assertEqual(read(ok, half), (True, False, False))
        self.assertEqual(read(bad, keeps), (False, True, False))
        self.assertEqual(read(thin, keeps), (False, True, False))
        self.assertEqual(read(ok, keeps, bins=comparison(0, -.1, 0, -.01)), (True, None, False))
        self.assertEqual(read(ok, keeps, flags=comparison(0, -.1, 0, -.01)), (True, True, False))      # a tie with flags is not enough
        self.assertEqual(read(ok, keeps, frozen=bad), (True, True, False))
        self.assertEqual(read(ok, keeps, straight=comparison(0, -.1, 0, -.01, .01)), (None, True, False))   # no loss there to limit
        self.assertEqual(read(ok, keeps, informative=False), (None, True, False))


if __name__ == '__main__':
    unittest.main()
