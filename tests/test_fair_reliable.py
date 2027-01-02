# -*- coding: utf-8 -*-
"""Checks of experiments/fair_reliable.py that need no dataset."""
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), ROOT]
import fair_reliable as fr                                                      # noqa: E402
from baf_prepare import CONTINUOUS                                              # noqa: E402


class TestFairReliable(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(0)
        self.n = 200000
        self.y, self.old, self.half = (g.random(self.n) < 0.05).astype(int), g.random(self.n) < 0.3, g.integers(0, 2, self.n)
        self.noise, self.bank = g.normal(size=self.n), g.integers(0, 5, self.n)

    def test_age_is_where_the_script_looks_for_it(self):
        self.assertEqual(CONTINUOUS[fr.AGE], 'customer_age')

    def test_threshold_flags_the_wanted_share(self):
        t = fr.threshold(self.noise, np.ones(self.n))
        self.assertAlmostEqual((self.noise > t).mean(), 0.05, delta=1e-4)
        w = (self.noise > 0).astype(float)                                      # only positive scores count: 5% of those
        t = fr.threshold(self.noise, w)
        self.assertAlmostEqual((self.noise[self.noise > 0] > t).mean(), 0.05, delta=1e-4)

    def test_no_gap_without_a_group_difference_and_the_right_one_with_it(self):
        z = self.noise + 2 * self.y
        m = dict(zip(fr.MEASURES, fr.fairness(z, self.y, self.old, self.half, np.ones(self.n))))
        self.assertLess(abs(m['gap']), 0.05)
        self.assertAlmostEqual(m['caught'], 0.639, delta=0.02)                  # P(N > 1.645 - 2)
        m = dict(zip(fr.MEASURES, fr.fairness(z + 0.5 * self.old, self.y, self.old, self.half, np.ones(self.n))))
        self.assertAlmostEqual(m['gap'], math.log(m['fpr over 50'] / m['fpr 50 or under']), delta=0.02)
        self.assertGreater(m['gap'], 0.7)
        self.assertAlmostEqual(0.3 * m['fpr over 50'] + 0.7 * m['fpr 50 or under'], 0.05, delta=0.003)
        self.assertAlmostEqual(m['caught, one limit per age group'], 0.639, delta=0.02)   # a limit per group undoes a shift of one group

    def test_coverage_of_the_conformal_sets(self):
        r = fr.reliability(self.noise + 2 * self.y - 3, self.y, self.old, self.bank, self.half)
        for k in ('frauds', 'honest', 'frauds over 50', 'frauds, bank 3'):
            self.assertAlmostEqual(r[f'coverage, {k}'], 0.9, delta=0.02)
        g = np.random.default_rng(1)
        z = g.normal(-3, 1, self.n)
        r = fr.reliability(z, (g.random(self.n) < 1 / (1 + np.exp(-z))).astype(int), self.old, self.bank, self.half)
        self.assertLess(r['calibration error'], 0.003)
        self.assertAlmostEqual(r['mean probability over fraud rate'], 1.0, delta=0.03)


if __name__ == '__main__':
    unittest.main()
