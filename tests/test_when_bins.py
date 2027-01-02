# -*- coding: utf-8 -*-
"""Checks of experiments/when_bins.py that need no dataset."""
import os
import sys
import unittest
from unittest import mock

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), ROOT]
import fast_dp_logreg as fl                                                     # noqa: E402
import when_bins as wb                                                          # noqa: E402

FRAUDS, OTHERS = 6740, 668926                                                   # BAF Base, months 0 to 4


class TestWhenBins(unittest.TestCase):
    def test_average_precision_with_ties_and_weights(self):
        g = np.random.default_rng(0)
        y, z, w = (g.random(4000) < 0.05).astype(int), np.round(g.normal(size=4000), 1), g.poisson(1.0, 4000).astype(np.uint8)
        ap = wb.weighted_ap(y, z)
        assert abs(ap(np.ones(4000)) - average_precision_score(y, z)) < 1e-12
        assert abs(ap(w) - average_precision_score(y, z, sample_weight=w)) < 1e-12
        assert abs(ap(w * (y >= 0)) - ap(w.astype(float))) < 1e-12                  # small integer weights do not overflow

    def test_expected_average_precision(self):
        g = np.random.default_rng(1)
        s = g.normal(size=200000)
        p = wb.sigmoid(2 * s - 6)
        got = np.mean([average_precision_score(g.random(len(s)) < p, s) for _ in range(8)])
        assert abs(wb.expected_ap(s, p) - got) < 0.01

    def test_every_cell_fits_in_the_pool(self):
        for s, _ in wb.cells().values():
            if s['data'] == 'baf' and s['labels'] == 'real':
                assert s['banks'] * s['frauds'] <= FRAUDS and s['banks'] * (s['rows'] - s['frauds']) <= OTHERS

    def test_the_control_cells_change_one_thing(self):
        c = {k: v[0] for k, v in wb.cells().items()}
        steps = lambda s: fl.steps_per_epoch(s['rows'], s['batch'])
        sigma = lambda s: fl.sigma_for(s['eps'], 1e-7, s['rows'], s['batch'], wb.ROUNDS)
        assert steps(c['C1']) == steps(c['R3']) == steps(c['C2']) and sigma(c['C1']) == sigma(c['R3'])
        assert c['C1']['frauds'] == c['R3']['frauds']
        assert abs(c['C1']['frauds'] / c['C1']['rows'] - c['C2']['frauds'] / c['C2']['rows']) < 1e-4

    def test_equal_frequency_bins_hold_equal_shares_and_reach_the_model_unchanged(self):
        g = np.random.default_rng(2)
        X = np.clip(g.standard_t(3, (32000, 3)), -5, 5).astype(np.float32)
        X[:, 2] = np.where(g.random(32000) < 0.6, -1.0, X[:, 2])                     # a column with a spike, as in the real data
        t = fl.Table(X, np.zeros((32000, 0), np.float32), np.zeros(32000, int))
        banks, V, bins = wb.placed([t], t, wb.Q32)
        pos = banks[0].encode(bins).pos.numpy() - np.arange(3) * bins
        assert bins == 32 and pos.min() >= 0 and pos.max() <= 31
        share = np.bincount(pos[:, 0], minlength=32) / 32000
        assert share.min() > 0.025 and share.max() < 0.04
        for j in range(3):                                                          # bins keep the order of the values
            o = np.argsort(X[:, j], kind='stable')
            assert (np.diff(pos[o, j]) >= 0).all()
        assert len(np.unique(pos[X[:, 2] == -1.0, 2])) == 1
        assert np.array_equal(V.encode(bins).pos.numpy(), banks[0].encode(bins).pos.numpy())

    def test_flags_mark_the_most_common_value_and_add_no_bins(self):
        X = np.array([[0.5, 1.0], [0.5, 2.0], [0.1, 2.0], [0.5, 3.0]], np.float32)
        rest = np.ones((4, 1), np.float32)
        t = fl.Table(X, rest, np.zeros(4, int))
        other = fl.Table(np.array([[0.5, 9.0]], np.float32), rest[:1], np.zeros(1, int))
        banks, V, bins = wb.placed([t], other, wb.FLAG)
        assert bins is None and np.array_equal(banks[0].cont.numpy(), X)
        assert banks[0].rest.numpy().tolist() == [[1, 1, 0], [1, 1, 1], [1, 0, 1], [1, 1, 0]]
        assert V.rest.numpy().tolist() == [[1, 1, 0]]                           # the value comes from the training rows

    def test_runs_are_stored_under_what_they_are(self):
        jobs = wb.jobs()
        trained = [j for j in jobs if j[2] != 'ridge']
        assert len({wb.key(j) for j in trained}) == len(trained)
        shared = len(jobs) - len({wb.key(j) for j in jobs})
        assert shared == 2 * wb.SEEDS                                           # R1 and C1 have the same rows, so one fit without privacy serves both
        s = wb.cells()['R4'][0]
        assert wb.key((s, None, 'ridge', 0, 0)) == wb.key((dict(s, eps=8.0), None, 'ridge', 0, 0))   # no privacy settings in a run without privacy
        assert wb.key((s, None, 0.01, 0, 0)) != wb.key((dict(s, eps=8.0), None, 0.01, 0, 0))

    def test_the_rate_is_chosen_without_the_seed_it_is_scored_on(self):
        def load(s, e, lr, k, rep):                                                 # seed 0 is a lucky outlier at 0.1, the others prefer 0.01
            v = (0.9 if k == 0 else 0.1) if lr == 0.1 else 0.3 if lr == 0.01 else 0.2
            return {'ap_half': [v, v], 'boot_half': [[v] * wb.N_DRAWS] * 2}
        with mock.patch.object(wb, 'load', load):
            val, _, chosen = wb.tuned({}, None, wb.RATES, range(4))
        assert np.isclose(val[0], 0.3) and chosen[0.01] >= 2

    def test_main_reading(self):
        def cell(gain, half):
            d = np.linspace(-half, half, wb.N_DRAWS)
            return {'tuned': {'gain_interval': [gain - half, gain + half], 'log_ratio': gain, 'log_ratio_draws': (gain + d).tolist()}}
        say = lambda a, b: wb.reading({('R3', 'width-32'): a, ('R4', 'width-32'): b})['reading']
        assert say(cell(.3, .1), cell(-.3, .1)) == 'crossover'
        assert say(cell(.5, .1), cell(.1, .01)) == 'shrinks without crossover'
        assert say(cell(.3, .1), cell(.3, .1)) == 'no change shown'
        assert say(cell(.05, .1), cell(-.3, .1)).startswith('not reproduced')
        assert say(cell(.3, .1), dict(cell(-.3, .1), uninformative=True)).startswith('none')


if __name__ == '__main__':
    unittest.main()
