"""Unit tests for the final-phase components (run: python -m unittest discover -s tests -v)."""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.federated.client import BankClient
from src.federated.common import EMATracker, privacy_ledger, merge_cfg, client_cfg
from src.federated.server import aggregate, compute_weights
from src.models.mlp import FraudMLP
from src.preprocessing.partition import FOLD_NAMES, dirichlet_partition
from src.training import state_to_numpy, BatchTensorDataset, identity_collate, train_epochs


def toy_partition(n=400, dim=6, fraud=0.1, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name in FOLD_NAMES:
        y = (rng.random(n) < fraud).astype(np.int64)
        X = (rng.normal(size=(n, dim)) + y[:, None]).astype(np.float32)
        out[name] = (X, y)
    return out


BASE = dict(private=True, sigma=None, target_epsilon=3.0, delta=1e-5, batch_size=64, local_epochs=1, lr=1e-3,
            n_rounds=3, eps_uncertainty=0.05, lambda_adapt=0.5, max_grad_norm=1.0)


class FlowerStatePersistence(unittest.TestCase):
    def test_dp_state_round_trip_matches_a_persistent_client(self):
        """Flower re-creates the client every round; exporting/importing the accountant must not change epsilon."""
        part = toy_partition()
        arrays = state_to_numpy(FraudMLP(6))
        persistent = BankClient(0, part, dict(BASE))
        state = None
        for rnd in (1, 2, 3):
            _, _, m_persistent = persistent.fit(arrays, rnd)
            fresh = BankClient(0, part, dict(BASE, sigma=state['sigma']) if state else dict(BASE))
            fresh.load_dp_state(state)
            _, _, m_fresh = fresh.fit(arrays, rnd)
            state = fresh.dp_state()
            self.assertAlmostEqual(m_persistent['epsilon'], m_fresh['epsilon'], places=10)
            self.assertEqual(m_persistent['steps'], m_fresh['steps'])
        self.assertLess(abs(m_fresh['epsilon'] - 3.0), 0.05)      # budget-first sigma spends the target

    def test_benign_statistic_uses_only_legitimate_validation_rows(self):
        part = toy_partition()
        arrays = state_to_numpy(FraudMLP(6))
        c = BankClient(0, part, dict(BASE, uncertainty_stat='benign'))
        _, _, m = c.fit(arrays, 1)
        self.assertEqual(c.last_diagnostics['uncertainty_rows'], int((part['validation'][1] == 0).sum()))
        c2 = BankClient(0, part, dict(BASE, uncertainty_stat='marginal'))
        _, _, m2 = c2.fit(arrays, 1)
        self.assertEqual(c2.last_diagnostics['uncertainty_rows'], len(part['validation'][1]))
        self.assertTrue(0.0 <= m['uncertainty'] <= 1.0)
        self.assertNotIn('uncertainty_rows', m)                  # class counts never leave the bank
        self.assertNotIn('train_loss', m)


class Training(unittest.TestCase):
    def test_batched_fetch_gives_identical_batches(self):
        X = torch.arange(200, dtype=torch.float32).reshape(100, 2); y = torch.arange(100) % 2
        g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
        a = list(torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, y), batch_size=16, shuffle=True, generator=g1))
        b = list(torch.utils.data.DataLoader(BatchTensorDataset(X, y), batch_size=16, shuffle=True, generator=g2,
                                             collate_fn=identity_collate))
        self.assertEqual(len(a), len(b))
        for (xa, ya), (xb, yb) in zip(a, b):
            self.assertTrue(torch.equal(xa, xb) and torch.equal(ya, yb))

    def test_noise_kinds_share_the_gaussian_standard_deviation(self):
        from src.dp.adaptive_optimizer import AdaptiveDPOptimizer
        for kind in ('gaussian', 'laplace', 'uniform'):
            lin = torch.nn.Linear(500, 400)
            opt = AdaptiveDPOptimizer(torch.optim.SGD(lin.parameters(), lr=0.1), noise_multiplier=1.5,
                                      max_grad_norm=2.0, expected_batch_size=1)
            opt.noise_kind = kind
            opt.generator = torch.Generator().manual_seed(1)
            for p in opt.params:
                p.summed_grad = torch.zeros_like(p)
            opt.add_noise()
            std = float(torch.cat([p.grad.flatten() for p in opt.params]).std())
            self.assertAlmostEqual(std, 3.0, delta=0.05, msg=kind)

    def test_adaptive_clipping_never_exceeds_the_uniform_bound(self):
        X = np.random.default_rng(0).normal(size=(256, 6)).astype(np.float32) * 5
        y = (np.arange(256) % 7 == 0).astype(np.int64)
        from opacus.accountants import RDPAccountant
        stats = train_epochs(FraudMLP(6), X, y, epochs=1, batch_size=64, lr=1e-3, sigma=1.0, accountant=RDPAccountant(),
                             lambda_adapt=0.5, noise_seed=0)
        self.assertLessEqual(stats['clip_frac_uniform'], stats['clip_frac'] + 1e-12)
        self.assertTrue(0.5 - 1e-9 <= stats['mean_scale_benign'] <= 1.0)


class ServerAndLedger(unittest.TestCase):
    def test_uncertainty_weights_shift_mass_to_confident_banks(self):
        w = compute_weights('uncertainty', [100, 100], [0.0, 0.5], u_floor=0.05)
        self.assertGreater(w[0], w[1]); self.assertAlmostEqual(float(np.sum(w)), 1.0)
        wc = compute_weights('uncertainty_clipped', [100, 100], [0.0, 0.5], u_floor=0.05, clip_lo=0.5, clip_hi=2.0)
        self.assertLessEqual(max(wc) / 0.5, 2.0 + 1e-9)
        arrays = [[np.ones(3, np.float32)], [np.zeros(3, np.float32)]]
        new, ws = aggregate('size', arrays, [3, 1])
        np.testing.assert_allclose(new[0], np.full(3, 0.75))

    def test_ledger_reports_each_role_separately(self):
        cfg = merge_cfg({'dp': {'delta': 1e-7}})
        # uncertainty release, no monitoring: validation rows get their own pure-DP guarantee
        led = privacy_ledger(cfg, [], [{'epsilon_max': 2.99, 'epsilon_uncertainty_total': 1.0}], federated_eval=False)
        self.assertNotIn('per_transaction_epsilon', led)          # no combined claim across adjacency relations
        self.assertEqual(led['training_transactions']['epsilon_max_over_banks'], 2.99)
        self.assertEqual(led['training_transactions']['delta'], 1e-7)
        self.assertEqual(led['validation_transactions']['epsilon_total'], 1.0)
        self.assertEqual(led['federated_monitoring'], 'disabled')
        # monitoring on: validation rows have no guarantee, whatever the uncertainty budget
        led = privacy_ledger(cfg, [], [{'epsilon_max': 2.99, 'epsilon_uncertainty_total': 1.0}], federated_eval=True)
        self.assertEqual(led['validation_transactions']['guarantee'], 'none')
        self.assertIn('federated monitoring scores', led['unaccounted'])
        # no release at all (arms A and B)
        led = privacy_ledger(cfg, [], [{'epsilon_max': 2.99, 'epsilon_uncertainty_total': 0.0}], federated_eval=False)
        self.assertEqual(led['validation_transactions']['guarantee'], 'not released')

    def test_ema_is_post_processing_of_the_released_models(self):
        e = EMATracker(betas=(0.5,))
        e.update([np.array([0.0])]); e.update([np.array([2.0])]); e.update([np.array([4.0])])
        self.assertAlmostEqual(float(e.arrays(0.5, [np.zeros(1, np.float32)])[0][0]), 2.5)

    def test_flower_config_record_round_trip(self):
        from src.federated.flower_engine import client_record, _settings
        cfg = merge_cfg({'name': 't', 'fl': {'weighting': 'uncertainty'},
                         'dp': {'uncertainty_stat': 'benign', 'lambda_adapt': 0.5},
                         'attack': {'malicious_clients': [1, 3], 'type': 'label_flip'}})
        rec = client_record(cfg, seed=4)
        self.assertFalse(any(v is None for v in rec.values()))
        ccfg, rt = _settings(dict(rec, **{'server-round': 7}))
        self.assertEqual(ccfg, dict(client_cfg(cfg), sigma=None))
        self.assertEqual(rt['malicious'], [1, 3]); self.assertEqual(rt['server_round'], 7); self.assertEqual(rt['seed'], 4)


class DataLayout(unittest.TestCase):
    def test_npy_layout_round_trip(self):
        from src.preprocessing.pipeline import save_npy_layout
        from src.utils import load_partitions, load_holdout, load_pool, load_bank
        rng = np.random.default_rng(0)
        X = rng.normal(size=(30_000, 4)).astype(np.float32); y = (rng.random(30_000) < 0.05).astype(np.int64)
        parts = dirichlet_partition(X, y, 5, alpha=0.5, verbose=False)
        with tempfile.TemporaryDirectory() as d:
            save_npy_layout(d, parts, X[:100], y[:100], {'n_fed': len(y), 'n_features': 4})
            back = load_partitions(d, mmap=False)
            for a, b in zip(parts, back):
                for f in FOLD_NAMES:
                    np.testing.assert_array_equal(a[f][0], b[f][0]); np.testing.assert_array_equal(a[f][1], b[f][1])
            del a, b
            Xp, yp = load_pool(d)
            np.testing.assert_array_equal(Xp, X); np.testing.assert_array_equal(yp, y)
            self.assertEqual(load_holdout(d)[0].shape, (100, 4))
            del back
            import gc; gc.collect()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
