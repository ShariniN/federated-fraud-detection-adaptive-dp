import unittest

import numpy as np
import torch

from src.conformal.calibration import conformal_quantile
from src.dp.accountant import noisy_mean_bounded
from src.federated.client import BankClient
from src.models.mlp import FraudMLP
from src.preprocessing.partition import FOLD_NAMES, dirichlet_partition, fold_roles
from src.training import state_to_numpy


class ResearchProtocolTests(unittest.TestCase):
    def test_bank_assignment_preserves_roles_across_heterogeneity(self):
        y = np.arange(40_000) % 20 == 0
        x = np.arange(len(y))
        roles = fold_roles(y)
        for alpha in (0.1, 0.5, 5.0):
            banks = dirichlet_partition(x, y, 5, alpha=alpha, verbose=False)
            for role, name in enumerate(FOLD_NAMES):
                rows = np.concatenate([bank[name][0] for bank in banks])
                np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(roles == role))
                self.assertTrue(all(len(bank[name][0]) for bank in banks))

    def test_small_fraud_calibration_fold(self):
        scores = np.arange(15) / 15
        self.assertTrue(np.isinf(conformal_quantile(scores, 0.05)))
        self.assertEqual(conformal_quantile(scores, 0.10), max(scores))

    def test_no_raw_release_when_budget_is_disabled(self):
        with self.assertRaises(ValueError):
            noisy_mean_bounded(np.array([0.1, 0.2]), 0.0, np.random.default_rng(1))

    def test_private_client_message_fields(self):
        rng = np.random.default_rng(11)
        partition = {name: (rng.normal(size=(32, 4)).astype('f'), np.arange(32) % 2)
                     for name in FOLD_NAMES}
        arrays = state_to_numpy(FraudMLP(4))
        for budget in (0.0, 0.05):
            cfg = dict(private=True, sigma=1.0, delta=1e-5, batch_size=8,
                       local_epochs=1, lr=0.001, eps_uncertainty=budget, lambda_adapt=0.5)
            client = BankClient(0, partition, cfg)
            _, _, metrics = client.fit(arrays, 1)
            keys = {'client', 'round', 'n_train', 'epsilon', 'sigma', 'steps', 'seconds'}
            if budget:
                keys.add('uncertainty')
            self.assertEqual(set(metrics), keys)
            self.assertEqual(client.privacy_row()['steps'], 4)
            self.assertGreater(metrics['epsilon'], 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
