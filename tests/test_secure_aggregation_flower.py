"""Secure aggregation through the real Flower handlers: key setup, masked uploads, secure sum.

Five synthetic banks; each bank's client_query and client_train run with its own Context, and
FraudStrategy.aggregate_train combines the replies. No project data is used.

Run: python -m unittest tests.test_secure_aggregation_flower -v
"""
import gc
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MessageType, RecordDict

from src.federated import flower_engine as fe
from src.federated import secure_aggregation as sa
from src.federated.common import merge_cfg
from src.federated.server import aggregate
from src.models.mlp import FraudMLP
from src.preprocessing.partition import dirichlet_partition
from src.preprocessing.pipeline import save_npy_layout
from src.training import state_to_numpy

DIM = 6
K = 5


class _Reply:
    """What FedAvg hands to aggregate_train: messages with content and no error."""
    def __init__(self, msg):
        self.content, self.error = msg.content, None

    def has_error(self):
        return False

    def has_content(self):
        return True


class SecureAggregationFlower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='fyp_secagg_')
        rng = np.random.default_rng(0)
        y = (rng.random(20_000) < 0.05).astype(np.int64)
        X = (rng.normal(size=(20_000, DIM)) + y[:, None]).astype(np.float32)
        parts = dirichlet_partition(X, y, K, alpha=0.5, verbose=False)
        save_npy_layout(cls.tmp, parts, X[:200], y[:200], {'n_fed': len(y), 'n_features': DIM})

    @classmethod
    def tearDownClass(cls):
        fe._BANKS.clear()
        gc.collect()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cfg(self, weighting='size'):
        return merge_cfg({'name': 'secagg', 'data': {'processed_dir': self.tmp},
                          'fl': {'n_rounds': 2, 'batch_size': 256, 'weighting': weighting},
                          'dp': {'delta': 1e-7, 'eps_uncertainty': 0.05 if weighting != 'size' else 0.0}})

    def contexts(self):
        return [Context(run_id=1, node_id=100 + k, node_config={'partition-id': k, 'num-partitions': K},
                        state=RecordDict(), run_config={}) for k in range(K)]

    def setup_keys(self, strategy, ctxs, audit_dir=None):
        q = Message(content=RecordDict({'config': ConfigRecord({'action': 'secagg-setup', 'data_dir': self.tmp})}),
                    dst_node_id=1, message_type=MessageType.QUERY)
        pubs, ns = {}, {}
        for ctx in ctxs:
            c = dict(fe.client_query(q, ctx).content['config'])
            pubs[int(c['partition-id'])], ns[int(c['partition-id'])] = c['public-key'], int(c['n-train'])
            self.assertEqual(len(c['public-key']), 32)
            self.assertNotIn('private', c)                    # the private key never leaves the bank
        strategy.enable_secure_aggregation(pubs, ns, audit_dir)
        return ns

    def train_round(self, strategy, ctxs, rnd, diag_dir):
        payload = dict(strategy.payload, **{'server-round': rnd, 'diag_dir': diag_dir or ''})
        arrays = state_to_numpy(FraudMLP(DIM))
        strategy.shapes = [a.shape for a in arrays]
        msg = Message(content=RecordDict({'arrays': ArrayRecord(arrays), 'config': ConfigRecord(payload)}),
                      dst_node_id=1, message_type=MessageType.TRAIN)
        return [fe.client_train(msg, ctx) for ctx in ctxs]

    def test_server_sees_only_masks_and_recovers_the_average(self):
        cfg = self.cfg()
        diag = os.path.join(self.tmp, 'diag')
        strategy = fe.FraudStrategy(cfg, seed=0, federated_eval=False, diag_dir=diag)
        ctxs = self.contexts()
        ns = self.setup_keys(strategy, ctxs, audit_dir=os.path.join(self.tmp, 'server_audit'))
        replies = self.train_round(strategy, ctxs, 1, diag)
        for r in replies:
            up = r.content['arrays'].to_numpy_ndarrays()
            self.assertEqual(len(up), 1)                      # one masked vector, not the model's arrays
            self.assertEqual(up[0].dtype, np.uint32)
            u = up[0].astype(np.float64) / 2 ** 32
            self.assertAlmostEqual(u.mean(), 0.5, delta=0.05)
        new, _ = strategy.aggregate_train(1, [_Reply(r) for r in replies])
        got, _ = sa.flatten(new.to_numpy_ndarrays())
        plain = [np.load(os.path.join(diag, 'secagg_audit', f'bank_{k}_r01.npy')) for k in range(K)]
        server = np.load(os.path.join(self.tmp, 'server_audit', 'server_r01.npy'))
        self.assertLessEqual(float(np.abs(got - np.sum(plain, axis=0)).max()), sa.error_bound(K) + 1e-6)
        self.assertTrue(np.allclose(server, got, atol=1e-6))
        # the audit files equal what size-weighted FedAvg would have computed from the unmasked weights
        weights = [p / (ns[k] / sum(ns.values())) for k, p in enumerate(plain)]
        ref, _ = aggregate('size', [sa.unflatten(w, strategy.shapes) for w in weights], [ns[k] for k in range(K)])
        self.assertLessEqual(float(np.abs(sa.flatten(ref)[0] - got).max()), sa.error_bound(K) + 1e-5)
        sec = strategy.round_train['secure_aggregation']
        self.assertEqual(sec['clipped_values'], 0)
        self.assertEqual(strategy.round_train['weights'], [ns[k] / sum(ns.values()) for k in range(K)])

    def test_missing_bank_fails_loudly(self):
        cfg = self.cfg()
        strategy = fe.FraudStrategy(cfg, seed=0, federated_eval=False, diag_dir=None)
        ctxs = self.contexts()
        self.setup_keys(strategy, ctxs)
        replies = self.train_round(strategy, ctxs, 1, None)[:-1]
        with self.assertRaises(RuntimeError):
            strategy.aggregate_train(1, [_Reply(r) for r in replies])

    def test_only_size_weighting_is_allowed(self):
        strategy = fe.FraudStrategy(self.cfg('uncertainty'), seed=0, federated_eval=False)
        with self.assertRaises(ValueError):
            strategy.enable_secure_aggregation({k: b'\x00' * 32 for k in range(K)}, {k: 1 for k in range(K)})

    def test_training_before_key_setup_is_refused(self):
        cfg = self.cfg()
        strategy = fe.FraudStrategy(cfg, seed=0, federated_eval=False)
        ctxs = self.contexts()
        self.setup_keys(strategy, ctxs)
        fresh = self.contexts()                               # nodes without a private key
        with self.assertRaises(RuntimeError):
            self.train_round(strategy, fresh[:1], 1, None)


if __name__ == '__main__':
    unittest.main()
