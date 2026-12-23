"""Tests of the actual Flower reply handlers (what a bank sends to the server).

Run: python -m unittest tests.test_flower_replies -v
"""
import gc
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MessageType, RecordDict

from src.federated import flower_engine as fe
from src.federated.common import merge_cfg
from src.models.mlp import FraudMLP
from src.preprocessing.partition import dirichlet_partition
from src.preprocessing.pipeline import save_npy_layout
from src.training import state_to_numpy

# Everything a training reply may contain: allow-listed bank metrics plus public metadata.
TRAIN_FIELDS = {'client', 'round', 'n_train', 'epsilon', 'sigma', 'steps', 'seconds',
                'num-examples', 'partition-id', 'q'}
EVAL_FIELDS = {'num-examples', 'partition-id', 'auc-pr', 'auc-roc'}
DIM = 6


class FlowerReplies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='fyp_flower_')
        rng = np.random.default_rng(0)
        y = (rng.random(30_000) < 0.05).astype(np.int64)
        X = (rng.normal(size=(30_000, DIM)) + y[:, None]).astype(np.float32)
        parts = dirichlet_partition(X, y, 5, alpha=0.5, verbose=False)
        save_npy_layout(cls.tmp, parts, X[:200], y[:200], {'n_fed': len(y), 'n_features': DIM})

    @classmethod
    def tearDownClass(cls):
        fe._BANKS.clear()
        gc.collect()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cfg(self, arm):
        weighting = 'uncertainty' if arm in ('C', 'D') else 'size'
        lam = 0.5 if arm in ('B', 'D') else 0.0
        return merge_cfg({'name': arm, 'data': {'processed_dir': self.tmp},
                          'fl': {'n_rounds': 2, 'batch_size': 256, 'weighting': weighting},
                          'dp': {'delta': 1e-7, 'lambda_adapt': lam, 'eps_uncertainty': 0.05}})

    def message(self, cfg, rnd, kind=MessageType.TRAIN):
        payload = dict(fe.client_record(cfg, seed=0), **{'server-round': rnd})
        arrays = ArrayRecord(state_to_numpy(FraudMLP(DIM)))
        return Message(content=RecordDict({'arrays': arrays, 'config': ConfigRecord(payload)}),
                       dst_node_id=1, message_type=kind)

    def context(self, pid=2):
        return Context(run_id=1, node_id=1, node_config={'partition-id': pid, 'num-partitions': 5},
                       state=RecordDict(), run_config={})

    def test_training_reply_fields_per_arm(self):
        for arm in ('A', 'B', 'C', 'D'):
            cfg = self.cfg(arm)
            ctx = self.context()
            reply = fe.client_train(self.message(cfg, 1), ctx)
            metrics = dict(reply.content['metrics'])
            expected = TRAIN_FIELDS | ({'uncertainty'} if arm in ('C', 'D') else set())
            self.assertEqual(set(metrics), expected, arm)
            # the weights are the only array payload, with the model's shapes
            got = reply.content['arrays'].to_numpy_ndarrays()
            self.assertEqual([a.shape for a in got], [a.shape for a in state_to_numpy(FraudMLP(DIM))])
            self.assertTrue(all(np.isfinite(a).all() for a in got))
            if arm in ('C', 'D'):
                self.assertTrue(0.0 <= metrics['uncertainty'] <= 1.0)

    def test_uncertainty_needs_uncertainty_weighting(self):
        # client_cfg zeroes the release budget for any other weighting, whatever the YAML says
        cfg = self.cfg('A')
        self.assertEqual(fe.client_record(cfg, 0)['cfg.eps_uncertainty'], 0.0)
        self.assertEqual(fe.client_record(self.cfg('D'), 0)['cfg.eps_uncertainty'], 0.05)

    def test_accountant_state_composes_over_rounds(self):
        cfg = self.cfg('D')
        ctx = self.context()
        m1 = dict(fe.client_train(self.message(cfg, 1), ctx).content['metrics'])
        self.assertIn('dp', ctx.state)
        m2 = dict(fe.client_train(self.message(cfg, 2), ctx).content['metrics'])
        self.assertEqual(m2['steps'], 2 * m1['steps'])
        self.assertGreater(m2['epsilon'], m1['epsilon'])
        self.assertLess(m2['epsilon'], 3.0 + 1e-6)          # budget-first sigma spends at most the target
        self.assertEqual(m1['sigma'], m2['sigma'])

    def test_evaluation_reply_fields(self):
        cfg = self.cfg('A')
        reply = fe.client_evaluate(self.message(cfg, 1, MessageType.EVALUATE), self.context())
        self.assertEqual(set(dict(reply.content['metrics'])), EVAL_FIELDS)
        self.assertNotIn('arrays', reply.content)

    def test_disabled_monitoring_sends_no_evaluate_messages(self):
        strategy = fe.FraudStrategy(self.cfg('D'), seed=0, federated_eval=False)
        self.assertEqual(strategy.fraction_evaluate, 0.0)
        self.assertEqual(list(strategy.configure_evaluate(1, ArrayRecord(state_to_numpy(FraudMLP(DIM))),
                                                          ConfigRecord(), grid=None)), [])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
