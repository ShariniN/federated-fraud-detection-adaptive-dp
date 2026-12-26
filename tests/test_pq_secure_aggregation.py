"""Hybrid post-quantum key agreement (X25519 + ML-KEM-768) for secure aggregation.

Primitives, then the real Flower handlers (client_query, client_train, FraudStrategy) on five synthetic
banks. No project data is used. Protocol: results/final/protocol_pq_secure_aggregation/PROTOCOL.md.

Run: python -m unittest tests.test_pq_secure_aggregation -v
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
from src.models.mlp import FraudMLP
from src.preprocessing.partition import dirichlet_partition
from src.preprocessing.pipeline import save_npy_layout
from src.training import state_to_numpy

DIM, K = 6, 5


def pair_secrets_by_hand(a, b):
    """Both banks' view of one hybrid pair secret, computed with the primitives directly."""
    xa, pa = sa.new_keypair()
    xb, pb = sa.new_keypair()
    dk_b, ek_b = sa.new_kem_keypair()
    ss, ct = sa.encapsulate(ek_b)
    sender = sa.hybrid_secret(ss, xa, pb, a, b, pa, pb, ek_b, ct)
    receiver = sa.hybrid_secret(sa.decapsulate(dk_b, ct), xb, pa, a, b, pa, pb, ek_b, ct)
    return sender, receiver, (xa, pa, xb, pb, dk_b, ek_b, ss, ct)


class HybridPrimitives(unittest.TestCase):
    def test_sizes_are_those_of_ml_kem_768(self):
        dk, ek = sa.new_kem_keypair()
        ss, ct = sa.encapsulate(ek)
        self.assertEqual((len(dk), len(ek), len(ct), len(ss)), (2400, 1184, 1088, 32))

    def test_both_banks_derive_the_same_secret(self):
        s, r, _ = pair_secrets_by_hand(1, 3)
        self.assertEqual(s, r)
        self.assertEqual(len(s), 32)
        self.assertEqual(sa.confirmation_tag(s, 1, 3), sa.confirmation_tag(r, 3, 1))

    def test_secret_depends_on_both_components(self):
        s, _, (xa, pa, xb, pb, dk_b, ek_b, ss, ct) = pair_secrets_by_hand(0, 2)
        other_kem = bytes(32)
        self.assertNotEqual(sa.hybrid_secret(other_kem, xa, pb, 0, 2, pa, pb, ek_b, ct), s)
        xc, pc = sa.new_keypair()
        self.assertNotEqual(sa.hybrid_secret(ss, xc, pb, 0, 2, pa, pb, ek_b, ct), s)
        self.assertNotEqual(sa.hybrid_secret(ss, xa, pb, 0, 3, pa, pb, ek_b, ct), s)      # pair ids are bound

    def test_hybrid_secret_differs_from_the_x25519_secret(self):
        s, _, (xa, pa, xb, pb, *_rest) = pair_secrets_by_hand(0, 1)
        self.assertNotEqual(s, sa.shared_secret(xa, pb))

    def test_corrupted_ciphertext_gives_a_different_secret_without_an_error(self):
        _, r, (xa, pa, xb, pb, dk_b, ek_b, ss, ct) = pair_secrets_by_hand(0, 1)
        bad = bytearray(ct)
        bad[10] ^= 1
        got = sa.hybrid_secret(sa.decapsulate(dk_b, bytes(bad)), xb, pa, 0, 1, pa, pb, ek_b, bytes(bad))
        self.assertNotEqual(got, r)                      # implicit rejection: this is why key confirmation exists

    def test_keys_are_fresh_each_time(self):
        """Nothing seeds the KEM: two key generations and two encapsulations differ."""
        (dk1, ek1), (dk2, ek2) = sa.new_kem_keypair(), sa.new_kem_keypair()
        self.assertNotEqual(ek1, ek2)
        self.assertNotEqual(sa.encapsulate(ek1)[1], sa.encapsulate(ek1)[1])

    def test_masks_from_hybrid_secrets_cancel(self):
        rng = np.random.default_rng(0)
        secrets = {}
        for i in range(K):
            for j in range(i + 1, K):
                s, r, _ = pair_secrets_by_hand(i, j)
                secrets[(i, j)] = secrets[(j, i)] = s
        vecs = [rng.uniform(-0.3, 0.3, 500) for _ in range(K)]
        nonce = os.urandom(32)
        uploads = [sa.mask_with_secrets(sa.encode(v)[0], i, {j: secrets[(i, j)] for j in range(K) if j != i}, nonce, 4)
                   for i, v in enumerate(vecs)]
        got = sa.decode_sum(sa.unmask_sum(uploads), K)
        self.assertLessEqual(float(np.abs(got - np.sum(vecs, axis=0)).max()), sa.error_bound(K) + 1e-12)

    def test_x25519_masking_is_unchanged_by_the_refactor(self):
        """mask() must give exactly the uploads of the pre-hybrid implementation for the same keys and codes."""
        import hashlib
        keys = {k: sa.new_keypair() for k in range(K)}
        pubs = {k: v[1] for k, v in keys.items()}
        codes = sa.encode(np.linspace(-0.2, 0.2, 300), rng=np.random.default_rng(1))[0]
        nonce = os.urandom(32)
        for me in range(K):
            ref = codes.astype(np.uint64)                # the 23 Dec loop, written out
            for other, pub in sorted(pubs.items()):
                if other == me:
                    continue
                s = sa.mask_stream(sa.round_key(sa.shared_secret(keys[me][0], pub), nonce, 3, me, other), len(ref))
                ref = ref + s if me < other else ref - s
            ref = (ref & sa.MOD_MASK).astype(np.uint32)
            self.assertEqual(hashlib.sha256(sa.mask(codes, me, pubs, keys[me][0], nonce, 3).tobytes()).hexdigest(),
                             hashlib.sha256(ref.tobytes()).hexdigest())


class _Reply:
    def __init__(self, msg):
        self.content, self.error = msg.content, None

    def has_error(self):
        return False

    def has_content(self):
        return True


class HybridThroughFlowerHandlers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='fyp_pqsa_')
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

    def cfg(self):
        return merge_cfg({'name': 'pqsa', 'data': {'processed_dir': self.tmp},
                          'fl': {'n_rounds': 2, 'batch_size': 256, 'weighting': 'size'},
                          'dp': {'delta': 1e-7, 'eps_uncertainty': 0.0}})

    def contexts(self):
        return [Context(run_id=1, node_id=100 + k, node_config={'partition-id': k, 'num-partitions': K},
                        state=RecordDict(), run_config={}) for k in range(K)]

    @staticmethod
    def query(ctx, config):
        msg = Message(content=RecordDict({'config': ConfigRecord(config)}), dst_node_id=1, message_type=MessageType.QUERY)
        return dict(fe.client_query(msg, ctx).content['config'])

    def setup(self, strategy, ctxs, tamper=None, audit_dir=None):
        pubs, ns, eks = {}, {}, {}
        for ctx in ctxs:
            c = self.query(ctx, {'action': 'secagg-setup', 'data_dir': self.tmp, 'kem': 'hybrid'})
            pid = int(c['partition-id'])
            pubs[pid], ns[pid], eks[pid] = c['public-key'], int(c['n-train']), c['kem-public']
            self.assertEqual((len(c['public-key']), len(c['kem-public'])), (32, 1184))
            self.assertFalse([k for k in c if 'private' in k])             # private keys never leave the bank

        def send(by_bank):
            out = {}
            for pid, cfg_ in by_bank.items():
                if tamper and cfg_['action'] == 'secagg-decap' and f'ct.{tamper[0]}' in cfg_ and pid == tamper[1]:
                    bad = bytearray(cfg_[f'ct.{tamper[0]}'])
                    bad[0] ^= 1
                    cfg_ = dict(cfg_, **{f'ct.{tamper[0]}': bytes(bad)})
                reply = self.query(ctxs[pid], cfg_)
                self.assertFalse([k for k in reply if k.startswith('pair') or 'private' in k])   # secrets stay put
                out[pid] = reply
            return out

        info = fe.hybrid_key_exchange(send, pubs, eks)
        strategy.enable_secure_aggregation(pubs, ns, audit_dir, kem='hybrid')
        return info, ns

    def train_round(self, strategy, ctxs, rnd, diag_dir):
        payload = dict(strategy.payload, **{'server-round': rnd, 'diag_dir': diag_dir or ''})
        arrays = state_to_numpy(FraudMLP(DIM))
        strategy.shapes = [a.shape for a in arrays]
        msg = Message(content=RecordDict({'arrays': ArrayRecord(arrays), 'config': ConfigRecord(payload)}),
                      dst_node_id=1, message_type=MessageType.TRAIN)
        return [fe.client_train(msg, ctx) for ctx in ctxs]

    def test_hybrid_round_recovers_the_average_from_masked_uploads(self):
        diag = os.path.join(self.tmp, 'diag_h')
        strategy = fe.FraudStrategy(self.cfg(), seed=0, federated_eval=False, diag_dir=diag)
        ctxs = self.contexts()
        info, ns = self.setup(strategy, ctxs, audit_dir=os.path.join(self.tmp, 'server_audit_h'))
        self.assertEqual(info['pairs_confirmed'], K * (K - 1) // 2)
        self.assertEqual(info['ciphertext_bytes'], 1088 * K * (K - 1) // 2)
        self.assertEqual(info['kem_public_key_bytes'], 1184 * K)
        for ctx in ctxs:                                                   # every bank holds a secret for every peer
            st = dict(ctx.state['secagg'])
            me = int(ctx.node_config['partition-id'])
            self.assertEqual(sorted(int(k[5:]) for k in st if k.startswith('pair.')), [j for j in range(K) if j != me])
        replies = self.train_round(strategy, ctxs, 1, diag)
        n_params = sum(a.size for a in state_to_numpy(FraudMLP(DIM)))
        for r in replies:
            up = r.content['arrays'].to_numpy_ndarrays()
            self.assertEqual((len(up), up[0].dtype, up[0].nbytes), (1, np.uint32, 4 * n_params))   # same as X25519 mode
        new, _ = strategy.aggregate_train(1, [_Reply(r) for r in replies])
        got, _ = sa.flatten(new.to_numpy_ndarrays())
        plain = [np.load(os.path.join(diag, 'secagg_audit', f'bank_{k}_r01.npy')) for k in range(K)]
        self.assertLessEqual(float(np.abs(got - np.sum(plain, axis=0)).max()), sa.error_bound(K) + 1e-6)
        self.assertEqual(strategy.round_train['secure_aggregation']['clipped_values'], 0)

    def test_a_corrupted_ciphertext_stops_key_setup(self):
        strategy = fe.FraudStrategy(self.cfg(), seed=0, federated_eval=False)
        with self.assertRaisesRegex(RuntimeError, 'key confirmation failed for banks 1 and 3'):
            self.setup(strategy, self.contexts(), tamper=(1, 3))

    def test_training_without_completed_hybrid_setup_is_refused(self):
        strategy = fe.FraudStrategy(self.cfg(), seed=0, federated_eval=False)
        ctxs = self.contexts()
        self.setup(strategy, ctxs)
        fresh = self.contexts()
        for ctx in fresh:                                                  # round 1 only: no pair secrets yet
            self.query(ctx, {'action': 'secagg-setup', 'data_dir': self.tmp, 'kem': 'hybrid'})
        with self.assertRaises(RuntimeError):
            self.train_round(strategy, fresh[:1], 1, None)

    def test_unknown_key_agreement_is_refused(self):
        strategy = fe.FraudStrategy(self.cfg(), seed=0, federated_eval=False)
        with self.assertRaises(ValueError):
            strategy.enable_secure_aggregation({k: b'\x00' * 32 for k in range(K)}, {k: 1 for k in range(K)}, kem='rsa')


if __name__ == '__main__':
    unittest.main()
