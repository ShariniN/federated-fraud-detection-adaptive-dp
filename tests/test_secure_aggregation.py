"""Unit tests for src/federated/secure_aggregation.py (synthetic arrays only)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.federated import secure_aggregation as sa   # noqa: E402

SHAPES = [(32, 480), (32,), (16, 32), (16,), (2, 16), (2,)]


def banks(k=5, seed=0):
    rng = np.random.default_rng(seed)
    models = [[rng.normal(0, 0.3, s).astype(np.float32) for s in SHAPES] for _ in range(k)]
    n = rng.integers(10_000, 300_000, k)
    keys = [sa.new_keypair() for _ in range(k)]
    return models, n, keys


def uploads(models, n, keys, nonce, rnd, drop=None):
    pub = {i: keys[i][1] for i in range(len(models))}
    out, plain = [], []
    for i, m in enumerate(models):
        vec, _ = sa.flatten(m)
        scaled = vec * (n[i] / n.sum())
        plain.append(scaled)
        codes, clipped = sa.encode(scaled, rng=np.random.default_rng(100 + i))
        assert clipped == 0
        if i != drop:
            out.append(sa.mask(codes, i, pub, keys[i][0], nonce, rnd))
    return out, plain


class SecureAggregation(unittest.TestCase):
    def test_pairwise_secrets_agree(self):
        a, b = sa.new_keypair(), sa.new_keypair()
        self.assertEqual(sa.shared_secret(a[0], b[1]), sa.shared_secret(b[0], a[1]))

    def test_secure_sum_equals_weighted_average_within_bound(self):
        models, n, keys = banks()
        masked, plain = uploads(models, n, keys, b'\x01' * 32, 3)
        got, _ = sa.flatten(sa.secure_weighted_average(masked, SHAPES))
        want = np.sum(plain, axis=0)
        self.assertLessEqual(float(np.abs(got - want).max()), sa.error_bound(5) + 1e-6)

    def test_one_masked_upload_looks_uniform_and_hides_the_update(self):
        models, n, keys = banks()
        masked, plain = uploads(models, n, keys, b'\x02' * 32, 1)
        u = masked[0].astype(np.float64) / 2 ** 32
        self.assertAlmostEqual(u.mean(), 0.5, delta=0.01)
        self.assertAlmostEqual(u.std(), 12 ** -0.5, delta=0.01)
        codes, _ = sa.encode(plain[0], rng=np.random.default_rng(100))
        self.assertLess(abs(np.corrcoef(u, codes.astype(np.float64))[0, 1]), 0.05)

    def test_missing_bank_leaves_only_noise(self):
        models, n, keys = banks()
        masked, plain = uploads(models, n, keys, b'\x03' * 32, 2, drop=4)
        got, _ = sa.flatten(sa.unflatten(sa.decode_sum(sa.unmask_sum(masked), 4), SHAPES))
        self.assertGreater(float(np.abs(got - np.sum(plain[:4], axis=0)).mean()), 1.0)

    def test_masks_change_every_round_and_every_run(self):
        models, n, keys = banks()
        a, _ = uploads(models, n, keys, b'\x04' * 32, 1)
        b, _ = uploads(models, n, keys, b'\x04' * 32, 2)
        c, _ = uploads(models, n, keys, b'\x05' * 32, 1)
        self.assertGreater(np.mean(a[0] != b[0]), 0.99)
        self.assertGreater(np.mean(a[0] != c[0]), 0.99)

    def test_worst_case_range_does_not_overflow(self):
        k = 5
        codes = [np.full(1000, (1 << sa.LEVEL_BITS) - 1, dtype=np.uint64) for _ in range(k)]
        total = sa.unmask_sum(codes)
        self.assertTrue(np.all(total == k * ((1 << sa.LEVEL_BITS) - 1)))
        self.assertAlmostEqual(float(sa.decode_sum(total, k)[0]), k * sa.CLIP, places=4)

    def test_encoding_is_unbiased_and_counts_clipping(self):
        x = np.full(200_000, 0.123456789)
        codes, clipped = sa.encode(x, rng=np.random.default_rng(1))
        self.assertEqual(clipped, 0)
        self.assertAlmostEqual(float(sa.decode_sum(codes, 1).mean()), 0.123456789, places=6)
        _, clipped = sa.encode(np.array([0.0, sa.CLIP * 2, -sa.CLIP * 3]))
        self.assertEqual(clipped, 2)


if __name__ == '__main__':
    unittest.main()
