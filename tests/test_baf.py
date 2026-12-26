# -*- coding: utf-8 -*-
"""Bank Account Fraud study: fold construction and the pieces of the study script that need no training."""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
sys.path.insert(0, ROOT)
import baf_prepare as bp  # noqa: E402

OSES = ('linux', 'macintosh', 'other', 'windows', 'x11')


def toy_frame(n=800, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) * 10 + 20 for c in bp.CONTINUOUS})
    for c in bp.MISSING_MINUS_ONE:
        df[c] = np.where(rng.random(n) < 0.3, -1, np.abs(df[c]).round())
    df['intended_balcon_amount'] = np.where(rng.random(n) < 0.5, -rng.random(n), rng.random(n) * 50)
    for c in bp.BINARY:
        df[c] = rng.integers(0, 2, n)
    df['payment_type'] = rng.choice(['AA', 'AB', 'AC'], n)
    df['employment_status'] = rng.choice(['CA', 'CB'], n)
    df['housing_status'] = rng.choice(['BA', 'BB', 'BC'], n)
    df['source'] = rng.choice(['INTERNET', 'TELEAPP'], n)
    df['device_fraud_count'] = 0
    df[bp.KEY] = rng.choice(OSES, n)
    df['month'] = rng.integers(0, 8, n)
    df[bp.LABEL] = (rng.random(n) < 0.1).astype(int)
    return df


class PrepareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.df = toy_frame()
        cls.csv = os.path.join(cls.tmp.name, 'Base.csv')
        cls.df.to_csv(cls.csv, index=False)
        cls.out = os.path.join(cls.tmp.name, 'out')
        cls.meta = bp.prepare(cls.csv, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load(self, bank, name, out=None):
        d = os.path.join(out or self.out, 'fed', 'banks', f'bank_{bank}')
        return tuple(np.load(os.path.join(d, f'{name}_{k}.npy')) for k in ('X', 'y', 'idx'))

    def test_one_bank_per_key_value_in_alphabetical_order(self):
        self.assertEqual([b[bp.KEY] for b in self.meta['banks']], list(OSES))
        for k, value in enumerate(OSES):
            _, _, idx = self.load(k, 'train')
            self.assertTrue((self.df[bp.KEY].to_numpy()[idx] == value).all())

    def test_folds_follow_the_month_roles(self):
        month = self.df['month'].to_numpy()
        for k in range(5):
            self.assertTrue(np.isin(month[self.load(k, 'train')[2]], bp.TRAIN_MONTHS).all())
            self.assertTrue(np.isin(month[self.load(k, 'validation')[2]], bp.VAL_MONTHS).all())
            sealed = np.load(os.path.join(self.out, 'sealed', f'bank_{k}', 'eval_idx.npy'))
            self.assertTrue(np.isin(month[sealed], bp.SEALED_MONTHS).all())

    def test_every_row_is_used_exactly_once(self):
        seen = []
        for k in range(5):
            seen += [self.load(k, 'train')[2], self.load(k, 'validation')[2],
                     np.load(os.path.join(self.out, 'sealed', f'bank_{k}', 'eval_idx.npy'))]
        seen = np.concatenate(seen)
        self.assertEqual(len(seen), len(self.df))
        self.assertEqual(len(np.unique(seen)), len(self.df))

    def test_federation_folder_holds_no_test_or_calibration_rows(self):
        for k in range(5):
            for name in ('test', 'calibration'):
                X, y, idx = self.load(k, name)
                self.assertEqual((X.shape, len(y), len(idx)), ((0, self.meta['n_features']), 0, 0))

    def test_labels_match_the_file_and_sealed_labels_are_kept_apart(self):
        y_all = self.df[bp.LABEL].to_numpy()
        for k in range(5):
            _, y, idx = self.load(k, 'train')
            np.testing.assert_array_equal(y, y_all[idx])
            self.assertEqual(sorted(os.listdir(os.path.join(self.out, 'sealed', f'bank_{k}'))), ['eval_X.npy', 'eval_idx.npy'])
            sealed_idx = np.load(os.path.join(self.out, 'sealed', f'bank_{k}', 'eval_idx.npy'))
            np.testing.assert_array_equal(np.load(os.path.join(self.out, 'sealed', 'labels', f'bank_{k}_eval_y.npy')), y_all[sealed_idx])

    def test_meta_records_no_sealed_fraud_count(self):
        for b in self.meta['banks']:
            self.assertEqual(set(b['sealed']), {'rows'})

    def test_bank_identity_label_and_month_are_not_features(self):
        names = self.meta['feature_names']
        self.assertEqual(len(names), self.meta['n_features'])
        self.assertFalse([n for n in names if n.startswith((bp.KEY, bp.LABEL, 'month', 'device_fraud_count'))])

    def test_features_are_finite_and_clipped(self):
        for k in range(5):
            X = self.load(k, 'train')[0]
            self.assertTrue(np.isfinite(X).all())
            self.assertLessEqual(float(np.abs(X).max()), bp.CLIP + 1e-6)

    def test_preprocessing_is_fitted_on_training_months_only(self):
        """Changing feature values in validation and sealed months must not change any training row."""
        df = self.df.copy()
        later = ~df['month'].isin(bp.TRAIN_MONTHS)
        for c in ('velocity_24h', 'credit_risk_score', 'zip_count_4w'):
            df.loc[later, c] = df.loc[later, c] * 7 + 1000
        csv = os.path.join(self.tmp.name, 'Changed.csv')
        df.to_csv(csv, index=False)
        out = os.path.join(self.tmp.name, 'out_changed')
        bp.prepare(csv, out)
        for k in range(5):
            np.testing.assert_array_equal(self.load(k, 'train')[0], self.load(k, 'train', out)[0])
        self.assertFalse(np.array_equal(self.load(0, 'validation')[0], self.load(0, 'validation', out)[0]))

    def test_missing_values_get_an_indicator_and_the_training_median(self):
        names = self.meta['feature_names']
        col = 'bank_months_count'
        for k in range(5):
            X, _, idx = self.load(k, 'train')
            raw = self.df[col].to_numpy()[idx]
            np.testing.assert_array_equal(X[:, names.index(f'{col}__missing')], (raw == -1).astype(np.float32))
            filled = X[raw == -1, names.index(col)]
            if len(filled):
                self.assertEqual(len(np.unique(filled)), 1)


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import baf_study
        cls.bs = baf_study

    def test_tpr_at_five_percent_fpr(self):
        y = np.array([0] * 100 + [1] * 4)
        p = np.concatenate([np.arange(100) / 100.0, [0.99, 0.97, 0.5, 0.1]])
        self.assertAlmostEqual(self.bs.tpr_at_fpr(y, p), 0.5)

    def test_seed_ranges(self):
        self.assertEqual(self.bs.parse_seeds('3-12'), list(range(3, 13)))
        self.assertEqual(self.bs.parse_seeds('7'), [7])

    def test_federated_configuration_is_the_private_benchmark(self):
        c = self.bs.fed_cfg(self.bs.FED_GRID[0])
        self.assertEqual((c['dp']['target_epsilon'], c['dp']['delta'], c['dp']['max_grad_norm']), (3.0, 1e-7, 1.0))
        self.assertTrue(c['dp']['private'])
        self.assertEqual((c['dp']['lambda_adapt'], c['dp']['eps_uncertainty'], c['fl']['weighting']), (0.0, 0.0, 'size'))
        self.assertEqual((c['fl']['n_rounds'], c['fl']['n_clients'], c['fl']['local_epochs']), (self.bs.FED_GRID[0]['rounds'], 5, 1))
        self.assertFalse(self.bs.fed_cfg(self.bs.FED_GRID[0], private=False)['dp']['private'])
        self.assertEqual(len({self.bs.fed_name(c) for c in self.bs.FED_GRID}), len(self.bs.FED_GRID))
        self.assertEqual(os.path.normpath(c['data']['processed_dir']), os.path.normpath('data/baf/fed'))

    def test_confirmation_job_list(self):
        jobs = self.bs.confirm_jobs()
        self.assertEqual(len(jobs), 10 * (5 * 2 + 2 + 1 + 1))
        self.assertEqual(len(set(jobs)), len(jobs))
        self.assertEqual({s for _, _, s in jobs}, set(range(3, 13)))
        self.assertEqual({b for k, b, _ in jobs if k == 'dp'}, set(self.bs.SMALL))

    def test_dp_ebm_declares_every_column_continuous_with_public_bounds(self):
        """Left to itself the library bins 0/1 columns from the data without noise (audit, 26 Dec 2026)."""
        rng = np.random.default_rng(0)
        X = np.hstack([rng.normal(size=(400, len(bp.CONTINUOUS))).clip(-5, 5),
                       rng.integers(0, 2, (400, self.bs.DIM - len(bp.CONTINUOUS)))]).astype(np.float32)
        X[:, -1] = 0                                        # a 0/1 column with one value absent
        m = self.bs.train_dp_ebm(0, 0, X, (rng.random(400) < 0.3).astype(int))
        self.assertEqual(set(m.feature_types_in_), {'continuous'})
        self.assertEqual(len(self.bs.EBM_BOUNDS), self.bs.DIM)
        self.assertEqual(self.bs.EBM_BOUNDS[0], (-bp.CLIP, bp.CLIP))
        self.assertEqual(self.bs.EBM_BOUNDS[self.bs.DIM - 1], (0.0, 1.0))

    def test_selection_and_confirmation_seeds_do_not_overlap(self):
        self.assertFalse(set(self.bs.SEL_SEEDS) & set(self.bs.CONF_SEEDS))

    def test_sealed_labels_are_reachable_from_the_analysis_only(self):
        callers, holders = self.bs.sealed_label_access()
        self.assertEqual(callers, ['analyse'])
        self.assertEqual(holders, ['sealed_label_access', 'sealed_labels'])

    def test_training_folds_cannot_be_asked_for_sealed_rows(self):
        for name in ('test', 'calibration', 'eval', 'sealed'):
            with self.assertRaises(AssertionError):
                self.bs.fold(0, name)

    def test_script_names_no_ieee_cis_data_folder(self):
        src = open(self.bs.__file__, encoding='utf-8').read()
        self.assertNotIn(os.path.join('data', 'final').replace('\\', '/'), src.replace('\\', '/'))
        self.assertNotIn('load_holdout', src)


class BinnedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import baf_binned
        cls.bb = baf_binned

    def row(self, value):
        x = np.zeros((1, self.bb.bs.DIM), np.float32)
        x[0, :self.bb.N_CONT] = value
        return x

    def test_exactly_one_bin_per_continuous_column(self):
        rng = np.random.default_rng(0)
        X = np.hstack([rng.uniform(-5, 5, (300, self.bb.N_CONT)), rng.integers(0, 2, (300, self.bb.bs.DIM - self.bb.N_CONT))]).astype(np.float32)
        for k in self.bb.BINS:
            B = self.bb.binned(X, k)
            self.assertEqual(B.shape, (300, self.bb.dim(k)))
            onehot = B[:, :self.bb.N_CONT * k].reshape(300, self.bb.N_CONT, k)
            np.testing.assert_array_equal(onehot.sum(2), 1)
            np.testing.assert_array_equal(B[:, self.bb.N_CONT * k:], X[:, self.bb.N_CONT:])

    def test_bin_edges_are_fixed_and_cover_the_public_range(self):
        k = 32
        self.assertEqual(int(self.bb.binned(self.row(-5.0), k)[0, :k].argmax()), 0)
        self.assertEqual(int(self.bb.binned(self.row(5.0), k)[0, :k].argmax()), k - 1)
        self.assertEqual(int(self.bb.binned(self.row(0.0), k)[0, :k].argmax()), k // 2)
        self.assertEqual(int(self.bb.binned(self.row(-4.99), k)[0, :k].argmax()), 0)

    def test_a_rows_bins_do_not_depend_on_other_rows(self):
        rng = np.random.default_rng(1)
        X = rng.uniform(-5, 5, (50, self.bb.bs.DIM)).astype(np.float32)
        whole = self.bb.binned(X, 16)
        for i in (0, 17, 49):
            np.testing.assert_array_equal(whole[i], self.bb.binned(X[i:i + 1], 16)[0])

    def test_grid_is_logistic_regression_at_the_benchmark_privacy_budget(self):
        self.assertEqual(len(self.bb.GRID), 12)
        self.assertEqual(len({self.bb.name(c) for c in self.bb.GRID}), 12)
        c = self.bb.cfg(self.bb.GRID[0])
        self.assertEqual(c['model'], 'lr')
        self.assertEqual((c['dp']['target_epsilon'], c['dp']['delta'], c['dp']['max_grad_norm'], c['dp']['private']), (3.0, 1e-7, 1.0, True))
        self.assertEqual(c['fl']['weighting'], 'size')
        self.assertIn('fed_bin', c['data']['processed_dir'])

    def test_sealed_labels_are_reachable_from_the_analysis_only(self):
        self.assertEqual(self.bb.label_readers(), ['analyse'])

    def test_same_seeds_and_primary_bank_as_the_benchmark_study(self):
        self.assertEqual((self.bb.SEL_SEEDS, self.bb.CONF_SEEDS, self.bb.PRIMARY), (self.bb.bs.SEL_SEEDS, self.bb.bs.CONF_SEEDS, self.bb.bs.PRIMARY))


if __name__ == '__main__':
    unittest.main()
