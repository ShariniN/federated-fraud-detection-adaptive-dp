"""End-to-end smoke test of experiments/federation_benefit.py on synthetic banks (no project data)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))


class FederationBenefitPipeline(unittest.TestCase):
    def test_statistics_helpers(self):
        import federation_benefit as fb
        self.assertAlmostEqual(fb.sign_flip_p([1, 1, 1]), 0.25)
        self.assertAlmostEqual(fb.sign_flip_p([0.0, 0.0]), 1.0)
        self.assertEqual(fb.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertAlmostEqual(fb.weighted_gain({0: 0.5, 1: 0.5}, {0: 0.4, 1: 0.1}, {0: 1, 1: 3}), 0.325)
        self.assertEqual(fb.top_frauds(np.array([1, 0, 1, 0] * 25), np.linspace(1, 0, 100)), 1)

    def test_script_names_no_frozen_file(self):
        src = open(os.path.join(ROOT, 'experiments', 'federation_benefit.py'), encoding='utf-8').read()
        self.assertNotIn('load_' + 'holdout', src)
        self.assertNotIn('hold' + 'out_', src)

    def test_pipeline_on_synthetic_banks(self):
        import federation_benefit as fb
        from _common import folds_fingerprint
        from src.federated.common import arrays_sha256
        from src.models import get_model
        from src.training import state_to_numpy
        from src.utils import set_seed
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            data, out = os.path.join(tmp, 'data'), os.path.join(tmp, 'out')
            w = rng.normal(size=fb.DIM) / 8
            for b in fb.BANKS:
                d = os.path.join(data, 'banks', f'bank_{b}')
                os.makedirs(d)
                for f, n in (('train', 500 if b != fb.BIG else 900), ('validation', 150), ('test', 200), ('calibration', 120)):
                    X = rng.normal(size=(n, fb.DIM)).astype(np.float32)
                    y = ((X @ w + rng.normal(size=n)) > 1.2).astype(np.int64)
                    y[:6] = 1
                    np.save(os.path.join(d, f'{f}_X.npy'), X)
                    np.save(os.path.join(d, f'{f}_y.npy'), y)
                    np.save(os.path.join(d, f'{f}_idx.npy'), np.arange(n))
            feds = {}
            for s in (0, 3, 4, 5):
                rd = os.path.join(tmp, 'fed', f'seed_{s}')
                os.makedirs(rd)
                set_seed(s)
                arrays = state_to_numpy(get_model('fraud_mlp', fb.DIM))
                np.savez(os.path.join(rd, 'global_model.npz'), *arrays)
                json.dump({'history': [{'initial_sha256': arrays_sha256(arrays)}]}, open(os.path.join(rd, 'history.json'), 'w'))
                feds[s] = rd
            old = {k: getattr(fb, k) for k in ('DATA', 'OUT', 'SEL_SEEDS', 'CONF_SEEDS', 'SWEEP_SIZES', 'NP_MLP_GRID', 'NP_TREE_GRID',
                                               'DP_GRID', 'FOLD_HASH', 'N_BOOT', 'fed_dir', 'customer_free_mask')}
            try:
                fb.DATA, fb.OUT = data, out
                fb.SEL_SEEDS, fb.CONF_SEEDS, fb.SWEEP_SIZES, fb.N_BOOT = (0,), (3, 4, 5), (300,), 20
                fb.NP_MLP_GRID = []          # the local arm is the tree model, as selected in the real run
                fb.NP_TREE_GRID = [dict(kind='np_tree', lr=0.1, leaves=31)]
                fb.DP_GRID = [fb.DP_SAME, dict(kind='dp', model='lr', batch=256, epochs=5, lr=3e-3)]
                fb.FOLD_HASH = folds_fingerprint(data)
                fb.fed_dir = lambda s: feds[s]
                for s in (3, 4, 5):                       # stored per-bank test AP of the "federated" model
                    m = fb.load_global_model(feds[s], fb.DIM)
                    rows = []
                    for b in fb.BANKS:
                        X, y, n_test = fb.eval_rows(b)
                        rows.append({'client': b, 'auc_pr': float(average_precision_score(y[:n_test], fb.proba(m, X)[:n_test]))})
                    json.dump(rows, open(os.path.join(feds[s], 'local_eval.json'), 'w'))

                class A:
                    shard = None
                fb.select(A)
                fb.choose(A)
                fb.confirm(A)
                with self.assertRaises(SystemExit) as cm:
                    fb.verify(A)
                self.assertEqual(cm.exception.code, 0, json.load(open(os.path.join(out, 'VERIFICATION.json')))['failed'])
                fb.analyse(A)
                R = json.load(open(os.path.join(out, 'results.json')))
                self.assertIn(R['headline'], ('positive', 'null for the headline (H1 only)', 'not supported'))
                self.assertEqual(len(R['H2_fed_vs_local_np']['per_seed']), 3)
                self.assertIn('customer_key_subset', R['secondary'])
                self.assertTrue(os.path.exists(os.path.join(out, 'RESULTS.md')))
                # the personalisation protocol runs on top of the same stored scores
                import personalisation as pz
                keep = {k: getattr(pz, k) for k in ('OUT', 'PREV', 'SEEDS', 'TREE', 'N_BOOT')}
                try:
                    pz.OUT, pz.PREV = os.path.join(tmp, 'out2'), os.path.join(out, 'confirmation')
                    pz.SEEDS, pz.TREE, pz.N_BOOT = (3, 4, 5), fb.NP_TREE_GRID[0], 10
                    pz.fit(A)
                    with self.assertRaises(SystemExit) as cm:
                        pz.verify(A)
                    self.assertEqual(cm.exception.code, 0, json.load(open(os.path.join(pz.OUT, 'VERIFICATION.json')))['failed'])
                    pz.analyse(A)
                    R2 = json.load(open(os.path.join(pz.OUT, 'results.json')))
                    prim = R2['primary_personalised_vs_better_of_two_banks_0_2']
                    self.assertEqual(len(prim['per_seed']), 3)
                    self.assertLessEqual(prim['bootstrap_ci95'][0], prim['bootstrap_ci95'][1])
                    self.assertEqual(sum(R2['chosen_counts']['0'].values()), 3)
                    self.assertIn('finetune', R2['descriptive']['mean_ap'])
                    self.assertLessEqual(R2['descriptive']['share_more_than_0.01_below_local'], 1.0)
                finally:
                    for k, v in keep.items():
                        setattr(pz, k, v)
            finally:
                for k, v in old.items():
                    setattr(fb, k, v)


if __name__ == '__main__':
    unittest.main()
