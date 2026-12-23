"""Pivot evidence: aggregation weights under the marginal and benign-row uncertainty statistics,
recomputed from the final-comparison checkpoints.

Run from the project root: python experiments/pivot_benign_weights.py
"""
import os, sys, json, numpy as np, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from src.utils import load_partitions
from src.federated.simulation import load_global_model
from src.conformal.scores import predict_proba, lac_scores
parts = load_partitions('data/final/full', mmap=True)
P = 'results/final/protocol_delta1e-7/federated'
n = np.array([len(p['train'][1]) for p in parts], float)
print('size weights', (n / n.sum()).round(3))
for arm in ['baseline_dp_fedavg', 'component2_only']:
    for s in [0, 1, 2]:
        m = load_global_model(f'{P}/{arm}/seed_{s}', 480)
        um, ub = [], []
        for p in parts:
            X, y = p['validation']
            sc = lac_scores(predict_proba(m, np.asarray(X)), y)
            um.append(sc.mean()); ub.append(sc[y == 0].mean())
        um, ub = np.array(um), np.array(ub)
        wm = n / (um + 0.05); wm /= wm.sum()
        wb = n / (ub + 0.05); wb /= wb.sum()
        print(arm, s, 'u_marg', um.round(4), 'w_marg', wm.round(3), '| u_benign', ub.round(4), 'w_benign', wb.round(3))
