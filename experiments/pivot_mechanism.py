"""Pivot evidence: per-sample gradient norm vs LAC score, and the simulated effect of C and lambda.

Run from the project root: python experiments/pivot_mechanism.py (reproduces the numbers in
results/final/protocol_pivot/PROTOCOL.md; the first sampling block only advances the RNG).
"""
import os, sys, numpy as np, torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from src.utils import load_partitions
from src.federated.simulation import load_global_model
from torch.func import functional_call, vmap, grad
parts = load_partitions('data/final/full', mmap=True)
rng = np.random.default_rng(0)
X = np.concatenate([np.asarray(p['train'][0][rng.choice(len(p['train'][1]), 3000, replace=False)]) for p in parts])
y = np.concatenate([np.asarray(p['train'][1])[rng.choice(len(p['train'][1]), 3000, replace=False)] for p in parts])
# resample y aligned with X: redo with same indices
Xs, ys = [], []
for p in parts:
    idx = rng.choice(len(p['train'][1]), 4000, replace=False)
    Xs.append(np.asarray(p['train'][0][idx])); ys.append(np.asarray(p['train'][1])[idx])
X, y = np.concatenate(Xs), np.concatenate(ys)
for rd in ['results/final/protocol_delta1e-7/federated/baseline_dp_fedavg/seed_0']:
    m = load_global_model(rd, 480).eval()
    params = {k: v.detach() for k, v in m.named_parameters()}
    def loss_fn(p, x, t):
        out = functional_call(m, p, (x.unsqueeze(0),))
        return torch.nn.functional.cross_entropy(out, t.unsqueeze(0))
    g = vmap(grad(loss_fn), in_dims=(None, 0, 0))(params, torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    norms = torch.sqrt(sum((v.flatten(1) ** 2).sum(1) for v in g.values())).numpy()
    with torch.no_grad():
        pr = torch.softmax(m(torch.tensor(X, dtype=torch.float32)), 1).numpy()
    u = 1 - pr[np.arange(len(y)), y]
    print('corr(log norm, log u):', np.corrcoef(np.log(norms + 1e-12), np.log(u + 1e-12))[0, 1].round(3))
    print('median norm fraud %.3f benign %.4f | fraud share rows %.3f' % (np.median(norms[y == 1]), np.median(norms[y == 0]), y.mean()))
    for C in (1.0, 0.3, 0.1):
        for lam in (0.0, 0.5, 1.0):
            scale = np.clip((1 - lam) + lam * u, 0.1, 1.0)
            bound = C * scale
            clipped = np.minimum(norms, bound)
            share = clipped[y == 1].sum() / clipped.sum()
            print(f'C={C} lam={lam}: rows clipped {np.mean(norms > bound):.3f}, fraud share of clipped signal {share:.3f}, mean signal per row {clipped.mean():.4f}')
