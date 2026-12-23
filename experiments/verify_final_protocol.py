# -*- coding: utf-8 -*-
"""Verify the final four-arm comparison against results/final/protocol_delta1e-7/PROTOCOL.md.

    python experiments/verify_final_protocol.py engine-check
    python experiments/verify_final_protocol.py runs

Read-only apart from writing engine_check/ENGINE_CHECK.json or VERIFICATION.json in the protocol folder.
Exits non-zero if any criterion fails.
"""
import json
import math
import os
import sys

import numpy as np

from _common import ROOT, code_fingerprint, folds_fingerprint
from opacus.accountants import RDPAccountant

PROTO = os.path.join('results', 'final', 'protocol_delta1e-7')
ARMS = ('baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system')
UNCERTAINTY_ARMS = ('component2_only', 'full_system')
ALLOWED = {'client', 'round', 'n_train', 'epsilon', 'sigma', 'steps', 'seconds', 'partition_id', 'q', 'uncertainty'}
SHAPES = [(32, 480), (32,), (16, 32), (16,), (2, 16), (2,)]


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


class Checks:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, detail=''):
        self.rows.append({'check': name, 'ok': bool(ok), 'detail': str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))
        return bool(ok)

    @property
    def failed(self):
        return [r for r in self.rows if not r['ok']]


def recompute(c, delta):
    a = RDPAccountant()
    a.history = [(c['sigma'], c['q'], c['steps'])]
    return float(a.get_epsilon(delta))


def ledger_rows(rd):
    return {c['client']: c for c in load(os.path.join(rd, 'privacy.json'))['per_client']}


def engine_check():
    P = load(os.path.join(PROTO, 'protocol.json'))
    base = os.path.join(PROTO, 'engine_check')
    fl, ip = (os.path.join(base, n, 'seed_0') for n in ('check_flower_full_system', 'check_inprocess_full_system'))
    chk = Checks()
    a, b = ledger_rows(fl), ledger_rows(ip)
    for k in range(5):
        same = all(a[k][f] == b[k][f] for f in ('sigma', 'q', 'steps', 'epsilon'))
        chk(f'bank {k}: identical (sigma, q, steps, epsilon) in both engines', same,
            f"flower {a[k]['sigma']:.6f}/{a[k]['steps']}/{a[k]['epsilon']:.6f} inprocess {b[k]['sigma']:.6f}/{b[k]['steps']}/{b[k]['epsilon']:.6f}")
        chk(f"bank {k}: steps = ceil(n/1024) x 3", a[k]['steps'] == math.ceil(a[k]['n_train'] / 1024) * 3)
    for name, rd in (('flower', fl), ('inprocess', ip)):
        led = load(os.path.join(rd, 'privacy.json'))
        chk(f'{name}: uncertainty release total = 3 x 0.05', abs(led['uncertainty_release_epsilon_total'] - 0.15) < 1e-12,
            led['uncertainty_release_epsilon_total'])
        chk(f'{name}: ledger v2, monitoring disabled, delta 1e-7',
            led.get('ledger_version') == 2 and led['federated_monitoring'] == 'disabled' and led['dp_sgd_delta'] == 1e-7)
    ha, hb = (load(os.path.join(x, 'history.json'))['history'] for x in (fl, ip))
    chk('identical initial weights in both engines', ha[0]['initial_sha256'] == hb[0]['initial_sha256'])
    chk('uncertainty reported by every bank in every round (both engines)',
        all('uncertainty' in c for H in (ha, hb) for h in H[1:] for c in h['clients']))
    chk('no federated evaluation replies (Flower)', all(not h.get('federated_eval') for h in ha[1:]))
    sa, sb = load(os.path.join(fl, 'summary.json')), load(os.path.join(ip, 'summary.json'))
    out = {'checks': chk.rows, 'holdout_ap': {'flower': sa['auc_pr'], 'inprocess': sb['auc_pr']},
           'note': 'AP cannot match exactly: DP noise and Poisson sampling use fresh randomness in each run.'}
    with open(os.path.join(base, 'ENGINE_CHECK.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(f"hold-out AP after 3 rounds: Flower {sa['auc_pr']:.4f}, in-process {sb['auc_pr']:.4f}")
    return chk


def runs():
    P = load(os.path.join(PROTO, 'protocol.json'))
    fed = os.path.join(PROTO, 'federated')
    chk = Checks()
    sigma = {b['bank']: b['sigma'] for b in P['banks']}
    from src.utils import load_holdout, load_partitions, pooled
    from src.federated.simulation import load_global_model
    from src.evaluation.metrics import evaluate_model
    Xh, yh = load_holdout(P['data_dir'])
    Xv, yv = pooled(load_partitions(P['data_dir'], mmap=True), 'validation')
    chk('fold fingerprint of the data on disk equals the protocol', folds_fingerprint(P['data_dir']) == P['folds_sha256'])
    inits = {}
    for arm in ARMS:
        for s in P['seeds']:
            rd = os.path.join(fed, arm, f'seed_{s}')
            tag = f'{arm}/seed_{s}'
            if not chk(f'{tag}: summary, privacy, history and checkpoint present',
                       all(os.path.exists(os.path.join(rd, f)) for f in ('summary.json', 'privacy.json', 'history.json', 'global_model.npz'))):
                continue
            S, L = load(os.path.join(rd, 'summary.json')), load(os.path.join(rd, 'privacy.json'))
            Hd = load(os.path.join(rd, 'history.json'))
            H, cfg = Hd['history'], Hd['config']
            pr = cfg.get('protocol') or {}
            chk(f'{tag}: code hash', pr.get('code_sha256') == P['code_sha256'], pr.get('code_sha256', '')[:12])
            chk(f'{tag}: fold hash', pr.get('folds_sha256') == P['folds_sha256'])
            chk(f'{tag}: delta 1e-7, C 1, 20 rounds, Flower, monitoring off',
                cfg['dp']['delta'] == 1e-7 and cfg['dp']['max_grad_norm'] == 1.0 and cfg['fl']['n_rounds'] == 20
                and S['engine'] == 'flower' and S.get('federated_eval') is False and L['federated_monitoring'] == 'disabled')
            chk(f'{tag}: no federated evaluation replies in any round', all(not h.get('federated_eval') for h in H[1:]) and len(H) == 21)
            # checkpoint: finite, right shapes, re-scored hold-out AP equals the stored one
            d = np.load(os.path.join(rd, 'global_model.npz'))
            arrs = [d[f'arr_{i}'] for i in range(len(d.files))]
            chk(f'{tag}: checkpoint shapes and finite', [a.shape for a in arrs] == SHAPES and all(np.isfinite(a).all() for a in arrs))
            m = load_global_model(rd, Xh.shape[1])
            ap = evaluate_model(m, Xh, yh, Xv, yv)['auc_pr']
            chk(f'{tag}: re-scored hold-out AP equals summary', abs(ap - S['auc_pr']) < 1e-10, f'{ap:.6f}')
            # ledger
            for c in L['per_client']:
                k = c['client']
                ok = (abs(recompute(c, 1e-7) - c['epsilon']) < 1e-9 and c['epsilon'] <= 3.0 + 1e-9
                      and c['steps'] == math.ceil(c['n_train'] / 1024) * 20 and abs(c['sigma'] - sigma[k]) < 1e-12)
                chk(f'{tag}: bank {k} ledger (eps recompute, <= 3, steps, sigma)', ok, f"eps {c['epsilon']:.4f}")
            keys = {key for h in H[1:] for c in h['clients'] for key in c}
            chk(f'{tag}: training replies only allow-listed fields', keys <= ALLOWED, sorted(keys - ALLOWED))
            has_u = [('uncertainty' in c) for h in H[1:] for c in h['clients']]
            want = arm in UNCERTAINTY_ARMS
            chk(f'{tag}: uncertainty in every round iff uncertainty-weighted', all(x == want for x in has_u))
            chk(f'{tag}: validation release total', abs(L['uncertainty_release_epsilon_total'] - (1.0 if want else 0.0)) < 1e-12,
                L['uncertainty_release_epsilon_total'])
            inits.setdefault(s, set()).add(H[0]['initial_sha256'])
    for s, hs in inits.items():
        chk(f'seed {s}: identical initial weights across the four arms', len(hs) == 1)
    chk('initial weights differ between seeds', len({next(iter(h)) for h in inits.values()}) == len(inits))
    with open(os.path.join(PROTO, 'VERIFICATION.json'), 'w') as f:
        json.dump({'checks': chk.rows, 'failed': chk.failed}, f, indent=1)
    return chk


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd not in ('engine-check', 'runs'):
        raise SystemExit(__doc__)
    sha, _ = code_fingerprint()
    print(f'current code hash {sha[:12]}')
    chk = engine_check() if cmd == 'engine-check' else runs()
    print(f'{len(chk.rows) - len(chk.failed)}/{len(chk.rows)} checks passed')
    sys.exit(1 if chk.failed else 0)


if __name__ == '__main__':
    main()
