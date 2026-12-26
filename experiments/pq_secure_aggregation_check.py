# -*- coding: utf-8 -*-
"""Verification of hybrid post-quantum key agreement for secure aggregation
(results/final/protocol_pq_secure_aggregation/PROTOCOL.md).

    python experiments/pq_secure_aggregation_check.py queue       # all runs, one federation at a time
    python experiments/pq_secure_aggregation_check.py run --arm hybrid --seed 0
    python experiments/pq_secure_aggregation_check.py verify
    python experiments/pq_secure_aggregation_check.py report

Every run takes the engine's hold-out-free path and uses the binned Bank Account Fraud folds of
data/baf/fed_bin32, which hold training and validation months only (no test or calibration rows).
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = os.path.join('results', 'final', 'protocol_pq_secure_aggregation')
DATA = os.path.join('data', 'baf', 'fed_bin32')
SEEDS = (0, 1, 2)
ARMS = ('x25519', 'hybrid')
ROUNDS = 20
K = 5


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def script_sha():
    with open(os.path.abspath(__file__), 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()


def config(arm):
    """The binned private federation selected in protocol_baf_binned, under a name per arm."""
    from src.federated.common import merge_cfg
    return merge_cfg({'name': arm, 'model': 'lr',
                      'fl': {'n_clients': K, 'n_rounds': ROUNDS, 'local_epochs': 1, 'batch_size': 1024, 'lr': 0.003,
                             'weighting': 'size', 'mu': 0.0},
                      'dp': {'private': True, 'target_epsilon': 3.0, 'delta': 1e-7, 'max_grad_norm': 1.0,
                             'lambda_adapt': 0.0, 'eps_uncertainty': 0.0},
                      'data': {'processed_dir': DATA}, 'attack': {}, 'protocol': 'pq_secure_aggregation'})


def write_protocol_json():
    path = os.path.join(OUT, 'protocol.json')
    if os.path.exists(path):
        return
    from _common import code_fingerprint
    import kyber_py  # noqa: F401  (fails early if the library is missing)
    from importlib.metadata import version
    sha, n = code_fingerprint()
    save_json(path, {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': script_sha(),
                     'training_code_sha256': sha, 'training_code_files': n, 'kyber_py_version': version('kyber-py'),
                     'data_dir': DATA.replace('\\', '/'), 'seeds': SEEDS, 'arms': ARMS, 'rounds': ROUNDS})


def run(args):
    from src.federated.flower_engine import run_flower
    write_protocol_json()
    s = run_flower(config(args.arm), args.seed, OUT, actors=1, threads=1, federated_eval=False,
                   secure_agg=('hybrid' if args.arm == 'hybrid' else True), audit=True, score_holdout=False)
    print(f"{args.arm} seed {args.seed}: validation AP {s['final_validation_auc_pr']:.4f}", flush=True)


def queue(args):
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUTF8='1', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO='0', RAY_DEDUP_LOGS='1')
    try:
        from keep_awake import keep_awake
        keep_awake()
    except Exception:
        pass
    for seed in SEEDS:
        for arm in ARMS:
            rd = os.path.join(OUT, arm, f'seed_{seed}')
            for attempt in (1, 2, 3):                   # a Ray start-up failure leaves no summary; the same run is repeated
                if os.path.exists(os.path.join(rd, 'summary.json')):
                    break
                os.makedirs(rd, exist_ok=True)
                print(f"[{time.strftime('%H:%M:%S')}] {arm} seed {seed} (attempt {attempt})", flush=True)
                with open(os.path.join(rd, 'stdout.log'), 'a', encoding='utf-8') as out:
                    code = subprocess.call([sys.executable, '-u', os.path.abspath(__file__), 'run', '--arm', arm, '--seed', str(seed)],
                                           cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
                print(f"[{time.strftime('%H:%M:%S')}]   exit {code}", flush=True)


def verify(args):
    from opacus.accountants import RDPAccountant
    from src.federated import secure_aggregation as sa
    P = load_json(os.path.join(OUT, 'protocol.json'))
    rows = []

    def chk(name, ok, detail=''):
        rows.append({'check': name, 'ok': bool(ok), 'detail': str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))

    chk('script unchanged since the first run', script_sha() == P['script_sha256'])
    chk('the data folder holds no test or calibration rows',
        all(len(np.load(os.path.join(DATA, 'banks', f'bank_{b}', f'{f}_y.npy'))) == 0 for b in range(K) for f in ('test', 'calibration')))
    bound = sa.error_bound(K) + 1e-9
    for s in SEEDS:
        led, init, upload = {}, {}, {}
        for arm in ARMS:
            rd = os.path.join(OUT, arm, f'seed_{s}')
            ok = os.path.exists(os.path.join(rd, 'summary.json'))
            chk(f'{arm} seed {s}: run complete', ok)
            if not ok:
                continue
            S, H = load_json(os.path.join(rd, 'summary.json')), load_json(os.path.join(rd, 'history.json'))
            chk(f'{arm} seed {s}: no test output', S.get('holdout_scored') is False
                and not os.path.exists(os.path.join(rd, 'holdout.json')) and not os.path.exists(os.path.join(rd, 'local_eval.json')))
            chk(f'{arm} seed {s}: {ROUNDS} rounds, federated evaluation off', len(H['history']) == ROUNDS + 1 and S['federated_eval'] is False)
            ks = H['secure_aggregation']['key_setup']
            chk(f'{arm} seed {s}: key agreement recorded as {arm}', ks['kem'] == arm, ks)
            if arm == 'hybrid':
                chk(f'hybrid seed {s}: key confirmation passed for all {K * (K - 1) // 2} pairs; ML-KEM traffic as specified',
                    ks['pairs_confirmed'] == K * (K - 1) // 2 and ks['ciphertext_bytes'] == 1088 * K * (K - 1) // 2
                    and ks['kem_public_key_bytes'] == 1184 * K, ks)
            led[arm] = {c['client']: c for c in load_json(os.path.join(rd, 'privacy.json'))['per_client']}
            for c in led[arm].values():
                acc = RDPAccountant()
                acc.history = [(c['sigma'], c['q'], c['steps'])]
                eps = float(acc.get_epsilon(delta=1e-7))
                chk(f"{arm} seed {s} bank {c['client']}: epsilon recomputed and at most 3", abs(eps - c['epsilon']) < 1e-9 and eps <= 3 + 1e-9, f'{eps:.4f}')
            worst, clipped, sizes = 0.0, 0, set()
            for r in range(1, ROUNDS + 1):
                banks = sorted(glob.glob(os.path.join(rd, 'bank_diagnostics', 'secagg_audit', f'bank_*_r{r:02d}.npy')))
                if len(banks) != K:
                    chk(f'{arm} seed {s} round {r}: five bank audit files', False, len(banks))
                    continue
                server = np.load(os.path.join(rd, 'secagg_audit', f'server_r{r:02d}.npy'))
                worst = max(worst, float(np.abs(np.sum([np.load(b) for b in banks], axis=0) - server).max()))
                info = H['history'][r]['secure_aggregation']
                clipped += info['clipped_values']
                sizes.add((info['bytes_per_upload'], info['dtype']))
            chk(f"{arm} seed {s}: server aggregate equals the sum of the banks' unmasked updates in every round",
                worst <= bound, f'worst {worst:.2e}, bound {bound:.2e}')
            chk(f'{arm} seed {s}: no value clipped', clipped == 0, clipped)
            upload[arm] = sizes
            init[arm] = H['history'][0]['initial_sha256']
        if len(led) == 2:
            chk(f'seed {s}: per-bank sigma, q, steps and epsilon identical in the two arms',
                all(all(led['x25519'][k][f] == led['hybrid'][k][f] for f in ('sigma', 'q', 'steps', 'epsilon')) for k in led['x25519']))
            chk(f'seed {s}: identical initial weights in the two arms', init['x25519'] == init['hybrid'])
            chk(f'seed {s}: uploads identical in size and type in the two arms (one uint32 vector)',
                upload['x25519'] == upload['hybrid'] and len(upload['hybrid']) == 1 and next(iter(upload['hybrid']))[1] == 'uint32',
                upload['hybrid'])
    failed = [r for r in rows if not r['ok']]
    save_json(os.path.join(OUT, 'VERIFICATION.json'), {'checks': rows, 'failed': failed})
    print(f'{len(rows) - len(failed)}/{len(rows)} checks passed')
    sys.exit(1 if failed else 0)


def report(args):
    V = load_json(os.path.join(OUT, 'VERIFICATION.json'))
    if V['failed']:
        raise SystemExit('verification has failed checks')
    res = {a: {'key_setup_seconds': [], 'round_seconds': [], 'validation_ap': [], 'key_setup': None} for a in ARMS}
    for s in SEEDS:
        for arm in ARMS:
            H = load_json(os.path.join(OUT, arm, f'seed_{s}', 'history.json'))
            res[arm]['key_setup_seconds'].append(H['secure_aggregation']['key_setup_seconds'])
            res[arm]['round_seconds'] += [h['seconds'] for h in H['history'][1:]]
            res[arm]['validation_ap'].append(load_json(os.path.join(OUT, arm, f'seed_{s}', 'summary.json'))['final_validation_auc_pr'])
            res[arm]['key_setup'] = H['secure_aggregation']['key_setup']
            res[arm]['bytes_per_upload'] = H['history'][1]['secure_aggregation']['bytes_per_upload']
    traffic = {a: res[a]['key_setup'].get('x25519_public_key_bytes', 0) + res[a]['key_setup'].get('kem_public_key_bytes', 0)
               + res[a]['key_setup'].get('ciphertext_bytes', 0) + res[a]['key_setup'].get('confirmation_tag_bytes', 0) for a in ARMS}
    save_json(os.path.join(OUT, 'results.json'), dict(res, key_setup_traffic_bytes=traffic, checks=len(V['checks'])))
    m = lambda v: f'{np.mean(v):.1f}'
    L = ['# Hybrid post-quantum key agreement for secure aggregation: verification results', '',
         f"{len(V['checks'])}/{len(V['checks'])} verification checks passed (see `VERIFICATION.json`). Binned private federation on the "
         f"Bank Account Fraud training and validation months, 5 banks, {ROUNDS} rounds, seeds {', '.join(map(str, SEEDS))}.", '',
         '## Cost', '', '| Measure | X25519 only | Hybrid X25519 + ML-KEM-768 |', '|---|---|---|',
         f"| Key setup, seconds per run (mean) | {m(res['x25519']['key_setup_seconds'])} | {m(res['hybrid']['key_setup_seconds'])} |",
         f"| Key-setup query rounds | 1 | 3 |",
         f"| Key-setup traffic through the server, bytes (public keys, ciphertexts, confirmation tags) | {traffic['x25519']:,} | {traffic['hybrid']:,} |",
         f"| Seconds per training round (mean) | {m(res['x25519']['round_seconds'])} | {m(res['hybrid']['round_seconds'])} |",
         f"| Bytes per masked upload | {res['x25519']['bytes_per_upload']:,} | {res['hybrid']['bytes_per_upload']:,} |", '',
         '## Model quality (descriptive)', '',
         'Final pooled-validation AP. DP noise and sampling draw fresh randomness, so the arms are not expected to match exactly.', '',
         '| Seed | X25519 only | Hybrid |', '|---|---|---|']
    L += [f"| {s} | {res['x25519']['validation_ap'][i]:.4f} | {res['hybrid']['validation_ap'][i]:.4f} |" for i, s in enumerate(SEEDS)]
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['queue', 'run', 'verify', 'report'])
    ap.add_argument('--arm', choices=ARMS)
    ap.add_argument('--seed', type=int)
    a = ap.parse_args()
    {'queue': queue, 'run': run, 'verify': verify, 'report': report}[a.command](a)
