# -*- coding: utf-8 -*-
"""Verification of secure aggregation (results/final/protocol_secure_aggregation/PROTOCOL.md).

    python experiments/secure_aggregation_check.py queue [--shard k/n]   # run the plain and secure jobs
    python experiments/secure_aggregation_check.py run --arm secure --seed 0
    python experiments/secure_aggregation_check.py verify
    python experiments/secure_aggregation_check.py report

Every run uses the engine's hold-out-free path: the chronological hold-out is never loaded and no bank's
test or calibration fold is read. Only training folds (training) and validation folds (monitoring) are used.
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

OUT = os.path.join('results', 'final', 'protocol_secure_aggregation')
PRIOR = os.path.join('results', 'final', 'protocol_delta1e-7', 'federated', 'baseline_dp_fedavg')
SEEDS = (0, 1, 2)
ARMS = ('plain', 'secure')
N_PARAMS = 15954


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
    import yaml
    from src.federated.common import merge_cfg
    with open(os.path.join(ROOT, 'experiments', 'configs', 'baseline_dp_fedavg.yaml')) as f:
        cfg = yaml.safe_load(f)
    cfg['name'] = arm
    cfg['data'] = {'processed_dir': 'data/final/full'}
    cfg['fl']['n_rounds'] = 20
    cfg['dp'].update({'max_grad_norm': 1.0, 'delta': 1e-7})
    return merge_cfg(cfg)


def write_protocol_json():
    path = os.path.join(OUT, 'protocol.json')
    if os.path.exists(path):
        return
    from _common import code_fingerprint, folds_fingerprint
    sha, n = code_fingerprint()
    save_json(path, {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': script_sha(),
                     'training_code_sha256': sha, 'training_code_files': n,
                     'folds_sha256': folds_fingerprint('data/final/full'), 'seeds': SEEDS, 'arms': ARMS})


def run(args):
    from src.federated.flower_engine import run_flower
    write_protocol_json()
    cfg = config(args.arm)
    s = run_flower(cfg, args.seed, OUT, actors=1, threads=1, federated_eval=False,
                   secure_agg=(args.arm == 'secure'), audit=(args.arm == 'secure'), score_holdout=False)
    print(f"{args.arm} seed {args.seed}: validation AP {s['final_validation_auc_pr']:.4f}", flush=True)


def queue(args):
    jobs = [(a, s) for s in SEEDS for a in ARMS]
    if args.shard:
        k, n = (int(x) for x in args.shard.split('/'))
        jobs = jobs[k::n]
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUTF8='1', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO='0', RAY_DEDUP_LOGS='1')
    try:
        from keep_awake import keep_awake
        keep_awake()
    except Exception:
        pass
    for arm, seed in jobs:
        rd = os.path.join(OUT, arm, f'seed_{seed}')
        if os.path.exists(os.path.join(rd, 'summary.json')):
            continue
        os.makedirs(rd, exist_ok=True)
        print(f"[{time.strftime('%H:%M:%S')}] {arm} seed {seed}", flush=True)
        with open(os.path.join(rd, 'stdout.log'), 'a', encoding='utf-8') as out:
            code = subprocess.call([sys.executable, '-u', os.path.abspath(__file__), 'run', '--arm', arm, '--seed', str(seed)],
                                   cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        print(f"[{time.strftime('%H:%M:%S')}]   exit {code}", flush=True)


def verify(args):
    from opacus.accountants import RDPAccountant
    from _common import folds_fingerprint
    from src.federated import secure_aggregation as sa
    P = load_json(os.path.join(OUT, 'protocol.json'))
    rows = []

    def chk(name, ok, detail=''):
        rows.append({'check': name, 'ok': bool(ok), 'detail': str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))

    chk('script unchanged since the first run', script_sha() == P['script_sha256'])
    chk('fold hash as in the final comparison', folds_fingerprint('data/final/full') == P['folds_sha256'])
    bound = sa.error_bound(5) + 1e-9
    for s in SEEDS:
        led = {}
        for arm in ARMS:
            rd = os.path.join(OUT, arm, f'seed_{s}')
            ok = os.path.exists(os.path.join(rd, 'summary.json'))
            chk(f'{arm} seed {s}: run complete', ok)
            if not ok:
                continue
            S = load_json(os.path.join(rd, 'summary.json'))
            H = load_json(os.path.join(rd, 'history.json'))
            chk(f'{arm} seed {s}: no hold-out or test-fold output', S.get('holdout_scored') is False
                and not os.path.exists(os.path.join(rd, 'holdout.json')) and not os.path.exists(os.path.join(rd, 'local_eval.json')))
            chk(f'{arm} seed {s}: 20 rounds, federated evaluation off', len(H['history']) == 21 and S['federated_eval'] is False)
            led[arm] = {c['client']: c for c in load_json(os.path.join(rd, 'privacy.json'))['per_client']}
            for c in led[arm].values():
                acc = RDPAccountant()
                acc.history = [(c['sigma'], c['q'], c['steps'])]
                eps = float(acc.get_epsilon(delta=1e-7))
                chk(f"{arm} seed {s} bank {c['client']}: epsilon recomputed and at most 3", abs(eps - c['epsilon']) < 1e-9 and eps <= 3 + 1e-9,
                    f'{eps:.4f}')
            if arm == 'secure':
                worst, clipped, sizes = 0.0, 0, set()
                for r in range(1, 21):
                    banks = sorted(glob.glob(os.path.join(rd, 'bank_diagnostics', 'secagg_audit', f'bank_*_r{r:02d}.npy')))
                    server = np.load(os.path.join(rd, 'secagg_audit', f'server_r{r:02d}.npy'))
                    if len(banks) != 5:
                        chk(f'secure seed {s} round {r}: five bank audit files', False, len(banks))
                        continue
                    worst = max(worst, float(np.abs(np.sum([np.load(b) for b in banks], axis=0) - server).max()))
                    info = H['history'][r]['secure_aggregation']
                    clipped += info['clipped_values']
                    sizes.add((info['bytes_per_upload'], info['dtype']))
                chk(f'secure seed {s}: server aggregate equals the sum of the banks\' unmasked updates in every round',
                    worst <= bound, f'worst {worst:.2e}, bound {bound:.2e}')
                chk(f'secure seed {s}: no value clipped', clipped == 0, clipped)
                chk(f'secure seed {s}: uploads are one uint32 vector of 4 bytes per parameter', sizes == {(4 * N_PARAMS, 'uint32')}, sizes)
        if len(led) == 2:
            same = all(all(led['plain'][k][f] == led['secure'][k][f] for f in ('sigma', 'q', 'steps', 'epsilon')) for k in led['plain'])
            chk(f'seed {s}: per-bank sigma, q, steps and epsilon identical in plain and secure runs', same)
            inits = {a: load_json(os.path.join(OUT, a, f'seed_{s}', 'history.json'))['history'][0]['initial_sha256'] for a in ARMS}
            prior = load_json(os.path.join(PRIOR, f'seed_{s}', 'history.json'))['history'][0]['initial_sha256']
            chk(f'seed {s}: identical initial weights (plain, secure, earlier final comparison)', inits['plain'] == inits['secure'] == prior)
    failed = [r for r in rows if not r['ok']]
    save_json(os.path.join(OUT, 'VERIFICATION.json'), {'checks': rows, 'failed': failed})
    print(f'{len(rows) - len(failed)}/{len(rows)} checks passed')
    sys.exit(1 if failed else 0)


def report(args):
    V = load_json(os.path.join(OUT, 'VERIFICATION.json'))
    if V['failed']:
        raise SystemExit('verification has failed checks')
    rows, setup, per_round = [], [], {a: [] for a in ARMS}
    for s in SEEDS:
        r = {'seed': s}
        for arm in ARMS:
            H = load_json(os.path.join(OUT, arm, f'seed_{s}', 'history.json'))
            r[arm] = load_json(os.path.join(OUT, arm, f'seed_{s}', 'summary.json'))['final_validation_auc_pr']
            per_round[arm] += [h['seconds'] for h in H['history'][1:]]
            if arm == 'secure':
                setup.append(H['secure_aggregation']['key_setup_seconds'])
        r['earlier'] = load_json(os.path.join(PRIOR, f'seed_{s}', 'history.json'))['history'][-1]['global']['auc_pr']
        rows.append(r)
    res = {'validation_ap': rows, 'key_setup_seconds': setup,
           'mean_round_seconds': {a: float(np.mean(v)) for a, v in per_round.items()},
           'bytes_per_upload': 4 * N_PARAMS, 'checks': len(V['checks'])}
    save_json(os.path.join(OUT, 'results.json'), res)
    L = ['# Secure aggregation: verification results', '',
         f"{len(V['checks'])}/{len(V['checks'])} verification checks passed (see `VERIFICATION.json`).", '',
         '## Cost', '',
         '| Measure | Plain | Secure |', '|---|---|---|',
         f"| Mean seconds per round (5 banks, 20 rounds, 3 seeds) | {res['mean_round_seconds']['plain']:.1f} | {res['mean_round_seconds']['secure']:.1f} |",
         f"| One-off key setup, seconds | not applicable | {np.mean(setup):.1f} (per run) |",
         f"| Bytes per upload | {4 * N_PARAMS:,} (float32) | {4 * N_PARAMS:,} (uint32) |", '',
         '## Model quality (descriptive)', '',
         'Final pooled-validation AP. DP noise is fresh in every run, so the three columns are not expected to match exactly.', '',
         '| Seed | Plain (this protocol) | Secure (this protocol) | Earlier final comparison, arm A |', '|---|---|---|---|']
    L += [f"| {r['seed']} | {r['plain']:.4f} | {r['secure']:.4f} | {r['earlier']:.4f} |" for r in rows]
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['queue', 'run', 'verify', 'report'])
    ap.add_argument('--arm', choices=ARMS)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--shard', default=None)
    a = ap.parse_args()
    {'queue': queue, 'run': run, 'verify': verify, 'report': report}[a.command](a)
