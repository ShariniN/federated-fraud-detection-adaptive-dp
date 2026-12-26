# -*- coding: utf-8 -*-
"""Replication of the binned private federation on two untouched Bank Account Fraud variants.

Protocol: results/final/protocol_baf_replication/PROTOCOL.md (recorded before any run).

    python experiments/baf_replication.py prepare            # variant folds, overlap with Base removed, binned copies
    python experiments/baf_replication.py queue              # every federated run, one at a time, with retries
    python experiments/baf_replication.py run --variant I --arm fedbin --eps 3 --seed 3
    python experiments/baf_replication.py score              # store every arm's scores on the sealed rows (no labels)
    python experiments/baf_replication.py verify
    python experiments/baf_replication.py analyse            # opens the sealed labels

Every setting is frozen from the Base studies (experiments/baf_study.py, experiments/baf_binned.py), whose
code is imported and not changed. No grid and no selection is run here.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import baf_study as bs                                                          # noqa: E402  (sets the working folder)
import baf_binned as bb                                                         # noqa: E402
import baf_prepare as bp                                                        # noqa: E402

import numpy as np                                                              # noqa: E402
import pandas as pd                                                             # noqa: E402
import torch                                                                    # noqa: E402
from opacus.accountants import RDPAccountant                                    # noqa: E402
import federation_benefit as fb_mod                                             # noqa: E402
import personalisation as pz_mod                                                # noqa: E402
from sklearn.metrics import average_precision_score as AP                       # noqa: E402

from src.federated.common import merge_cfg                                      # noqa: E402
from src.federated.simulation import load_global_model                          # noqa: E402

OUT = os.path.join('results', 'final', 'protocol_baf_replication')
BASE_CSV = os.path.join('data', 'baf', 'Base.csv')
VARIANTS = {'I': os.path.join('data', 'baf', 'variants', 'Variant_I.csv'),
            'II': os.path.join('data', 'baf', 'variants', 'Variant_II.csv')}
ROOT = {'I': os.path.join('data', 'baf_v1'), 'II': os.path.join('data', 'baf_v2')}
BANKS, SMALL, PRIMARY = bs.BANKS, bs.SMALL, bs.PRIMARY
SEEDS = tuple(range(3, 13))
BASE_SEEDS = tuple(range(3, 13))                                 # the Base studies' confirmation seeds
CURVE_SEEDS, CURVE_EPS, CURVE_VARIANT = tuple(range(3, 8)), (1.0, 8.0), 'I'
CURVE_ARMS = ('fed', 'fedbin', 'fedlr_raw')
EPS, DELTA, CLIP, BINS = 3.0, 1e-7, 1.0, 32
ARMS = {                                                         # frozen from the Base studies' selections
    'fed': dict(model='fraud_mlp', batch=1024, lr=0.003, rounds=40, binned=False),
    'fedbin': dict(model='lr', batch=1024, lr=0.003, rounds=20, binned=True),
    'fedlr_raw': dict(model='lr', batch=1024, lr=0.003, rounds=20, binned=False),
}
TREE = dict(kind='np_tree', lr=0.05, leaves=7, min_leaf=100)
MIN_GAIN, ALPHA, N_BOOT = 0.02, 0.05, 2000
save_json, load_json, log, logit = bs.save_json, bs.load_json, bs.log, bs.logit


# --------------------------------------------------------------------------- data

def fed_dir(v, binned=False):
    return os.path.join(ROOT[v], 'fed_bin32' if binned else 'fed')


def fold(v, bank, name, binned=False):
    assert name in ('train', 'validation'), name
    d = os.path.join(fed_dir(v, binned), 'banks', f'bank_{bank}')
    return np.load(os.path.join(d, f'{name}_X.npy'), mmap_mode='r'), np.load(os.path.join(d, f'{name}_y.npy'))


def sealed_features(v, bank):
    return np.load(os.path.join(ROOT[v], 'sealed', f'bank_{bank}', 'eval_X.npy'))


def sealed_labels_replication(v, bank):
    """Labels of a variant's months 6-7. Called by `analyse` only."""
    return np.load(os.path.join(ROOT[v], 'sealed', 'labels', f'bank_{bank}_eval_y.npy'))


def feature_hashes(df):
    """Hash of a row's model inputs (every column except the label, the month and the bank key)."""
    cols = [c for c in df.columns if c not in ('fraud_bool', 'month', 'device_os')]
    return pd.util.hash_pandas_object(df[cols], index=False).to_numpy()


def prepare(args):
    """Variant folds by baf_prepare (unchanged), then remove every sealed row that duplicates a Base row,
    then the fixed 32-bin copy of the training and validation folds. Sealed labels are only copied and
    sliced, never summarised."""
    base = pd.read_csv(BASE_CSV).drop(columns=['fraud_bool'])
    base_hashes = set(feature_hashes(base).tolist())
    record = {}
    for v, csv in VARIANTS.items():
        if os.path.exists(os.path.join(ROOT[v], 'prepared.json')):
            record[v] = load_json(os.path.join(ROOT[v], 'prepared.json'))
            continue
        meta = bp.prepare(csv, ROOT[v])
        if meta['n_features'] != bs.DIM:
            raise SystemExit(f'variant {v} has {meta["n_features"]} inputs, the frozen models expect {bs.DIM}')
        raw = pd.read_csv(csv).drop(columns=['fraud_bool'])
        h = feature_hashes(raw)
        removed = {}
        for b in BANKS:
            s = os.path.join(ROOT[v], 'sealed', f'bank_{b}')
            idx = np.load(os.path.join(s, 'eval_idx.npy'))
            keep = ~np.isin(h[idx], list(base_hashes))
            removed[b] = int((~keep).sum())
            np.save(os.path.join(s, 'eval_X.npy'), np.load(os.path.join(s, 'eval_X.npy'))[keep])
            np.save(os.path.join(s, 'eval_idx.npy'), idx[keep])
            lab = os.path.join(ROOT[v], 'sealed', 'labels', f'bank_{b}_eval_y.npy')
            np.save(lab, np.load(lab)[keep])
            meta['banks'][b]['sealed'] = {'rows': int(keep.sum()), 'removed_overlap_with_base': removed[b]}
        with open(os.path.join(fed_dir(v), 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=1)
        for b in BANKS:                                          # fixed-bin copy, training and validation folds only
            src, dst = os.path.join(fed_dir(v), 'banks', f'bank_{b}'), os.path.join(fed_dir(v, True), 'banks', f'bank_{b}')
            os.makedirs(dst, exist_ok=True)
            for name in ('train', 'validation', 'test', 'calibration'):
                X = np.load(os.path.join(src, f'{name}_X.npy'), mmap_mode='r')
                np.save(os.path.join(dst, f'{name}_X.npy'), bb.binned(X, BINS) if len(X) else np.zeros((0, bb.dim(BINS)), np.float32))
                for suffix in ('y', 'idx'):
                    np.save(os.path.join(dst, f'{name}_{suffix}.npy'), np.load(os.path.join(src, f'{name}_{suffix}.npy')))
        bmeta = dict(meta, n_features=bb.dim(BINS), representation=f'baf_bin{BINS}', bins=BINS)
        with open(os.path.join(fed_dir(v, True), 'meta.json'), 'w') as f:
            json.dump(bmeta, f, indent=1)
        record[v] = {'source': os.path.basename(csv), 'source_sha256': meta['source_sha256'], 'removed_overlap_with_base': removed,
                     'sealed_rows': {b: meta['banks'][b]['sealed']['rows'] for b in BANKS},
                     'train_rows': {b: meta['banks'][b]['train']['rows'] for b in BANKS}}
        save_json(os.path.join(ROOT[v], 'prepared.json'), record[v])
        log(f"variant {v}: removed {sum(removed.values())} sealed rows that duplicate Base rows; "
            f"sealed rows left {sum(record[v]['sealed_rows'].values())}")
    write_protocol_json()
    return record


# --------------------------------------------------------------------------- federated runs

def run_name(arm, eps):
    return f'{arm}_eps{eps:g}'


def run_dir(v, arm, eps, seed):
    return os.path.join(OUT, f'variant_{v}', 'federated', run_name(arm, eps), f'seed_{seed}')


def cfg(v, arm, eps):
    a = ARMS[arm]
    return merge_cfg({'name': run_name(arm, eps), 'model': a['model'],
                      'fl': {'n_clients': 5, 'n_rounds': a['rounds'], 'local_epochs': 1, 'batch_size': a['batch'], 'lr': a['lr'],
                             'weighting': 'size', 'mu': 0.0},
                      'dp': {'private': True, 'target_epsilon': float(eps), 'delta': DELTA, 'max_grad_norm': CLIP,
                             'lambda_adapt': 0.0, 'eps_uncertainty': 0.0},
                      'data': {'processed_dir': fed_dir(v, a['binned'])}, 'attack': {}, 'protocol': 'baf_replication'})


def jobs():
    out = [(v, arm, EPS, s) for v in VARIANTS for s in SEEDS for arm in ARMS]
    out += [(CURVE_VARIANT, arm, e, s) for e in CURVE_EPS for s in CURVE_SEEDS for arm in CURVE_ARMS]
    return out


def run(args):
    from src.federated.flower_engine import run_flower
    write_protocol_json()
    eps = float(args.eps)
    s = run_flower(cfg(args.variant, args.arm, eps), args.seed, os.path.join(OUT, f'variant_{args.variant}', 'federated'),
                   actors=3, threads=1, federated_eval=False, secure_agg=True, audit=False, score_holdout=False)
    print(f"variant {args.variant} {run_name(args.arm, eps)} seed {args.seed}: validation AP {s['final_validation_auc_pr']:.4f}", flush=True)


def queue(args):
    env = dict(os.environ, PYTHONUTF8='1', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO='0', RAY_DEDUP_LOGS='1')
    try:
        from keep_awake import keep_awake
        keep_awake()
    except Exception:
        pass
    for v, arm, eps, s in jobs():
        rd = run_dir(v, arm, eps, s)
        for attempt in (1, 2, 3):                # a Ray start-up failure leaves no summary; the same run is repeated
            if os.path.exists(os.path.join(rd, 'summary.json')):
                break
            os.makedirs(rd, exist_ok=True)
            log(f'variant {v} {run_name(arm, eps)} seed {s} (attempt {attempt})')
            with open(os.path.join(rd, 'stdout.log'), 'a', encoding='utf-8') as out:
                code = subprocess.call([sys.executable, '-u', os.path.abspath(__file__), 'run', '--variant', v, '--arm', arm,
                                        '--eps', str(eps), '--seed', str(s)], env=env, stdout=out, stderr=subprocess.STDOUT)
            log(f'  exit {code}')


# --------------------------------------------------------------------------- scores (no labels)

def model_of(v, arm, eps, seed):
    a = ARMS[arm]
    return load_global_model(run_dir(v, arm, eps, seed), bb.dim(BINS) if a['binned'] else bs.DIM, model=a['model'])


def score(args):
    """Every arm's logits on each bank's sealed rows. Sealed labels are not opened; only validation metrics are computed."""
    for v in VARIANTS:
        sx = {b: sealed_features(v, b) for b in BANKS}
        sxb = {b: bb.binned(sx[b], BINS) for b in BANKS}
        base = os.path.join(OUT, f'variant_{v}', 'scores')
        os.makedirs(base, exist_ok=True)
        own_bin = os.path.join(base, 'localbin.npz')
        if not os.path.exists(own_bin):
            arrays, info = {}, {}
            for b in BANKS:
                X, y = fold(v, b, 'train', True)
                Xv, yv = fold(v, b, 'validation', True)
                best = None
                for C in bb.LOCAL_C:
                    from sklearn.linear_model import LogisticRegression
                    m = LogisticRegression(C=C, max_iter=500).fit(np.asarray(X), y)
                    ap_ = float(AP(yv, m.decision_function(np.asarray(Xv))))
                    if best is None or ap_ > best[0]:
                        best = (ap_, C, m)
                arrays[f'eval_b{b}'] = best[2].decision_function(sxb[b]).astype(np.float32)
                info[b] = {'C': best[1], 'validation_ap': best[0]}
            np.savez_compressed(own_bin, **arrays)
            save_json(own_bin.replace('.npz', '.json'), info)
            log(f'variant {v}: own binned models stored')
        for s in SEEDS:
            path = os.path.join(base, f'seed_{s}.npz')
            if os.path.exists(path):
                continue
            arrays, val = {}, {}
            runs = [(arm, EPS) for arm in ARMS] + ([(arm, e) for e in CURVE_EPS for arm in CURVE_ARMS]
                                                   if v == CURVE_VARIANT and s in CURVE_SEEDS else [])
            for arm, eps in runs:
                m = model_of(v, arm, eps, s)
                binned = ARMS[arm]['binned']
                for b in BANKS:
                    arrays[f'{run_name(arm, eps)}_b{b}'] = logit(bs.fb.proba(m, sxb[b] if binned else sx[b])).astype(np.float32)
                Xv = np.concatenate([np.asarray(fold(v, b, 'validation', binned)[0]) for b in BANKS])
                yv = np.concatenate([fold(v, b, 'validation')[1] for b in BANKS])
                val[run_name(arm, eps)] = float(AP(yv, bs.fb.proba(m, Xv)))
            for b in BANKS:                                         # each bank's own trees
                X, y = fold(v, b, 'train')
                tree, _ = bs.train_np_tree(s, np.asarray(X), y, TREE)
                arrays[f'local_np_b{b}'] = logit(bs.fb.proba(tree, sx[b])).astype(np.float32)
            Xp = np.concatenate([np.asarray(fold(v, b, 'train')[0]) for b in BANKS])
            yp = np.concatenate([fold(v, b, 'train')[1] for b in BANKS])
            pooled, _ = bs.train_np_tree(s, Xp, yp, TREE)             # ceiling, no privacy
            ebm, n = {}, {}
            for b in BANKS:
                X, y = fold(v, b, 'train')
                ebm[b], n[b] = bs.train_dp_ebm(s, b, np.asarray(X), y), len(y)
            w = {b: n[b] / sum(n.values()) for b in BANKS}
            for b in BANKS:
                arrays[f'pooled_tree_b{b}'] = logit(bs.fb.proba(pooled, sx[b])).astype(np.float32)
                arrays[f'ebm_merged_b{b}'] = sum(w[j] * ebm[j].decision_function(sx[b]) for j in BANKS).astype(np.float32)
            np.savez_compressed(path, **arrays)
            save_json(path.replace('.npz', '.json'), {'seed': s, 'pooled_validation_ap': val, 'ebm_weights': w})
            log(f'variant {v} seed {s}: scores stored; pooled validation AP ' + ', '.join(f'{k} {x:.4f}' for k, x in val.items()))


# --------------------------------------------------------------------------- protocol record and checks

def script_sha(path=None):
    with open(path or os.path.abspath(__file__), 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()


def folds_fingerprint():
    h = hashlib.sha256()
    for v in VARIANTS:
        for b in BANKS:
            for name in ('train', 'validation'):
                h.update(np.load(os.path.join(fed_dir(v), 'banks', f'bank_{b}', f'{name}_idx.npy')).tobytes())
            h.update(np.load(os.path.join(ROOT[v], 'sealed', f'bank_{b}', 'eval_idx.npy')).tobytes())
    return h.hexdigest()


HELPERS = {'baf_study': bs, 'baf_binned': bb, 'federation_benefit': fb_mod, 'personalisation': pz_mod}


def write_protocol_json():
    path = os.path.join(OUT, 'protocol.json')
    if os.path.exists(path) or not all(os.path.exists(os.path.join(ROOT[v], 'prepared.json')) for v in VARIANTS):
        return
    from _common import code_fingerprint
    save_json(path, {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': script_sha(),
                     'baf_prepare_sha256': script_sha(bp.__file__), 'folds_sha256': folds_fingerprint(),
                     'helper_sha256': {k: script_sha(m.__file__) for k, m in HELPERS.items()},
                     'training_code_sha256': code_fingerprint()[0],
                     'arms': ARMS, 'tree': TREE, 'seeds': SEEDS, 'curve': {'variant': CURVE_VARIANT, 'eps': CURVE_EPS, 'seeds': CURVE_SEEDS},
                     'epsilon': EPS, 'delta': DELTA, 'bins': BINS, 'min_gain': MIN_GAIN, 'alpha': ALPHA, 'bootstrap': N_BOOT})


def label_readers():
    """(functions that call the sealed-label accessor, functions that name the sealed 'labels' folder)."""
    import ast
    tree = ast.parse(open(os.path.abspath(__file__), encoding='utf-8').read())
    callers, holders = set(), set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'sealed_labels_replication':
                callers.add(fn.name)
            if isinstance(n, ast.Constant) and n.value == 'labels':
                holders.add(fn.name)
    return sorted(callers), sorted(holders)


def score_files():
    return [os.path.join(OUT, f'variant_{v}', 'scores', f'seed_{s}.npz') for v in VARIANTS for s in SEEDS] + \
           [os.path.join(OUT, f'variant_{v}', 'scores', 'localbin.npz') for v in VARIANTS]


def verify(args):
    P = load_json(os.path.join(OUT, 'protocol.json'))
    rows = []

    def chk(name, ok, detail=''):
        rows.append({'check': name, 'ok': bool(ok), 'detail': str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))

    chk('script unchanged since the first run', script_sha() == P['script_sha256'], script_sha()[:12])
    chk('baf_prepare.py unchanged since the first run', script_sha(bp.__file__) == P['baf_prepare_sha256'])
    chk('fold hash equals the protocol', folds_fingerprint() == P['folds_sha256'])
    callers, holders = label_readers()
    chk('sealed labels are read by the analysis only; the labels folder is named only by the accessor and by prepare (which copies and slices it)',
        callers == ['analyse'] and holders == ['label_readers', 'prepare', 'sealed_labels_replication'], (callers, holders))
    from _common import code_fingerprint
    chk('imported study code (baf_study, baf_binned, federation_benefit, personalisation) unchanged since the first run',
        all(script_sha(m.__file__) == P['helper_sha256'][k] for k, m in HELPERS.items()))
    chk('training code unchanged since the first run', code_fingerprint()[0] == P['training_code_sha256'])
    sel_a = load_json(os.path.join('results', 'final', 'protocol_baf', 'selection.json'))
    sel_b = load_json(os.path.join('results', 'final', 'protocol_baf_binned', 'selection.json'))
    fa, fb_ = sel_a['fed']['config'], sel_b['fedbin']['config']
    chk('frozen settings equal the Base selections (benchmark, FedBin, unbinned control, own trees, own binned model)',
        (fa['model'], fa['batch'], fa['lr'], fa['rounds']) == (ARMS['fed']['model'], ARMS['fed']['batch'], ARMS['fed']['lr'], ARMS['fed']['rounds'])
        and (fb_['bins'], fb_['batch'], fb_['lr'], fb_['rounds']) == (BINS, ARMS['fedbin']['batch'], ARMS['fedbin']['lr'], ARMS['fedbin']['rounds'])
        and (ARMS['fedlr_raw']['batch'], ARMS['fedlr_raw']['lr'], ARMS['fedlr_raw']['rounds']) == (fb_['batch'], fb_['lr'], fb_['rounds'])
        and sel_a['local_np']['config'] == TREE and tuple(bb.LOCAL_C) == (0.01, 0.1, 1.0, 10.0),
        (fa, fb_, sel_a['local_np']['config']))
    last = max(os.path.getmtime(p) for p in score_files()) if all(os.path.exists(p) for p in score_files()) else None
    chk('no sealed label had been read when the scores were stored', last is not None and not os.path.exists(os.path.join(OUT, 'SEALED_READ.json')))
    chk('no result of the analysis existed before this verification', not os.path.exists(os.path.join(OUT, 'results.json')))
    base_hashes = set(feature_hashes(pd.read_csv(BASE_CSV).drop(columns=['fraud_bool'])).tolist())
    for v, csv in VARIANTS.items():
        h = feature_hashes(pd.read_csv(csv).drop(columns=['fraud_bool']))
        overlap = sum(int(np.isin(h[np.load(os.path.join(ROOT[v], 'sealed', f'bank_{b}', 'eval_idx.npy'))], list(base_hashes)).sum()) for b in BANKS)
        chk(f'variant {v}: no sealed row duplicates a Base row', overlap == 0, overlap)
        chk(f'variant {v}: federation folders hold no test or calibration rows',
            all(len(np.load(os.path.join(fed_dir(v, bn), 'banks', f'bank_{b}', f'{f}_y.npy'))) == 0
                for bn in (False, True) for b in BANKS for f in ('test', 'calibration')))
        ok_bin = True
        for b in BANKS:
            for name in ('train', 'validation'):
                src, dst = os.path.join(fed_dir(v), 'banks', f'bank_{b}'), os.path.join(fed_dir(v, True), 'banks', f'bank_{b}')
                ok_bin &= all(np.array_equal(np.load(os.path.join(src, f'{name}_{k}.npy')), np.load(os.path.join(dst, f'{name}_{k}.npy'))) for k in ('y', 'idx'))
                raw = np.load(os.path.join(src, f'{name}_X.npy'), mmap_mode='r')
                got = np.load(os.path.join(dst, f'{name}_X.npy'), mmap_mode='r')
                for lo in range(0, len(raw), 20000):
                    B = np.asarray(got[lo:lo + 20000])
                    ok_bin &= np.array_equal(B, bb.binned(raw[lo:lo + 20000], BINS)) and bool((B[:, :bb.N_CONT * BINS].sum(1) == bb.N_CONT).all())
        chk(f'variant {v}: binned training and validation folds equal the fixed-bin transform (same rows and labels, one bin per input)', ok_bin)
        n_tr = load_json(os.path.join(ROOT[v], 'prepared.json'))['train_rows']
        tot = sum(n_tr.values())
        chk(f'variant {v}: bank {PRIMARY} holds under 10% of training rows', n_tr[str(PRIMARY)] < 0.1 * tot, f"{n_tr[str(PRIMARY)] / tot:.3f}")
    for v, arm, eps, s in jobs():
        d = run_dir(v, arm, eps, s)
        if not os.path.exists(os.path.join(d, 'summary.json')):
            chk(f'variant {v} {run_name(arm, eps)} seed {s}: run complete', False)
            continue
        summ, priv, hist = (load_json(os.path.join(d, f)) for f in ('summary.json', 'privacy.json', 'history.json'))
        ok = True
        for pc in priv['per_client']:
            acc = RDPAccountant()
            acc.history = [(pc['sigma'], pc['q'], pc['steps'])]
            e = float(acc.get_epsilon(delta=DELTA))
            ok &= e <= eps + 1e-9 and abs(e - pc['epsilon']) < 1e-6
        ok &= summ['max_grad_norm'] == CLIP and summ['delta'] == DELTA and summ['rounds'] == ARMS[arm]['rounds']
        ok &= summ.get('holdout_scored') is False and not os.path.exists(os.path.join(d, 'holdout.json'))
        ok &= all(h.get('secure_aggregation') and int(h['secure_aggregation']['clipped_values']) == 0 for h in hist['history'][1:])
        chk(f'variant {v} {run_name(arm, eps)} seed {s}: epsilon <= {eps:g} recomputed, C = 1, frozen rounds, secure aggregation, no test output', ok,
            f"eps max {priv['dp_sgd_epsilon_max']:.4f}")
    for v in VARIANTS:
        chk(f'variant {v}: scores stored for every seed', all(os.path.exists(os.path.join(OUT, f'variant_{v}', 'scores', f'seed_{s}.npz')) for s in SEEDS)
            and os.path.exists(os.path.join(OUT, f'variant_{v}', 'scores', 'localbin.npz')))
    failed = [r for r in rows if not r['ok']]
    save_json(os.path.join(OUT, 'VERIFICATION.json'), {'checks': rows, 'failed': failed})
    print(f'{len(rows) - len(failed)}/{len(rows)} checks passed')
    sys.exit(1 if failed else 0)


# --------------------------------------------------------------------------- analysis

def analyse(args):
    V = load_json(os.path.join(OUT, 'VERIFICATION.json'))
    if V['failed']:
        raise SystemExit('verification has failed checks; fix them before reading results')
    if os.path.exists(os.path.join(OUT, 'results.json')) or os.path.exists(os.path.join(OUT, 'SEALED_READ.json')):
        raise SystemExit('the sealed labels have already been read once; the analysis is not run again')
    reads = os.path.join(OUT, 'SEALED_READ.json')
    log_ = load_json(reads) if os.path.exists(reads) else {'reads': []}
    log_['reads'].append(time.strftime('%Y-%m-%d %H:%M:%S'))
    save_json(reads, log_)
    level = 1 - ALPHA / len(VARIANTS)
    R = {'primary': {}, 'descriptive': {}, 'interval_level': level, 'min_gain': MIN_GAIN}
    f4 = lambda x: f'{x:.4f}'
    cc = lambda r: f"{r['mean']:+.4f} ({r['wins']} / {r['losses']}, p {r['sign_flip_p']:.4f})"
    summarise = lambda d: {'per_seed': d, 'mean': float(np.mean(d)), 'wins': int(np.sum(np.array(d) > 0)),
                           'losses': int(np.sum(np.array(d) < 0)), 'sign_flip_p': bs.fb.sign_flip_p(d)}
    per_variant = {}
    for v in VARIANTS:
        Y = {b: sealed_labels_replication(v, b) for b in BANKS}
        W = {b: int(Y[b].sum()) for b in BANKS}
        y_all = np.concatenate([Y[b] for b in BANKS])
        own_bin = np.load(os.path.join(OUT, f'variant_{v}', 'scores', 'localbin.npz'))
        Z = {s: np.load(os.path.join(OUT, f'variant_{v}', 'scores', f'seed_{s}.npz')) for s in SEEDS}
        sc = lambda key, s, b: own_bin[f'eval_b{b}'] if key == 'local_bin' else Z[s][f'{key}_b{b}']
        cat = lambda key, s, rows=None: np.concatenate([sc(key, s, b) if rows is None else sc(key, s, b)[rows[b]] for b in BANKS])
        ap = lambda key, s, b: float(AP(Y[b], sc(key, s, b)))
        pooled = lambda key, s: float(AP(y_all, cat(key, s)))
        F, FB, RAW = run_name('fed', EPS), run_name('fedbin', EPS), run_name('fedlr_raw', EPS)
        strata = {b: [np.flatnonzero(Y[b] == k) for k in (0, 1)] for b in BANKS}

        def pooled_contrast(a, k, seed0):
            res = summarise([pooled(a, s) - pooled(k, s) for s in SEEDS])
            rng, boots = np.random.default_rng(seed0), []
            for _ in range(N_BOOT):
                seeds = rng.choice(SEEDS, len(SEEDS))
                rows = {b: np.concatenate([rng.choice(ix, len(ix)) for ix in strata[b]]) for b in BANKS}
                yb = np.concatenate([Y[b][rows[b]] for b in BANKS])
                boots.append(np.mean([AP(yb, cat(a, s, rows)) - AP(yb, cat(k, s, rows)) for s in seeds]))
            res['interval'] = [float(np.quantile(boots, (1 - level) / 2)), float(np.quantile(boots, 1 - (1 - level) / 2))]
            return res

        r = pooled_contrast(FB, F, 20261227)
        weighted = float(np.mean([sum(W[b] * (ap(FB, s, b) - ap(F, s, b)) for b in BANKS) / sum(W.values()) for s in SEEDS]))
        mp = lambda key: float(np.mean([pooled(key, s) for s in SEEDS]))
        r['guards'] = {'above_unbinned_control': mp(FB) > mp(RAW), 'fraud_weighted_per_bank_gain_at_least_minimum': weighted >= MIN_GAIN}
        r['fraud_weighted_per_bank_gain'] = weighted
        R['primary'][f'B1_variant_{v}'] = r
        keys = [F, RAW, FB, 'ebm_merged', 'local_np', 'local_bin', 'pooled_tree']
        k_all = int(np.floor(0.02 * len(y_all)))
        top = lambda key: float(np.mean([y_all[np.argsort(-cat(key, s), kind='stable')[:k_all]].sum() for s in SEEDS]))
        desc = {'sealed_frauds': W, 'sealed_rows': {b: int(len(Y[b])) for b in BANKS}, 'alerts_top2pct': k_all,
                'pooled_ap': {k: mp(k) for k in (F, RAW, FB, 'ebm_merged', 'pooled_tree')},
                'pooled_frauds_top2pct': {k: top(k) for k in (F, RAW, FB, 'ebm_merged', 'pooled_tree')},
                'per_bank_ap': {k: {b: float(np.mean([ap(k, s, b) for s in SEEDS])) for b in BANKS} for k in keys},
                'binned_vs_unbinned_pooled': pooled_contrast(FB, RAW, 20261228),
                'binned_vs_merged_ebm_pooled': summarise([pooled(FB, s) - pooled('ebm_merged', s) for s in SEEDS]),
                'binned_vs_benchmark_per_bank': {b: summarise([ap(FB, s, b) - ap(F, s, b) for s in SEEDS]) for b in BANKS},
                'binned_vs_own_model_per_bank': {b: summarise([ap(FB, s, b) - ap('local_np', s, b) for s in SEEDS]) for b in BANKS},
                'binned_vs_own_binned_model_per_bank': {b: summarise([ap(FB, s, b) - ap('local_bin', s, b) for s in SEEDS]) for b in BANKS},
                'pooled_tree_vs_binned_pooled': summarise([pooled('pooled_tree', s) - pooled(FB, s) for s in SEEDS])}
        if v == CURVE_VARIANT:
            curve = {}
            for e in (CURVE_EPS[0], EPS, CURVE_EPS[1]):
                ss = CURVE_SEEDS
                curve[f'{e:g}'] = {arm: {'pooled_ap': float(np.mean([pooled(run_name(arm, e), s) for s in ss])),
                                         'frauds_top2pct': float(np.mean([y_all[np.argsort(-cat(run_name(arm, e), s), kind='stable')[:k_all]].sum() for s in ss]))}
                                   for arm in CURVE_ARMS}
                curve[f'{e:g}']['gain'] = summarise([pooled(run_name('fedbin', e), s) - pooled(run_name('fed', e), s) for s in ss])
            desc['privacy_curve_seeds_3_to_7'] = curve
        vals = [load_json(os.path.join(OUT, f'variant_{v}', 'scores', f'seed_{s}.json'))['pooled_validation_ap'] for s in SEEDS]
        base_runs = {F: os.path.join('results', 'final', 'protocol_baf', 'federated', 'fed_fraud_mlp_b1024_lr0.003_r40'),
                     FB: os.path.join('results', 'final', 'protocol_baf_binned', 'federated', 'fedbin32_b1024_lr0.003_r20'),
                     RAW: os.path.join('results', 'final', 'protocol_baf_binned', 'federated', 'fedlr_raw_b1024_lr0.003_r20')}
        desc['validation_carry_over'] = {k: {'variant_month5_pooled_ap': float(np.mean([x[k] for x in vals])),
                                             'base_month5_pooled_ap': float(np.mean([load_json(os.path.join(base_runs[k], f'seed_{s}', 'summary.json'))['final_validation_auc_pr'] for s in BASE_SEEDS]))}
                                         for k in (F, FB, RAW)}
        R['descriptive'][f'variant_{v}'] = desc
        per_variant[v] = desc
    hp = bs.fb.holm([R['primary'][k]['sign_flip_p'] for k in R['primary']])
    for i, k in enumerate(R['primary']):
        r = R['primary'][k]
        r['holm_p'] = hp[i]
        ok = r['mean'] >= MIN_GAIN and hp[i] <= ALPHA and r['interval'][0] > 0 and all(r['guards'].values())
        r['reading'] = 'positive' if ok else ('no gain' if r['interval'][1] < MIN_GAIN else 'inconclusive')
    n_pos = sum(R['primary'][k]['reading'] == 'positive' for k in R['primary'])
    R['verdict'] = ('held on both variants' if n_pos == len(VARIANTS) else 'held on one variant' if n_pos else 'did not hold')
    save_json(os.path.join(OUT, 'results.json'), R)
    L = ['# Replication on data not previously scored (same generator as Base): results', '',
         f"Seeds 3 to 12, every setting frozen from the Base studies. Test windows: months 6 and 7 of Variants I and II, with every row "
         f"whose model inputs duplicate a Base row removed. {len(V['checks'])}/{len(V['checks'])} verification checks passed. The variants come "
         "from the same generator as Base, so this shows whether the result survives a fresh sample, not whether it holds beyond this generator.", '',
         f"**Verdict: {R['verdict']}.**", '',
         f"| Contrast | Mean pooled-AP gain | Minimum | Wins / losses | Sign-flip p | Holm p | {100 * level:.1f}% row-level interval | Guards | Reading |",
         '|---|---|---|---|---|---|---|---|---|']
    for k, r in R['primary'].items():
        L.append(f"| {k.replace('_', ' ')}: binned federation minus benchmark | {r['mean']:+.4f} | {MIN_GAIN} | {r['wins']} / {r['losses']} | "
                 f"{r['sign_flip_p']:.4f} | {r['holm_p']:.4f} | [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | "
                 f"{'all hold' if all(r['guards'].values()) else 'not all hold'} | {r['reading']} |")
    for v, desc in per_variant.items():
        F, FB, RAW = run_name('fed', EPS), run_name('fedbin', EPS), run_name('fedlr_raw', EPS)
        L += ['', f'## Variant {v} (descriptive)', '',
              f"Test rows {sum(desc['sealed_rows'].values()):,}, frauds {sum(desc['sealed_frauds'].values()):,}; the top 2% is {desc['alerts_top2pct']:,} alerts.", '',
              '| One shared model for all banks | Privacy | Pooled AP | Frauds in the top 2% |', '|---|---|---|---|']
        for k, lab, pr in ((F, 'Benchmark DP-FedAvg', 'ε ≤ 3'), (RAW, 'Logistic regression, unbinned, same schedule', 'ε ≤ 3'),
                           ('ebm_merged', 'Merged DP-EBM', 'ε = 3'), (FB, '**Binned federation**', 'ε ≤ 3'),
                           ('pooled_tree', 'Pooled trees (ceiling)', 'none')):
            L.append(f"| {lab} | {pr} | {f4(desc['pooled_ap'][k])} | {desc['pooled_frauds_top2pct'][k]:.1f} |")
        L += ['', '| Bank | Test frauds | Benchmark | Binned federation | Own trees, no noise | Own binned model, no noise | Pooled trees |', '|---|---|---|---|---|---|---|']
        for b in BANKS:
            pb = desc['per_bank_ap']
            L.append(f"| {b}{' small' if b in SMALL else ''} | {desc['sealed_frauds'][b]} | {f4(pb[F][b])} | {f4(pb[FB][b])} | {f4(pb['local_np'][b])} | {f4(pb['local_bin'][b])} | {f4(pb['pooled_tree'][b])} |")
        bu = desc['binned_vs_unbinned_pooled']
        L += ['', '| Arm | Pooled validation AP, variant month 5 | Pooled validation AP, Base month 5 |', '|---|---|---|']
        L += [f"| {k} | {f4(x['variant_month5_pooled_ap'])} | {f4(x['base_month5_pooled_ap'])} |" for k, x in desc['validation_carry_over'].items()]
        L += ['', f"- Second benchmark (descriptive, same interval): binned minus unbinned logistic regression at the same schedule, pooled {cc(bu)}, "
              f"{100 * level:.1f}% interval [{bu['interval'][0]:+.4f}, {bu['interval'][1]:+.4f}]. Binned minus merged DP-EBM: {cc(desc['binned_vs_merged_ebm_pooled'])}. "
              f"Pooled trees minus binned: {cc(desc['pooled_tree_vs_binned_pooled'])}.",
              '- Binned minus benchmark, per bank: ' + '; '.join(f"bank {b} {cc(desc['binned_vs_benchmark_per_bank'][b])}" for b in BANKS) + '.',
              f"- Bank {PRIMARY}: binned federation minus own trees {cc(desc['binned_vs_own_model_per_bank'][PRIMARY])}; minus own binned model {cc(desc['binned_vs_own_binned_model_per_bank'][PRIMARY])}."]
        if 'privacy_curve_seeds_3_to_7' in desc:
            L += ['', '### Privacy and accuracy, Variant I, seeds 3 to 7 (descriptive; no trend is interpreted: the schedules were tuned at ε = 3 and differ in rounds)', '',
                  '| ε | Benchmark pooled AP | Unbinned LR pooled AP | Binned pooled AP | Binned minus benchmark (wins / losses) | Frauds in top 2%: benchmark / unbinned / binned |', '|---|---|---|---|---|---|']
            for e, row in desc['privacy_curve_seeds_3_to_7'].items():
                L.append(f"| {e} | {f4(row['fed']['pooled_ap'])} | {f4(row['fedlr_raw']['pooled_ap'])} | {f4(row['fedbin']['pooled_ap'])} | {row['gain']['mean']:+.4f} ({row['gain']['wins']} / {row['gain']['losses']}) | "
                         f"{row['fed']['frauds_top2pct']:.1f} / {row['fedlr_raw']['frauds_top2pct']:.1f} / {row['fedbin']['frauds_top2pct']:.1f} |")
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['prepare', 'queue', 'run', 'score', 'verify', 'analyse'])
    ap_.add_argument('--variant', choices=list(VARIANTS))
    ap_.add_argument('--arm', choices=list(ARMS))
    ap_.add_argument('--eps', type=float, default=EPS)
    ap_.add_argument('--seed', type=int)
    a = ap_.parse_args()
    torch.set_num_threads(1)
    {'prepare': prepare, 'queue': queue, 'run': run, 'score': score, 'verify': verify, 'analyse': analyse}[a.command](a)
