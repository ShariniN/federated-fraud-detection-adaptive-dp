# -*- coding: utf-8 -*-
"""Binned private federation (FedBin) on the Bank Account Fraud banks.

Protocol: results/final/protocol_baf_binned/PROTOCOL.md (recorded before the sealed test window of
experiments/baf_study.py was opened by anything).

The method. Each continuous input, already transformed and clipped to [-5, 5], is one-hot encoded
into equal-width bins over that range. The bin edges are fixed constants. A logistic regression on
these indicators (an additive model: one step function per input) is trained with the same
DP-FedAvg and secure aggregation as the benchmark, at the same privacy budget.

    python experiments/baf_binned.py prepare                       # binned copies of the training/validation folds
    python experiments/baf_binned.py fed --config K --seeds 0-2    # grid, validation only
    python experiments/baf_binned.py choose
    python experiments/baf_binned.py fed --seeds 3-12              # the chosen configuration
    python experiments/baf_binned.py fed --seeds 3-12 --noprivacy  # the same schedule without privacy (a ceiling)
    python experiments/baf_binned.py fed --seeds 3-12 --raw        # the same schedule on the 51 unbinned inputs (ablation)
    python experiments/baf_binned.py score                         # seeds 3-12: store scores on the sealed rows
    python experiments/baf_binned.py verify
    python experiments/baf_binned.py analyse                       # opens the sealed labels; after baf_study.py analyse

The benchmark's and the banks' own models' scores are read from the stored outputs of
experiments/baf_study.py (same banks, folds and seeds), so every comparison is paired.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import baf_study as bs                                                          # noqa: E402  (sets the working folder)

import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402
from opacus.accountants import RDPAccountant                                    # noqa: E402
from sklearn.linear_model import LogisticRegression                             # noqa: E402
from sklearn.metrics import average_precision_score as AP                       # noqa: E402

from src.dp.accountant import calibrate_sigma, opacus_sample_rate               # noqa: E402
from src.federated.simulation import load_global_model                          # noqa: E402
from src.models import get_model                                                # noqa: E402
from src.training import train_epochs                                           # noqa: E402
from src.utils import set_seed                                                  # noqa: E402

OUT = os.environ.get('BAF_BINNED_OUT', os.path.join('results', 'final', 'protocol_baf_binned'))
BASE = os.environ.get('BAF_OUT', os.path.join('results', 'final', 'protocol_baf'))     # stored outputs of baf_study.py
N_CONT = len(bs.bp.CONTINUOUS)
LO, HI = -bs.bp.CLIP, bs.bp.CLIP
BINS = (16, 32, 64)
GRID = [dict(bins=k, batch=1024, lr=lr, rounds=r) for k in BINS for lr in (3e-3, 1e-2) for r in (20, 40)]
LOCAL_C = (0.01, 0.1, 1.0, 10.0)                                   # the bank's own binned model: L2 strengths tried
BANKS, SMALL, PRIMARY = bs.BANKS, bs.SMALL, bs.PRIMARY
SEL_SEEDS, CONF_SEEDS = bs.SEL_SEEDS, bs.CONF_SEEDS
EPS, DELTA, CLIP = bs.EPS, bs.DELTA, bs.CLIP
MIN_GAIN = {'B1_binned_vs_benchmark_pooled': 0.02, 'B2_binned_vs_own_model': 0.015, 'B3_blend_vs_own_model': 0.015}
FAMILY = 6                                                         # confirmatory contrasts sharing the test window (3 + 3)
N_BOOT, ALPHA = 2000, 0.05
save_json, load_json, log, logit = bs.save_json, bs.load_json, bs.log, bs.logit


def binned(X, bins):
    """Fixed equal-width bins over [LO, HI] for each continuous column, one-hot; the other columns unchanged."""
    X = np.asarray(X)
    idx = np.clip(((X[:, :N_CONT] - LO) / (HI - LO) * bins).astype(np.int64), 0, bins - 1)
    out = np.zeros((len(X), N_CONT * bins + X.shape[1] - N_CONT), np.float32)
    out[np.repeat(np.arange(len(X)), N_CONT), (idx + np.arange(N_CONT) * bins).ravel()] = 1.0
    out[:, N_CONT * bins:] = X[:, N_CONT:]
    return out


def dim(bins):
    return N_CONT * bins + bs.DIM - N_CONT


def data_dir(bins):
    return os.path.join('data', 'baf', f'fed_bin{bins}')


def name(c, kind='private'):
    stem = f"b{c['batch']}_lr{c['lr']:g}_r{c['rounds']}"
    return {'private': f"fedbin{c['bins']}_{stem}", 'noprivacy': f"fedbin{c['bins']}_{stem}_noprivacy", 'raw': f'fedlr_raw_{stem}'}[kind]


def run_dir(c, seed, kind='private'):
    return os.path.join(OUT, 'federated', name(c, kind), f'seed_{seed}')


def model_of(c, seed, kind='private'):
    return load_global_model(run_dir(c, seed, kind), bs.DIM if kind == 'raw' else dim(c['bins']), model='lr')


def selection():
    p = os.path.join(OUT, 'selection.json')
    return load_json(p) if os.path.exists(p) else {}


def prepare(args):
    """Binned copies of every bank's training and validation folds. Test and calibration stay empty."""
    for k in BINS:
        if os.path.exists(os.path.join(data_dir(k), 'meta.json')):
            continue
        meta = load_json(os.path.join(bs.DATA, 'meta.json'))
        for b in BANKS:
            s, d = os.path.join(bs.DATA, 'banks', f'bank_{b}'), os.path.join(data_dir(k), 'banks', f'bank_{b}')
            os.makedirs(d, exist_ok=True)
            for fold in ('train', 'validation', 'test', 'calibration'):
                X = np.load(os.path.join(s, f'{fold}_X.npy'), mmap_mode='r')
                np.save(os.path.join(d, f'{fold}_X.npy'), binned(X, k) if len(X) else np.zeros((0, dim(k)), np.float32))
                for suffix in ('y', 'idx'):
                    shutil.copy(os.path.join(s, f'{fold}_{suffix}.npy'), os.path.join(d, f'{fold}_{suffix}.npy'))
        names = meta['feature_names']
        meta.update(n_features=dim(k), representation=f'baf_bin{k}', bins=k, bin_range=[LO, HI],
                    feature_names=[f'{names[i]}__bin{j}' for i in range(N_CONT) for j in range(k)] + names[N_CONT:])
        with open(os.path.join(data_dir(k), 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=1)
        log(f'binned folds written: {data_dir(k)} ({dim(k)} inputs)')


def cfg(c, kind='private'):
    out = bs.fed_cfg(dict(model='lr', batch=c['batch'], lr=c['lr'], rounds=c['rounds']), private=kind != 'noprivacy')
    out['name'], out['protocol'] = name(c, kind), 'baf_binned'
    out['data'] = {'processed_dir': bs.DATA if kind == 'raw' else data_dir(c['bins'])}
    return out


def fed(args):
    """DP-FedAvg with secure aggregation. Reads training and validation folds only."""
    import logging
    from _common import Logger
    from src.federated.flower_engine import run_flower
    write_protocol_json()
    c = GRID[args.config] if args.config is not None else selection()['fedbin']['config']
    kind = 'noprivacy' if args.noprivacy else 'raw' if args.raw else 'private'
    logging.getLogger('flwr').setLevel(logging.WARNING)
    for s in bs.parse_seeds(args.seeds):
        d = run_dir(c, s, kind)
        if os.path.exists(os.path.join(d, 'summary.json')):
            continue
        os.makedirs(d, exist_ok=True)
        lg = Logger(os.path.join(d, 'run.log'))
        summ = run_flower(cfg(c, kind), s, os.path.join(OUT, 'federated'), actors=args.actors, threads=1, log=lg,
                          federated_eval=False, secure_agg=True, audit=False, score_holdout=False)
        lg(f"[{name(c, kind)} seed {s}] validation AP {summ['final_validation_auc_pr']:.4f}")


def choose(args):
    """The same rule as every arm of baf_study.py: fraud-weighted mean validation AP over the small banks, seeds 0-2."""
    w, table = bs.small_weights(), {}
    val = {b: bs.fold(b, 'validation') for b in SMALL}
    for c in GRID:
        per_seed = []
        for s in SEL_SEEDS:
            m = model_of(c, s)
            aps = {b: float(AP(val[b][1], bs.fb.proba(m, binned(val[b][0], c['bins'])))) for b in SMALL}
            per_seed.append(sum(w[b] * aps[b] for b in SMALL) / sum(w.values()))
        table[name(c)] = {'config': c, 'mean_validation_ap': float(np.mean(per_seed)), 'per_seed': per_seed}
    best = max(table.values(), key=lambda v: v['mean_validation_ap'])
    save_json(os.path.join(OUT, 'selection.json'), {'fedbin': best, 'candidates': table})
    log(f"fedbin: {name(best['config'])}  mean small-bank validation AP {best['mean_validation_ap']:.4f}")


def local_bin(bank, bins):
    """Control: the bank's OWN non-private logistic regression on the same bins, L2 strength chosen on its
    validation month. Returns (validation logits, sealed-row logits, chosen C, validation AP)."""
    X, y = bs.fold(bank, 'train')
    Xv, yv = bs.fold(bank, 'validation')
    Xb, Xvb = binned(X, bins), binned(Xv, bins)
    best = None
    for C in LOCAL_C:
        m = LogisticRegression(C=C, max_iter=500).fit(Xb, y)
        ap = float(AP(yv, m.decision_function(Xvb)))
        if best is None or ap > best[0]:
            best = (ap, C, m)
    ap, C, m = best
    return (m.decision_function(Xvb).astype(np.float32), m.decision_function(binned(bs.sealed_features(bank), bins)).astype(np.float32), C, ap)


def local_bin_dp(seed, bank, c):
    """Descriptive: the bank alone with DP-SGD on the binned inputs, at FedBin's schedule and privacy budget."""
    X, y = bs.fold(bank, 'train')
    Xb = binned(X, c['bins'])
    sigma = calibrate_sigma(EPS, DELTA, len(y), c['batch'], c['rounds'])
    set_seed(seed)
    model = get_model('lr', dim(c['bins']))
    acc = RDPAccountant()
    s = seed * 100003 + bank * 1009 + c['rounds'] * 31 + c['batch']
    torch.manual_seed(s)
    stats = train_epochs(model, Xb, y, epochs=c['rounds'], batch_size=c['batch'], lr=c['lr'], sigma=sigma, max_grad_norm=CLIP,
                         accountant=acc, generator=torch.Generator().manual_seed(s))
    info = {'sigma': float(sigma), 'q': float(opacus_sample_rate(len(y), c['batch'])), 'steps': int(stats['steps']),
            'epsilon': float(acc.get_epsilon(delta=DELTA))}
    return logit(bs.fb.proba(model, binned(bs.sealed_features(bank), c['bins']))).astype(np.float32), info


def score(args):
    """Seeds 3-12: every new scorer's logits on each bank's validation and sealed rows.
    Sealed labels are not opened and no metric on sealed rows is computed here."""
    c = selection()['fedbin']['config']
    os.makedirs(os.path.join(OUT, 'scores'), exist_ok=True)
    for b in BANKS:                                         # the own-binned control does not depend on the seed
        base = os.path.join(OUT, 'scores', f'localbin__b{b}')
        if not os.path.exists(base + '.json'):
            v, e, C, ap = local_bin(b, c['bins'])
            np.savez_compressed(base + '.npz', val=v, eval=e)
            save_json(base + '.json', {'bank': b, 'bins': c['bins'], 'C': C, 'validation_ap': ap})
            log(f'own binned model, bank {b}: C {C}, validation AP {ap:.4f}')
    for s in CONF_SEEDS:
        base = os.path.join(OUT, 'scores', f'fedbin__s{s}')
        if os.path.exists(base + '.json'):
            continue
        arrays, val_ap, dp_info = {}, {}, {}
        for kind, tag in (('private', ''), ('noprivacy', 'noprivacy_'), ('raw', 'raw_')):
            m = model_of(c, s, kind)
            prep = (lambda X: np.asarray(X)) if kind == 'raw' else (lambda X: binned(X, c['bins']))
            for b in BANKS:
                Xv, yv = bs.fold(b, 'validation')
                arrays[f'val_{tag}b{b}'] = logit(bs.fb.proba(m, prep(Xv))).astype(np.float32)
                arrays[f'eval_{tag}b{b}'] = logit(bs.fb.proba(m, prep(bs.sealed_features(b)))).astype(np.float32)
                if kind == 'private':
                    val_ap[b] = float(AP(yv, arrays[f'val_b{b}']))
        for b in SMALL:
            arrays[f'eval_localdp_b{b}'], dp_info[b] = local_bin_dp(s, b, c)
        np.savez_compressed(base + '.npz', **arrays)
        save_json(base + '.json', {'seed': s, 'config': c, 'validation_ap': val_ap, 'local_dp': dp_info})
        log(f'score seed {s}: validation AP ' + ', '.join(f'bank {b} {v:.4f}' for b, v in val_ap.items()))


# --------------------------------------------------------------------------- protocol record and checks

def script_sha(path=None):
    with open(path or os.path.abspath(__file__), 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()


def write_protocol_json():
    path = os.path.join(OUT, 'protocol.json')
    if os.path.exists(path):
        return
    from _common import code_fingerprint
    save_json(path, {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': script_sha(),
                     'baf_study_sha256': script_sha(bs.__file__), 'training_code_sha256': code_fingerprint()[0],
                     'folds_sha256': bs.folds_fingerprint(), 'grid': GRID, 'bins': BINS, 'bin_range': [LO, HI],
                     'local_C': LOCAL_C, 'epsilon': EPS, 'delta': DELTA, 'max_grad_norm': CLIP, 'selection_seeds': SEL_SEEDS,
                     'confirmation_seeds': CONF_SEEDS, 'primary_bank': PRIMARY, 'min_gain': MIN_GAIN, 'alpha': ALPHA,
                     'family': FAMILY, 'bootstrap': N_BOOT})


def sealed_labels_binned(bank):
    """Labels of months 6-7. Called by `analyse` only."""
    return np.load(os.path.join(bs.SEALED, 'labels', f'bank_{bank}_eval_y.npy'))


def label_readers():
    """Functions of this file that call sealed_labels_binned or bs.sealed_labels, from its syntax tree."""
    import ast
    tree = ast.parse(open(os.path.abspath(__file__), encoding='utf-8').read())
    out = set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and (getattr(n.func, 'id', None) == 'sealed_labels_binned'
                                            or getattr(n.func, 'attr', None) == 'sealed_labels'):
                out.add(fn.name)
    return sorted(out)


def score_files():
    return ([os.path.join(OUT, 'scores', f'fedbin__s{s}.npz') for s in CONF_SEEDS]
            + [os.path.join(OUT, 'scores', f'localbin__b{b}.npz') for b in BANKS])


def scored_before_any_read():
    """True if no sealed label had been read (by either study) when the last of this study's scores was stored."""
    if not all(os.path.exists(p) for p in score_files()):
        return False
    last = max(os.path.getmtime(p) for p in score_files())
    for d in (BASE, OUT):
        p = os.path.join(d, 'SEALED_READ.json')
        if os.path.exists(p):
            first = time.mktime(time.strptime(load_json(p)['reads'][0], '%Y-%m-%d %H:%M:%S'))
            if first < last:
                return False
    return True


def verify(args):
    from _common import code_fingerprint
    P = load_json(os.path.join(OUT, 'protocol.json'))
    c = selection()['fedbin']['config']
    rows = []

    def chk(label, ok, detail=''):
        rows.append({'check': label, 'ok': bool(ok), 'detail': str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f'  ({detail})' if detail else ''))

    chk('fold hash equals the protocol', bs.folds_fingerprint() == P['folds_sha256'])
    chk('script unchanged since the first run', script_sha() == P['script_sha256'], script_sha()[:12])
    chk('baf_study.py unchanged since the first run', script_sha(bs.__file__) == P['baf_study_sha256'])
    chk('training code unchanged since the first run', code_fingerprint()[0] == P['training_code_sha256'])
    chk('sealed labels are opened by the analysis only', label_readers() == ['analyse'], label_readers())
    chk('no result of this analysis existed before this verification', not os.path.exists(os.path.join(OUT, 'results.json')))
    chk('every score of this study was stored before any sealed label was read by either study', scored_before_any_read())
    BV = load_json(os.path.join(BASE, 'VERIFICATION.json'))
    chk('the benchmark study passed its own verification', not BV['failed'], f"{len(BV['checks'])} checks")
    ok_rows, ok_bin = True, True
    for b in BANKS:
        for f in ('train', 'validation'):
            src, dst = os.path.join(bs.DATA, 'banks', f'bank_{b}'), os.path.join(data_dir(c['bins']), 'banks', f'bank_{b}')
            ok_rows &= all(np.array_equal(np.load(os.path.join(dst, f'{f}_{k}.npy')), np.load(os.path.join(src, f'{f}_{k}.npy'))) for k in ('idx', 'y'))
            raw, got = np.load(os.path.join(src, f'{f}_X.npy'), mmap_mode='r'), np.load(os.path.join(dst, f'{f}_X.npy'), mmap_mode='r')
            for lo in range(0, len(raw), 20000):            # every row, in chunks
                B = np.asarray(got[lo:lo + 20000])
                ok_bin &= np.array_equal(B, binned(raw[lo:lo + 20000], c['bins'])) and bool((B[:, :N_CONT * c['bins']].sum(1) == N_CONT).all())
        ok_bin &= len(np.load(os.path.join(data_dir(c['bins']), 'banks', f'bank_{b}', 'test_y.npy'))) == 0
    chk('binned folds hold the same rows and labels as the benchmark folds', ok_rows)
    chk('every binned input row equals the fixed-bin transform of the benchmark row, one bin per continuous column', ok_bin)
    for s in CONF_SEEDS:
        for kind in ('private', 'raw'):
            d = run_dir(c, s, kind)
            if not os.path.exists(os.path.join(d, 'summary.json')):
                chk(f'seed {s}: {kind} federated run complete', False)
                continue
            summ, priv, hist = (load_json(os.path.join(d, f)) for f in ('summary.json', 'privacy.json', 'history.json'))
            ok_eps = True
            for pc in priv['per_client']:
                acc = RDPAccountant()
                acc.history = [(pc['sigma'], pc['q'], pc['steps'])]
                e = float(acc.get_epsilon(delta=DELTA))
                ok_eps &= e <= EPS + 1e-9 and abs(e - pc['epsilon']) < 1e-6
            chk(f"seed {s}, {kind}: epsilon recomputed <= 3 at every bank, C = 1, delta = 1e-7, {c['rounds']} rounds",
                ok_eps and summ['max_grad_norm'] == CLIP and summ['delta'] == DELTA and summ['rounds'] == c['rounds'],
                f"eps max {priv['dp_sgd_epsilon_max']:.4f}")
            chk(f'seed {s}, {kind}: run never scored a test period', summ.get('holdout_scored') is False
                and not os.path.exists(os.path.join(d, 'holdout.json')) and not os.path.exists(os.path.join(d, 'local_eval.json')))
            sa_rounds = [h.get('secure_aggregation') for h in hist['history'][1:]]
            chk(f'seed {s}, {kind}: secure aggregation on in every round with no value clipped',
                all(r and int(r['clipped_values']) == 0 for r in sa_rounds))
        p = os.path.join(OUT, 'scores', f'fedbin__s{s}.json')
        chk(f'seed {s}: scores stored, the non-private ceiling run exists, and the bank-alone private runs stayed within epsilon 3',
            os.path.exists(p) and os.path.exists(os.path.join(run_dir(c, s, 'noprivacy'), 'summary.json'))
            and all(v['epsilon'] <= EPS + 1e-9 for v in load_json(p)['local_dp'].values()))
        chk(f'seed {s}: benchmark, own-model and DP-EBM scores of the same seed exist for every bank',
            all(os.path.exists(os.path.join(BASE, 'scores', bs.job_name('pers', b, s) + '.npz')) for b in BANKS)
            and os.path.exists(os.path.join(BASE, 'scores', bs.job_name('ebm', 'all', s) + '.npz')))
    chk('the own binned control is stored for every bank', all(os.path.exists(os.path.join(OUT, 'scores', f'localbin__b{b}.json')) for b in BANKS))
    failed = [r for r in rows if not r['ok']]
    save_json(os.path.join(OUT, 'VERIFICATION.json'), {'checks': rows, 'failed': failed})
    print(f'{len(rows) - len(failed)}/{len(rows)} checks passed')
    sys.exit(1 if failed else 0)


# --------------------------------------------------------------------------- analysis

def analyse(args):
    V = load_json(os.path.join(OUT, 'VERIFICATION.json'))
    if V['failed']:
        raise SystemExit('verification has failed checks; fix them before reading results')
    if not os.path.exists(os.path.join(BASE, 'results.json')):
        raise SystemExit('run `baf_study.py analyse` first: the six confirmatory contrasts are adjusted together')
    if not os.path.exists(os.path.join(OUT, 'SEALED_READ.json')) and not scored_before_any_read():
        raise SystemExit('a score of this study was stored after a sealed label had been read')
    c = selection()['fedbin']['config']
    Y = {b: sealed_labels_binned(b) for b in BANKS}
    reads = os.path.join(OUT, 'SEALED_READ.json')
    log_ = load_json(reads) if os.path.exists(reads) else {'reads': []}
    log_['reads'].append(time.strftime('%Y-%m-%d %H:%M:%S'))
    save_json(reads, log_)
    S = {}
    put = lambda arm, s, b, v: S.setdefault(arm, {}).setdefault(s, {}).__setitem__(b, v)
    own_bin = {b: np.load(os.path.join(OUT, 'scores', f'localbin__b{b}.npz'))['eval'] for b in BANKS}
    for s in CONF_SEEDS:
        zb = np.load(os.path.join(OUT, 'scores', f'fedbin__s{s}.npz'))
        zc = np.load(os.path.join(BASE, 'scores', bs.job_name('ceiling', 'all', s) + '.npz'))
        ze = np.load(os.path.join(BASE, 'scores', bs.job_name('ebm', 'all', s) + '.npz'))
        for b in BANKS:
            z = np.load(os.path.join(BASE, 'scores', bs.job_name('pers', b, s) + '.npz'))
            put('fed', s, b, z['eval_fed'])
            put('local_np', s, b, z['eval_local_np'])
            put('blend', s, b, z['eval_blend'])
            put('fedbin', s, b, zb[f'eval_b{b}'])
            put('fedbin_noprivacy', s, b, zb[f'eval_noprivacy_b{b}'])
            put('fedlr_raw', s, b, zb[f'eval_raw_b{b}'])
            put('blend_bin', s, b, 0.5 * (zb[f'eval_b{b}'] + z['eval_local_np']))
            put('local_bin', s, b, own_bin[b])
            put('own_blend', s, b, 0.5 * (own_bin[b] + z['eval_local_np']))
            put('pooled_tree', s, b, zc[f'eval_pooled_tree_b{b}'])
            put('ebm_merged', s, b, ze[f'eval_merged_b{b}'])
        for b in SMALL:
            put('local_bin_dp', s, b, zb[f'eval_localdp_b{b}'])
    cat = lambda arm, s, rows=None: np.concatenate([S[arm][s][b] if rows is None else S[arm][s][b][rows[b]] for b in BANKS])
    y_all = np.concatenate([Y[b] for b in BANKS])
    W = {b: int(Y[b].sum()) for b in BANKS}
    ap = lambda arm, s, b: float(AP(Y[b], S[arm][s][b]))
    pooled = lambda arm, s: float(AP(y_all, cat(arm, s)))
    mean_ap = lambda arm, b: float(np.mean([ap(arm, s, b) for s in CONF_SEEDS]))
    mean_pooled = lambda arm: float(np.mean([pooled(arm, s) for s in CONF_SEEDS]))
    level = 1 - ALPHA / FAMILY
    strata = {b: [np.flatnonzero(Y[b] == k) for k in (0, 1)] for b in BANKS}

    def summarise(d):
        return {'per_seed': d, 'mean': float(np.mean(d)), 'wins': int(np.sum(np.array(d) > 0)),
                'losses': int(np.sum(np.array(d) < 0)), 'sign_flip_p': bs.fb.sign_flip_p(d)}

    def contrast_bank(a, k, b, boot=False):
        res = summarise([ap(a, s, b) - ap(k, s, b) for s in CONF_SEEDS])
        if boot:
            rng, boots = np.random.default_rng(20261226), []
            for _ in range(N_BOOT):
                seeds = rng.choice(CONF_SEEDS, len(CONF_SEEDS))
                r = np.concatenate([rng.choice(ix, len(ix)) for ix in strata[b]])
                boots.append(np.mean([AP(Y[b][r], S[a][s][b][r]) - AP(Y[b][r], S[k][s][b][r]) for s in seeds]))
            res['interval'] = [float(np.quantile(boots, (1 - level) / 2)), float(np.quantile(boots, 1 - (1 - level) / 2))]
        return res

    def contrast_pooled(a, k, boot=False):
        res = summarise([pooled(a, s) - pooled(k, s) for s in CONF_SEEDS])
        if boot:                                            # rows resampled within bank and class, nested over seeds
            rng, boots = np.random.default_rng(20261227), []
            for _ in range(N_BOOT):
                seeds = rng.choice(CONF_SEEDS, len(CONF_SEEDS))
                rows = {b: np.concatenate([rng.choice(ix, len(ix)) for ix in strata[b]]) for b in BANKS}
                yb = np.concatenate([Y[b][rows[b]] for b in BANKS])
                boots.append(np.mean([AP(yb, cat(a, s, rows)) - AP(yb, cat(k, s, rows)) for s in seeds]))
            res['interval'] = [float(np.quantile(boots, (1 - level) / 2)), float(np.quantile(boots, 1 - (1 - level) / 2))]
        return res

    weighted = lambda a, k: float(np.mean([sum(W[b] * (ap(a, s, b) - ap(k, s, b)) for b in BANKS) / sum(W.values()) for s in CONF_SEEDS]))
    prim = {'B1_binned_vs_benchmark_pooled': contrast_pooled('fedbin', 'fed', boot=True),
            'B2_binned_vs_own_model': contrast_bank('fedbin', 'local_np', PRIMARY, boot=True),
            'B3_blend_vs_own_model': contrast_bank('blend_bin', 'local_np', PRIMARY, boot=True)}
    base_prim = load_json(os.path.join(BASE, 'results.json'))['primary']
    keys6 = list(base_prim) + list(prim)
    h6 = bs.fb.holm([base_prim[k]['sign_flip_p'] for k in base_prim] + [prim[k]['sign_flip_p'] for k in prim])
    holm6 = dict(zip(keys6, h6))
    guards = {'B1_binned_vs_benchmark_pooled': {
                  'above_logistic_regression_on_unbinned_inputs_same_schedule': mean_pooled('fedbin') > mean_pooled('fedlr_raw'),
                  'fraud_weighted_per_bank_gain_at_least_minimum': weighted('fedbin', 'fed') >= MIN_GAIN['B1_binned_vs_benchmark_pooled']},
              'B2_binned_vs_own_model': {'above_the_banks_own_binned_model': mean_ap('fedbin', PRIMARY) > mean_ap('local_bin', PRIMARY)},
              'B3_blend_vs_own_model': {'above_binned_federation_alone': mean_ap('blend_bin', PRIMARY) > mean_ap('fedbin', PRIMARY),
                                        'above_blend_of_the_banks_two_own_models': mean_ap('blend_bin', PRIMARY) > mean_ap('own_blend', PRIMARY)}}
    for k, r in prim.items():
        r['holm_p'], r['min_gain'], r['interval_level'], r['guards'] = holm6[k], MIN_GAIN[k], level, guards[k]
        ok = r['mean'] >= MIN_GAIN[k] and r['holm_p'] <= ALPHA and r['interval'][0] > 0 and all(guards[k].values())
        r['reading'] = 'positive' if ok else ('no gain' if r['interval'][1] < MIN_GAIN[k] else 'inconclusive')
    arms = ('fed', 'fedlr_raw', 'fedbin', 'fedbin_noprivacy', 'local_np', 'local_bin', 'blend', 'blend_bin', 'own_blend', 'ebm_merged', 'pooled_tree')
    stats = lambda a, b: {'mean_ap': mean_ap(a, b), 'sd': float(np.std([ap(a, s, b) for s in CONF_SEEDS], ddof=1)),
                          'mean_frauds_top2pct': float(np.mean([bs.fb.top_frauds(Y[b], S[a][s][b]) for s in CONF_SEEDS])),
                          'mean_tpr_at_5pct_fpr': float(np.mean([bs.tpr_at_fpr(Y[b], S[a][s][b]) for s in CONF_SEEDS]))}
    per_bank = {a: {b: stats(a, b) for b in BANKS} for a in arms}
    per_bank['local_bin_dp'] = {b: stats('local_bin_dp', b) for b in SMALL}
    k_all = int(np.floor(0.02 * len(y_all)))
    top_all = lambda arm: float(np.mean([y_all[np.argsort(-cat(arm, s), kind='stable')[:k_all]].sum() for s in CONF_SEEDS]))
    shared = ('fed', 'fedlr_raw', 'fedbin', 'fedbin_noprivacy', 'ebm_merged', 'pooled_tree')      # one model for all banks
    desc = {'per_bank': per_bank, 'pooled_ap': {a: mean_pooled(a) for a in shared},
            'pooled_frauds_top2pct': {a: top_all(a) for a in shared}, 'pooled_alerts_top2pct': k_all,
            'fraud_weighted_per_bank_gain_binned_vs_benchmark': weighted('fedbin', 'fed'),
            'binned_vs_unbinned_same_schedule_pooled': contrast_pooled('fedbin', 'fedlr_raw'),
            'binned_vs_merged_dp_ebm_pooled': contrast_pooled('fedbin', 'ebm_merged'),
            'binned_vs_benchmark_per_bank': {b: contrast_bank('fedbin', 'fed', b) for b in BANKS},
            'binned_vs_own_model_per_bank': {b: contrast_bank('fedbin', 'local_np', b) for b in BANKS},
            'binned_vs_own_binned_model_per_bank': {b: contrast_bank('fedbin', 'local_bin', b) for b in BANKS},
            'binned_vs_alone_private_binned_small': {b: contrast_bank('fedbin', 'local_bin_dp', b) for b in SMALL},
            'blend_vs_own_model_per_bank': {b: contrast_bank('blend_bin', 'local_np', b) for b in BANKS},
            'blend_vs_blend_of_own_models_per_bank': {b: contrast_bank('blend_bin', 'own_blend', b) for b in BANKS},
            'blend_with_binned_vs_blend_with_benchmark_per_bank': {b: contrast_bank('blend_bin', 'blend', b) for b in BANKS},
            'cost_of_privacy_per_bank': {b: contrast_bank('fedbin_noprivacy', 'fedbin', b) for b in BANKS},
            'pooled_tree_vs_binned_per_bank': {b: contrast_bank('pooled_tree', 'fedbin', b) for b in BANKS}}
    R = {'sealed_frauds': W, 'primary_bank': PRIMARY, 'selected': c,
         'benchmark': load_json(os.path.join(BASE, 'selection.json'))['fed']['config'], 'alpha': ALPHA, 'family': FAMILY,
         'holm_over_six': holm6, 'primary': prim, 'descriptive': desc}
    save_json(os.path.join(OUT, 'results.json'), R)

    f4 = lambda x: f'{x:.4f}'
    cc = lambda r: f"{r['mean']:+.4f} ({r['wins']} / {r['losses']}, p {r['sign_flip_p']:.4f})"
    names = {b['bank']: b['device_os'] for b in load_json(os.path.join(bs.DATA, 'meta.json'))['banks']}
    labels = {'B1_binned_vs_benchmark_pooled': 'B1: binned federation minus the benchmark DP-FedAvg, all test rows pooled, same privacy budget',
              'B2_binned_vs_own_model': f"B2: binned federation minus the bank's own non-private model, bank {PRIMARY}",
              'B3_blend_vs_own_model': f"B3: own model blended with the binned federation, minus own model, bank {PRIMARY}"}
    L = ['# Binned private federation on the Bank Account Fraud banks: results', '',
         f"Confirmation seeds 3 to 12. Test window: months 6 and 7. {len(V['checks'])}/{len(V['checks'])} verification checks passed. "
         f"Selected: {c['bins']} bins, batch {c['batch']}, learning rate {c['lr']:g}, {c['rounds']} rounds. "
         f"Benchmark as selected in the benchmark study: {bs.fed_name(R['benchmark'])}.", '',
         f"| Contrast | Mean AP gain | Minimum | Wins / losses | Sign-flip p | Holm p (six contrasts) | {100 * level:.2f}% row-level interval | Guards | Reading |",
         '|---|---|---|---|---|---|---|---|---|']
    for k, r in prim.items():
        L.append(f"| {labels[k]} | {r['mean']:+.4f} | {r['min_gain']} | {r['wins']} / {r['losses']} | {r['sign_flip_p']:.4f} | {r['holm_p']:.4f} | "
                 f"[{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | {'all hold' if all(r['guards'].values()) else 'not all hold'} | {r['reading']} |")
    L += ['', f"Positive: mean gain at least the minimum, p at most {ALPHA} after Holm adjustment over the six confirmatory contrasts that share this "
          "test window (three here, three in the benchmark study), interval above zero, and every guard holds. No gain: the interval's upper end is "
          "below the minimum. Otherwise inconclusive.", '',
          'Guards: ' + '; '.join(f"{k.split('_')[0]} {g.replace('_', ' ')}: {'yes' if v else 'no'}" for k in prim for g, v in prim[k]['guards'].items()) + '.', '',
          'The benchmark study\'s three contrasts under the same six-way adjustment: ' + '; '.join(f"{k.split('_')[0]} Holm p {holm6[k]:.4f}" for k in base_prim) + '.', '',
          '## One shared private model for all banks, all test rows pooled (descriptive)', '',
          '| Model | Privacy | AP | Frauds in the top 2% of all test rows |', '|---|---|---|---|',
          f"| Benchmark DP-FedAvg (as selected) | ε ≤ 3 | {f4(desc['pooled_ap']['fed'])} | {desc['pooled_frauds_top2pct']['fed']:.1f} |",
          f"| Logistic regression on the 51 unbinned inputs, FedBin's schedule | ε ≤ 3 | {f4(desc['pooled_ap']['fedlr_raw'])} | {desc['pooled_frauds_top2pct']['fedlr_raw']:.1f} |",
          f"| Merged DP-EBM | ε = 3 | {f4(desc['pooled_ap']['ebm_merged'])} | {desc['pooled_frauds_top2pct']['ebm_merged']:.1f} |",
          f"| **Binned federation (FedBin)** | ε ≤ 3 | {f4(desc['pooled_ap']['fedbin'])} | {desc['pooled_frauds_top2pct']['fedbin']:.1f} |",
          f"| Binned federation without privacy | none | {f4(desc['pooled_ap']['fedbin_noprivacy'])} | {desc['pooled_frauds_top2pct']['fedbin_noprivacy']:.1f} |",
          f"| Pooled trees without privacy | none | {f4(desc['pooled_ap']['pooled_tree'])} | {desc['pooled_frauds_top2pct']['pooled_tree']:.1f} |",
          '', f"The top 2% is {k_all:,} alerts; the test window has {int(y_all.sum()):,} frauds. "
          f"Binned minus unbinned at the same schedule: {cc(desc['binned_vs_unbinned_same_schedule_pooled'])}. "
          f"Binned minus merged DP-EBM: {cc(desc['binned_vs_merged_dp_ebm_pooled'])}. "
          f"Fraud-weighted mean per-bank gain over the benchmark: {desc['fraud_weighted_per_bank_gain_binned_vs_benchmark']:+.4f}.", '',
          '## Mean AP per bank (descriptive)', '',
          '| Bank | Test frauds | Benchmark | Unbinned, same schedule | Merged DP-EBM | Binned federation | Binned, no privacy | Own model, no noise | Own binned model, no noise | Own model + binned federation | Own two models blended | Pooled trees, no privacy |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for b in BANKS:
        L.append(f"| {b} ({names[b]}){' small' if b in SMALL else ''} | {W[b]} | " + ' | '.join(
            f4(per_bank[a][b]['mean_ap']) for a in ('fed', 'fedlr_raw', 'ebm_merged', 'fedbin', 'fedbin_noprivacy', 'local_np', 'local_bin', 'blend_bin', 'own_blend', 'pooled_tree')) + ' |')
    L += ['', '## Descriptive contrasts per bank (mean AP gain, wins / losses over 10 seeds, sign-flip p)', '']
    for key, lab in (('binned_vs_benchmark_per_bank', 'Binned federation minus benchmark'),
                     ('binned_vs_own_model_per_bank', "Binned federation minus the bank's own model"),
                     ('binned_vs_own_binned_model_per_bank', "Binned federation minus the bank's own binned model (does federation add over binning alone?)"),
                     ('blend_vs_own_model_per_bank', 'Own model blended with the binned federation, minus own model'),
                     ('blend_vs_blend_of_own_models_per_bank', "Blend with the binned federation minus the blend of the bank's two own models"),
                     ('blend_with_binned_vs_blend_with_benchmark_per_bank', 'Blend with the binned federation minus blend with the benchmark'),
                     ('cost_of_privacy_per_bank', 'Binned federation without privacy minus with privacy (one untuned schedule)'),
                     ('pooled_tree_vs_binned_per_bank', 'Pooled trees without privacy minus the binned federation')):
        L.append(f'- {lab}: ' + '; '.join(f'bank {b} {cc(desc[key][b])}' for b in BANKS) + '.')
    L.append('- Binned federation minus the bank alone with the same private binned model: '
             + '; '.join(f"bank {b} {cc(desc['binned_vs_alone_private_binned_small'][b])}" for b in SMALL) + '.')
    L += ['', 'Frauds in the top 2% per bank, true-positive rates at a 5% false-positive rate and standard deviations are in `results.json`.']
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['prepare', 'fed', 'choose', 'score', 'verify', 'analyse'])
    ap_.add_argument('--config', type=int, default=None, help='fed: index into GRID; omit for the chosen one')
    ap_.add_argument('--seeds', default='0-2')
    ap_.add_argument('--actors', type=int, default=3)
    ap_.add_argument('--noprivacy', action='store_true', help='fed: the chosen schedule without clipping or noise')
    ap_.add_argument('--raw', action='store_true', help='fed: the chosen schedule on the 51 unbinned inputs')
    a = ap_.parse_args()
    torch.set_num_threads(1)
    try:
        from keep_awake import keep_awake
        keep_awake()
    except Exception:
        pass
    {'prepare': prepare, 'fed': fed, 'choose': choose, 'score': score, 'verify': verify, 'analyse': analyse}[a.command](a)
