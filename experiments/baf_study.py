# -*- coding: utf-8 -*-
"""Bank Account Fraud (BAF) study: federation benefit and "federate privately, then personalise
locally" on a second dataset with banks that differ.

Protocol: results/final/protocol_baf/PROTOCOL.md (recorded before the first confirmatory run).

    python experiments/baf_study.py fed --config K --seeds 0-2     # DP-FedAvg with secure aggregation
    python experiments/baf_study.py choose fed                     # federated configuration (validation)
    python experiments/baf_study.py select [--shard k/n]           # local grids, seeds 0-2, validation only
    python experiments/baf_study.py choose local
    python experiments/baf_study.py select-pers                    # tree + federated score, blend: validation only
    python experiments/baf_study.py choose pers
    python experiments/baf_study.py fed --seeds 3-12               # the chosen configuration
    python experiments/baf_study.py fed --seeds 3-12 --noprivacy   # the same schedule without privacy (a ceiling)
    python experiments/baf_study.py confirm [--shard k/n]          # seeds 3-12: train, store scores
    python experiments/baf_study.py verify                         # checks before results are read
    python experiments/baf_study.py analyse                        # the pre-declared analysis

Data: data/baf, built by experiments/baf_prepare.py. Months 0-4 train, month 5 validation, months
6-7 the sealed test window. Only `confirm` opens the sealed features (to store scores; it computes
no metric on them) and only `analyse` opens the sealed labels. This script cannot open any
IEEE-CIS file: DATA and SEALED below are the only data folders it reads.
"""
import argparse
import hashlib
import os
import sys
import time
from itertools import product

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from _common import Logger                                                      # noqa: E402  (sets the working folder)

import numpy as np                                                              # noqa: E402
import torch                                                                    # noqa: E402
from opacus.accountants import RDPAccountant                                    # noqa: E402
from sklearn.metrics import average_precision_score                             # noqa: E402

import baf_prepare as bp                                                        # noqa: E402  (feature layout)
import federation_benefit as fb                                                 # noqa: E402  (statistics, helpers)
import personalisation as pz                                                    # noqa: E402  (logit, fine-tuning)
from src.dp.accountant import calibrate_sigma, opacus_sample_rate                 # noqa: E402
from src.evaluation.metrics import predict_fraud_proba                          # noqa: E402
from src.federated.common import arrays_sha256                                  # noqa: E402
from src.federated.simulation import load_global_model                          # noqa: E402
from src.models import get_model                                                # noqa: E402
from src.training import class_weights, state_to_numpy, train_epochs            # noqa: E402
from src.utils import set_seed                                                  # noqa: E402

DATA = os.path.join('data', 'baf', 'fed')
SEALED = os.path.join('data', 'baf', 'sealed')
OUT = os.environ.get('BAF_OUT', os.path.join('results', 'final', 'protocol_baf'))
DIM = 51
BANKS = (0, 1, 2, 3, 4)
SMALL = (1, 4)                       # under 10% of the federation's training rows each
PRIMARY = 1                          # the small bank the confirmatory contrasts are computed at
BIG = 0                              # the bank with the most training rows
SEL_SEEDS = (0, 1, 2)
CONF_SEEDS = tuple(range(3, 13))
EPS, DELTA, CLIP = 3.0, 1e-7, 1.0
MIN_GAIN = {'P1_personalised_vs_own_model': 0.015, 'P3_federated_vs_private_alone': 0.03, 'P4_merged_ebm_vs_ebm_alone': 0.01}
N_BOOT = 2000
ALPHA = 0.05

FED_GRID = [dict(model=m, batch=b, lr=lr, rounds=r)
            for m, b, lr, r in product(('fraud_mlp', 'lr'), (1024, 4096), (3e-3, 1e-2, 3e-2), (20, 40))]
NP_MLP_GRID = [dict(kind='np_mlp', batch=b, lr=lr, wd=wd, cw=cw)
               for b, lr, wd, cw in product((64, 256, 1024), (1e-3, 3e-3), (0.0, 1e-4), (False, True))]
NP_TREE_GRID = [dict(kind='np_tree', lr=lr, leaves=lv, min_leaf=ml)
                for lr, lv, ml in product((0.1, 0.05, 0.02), (7, 15, 31), (20, 100))]
DP_GRID = [dict(kind='dp', model=m, batch=b, epochs=e, lr=lr)
           for m, b, e, lr in product(('fraud_mlp', 'lr'), (256, 1024), (5, 10, 20), (1e-3, 3e-3))]
PERS_RULES = ('stack', 'blend')
# DP-EBM feature bounds, fixed by the preprocessing and independent of the data: continuous columns are clipped
# to +/-bp.CLIP, every other column is 0 or 1.
EBM_BOUNDS = {i: ((-bp.CLIP, bp.CLIP) if i < len(bp.CONTINUOUS) else (0.0, 1.0)) for i in range(DIM)}
INTERPRET_PKGS = os.environ.get('INTERPRET_PKGS', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '.tools-venv', 'interpret-pkgs')))
ARMS = ('fed', 'local_np', 'tree', 'stack', 'blend', 'finetune')

cfg_id, save_json, load_json, log, shard = fb.cfg_id, fb.save_json, fb.load_json, fb.log, fb.shard
logit, AP = pz.logit, average_precision_score


def fed_name(c, private=True):
    return f"fed_{c['model']}_b{c['batch']}_lr{c['lr']:g}_r{c['rounds']}" + ('' if private else '_noprivacy')


def fed_dir(c, seed, private=True):
    return os.path.join(OUT, 'federated', fed_name(c, private), f'seed_{seed}')


def fed_model(c, seed, private=True):
    return load_global_model(fed_dir(c, seed, private), DIM, model=c['model'])


def selection():
    return load_json(os.path.join(OUT, 'selection.json')) if os.path.exists(os.path.join(OUT, 'selection.json')) else {}


def update_selection(**kw):
    sel = selection()
    sel.update(kw)
    save_json(os.path.join(OUT, 'selection.json'), sel)
    return sel


# --------------------------------------------------------------------------- data

def fold(bank, name):
    assert name in ('train', 'validation'), name
    d = os.path.join(DATA, 'banks', f'bank_{bank}')
    return np.load(os.path.join(d, f'{name}_X.npy'), mmap_mode='r'), np.load(os.path.join(d, f'{name}_y.npy'))


def sealed_features(bank):
    """Features of months 6-7. Opened by `confirm` to store scores; no label is read here."""
    return np.load(os.path.join(SEALED, f'bank_{bank}', 'eval_X.npy'))


def sealed_labels(bank):
    """Labels of months 6-7. Opened by `analyse` only."""
    return np.load(os.path.join(SEALED, 'labels', f'bank_{bank}_eval_y.npy'))


def folds_fingerprint():
    h = hashlib.sha256()
    for k in BANKS:
        for name in ('train', 'validation'):
            h.update(np.load(os.path.join(DATA, 'banks', f'bank_{k}', f'{name}_idx.npy')).tobytes())
        h.update(np.load(os.path.join(SEALED, f'bank_{k}', 'eval_idx.npy')).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- federated training

def fed_cfg(c, private=True):
    return {'name': fed_name(c, private), 'model': c['model'],
            'fl': {'n_clients': 5, 'n_rounds': c['rounds'], 'local_epochs': 1, 'batch_size': c['batch'], 'lr': c['lr'],
                   'weighting': 'size', 'mu': 0.0},
            'dp': {'private': bool(private), 'target_epsilon': EPS, 'delta': DELTA, 'max_grad_norm': CLIP, 'lambda_adapt': 0.0,
                   'eps_uncertainty': 0.0},
            'data': {'processed_dir': DATA}, 'attack': {}, 'protocol': 'baf'}


def parse_seeds(text):
    lo, _, hi = text.partition('-')
    return list(range(int(lo), int(hi or lo) + 1))


def fed(args):
    """DP-FedAvg with secure aggregation on the five BAF banks. Reads training and validation folds only."""
    import logging
    from src.federated.flower_engine import run_flower
    write_protocol_json()
    c = FED_GRID[args.config] if args.config is not None else selection()['fed']['config']
    logging.getLogger('flwr').setLevel(logging.WARNING)
    private = not args.noprivacy                    # --noprivacy: the same schedule without clipping or noise (a ceiling)
    for s in parse_seeds(args.seeds):
        run_dir = fed_dir(c, s, private)
        if os.path.exists(os.path.join(run_dir, 'summary.json')):
            continue
        os.makedirs(run_dir, exist_ok=True)
        lg = Logger(os.path.join(run_dir, 'run.log'))
        summ = run_flower(fed_cfg(c, private), s, os.path.join(OUT, 'federated'), actors=args.actors, threads=1, log=lg,
                          federated_eval=False, secure_agg=True, audit=False, score_holdout=False)
        lg(f"[{fed_name(c, private)} seed {s}] validation AP {summ['final_validation_auc_pr']:.4f}")


# --------------------------------------------------------------------------- local training

def init_model(kind, seed):
    set_seed(seed)                    # the same seeded initial weights as the federated run of this seed
    return get_model(kind, DIM)


def train_np_mlp(seed, bank, X, y, c, max_epochs=60, patience=5):
    """Non-private FraudMLP. Early stopping uses a held-out 15% of the TRAINING fold (as the trees and the
    fine-tuning do), so the validation month is used for selection only."""
    model = init_model('fraud_mlp', seed)
    init_hash = arrays_sha256(state_to_numpy(model))
    idx = np.random.default_rng(seed * 1009 + bank).permutation(len(y))
    n_hold = max(1, int(0.15 * len(y)))
    hold, keep = np.sort(idx[:n_hold]), np.sort(idx[n_hold:])
    X = np.asarray(X)
    Xh, yh = X[hold], y[hold]
    torch.manual_seed(seed * 100003 + bank * 1009 + 17)
    gen = torch.Generator().manual_seed(seed * 100003 + bank * 1009 + 29)
    Xt, yt = torch.as_tensor(X[keep], dtype=torch.float32), torch.as_tensor(y[keep], dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=c['lr'], weight_decay=c['wd'])
    crit = torch.nn.CrossEntropyLoss(weight=class_weights(y[keep]) if c['cw'] else None)
    n, best_ap, best_state, best_epoch, bad = len(yt), -1.0, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for lo in range(0, n, c['batch']):
            b_ = perm[lo:lo + c['batch']]
            opt.zero_grad()
            crit(model(Xt[b_]), yt[b_]).backward()
            opt.step()
        ap = float(AP(yh, predict_fraud_proba(model, Xh))) if yh.sum() > 0 else 0.0
        if ap > best_ap + 1e-6:
            best_ap, best_epoch, bad = ap, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {'internal_holdout_ap': best_ap, 'epochs': best_epoch, 'initial_sha256': init_hash}


def train_dp(seed, bank, X, y, c):
    n = len(y)
    sigma = calibrate_sigma(EPS, DELTA, n, c['batch'], c['epochs'])
    model = init_model(c['model'], seed)
    init_hash = arrays_sha256(state_to_numpy(model))
    acc = RDPAccountant()
    s = seed * 100003 + bank * 1009 + c['epochs'] * 31 + c['batch']
    torch.manual_seed(s)
    stats = train_epochs(model, np.asarray(X), y, epochs=c['epochs'], batch_size=c['batch'], lr=c['lr'], sigma=sigma,
                         max_grad_norm=CLIP, accountant=acc, generator=torch.Generator().manual_seed(s))
    return model, {'sigma': float(sigma), 'q': float(opacus_sample_rate(n, c['batch'])), 'steps': int(stats['steps']),
                   # Opacus draws int(1 / q) Poisson batches per epoch; with q = 1 / ceil(n / B) that is one fewer than
                   # ceil(n / B) for some n (floating point). The accountant counts the steps actually taken.
                   'expected_steps': int(1.0 / opacus_sample_rate(n, c['batch'])) * c['epochs'], 'n_train': int(n),
                   'epsilon': float(acc.get_epsilon(delta=DELTA)), 'delta': DELTA, 'max_grad_norm': CLIP,
                   'initial_sha256': init_hash}


def train_np_tree(seed, X, y, c):
    """Gradient-boosted trees with early stopping on an internal split of the training fold (as in
    experiments/federation_benefit.py, with the leaf size added to the grid)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(learning_rate=c['lr'], max_leaf_nodes=c['leaves'], min_samples_leaf=c['min_leaf'],
                                       max_iter=500, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                       random_state=seed)
    m.fit(np.asarray(X), y)
    return m, {'iterations': int(m.n_iter_)}


def fit(c, seed, bank, X, y):
    """Train configuration c for one bank. Nothing here reads the validation month."""
    if c['kind'] == 'np_mlp':
        return train_np_mlp(seed, bank, X, y, c)
    if c['kind'] == 'np_tree':
        return train_np_tree(seed, X, y, c)
    return train_dp(seed, bank, X, y, c)


def interpret_module():
    """interpret-core, from the environment or from the tools folder it is installed in on this machine."""
    try:
        import interpret.privacy
    except ImportError:
        sys.path.append(INTERPRET_PKGS)
        import interpret.privacy
    return interpret


def train_dp_ebm(seed, bank, X, y):
    """A differentially private explainable boosting machine (interpret-core), library defaults, epsilon = 3."""
    DPExplainableBoostingClassifier = interpret_module().privacy.DPExplainableBoostingClassifier
    # Every column is declared continuous with fixed public bounds. Left to itself the library types 0/1 columns as
    # categories and bins them from the values present in the data, without noise, which voids the guarantee.
    # The seed makes a run reproducible; a real release must draw its noise from secret randomness.
    m = DPExplainableBoostingClassifier(epsilon=EPS, delta=DELTA, privacy_bounds=EBM_BOUNDS, feature_types=['continuous'] * DIM,
                                        random_state=seed * 1009 + bank, n_jobs=1)
    return m.fit(np.asarray(X), y)


def ebm_scores(seed, with_sealed):
    """Each bank's own DP-EBM, and the shared model the five make together: the mean of the five models'
    logits weighted by the banks' public training-row counts. Returns logits on validation (and sealed) rows."""
    interpret = interpret_module()
    models, n = {}, {}
    for b in BANKS:
        X, y = fold(b, 'train')
        models[b], n[b] = train_dp_ebm(seed, b, X, y), len(y)
    w = {b: n[b] / sum(n.values()) for b in BANKS}
    out, val_ap = {}, {}
    for b in BANKS:
        Xv, yv = fold(b, 'validation')
        sets = {'val': np.asarray(Xv)}
        if with_sealed:
            sets['eval'] = sealed_features(b)
        for k, X in sets.items():
            out[f'{k}_alone_b{b}'] = models[b].decision_function(X).astype(np.float32)
            out[f'{k}_merged_b{b}'] = sum(w[j] * models[j].decision_function(X) for j in BANKS).astype(np.float32)
        val_ap[b] = {a: float(AP(yv, out[f'val_{a}_b{b}'])) for a in ('alone', 'merged')}
    info = {'epsilon': EPS, 'delta': DELTA, 'weights': w, 'validation_ap': val_ap, 'interpret_version': interpret.__version__,
            'bounds': 'continuous +/-%g, other columns 0..1' % bp.CLIP}
    return out, info


def dp_same(sel):
    f = sel['fed']['config']
    return dict(kind='dp', model=f['model'], batch=f['batch'], epochs=f['rounds'], lr=f['lr'])


# --------------------------------------------------------------------------- selection (validation only)

def select(args):
    """Seeds 0-2, small banks, every local grid point. Reads training and validation folds only."""
    write_protocol_json()
    jobs = [(s, b, c) for s in SEL_SEEDS for b in SMALL for c in NP_TREE_GRID + NP_MLP_GRID + DP_GRID]
    for s, b, c in shard(jobs, args.shard):
        path = os.path.join(OUT, 'selection', f'{cfg_id(c)}__b{b}__s{s}.json')
        if os.path.exists(path):
            continue
        t0 = time.time()
        X, y = fold(b, 'train')
        model, info = fit(c, s, b, X, y)
        Xv, yv = fold(b, 'validation')
        ap = float(AP(yv, fb.proba(model, Xv)))
        save_json(path, {'config': c, 'bank': b, 'seed': s, 'validation_ap': ap, 'info': info,
                         'seconds': round(time.time() - t0, 1)})
        log(f"select {cfg_id(c)} bank {b} seed {s}: validation AP {ap:.4f} ({time.time() - t0:.0f}s)")


def small_weights():
    return {b: int(fold(b, 'validation')[1].sum()) for b in SMALL}


def pers_scores(seed, bank, sel, with_sealed):
    """Every scorer's logits for one bank and seed, on the validation fold and (if asked) the sealed rows."""
    fed_net = fed_model(sel['fed']['config'], seed)
    Xt, yt = fold(bank, 'train')
    Xv, yv = fold(bank, 'validation')
    Xt, Xv = np.asarray(Xt), np.asarray(Xv)
    sets = {'val': Xv}
    if with_sealed:
        sets['eval'] = sealed_features(bank)
    f_t = logit(fb.proba(fed_net, Xt)).astype(np.float32)
    f = {k: logit(fb.proba(fed_net, X)) for k, X in sets.items()}
    tree, _ = train_np_tree(seed, Xt, yt, sel['tree']['config'])
    t = {k: logit(fb.proba(tree, X)) for k, X in sets.items()}
    if sel['local_np']['config']['kind'] == 'np_tree':
        ln = t
    else:
        mlp, _ = fit(sel['local_np']['config'], seed, bank, Xt, yt)
        ln = {k: logit(fb.proba(mlp, X)) for k, X in sets.items()}
    stack, _ = train_np_tree(seed, np.column_stack([Xt, f_t]), yt, sel['tree']['config'])
    st = {k: logit(fb.proba(stack, np.column_stack([X, f[k].astype(np.float32)]))) for k, X in sets.items()}
    tuned, ft_epochs = pz.finetune(seed, bank, fed_net, Xt, yt)         # modifies fed_net; its scores were taken above
    ft = {k: logit(fb.proba(tuned, X)) for k, X in sets.items()}
    out = {}
    for k in sets:
        out[k] = {'fed': f[k], 'local_np': ln[k], 'tree': t[k], 'stack': st[k], 'blend': 0.5 * (f[k] + ln[k]),
                  'finetune': ft[k]}
    info = {'finetune_epochs': ft_epochs, 'fed_ap_on_training_rows': float(AP(yt, f_t)),
            'validation_ap': {a: float(AP(yv, v)) for a, v in out['val'].items()}}
    return out, info


def select_pers(args):
    """Seeds 0-2, small banks: validation AP of the two ways of combining the bank's own model with the
    federated score. Needs the chosen federated and local configurations."""
    sel = selection()
    for s, b in shard([(s, b) for s in SEL_SEEDS for b in SMALL], args.shard):
        path = os.path.join(OUT, 'selection', f'pers__b{b}__s{s}.json')
        if os.path.exists(path):
            continue
        t0 = time.time()
        _, info = pers_scores(s, b, sel, with_sealed=False)
        save_json(path, {'bank': b, 'seed': s, **info, 'seconds': round(time.time() - t0, 1)})
        log(f"select-pers bank {b} seed {s}: " + ', '.join(f'{k} {v:.4f}' for k, v in info['validation_ap'].items()))


def choose(args):
    if args.what == 'fed':
        # the same rule as the local arms: fraud-weighted mean validation AP over the small banks, last round
        w, table = small_weights(), {}
        val = {b: fold(b, 'validation') for b in SMALL}
        for c in FED_GRID:
            per_seed = []
            for s in SEL_SEEDS:
                m = fed_model(c, s)
                aps = {b: float(AP(val[b][1], fb.proba(m, np.asarray(val[b][0])))) for b in SMALL}
                per_seed.append(sum(w[b] * aps[b] for b in SMALL) / sum(w.values()))
            table[fed_name(c)] = {'config': c, 'mean_validation_ap': float(np.mean(per_seed)), 'per_seed': per_seed}
        best = max(table.values(), key=lambda v: v['mean_validation_ap'])
        update_selection(fed=best, fed_candidates=table)
        log(f"fed: {fed_name(best['config'])}  mean small-bank validation AP {best['mean_validation_ap']:.4f}")
    elif args.what == 'local':
        # per arm, the highest fraud-weighted mean validation AP over the small banks, averaged over seeds 0-2
        w, table = small_weights(), {}
        for c in NP_TREE_GRID + NP_MLP_GRID + DP_GRID:
            per_seed = []
            for s in SEL_SEEDS:
                aps = {b: load_json(os.path.join(OUT, 'selection', f'{cfg_id(c)}__b{b}__s{s}.json'))['validation_ap'] for b in SMALL}
                per_seed.append(sum(w[b] * aps[b] for b in SMALL) / sum(w.values()))
            table[cfg_id(c)] = {'config': c, 'mean_validation_ap': float(np.mean(per_seed)), 'per_seed': per_seed}
        best = lambda kinds: max((v for v in table.values() if v['config']['kind'] in kinds), key=lambda v: v['mean_validation_ap'])
        sel = update_selection(validation_fraud_weights=w, local_np=best(('np_mlp', 'np_tree')), tree=best(('np_tree',)),
                               local_dp=best(('dp',)), local_candidates=table)
        for arm in ('local_np', 'tree', 'local_dp'):
            log(f"{arm}: {cfg_id(sel[arm]['config'])}  mean validation AP {sel[arm]['mean_validation_ap']:.4f}")
    else:
        # one rule for every bank: the higher fraud-weighted mean validation AP over the small banks, seeds 0-2
        w, table = small_weights(), {}
        for rule in PERS_RULES:
            per_seed = []
            for s in SEL_SEEDS:
                aps = {b: load_json(os.path.join(OUT, 'selection', f'pers__b{b}__s{s}.json'))['validation_ap'][rule] for b in SMALL}
                per_seed.append(sum(w[b] * aps[b] for b in SMALL) / sum(w.values()))
            table[rule] = {'mean_validation_ap': float(np.mean(per_seed)), 'per_seed': per_seed}
        rule = max(PERS_RULES, key=lambda r: (table[r]['mean_validation_ap'], -PERS_RULES.index(r)))
        update_selection(pers={'rule': rule, 'candidates': table})
        log(f"pers: {rule}  " + ', '.join(f"{r} {table[r]['mean_validation_ap']:.4f}" for r in PERS_RULES))


# --------------------------------------------------------------------------- confirmation

def confirm_jobs():
    jobs = []
    for s in CONF_SEEDS:
        for b in BANKS:
            jobs.append(('pers', b, s))
            jobs.append(('dp_same', b, s))
        for b in SMALL:
            jobs.append(('dp', b, s))
        jobs.append(('ebm', 'all', s))
        jobs.append(('ceiling', 'all', s))
    return jobs


def job_name(kind, bank, seed):
    return f'{kind}__b{bank}__s{seed}'


def confirm(args):
    """Seeds 3-12. Trains each bank's own models and stores every scorer's scores on the sealed rows.
    Sealed labels are not opened and no metric on sealed rows is computed here."""
    sel = selection()
    for kind, b, s in shard(confirm_jobs(), args.shard):
        base = os.path.join(OUT, 'scores', job_name(kind, b, s))
        if os.path.exists(base + '.json'):
            continue
        t0 = time.time()
        if kind == 'pers':
            sc, info = pers_scores(s, b, sel, with_sealed=True)
            arrays = {f'{k}_{a}': v.astype(np.float32) for k in sc for a, v in sc[k].items()}
        elif kind == 'ebm':
            arrays, info = ebm_scores(s, with_sealed=True)
        elif kind == 'ceiling':                             # descriptive ceilings: what pooling without privacy would give
            Xp = np.concatenate([np.asarray(fold(k, 'train')[0]) for k in BANKS])
            yp = np.concatenate([fold(k, 'train')[1] for k in BANKS])
            pooled, info = train_np_tree(s, Xp, yp, sel['tree']['config'])
            net = fed_model(sel['fed']['config'], s, private=False)
            arrays = {}
            for k in BANKS:
                Xe = sealed_features(k)
                arrays[f'eval_pooled_tree_b{k}'] = logit(fb.proba(pooled, Xe)).astype(np.float32)
                arrays[f'eval_fed_noprivacy_b{k}'] = logit(fb.proba(net, Xe)).astype(np.float32)
        else:
            c = dp_same(sel) if kind == 'dp_same' else sel['local_dp']['config']
            X, y = fold(b, 'train')
            model, info = fit(c, s, b, X, y)
            arrays = {f'eval_b{b}': logit(fb.proba(model, sealed_features(b))).astype(np.float32)}
            if kind == 'dp_same':                           # each bank's private model at the small banks (single donors)
                for k in SMALL:
                    arrays[f'eval_b{k}'] = logit(fb.proba(model, sealed_features(k))).astype(np.float32)
            info['config'] = c
        os.makedirs(os.path.dirname(base), exist_ok=True)
        np.savez_compressed(base + '.npz', **arrays)
        save_json(base + '.json', {'kind': kind, 'bank': b, 'seed': s, 'info': info, 'seconds': round(time.time() - t0, 1)})
        log(f"confirm {job_name(kind, b, s)} done ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- protocol record and checks

def script_sha(path=None):
    with open(path or os.path.abspath(__file__), 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()


def sealed_label_access():
    """(functions that call sealed_labels, functions that name the sealed label folder), read from this file's syntax tree."""
    import ast
    tree = ast.parse(open(os.path.abspath(__file__), encoding='utf-8').read())
    callers, holders = set(), set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'sealed_labels':
                callers.add(fn.name)
            if isinstance(n, ast.Constant) and n.value == 'labels':
                holders.add(fn.name)
    top = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    for stmt in top:                                        # module level must not touch the sealed labels either
        for n in ast.walk(stmt):
            if (isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'sealed_labels') or (isinstance(n, ast.Constant) and n.value == 'labels'):
                callers.add('<module>')
    return sorted(callers), sorted(holders)


HELPERS = {'federation_benefit': fb.__file__, 'personalisation': pz.__file__,
           'baf_prepare': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baf_prepare.py')}


def write_protocol_json():
    path = os.path.join(OUT, 'protocol.json')
    if os.path.exists(path):
        return
    from _common import code_fingerprint
    sha, n = code_fingerprint()
    save_json(path, {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': script_sha(),
                     'helper_sha256': {k: script_sha(v) for k, v in HELPERS.items()}, 'training_code_sha256': sha,
                     'training_code_files': n, 'folds_sha256': folds_fingerprint(), 'data_dir': DATA.replace('\\', '/'),
                     'epsilon': EPS, 'delta': DELTA, 'max_grad_norm': CLIP, 'banks': BANKS,
                     'small_banks': SMALL, 'primary_bank': PRIMARY, 'big_bank': BIG, 'selection_seeds': SEL_SEEDS, 'confirmation_seeds': CONF_SEEDS,
                     'min_gain': MIN_GAIN, 'alpha': ALPHA, 'bootstrap': N_BOOT,
                     'grids': {'fed': FED_GRID, 'np_mlp': NP_MLP_GRID, 'np_tree': NP_TREE_GRID, 'dp': DP_GRID},
                     'pers_rules': PERS_RULES})


def verify(args):
    P = load_json(os.path.join(OUT, 'protocol.json'))
    sel = selection()
    rows = []

    def chk(name, ok, detail=''):
        rows.append({'check': name, 'ok': bool(ok), 'detail': str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))

    chk('fold hash equals the protocol', folds_fingerprint() == P['folds_sha256'])
    chk('script unchanged since the first run', script_sha() == P['script_sha256'], script_sha()[:12])
    chk('helper scripts unchanged since the first run', all(script_sha(v) == P['helper_sha256'][k] for k, v in HELPERS.items()))
    from _common import code_fingerprint
    chk('training code unchanged since the first run', code_fingerprint()[0] == P['training_code_sha256'])
    callers, holders = sealed_label_access()
    chk('sealed labels are opened by the analysis only', callers == ['analyse'] and holders == ['sealed_label_access', 'sealed_labels'],
        f'called in {callers}; path in {holders}')
    chk('no result of the analysis existed before this verification', not os.path.exists(os.path.join(OUT, 'results.json')))
    meta = load_json(os.path.join(DATA, 'meta.json'))
    n_tr = {b['bank']: b['train']['rows'] for b in meta['banks']}
    chk('small banks hold under 10% of the training rows each; the largest bank is BIG',
        all(n_tr[b] < 0.1 * sum(n_tr.values()) for b in SMALL) and all(n_tr[b] >= 0.1 * sum(n_tr.values()) for b in BANKS if b not in SMALL)
        and max(n_tr, key=n_tr.get) == BIG and meta['n_features'] == DIM)
    chk('the federation folds hold no test or calibration rows',
        all(len(np.load(os.path.join(DATA, 'banks', f'bank_{b}', f'{f}_y.npy'))) == 0 for b in BANKS for f in ('test', 'calibration')))
    jobs = confirm_jobs()
    missing = [job_name(*j) for j in jobs if not os.path.exists(os.path.join(OUT, 'scores', job_name(*j) + '.json'))]
    chk(f'all {len(jobs)} confirmation jobs complete', not missing, missing[:5])
    fc = sel['fed']['config']
    for s in CONF_SEEDS:
        d = fed_dir(fc, s)
        if not os.path.exists(os.path.join(d, 'summary.json')):
            chk(f'seed {s}: federated run complete', False)
            continue
        summ, priv, hist = (load_json(os.path.join(d, f)) for f in ('summary.json', 'privacy.json', 'history.json'))
        ok_eps = True
        for c in priv['per_client']:
            acc = RDPAccountant()
            acc.history = [(c['sigma'], c['q'], c['steps'])]
            ok_eps &= float(acc.get_epsilon(delta=DELTA)) <= EPS + 1e-9 and abs(float(acc.get_epsilon(delta=DELTA)) - c['epsilon']) < 1e-6
        chk(f"seed {s}: federated epsilon recomputed <= 3 at every bank, C = 1, delta = 1e-7, {fc['rounds']} rounds",
            ok_eps and summ['max_grad_norm'] == CLIP and summ['delta'] == DELTA and summ['rounds'] == fc['rounds'],
            f"eps max {priv['dp_sgd_epsilon_max']:.4f}")
        chk(f'seed {s}: federated run never scored a test period', summ.get('holdout_scored') is False
            and not os.path.exists(os.path.join(d, 'holdout.json')) and not os.path.exists(os.path.join(d, 'local_eval.json')))
        sa_rounds = [h.get('secure_aggregation') for h in hist['history'][1:]]
        chk(f'seed {s}: secure aggregation on in every round with no value clipped',
            all(r and int(r['clipped_values']) == 0 for r in sa_rounds), str(sa_rounds[-1])[:80])
        fed_init = hist['history'][0]['initial_sha256']
        for kind, b, s2 in jobs:
            if s2 != s or kind in ('pers', 'ebm', 'ceiling'):
                continue
            p = os.path.join(OUT, 'scores', job_name(kind, b, s) + '.json')
            if not os.path.exists(p):
                continue
            info = load_json(p)['info']
            acc = RDPAccountant()
            acc.history = [(info['sigma'], info['q'], info['steps'])]
            eps = float(acc.get_epsilon(delta=DELTA))
            chk(f'{job_name(kind, b, s)}: epsilon recomputed <= 3, C = 1, steps as planned',
                abs(eps - info['epsilon']) < 1e-9 and eps <= EPS + 1e-9 and info['max_grad_norm'] == CLIP
                and info['steps'] == info['expected_steps'], f'eps {eps:.4f}')
            if info['config']['model'] == fc['model']:
                chk(f'{job_name(kind, b, s)}: initial weights equal the federated run', info['initial_sha256'] == fed_init)
    for s in CONF_SEEDS:
        p = os.path.join(OUT, 'scores', job_name('ebm', 'all', s) + '.json')
        if os.path.exists(p):
            info = load_json(p)['info']
            chk(f'seed {s}: DP-EBM arms ran at epsilon 3, delta 1e-7 with weights that sum to one',
                info['epsilon'] == EPS and info['delta'] == DELTA and abs(sum(info['weights'].values()) - 1) < 1e-9)
    failed = [r for r in rows if not r['ok']]
    save_json(os.path.join(OUT, 'VERIFICATION.json'), {'checks': rows, 'failed': failed})
    print(f'{len(rows) - len(failed)}/{len(rows)} checks passed')
    sys.exit(1 if failed else 0)


# --------------------------------------------------------------------------- analysis

def tpr_at_fpr(y, p, fpr=0.05):
    thr = np.quantile(p[y == 0], 1 - fpr)
    return float(np.mean(p[y == 1] > thr))


def analyse(args):
    V = load_json(os.path.join(OUT, 'VERIFICATION.json'))
    if V['failed']:
        raise SystemExit('verification has failed checks; fix them before reading results')
    sel = selection()
    rule = sel['pers']['rule']
    Y = {b: sealed_labels(b) for b in BANKS}                # the one place the sealed labels are read
    reads = os.path.join(OUT, 'SEALED_READ.json')           # every read is logged; the first one is never overwritten
    log_ = load_json(reads) if os.path.exists(reads) else {'reads': []}
    log_['reads'].append(time.strftime('%Y-%m-%d %H:%M:%S'))
    save_json(reads, log_)
    S = {}                                                  # S[arm][seed][bank] -> logits on the sealed rows
    put = lambda arm, s, b, v: S.setdefault(arm, {}).setdefault(s, {}).__setitem__(b, v)
    load = lambda name: np.load(os.path.join(OUT, 'scores', name + '.npz'))
    for s in CONF_SEEDS:
        ze, zc = load(job_name('ebm', 'all', s)), load(job_name('ceiling', 'all', s))
        for b in BANKS:
            z = load(job_name('pers', b, s))
            for a in ARMS:
                put(a, s, b, z[f'eval_{a}'])
            put('pers', s, b, z[f'eval_{rule}'])
            put('local_dp_same', s, b, load(job_name('dp_same', b, s))[f'eval_b{b}'])
            put('ebm_alone', s, b, ze[f'eval_alone_b{b}'])
            put('ebm_merged', s, b, ze[f'eval_merged_b{b}'])
            put('pooled_tree', s, b, zc[f'eval_pooled_tree_b{b}'])
            put('fed_noprivacy', s, b, zc[f'eval_fed_noprivacy_b{b}'])
        for b in SMALL:
            put('local_dp', s, b, load(job_name('dp', b, s))[f'eval_b{b}'])
            put('big_dp', s, b, load(job_name('dp_same', BIG, s))[f'eval_b{b}'])
            for k in BANKS:                                 # single donors: bank k's private model, alone and blended
                if k != b:
                    donor = load(job_name('dp_same', k, s))[f'eval_b{b}']
                    put(f'donor{k}', s, b, donor)
                    put(f'blend_donor{k}', s, b, 0.5 * (donor + S['local_np'][s][b]))
    ap = lambda arm, s, b: float(AP(Y[b], S[arm][s][b]))
    mean_ap = lambda arm, b: float(np.mean([ap(arm, s, b) for s in CONF_SEEDS]))
    level = 1 - ALPHA / len(MIN_GAIN)                       # intervals adjusted for the number of confirmatory contrasts

    def contrast(a, c, banks, boot=False):
        w = {b: int(Y[b].sum()) for b in banks}
        d = [fb.weighted_gain({b: ap(a, s, b) for b in banks}, {b: ap(c, s, b) for b in banks}, w) for s in CONF_SEEDS]
        res = {'per_seed': d, 'mean': float(np.mean(d)), 'wins': int(np.sum(np.array(d) > 0)),
               'losses': int(np.sum(np.array(d) < 0)), 'sign_flip_p': fb.sign_flip_p(d)}
        if boot:                                            # rows resampled within bank and class, nested over seeds
            rng, boots = np.random.default_rng(20261226), []
            strata = {b: [np.flatnonzero(Y[b] == k) for k in (0, 1)] for b in banks}
            for _ in range(N_BOOT):
                seeds = rng.choice(CONF_SEEDS, len(CONF_SEEDS))
                rows = {b: np.concatenate([rng.choice(ix, len(ix)) for ix in strata[b]]) for b in banks}
                vals = [fb.weighted_gain({b: AP(Y[b][rows[b]], S[a][s][b][rows[b]]) for b in banks},
                                         {b: AP(Y[b][rows[b]], S[c][s][b][rows[b]]) for b in banks}, w) for s in seeds]
                boots.append(np.mean(vals))
            res['interval'] = [float(np.quantile(boots, (1 - level) / 2)), float(np.quantile(boots, 1 - (1 - level) / 2))]
            res['interval_level'] = level
        return res

    P = (PRIMARY,)
    prim = {'P1_personalised_vs_own_model': contrast('pers', 'local_np', P, boot=True),
            'P3_federated_vs_private_alone': contrast('fed', 'local_dp', P, boot=True),
            'P4_merged_ebm_vs_ebm_alone': contrast('ebm_merged', 'ebm_alone', P, boot=True)}
    hp = fb.holm([prim[k]['sign_flip_p'] for k in prim])
    for i, k in enumerate(prim):
        r = prim[k]
        r['holm_p'], r['min_gain'] = hp[i], MIN_GAIN[k]
        ok = r['mean'] >= MIN_GAIN[k] and hp[i] <= ALPHA and r['interval'][0] > 0
        if k == 'P1_personalised_vs_own_model':             # the combination must also beat the tree and the shared model
            r['guards'] = {'above_own_tree': mean_ap('pers', PRIMARY) > mean_ap('tree', PRIMARY),
                           'above_federated': mean_ap('pers', PRIMARY) > mean_ap('fed', PRIMARY)}
            ok = ok and all(r['guards'].values())
        r['reading'] = 'positive' if ok else ('no gain' if r['interval'][1] < MIN_GAIN[k] else 'inconclusive')
    headline = prim['P1_personalised_vs_own_model']['reading']
    arms_all = ARMS + ('pers', 'local_dp_same', 'ebm_alone', 'ebm_merged', 'pooled_tree', 'fed_noprivacy')
    stats = lambda a, b: {'mean_ap': mean_ap(a, b), 'sd': float(np.std([ap(a, s, b) for s in CONF_SEEDS], ddof=1)),
                          'mean_frauds_top2pct': float(np.mean([fb.top_frauds(Y[b], S[a][s][b]) for s in CONF_SEEDS])),
                          'mean_tpr_at_5pct_fpr': float(np.mean([tpr_at_fpr(Y[b], S[a][s][b]) for s in CONF_SEEDS]))}
    per_bank = {a: {b: stats(a, b) for b in BANKS} for a in arms_all}
    per_bank.update({a: {b: stats(a, b) for b in SMALL} for a in ('local_dp', 'big_dp')})
    donors = {k: {'donor_alone': mean_ap(f'donor{k}', PRIMARY), 'own_model_blended_with_donor': mean_ap(f'blend_donor{k}', PRIMARY)}
              for k in BANKS if k != PRIMARY}
    best_donor = max(donors, key=lambda k: donors[k]['own_model_blended_with_donor'])
    desc = {'per_bank': per_bank,
            'personalised_vs_own_model_per_bank': {b: contrast('pers', 'local_np', (b,)) for b in BANKS},
            'personalised_vs_federated_per_bank': {b: contrast('pers', 'fed', (b,)) for b in BANKS},
            'federated_vs_own_model_per_bank': {b: contrast('fed', 'local_np', (b,)) for b in BANKS},
            'federated_vs_private_alone_per_small_bank': {b: contrast('fed', 'local_dp', (b,)) for b in SMALL},
            'merged_ebm_vs_ebm_alone_per_bank': {b: contrast('ebm_merged', 'ebm_alone', (b,)) for b in BANKS},
            'merged_ebm_vs_federated_per_bank': {b: contrast('ebm_merged', 'fed', (b,)) for b in BANKS},
            'personalised_vs_own_model_all_banks': contrast('pers', 'local_np', BANKS),
            'personalised_vs_own_tree_primary': contrast('pers', 'tree', P),
            'personalised_vs_finetune_primary': contrast('pers', 'finetune', P),
            'stack_vs_own_model_primary': contrast('stack', 'local_np', P),
            'blend_vs_own_model_primary': contrast('blend', 'local_np', P),
            'federated_vs_largest_banks_private_model_primary': contrast('fed', 'big_dp', P),
            'federated_vs_alone_same_schedule_primary': contrast('fed', 'local_dp_same', P),
            'single_donors_at_primary_bank': donors, 'best_single_donor': best_donor,
            'blend_minus_blend_with_best_single_donor_primary': contrast('blend', f'blend_donor{best_donor}', P),
            'pooled_tree_vs_own_model_per_bank': {b: contrast('pooled_tree', 'local_np', (b,)) for b in BANKS},
            'federated_noprivacy_vs_federated_per_bank': {b: contrast('fed_noprivacy', 'fed', (b,)) for b in BANKS}}
    R = {'sealed_frauds': {b: int(Y[b].sum()) for b in BANKS}, 'sealed_rows': {b: int(len(Y[b])) for b in BANKS},
         'primary_bank': PRIMARY,
         'selected': {'fed': sel['fed']['config'], 'local_np': sel['local_np']['config'], 'tree': sel['tree']['config'],
                      'local_dp': sel['local_dp']['config'], 'personalisation_rule': rule},
         'alpha': ALPHA, 'primary': prim, 'headline_method': headline, 'descriptive': desc}
    save_json(os.path.join(OUT, 'results.json'), R)

    f4 = lambda x: f'{x:.4f}'
    c = lambda r: f"{r['mean']:+.4f} ({r['wins']} / {r['losses']}, p {r['sign_flip_p']:.4f})"
    names = {b['bank']: b['device_os'] for b in load_json(os.path.join(DATA, 'meta.json'))['banks']}
    labels = {'P1_personalised_vs_own_model': "P1: personalised minus the bank's own model (no privacy noise)",
              'P3_federated_vs_private_alone': 'P3: DP federated model minus training alone under the same privacy budget',
              'P4_merged_ebm_vs_ebm_alone': 'P4: second model family (DP-EBM): five banks merged minus the bank alone, same budget'}
    L = ['# Bank Account Fraud study: results', '',
         f"Confirmation seeds 3 to 12. Test window: months 6 and 7. {len(V['checks'])}/{len(V['checks'])} verification checks passed. "
         f"Confirmatory contrasts are computed at bank {PRIMARY} ({names[PRIMARY]}, {R['sealed_frauds'][PRIMARY]} test frauds).", '',
         f"**The method (P1): {headline}.** Personalisation rule chosen on validation: `{rule}`.", '',
         f"| Contrast at bank {PRIMARY} | Mean AP gain | Minimum | Wins / losses | Sign-flip p | Holm p | {100 * level:.1f}% row-level interval | Reading |",
         '|---|---|---|---|---|---|---|---|']
    for k, r in prim.items():
        L.append(f"| {labels[k]} | {r['mean']:+.4f} | {r['min_gain']} | {r['wins']} / {r['losses']} | {r['sign_flip_p']:.4f} | {r['holm_p']:.4f} | "
                 f"[{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}] | {r['reading']} |")
    L += ['', f"Positive: mean gain at least the minimum, Holm-adjusted p at most {ALPHA}, interval above zero (P1 also needs the personalised "
          "model above the bank's own tree and above the federated model). No gain: the interval's upper end is below the minimum. Otherwise inconclusive.", '',
          '## Mean AP per bank (descriptive)', '',
          '| Bank | Test frauds | Federated (DP) | Own model, no noise | Own tree | Tree + federated score | Blend | Fine-tuned network | Alone, same schedule and budget | Alone, tuned private | DP-EBM alone | DP-EBM merged | Pooled tree, no privacy | Federated, no privacy |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    g = lambda a, b: f4(per_bank[a][b]['mean_ap']) if b in per_bank[a] else ''
    for b in BANKS:
        L.append(f"| {b} ({names[b]}){' small' if b in SMALL else ''} | {R['sealed_frauds'][b]} | " + ' | '.join(
            g(a, b) for a in ('fed', 'local_np', 'tree', 'stack', 'blend', 'finetune', 'local_dp_same', 'local_dp', 'ebm_alone', 'ebm_merged', 'pooled_tree', 'fed_noprivacy')) + ' |')
    L += ['', '## Frauds found in the top 2% of each bank\'s test rows (descriptive, mean over seeds)', '',
          '| Bank | Test frauds | Federated (DP) | Own model, no noise | Personalised | Alone, tuned private | Pooled tree, no privacy |', '|---|---|---|---|---|---|---|']
    t = lambda a, b: f"{per_bank[a][b]['mean_frauds_top2pct']:.1f}" if b in per_bank[a] else ''
    for b in BANKS:
        L.append(f"| {b} ({names[b]}) | {R['sealed_frauds'][b]} | {t('fed', b)} | {t('local_np', b)} | {t('pers', b)} | {t('local_dp', b)} | {t('pooled_tree', b)} |")
    L += ['', '## Other descriptive contrasts (mean AP gain, wins / losses over 10 seeds, sign-flip p)', '',
          '- Personalised minus own model, per bank: ' + '; '.join(f"bank {b} {c(desc['personalised_vs_own_model_per_bank'][b])}" for b in BANKS) + '.',
          '- Personalised minus federated, per bank (not a like-for-like comparison: the personalised model is not private for the bank\'s own rows): '
          + '; '.join(f"bank {b} {c(desc['personalised_vs_federated_per_bank'][b])}" for b in BANKS) + '.',
          '- Federated minus own model, per bank: ' + '; '.join(f"bank {b} {c(desc['federated_vs_own_model_per_bank'][b])}" for b in BANKS) + '.',
          '- Federated minus training privately alone, per small bank: ' + '; '.join(f"bank {b} {c(desc['federated_vs_private_alone_per_small_bank'][b])}" for b in SMALL) + '.',
          '- DP-EBM merged minus alone, per bank: ' + '; '.join(f"bank {b} {c(desc['merged_ebm_vs_ebm_alone_per_bank'][b])}" for b in BANKS) + '.',
          '- DP-EBM merged minus the DP federated model, per bank: ' + '; '.join(f"bank {b} {c(desc['merged_ebm_vs_federated_per_bank'][b])}" for b in BANKS) + '.',
          f"- Bank {PRIMARY}: personalised minus own tree {c(desc['personalised_vs_own_tree_primary'])}; minus the fine-tuned network {c(desc['personalised_vs_finetune_primary'])}; "
          f"tree + federated score minus own model {c(desc['stack_vs_own_model_primary'])}; blend minus own model {c(desc['blend_vs_own_model_primary'])}.",
          f"- Bank {PRIMARY}: federated minus the largest bank's private model {c(desc['federated_vs_largest_banks_private_model_primary'])}; "
          f"federated minus alone at the same schedule and budget {c(desc['federated_vs_alone_same_schedule_primary'])}.",
          f"- Does the federation add over one donor? At bank {PRIMARY}, own model blended with one other bank's private model, mean AP: "
          + '; '.join(f"bank {k} {f4(v['own_model_blended_with_donor'])}" for k, v in donors.items())
          + f". Blend with the federated model minus blend with the best single donor (bank {best_donor}, chosen on the test window, which favours the donor): "
          f"{c(desc['blend_minus_blend_with_best_single_donor_primary'])}.",
          '- Ceiling, pooled tree without privacy minus own model, per bank: ' + '; '.join(f"bank {b} {c(desc['pooled_tree_vs_own_model_per_bank'][b])}" for b in BANKS) + '.',
          '- Cost of privacy, federated without privacy minus federated, per bank: ' + '; '.join(f"bank {b} {c(desc['federated_noprivacy_vs_federated_per_bank'][b])}" for b in BANKS) + '.',
          f"- All five banks, fraud-weighted: personalised minus own model {c(desc['personalised_vs_own_model_all_banks'])}.",
          '', 'True-positive rates at a 5% false-positive rate and standard deviations are in `results.json`.']
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['fed', 'select', 'select-pers', 'choose', 'confirm', 'verify', 'analyse'])
    ap_.add_argument('what', nargs='?', choices=['fed', 'local', 'pers'], help='for choose')
    ap_.add_argument('--shard', default=None, help='k/n: run every n-th job starting at k')
    ap_.add_argument('--config', type=int, default=None, help='fed: index into FED_GRID; omit for the chosen one')
    ap_.add_argument('--seeds', default='0-2', help='fed: a seed or a range such as 3-12')
    ap_.add_argument('--actors', type=int, default=3)
    ap_.add_argument('--noprivacy', action='store_true', help='fed: the chosen schedule without clipping or noise (a descriptive ceiling)')
    a = ap_.parse_args()
    torch.set_num_threads(1)
    try:
        from keep_awake import keep_awake
        keep_awake()                                    # no idle sleep while this process lives
    except Exception:
        pass
    {'fed': fed, 'select': select, 'select-pers': select_pers, 'choose': choose, 'confirm': confirm, 'verify': verify,
     'analyse': analyse}[a.command](a)
