# -*- coding: utf-8 -*-
"""Federate privately, then personalise locally: a PILOT on previously read IEEE-CIS rows.

Protocol: results/final/protocol_personalisation/PROTOCOL.md (recorded before any run).

    python experiments/personalisation.py fit [--shard k/n]   # seeds 3-12: fit local models, store scores
    python experiments/personalisation.py verify              # checks before results are read
    python experiments/personalisation.py analyse             # the pre-declared analysis

For each bank and seed there are four candidate scorers: FED (the stored DP-FedAvg model), LOCAL
(the bank's own non-private tree model), STACK (the same tree with the FED logit as one extra
input) and BLEND (the mean of the FED and LOCAL logits). The bank chooses among them on its own
validation fold. A fifth scorer, FINETUNE (the FED network fine-tuned on the bank's own rows without
noise, the published way to personalise), is a comparator and is never chosen. This script trains
no federated or private model. It loads the same four fold types as
experiments/federation_benefit.py and nothing from the frozen chronological test period.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import federation_benefit as fb                                    # noqa: E402  (fold loaders, tree fit, statistics)
from src.evaluation.metrics import predict_fraud_proba             # noqa: E402
from src.federated.simulation import load_global_model             # noqa: E402

OUT = os.path.join('results', 'final', 'protocol_personalisation')
PREV = os.path.join('results', 'final', 'protocol_federation_benefit', 'confirmation')
SEEDS = fb.CONF_SEEDS
BANKS, SMALL = fb.BANKS, fb.SMALL
MID = (0, 2)                                                       # primary: small banks with 100 to 1,000 training frauds
TREE = dict(kind='np_tree', lr=0.05, leaves=15)                    # fixed by E-0003's selection
CANDIDATES = ('fed', 'local', 'stack', 'blend')
ARMS = CANDIDATES + ('finetune',)
MIN_EFFECT = 0.015
N_BOOT = 1000


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def script_sha():
    with open(os.path.abspath(__file__), 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()


def write_protocol_json():
    path = os.path.join(OUT, 'protocol.json')
    if os.path.exists(path):
        return
    from _common import folds_fingerprint
    fb.save_json(path, {'recorded': time.strftime('%Y-%m-%d %H:%M'), 'script_sha256': script_sha(),
                        'federation_benefit_sha256': fb.script_sha(), 'folds_sha256': folds_fingerprint(fb.DATA),
                        'seeds': SEEDS, 'primary_banks': MID, 'small_banks': SMALL, 'tree': TREE, 'candidates': CANDIDATES,
                        'comparator': 'finetune', 'min_effect': MIN_EFFECT, 'bootstrap': N_BOOT})


def finetune(seed, bank, fed, X, y, batch=256, lr=1e-3, max_epochs=30, patience=3):
    """Non-private fine-tuning of the federated network on the bank's own rows. Early stopping uses a
    held-out 15% of the TRAINING fold, so the validation fold stays for the choice between scorers."""
    rng = np.random.default_rng(seed * 1009 + bank)
    idx = rng.permutation(len(y))
    n_hold = max(1, int(0.15 * len(y)))
    hold, keep = idx[:n_hold], idx[n_hold:]
    Xh, yh = X[hold], y[hold]
    Xt, yt = torch.as_tensor(X[keep], dtype=torch.float32), torch.as_tensor(y[keep], dtype=torch.long)
    torch.manual_seed(seed * 100003 + bank * 1009 + 41)
    gen = torch.Generator().manual_seed(seed * 100003 + bank * 1009 + 43)
    opt = torch.optim.Adam(fed.parameters(), lr=lr)
    crit = torch.nn.CrossEntropyLoss()
    score = lambda: float(average_precision_score(yh, predict_fraud_proba(fed, Xh))) if yh.sum() > 0 else 0.0
    best, best_state, bad, epochs = score(), {k: v.detach().clone() for k, v in fed.state_dict().items()}, 0, 0
    for epoch in range(1, max_epochs + 1):
        fed.train()
        perm = torch.randperm(len(yt), generator=gen)
        for lo in range(0, len(yt), batch):
            b_ = perm[lo:lo + batch]
            opt.zero_grad()
            crit(fed(Xt[b_]), yt[b_]).backward()
            opt.step()
        cur = score()
        if cur > best + 1e-6:
            best, bad, epochs = cur, 0, epoch
            best_state = {k: v.detach().clone() for k, v in fed.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    fed.load_state_dict(best_state)
    return fed, epochs


def fit(args):
    """Fit LOCAL, STACK and FINETUNE for every bank and seed and store every scorer's scores on the
    validation fold and on the evaluation rows. Only training and validation metrics are computed here."""
    write_protocol_json()
    jobs = [(s, b) for s in SEEDS for b in BANKS]
    for s, b in fb.shard(jobs, args.shard):
        base = os.path.join(OUT, 'scores', f'b{b}__s{s}')
        if os.path.exists(base + '.json'):
            continue
        t0 = time.time()
        fed = load_global_model(fb.fed_dir(s), fb.DIM)
        Xt, yt = fb.fold(b, 'train')
        Xv, yv = fb.fold(b, 'validation')
        Xe, ye, _ = fb.eval_rows(b)
        Xt, Xv = np.asarray(Xt), np.asarray(Xv)
        f_t, f_v, f_e = (logit(fb.proba(fed, X)) for X in (Xt, Xv, Xe))
        local, _ = fb.train_np_tree(s, Xt, yt, TREE)
        l_v, l_e = logit(fb.proba(local, Xv)), logit(fb.proba(local, Xe))
        stack, _ = fb.train_np_tree(s, np.column_stack([Xt, f_t.astype(np.float32)]), yt, TREE)
        s_v = logit(fb.proba(stack, np.column_stack([Xv, f_v.astype(np.float32)])))
        s_e = logit(fb.proba(stack, np.column_stack([Xe, f_e.astype(np.float32)])))
        tuned, ft_epochs = finetune(s, b, fed, Xt, yt)               # modifies `fed`; its scores were taken above
        t_v, t_e = logit(fb.proba(tuned, Xv)), logit(fb.proba(tuned, Xe))
        val = {'fed': f_v, 'local': l_v, 'stack': s_v, 'blend': 0.5 * (f_v + l_v), 'finetune': t_v}
        ev = {'fed': f_e, 'local': l_e, 'stack': s_e, 'blend': 0.5 * (f_e + l_e), 'finetune': t_e}
        os.makedirs(os.path.dirname(base), exist_ok=True)
        np.savez_compressed(base + '.npz', **{f'val_{k}': v.astype(np.float32) for k, v in val.items()},
                            **{f'eval_{k}': v.astype(np.float32) for k, v in ev.items()})
        val_ap = {k: float(average_precision_score(yv, v)) for k, v in val.items()}
        fb.save_json(base + '.json', {'bank': b, 'seed': s, 'validation_ap': val_ap, 'finetune_epochs': ft_epochs,
                                      'fed_ap_on_training_rows': float(average_precision_score(yt, f_t)),
                                      'seconds': round(time.time() - t0, 1)})
        fb.log(f"fit bank {b} seed {s}: validation AP " + ', '.join(f'{k} {v:.4f}' for k, v in val_ap.items())
               + f" ({time.time() - t0:.0f}s)")


def verify(args):
    from _common import folds_fingerprint
    P = fb.load_json(os.path.join(OUT, 'protocol.json'))
    rows = []

    def chk(name, ok, detail=''):
        rows.append({'check': name, 'ok': bool(ok), 'detail': str(detail)})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))

    chk('fold hash equals the protocol', folds_fingerprint(fb.DATA) == fb.FOLD_HASH == P['folds_sha256'])
    chk('script unchanged since the first run', script_sha() == P['script_sha256'], script_sha()[:12])
    chk('helper script unchanged since the first run', fb.script_sha() == P['federation_benefit_sha256'])
    src = open(os.path.abspath(__file__), encoding='utf-8').read()
    chk('script cannot open the frozen test period', not any(t in src for t in ('load_' + 'holdout', 'hold' + 'out_'))
        and fb.FOLDS == ('train', 'validation', 'test', 'calibration'))
    missing = [f'b{b}__s{s}' for s in SEEDS for b in BANKS if not os.path.exists(os.path.join(OUT, 'scores', f'b{b}__s{s}.json'))]
    chk(f'all {len(SEEDS) * len(BANKS)} bank-seed fits complete', not missing, missing[:5])
    for s in SEEDS:
        for b in BANKS:
            p = os.path.join(OUT, 'scores', f'b{b}__s{s}.npz')
            if not os.path.exists(p):
                continue
            z = np.load(p)
            old_fed = logit(np.load(os.path.join(PREV, f'fed__s{s}.npz'))[f'b{b}'])
            old_loc = logit(np.load(os.path.join(PREV, f'local_np__b{b}__s{s}.npz'))[f'b{b}'])
            chk(f'bank {b} seed {s}: federated scores equal those stored by the earlier experiment',
                np.allclose(z['eval_fed'], old_fed, atol=1e-4), float(np.abs(z['eval_fed'] - old_fed).max()))
            y = fb.eval_rows(b)[1]                      # the tree fit is deterministic; allow for thread-order rounding
            d_ap = abs(average_precision_score(y, z['eval_local']) - average_precision_score(y, old_loc))
            chk(f'bank {b} seed {s}: local tree reproduces the earlier experiment (AP within 1e-4)', d_ap < 1e-4,
                f"max score difference {float(np.abs(z['eval_local'] - old_loc).max()):.2e}")
    failed = [r for r in rows if not r['ok']]
    fb.save_json(os.path.join(OUT, 'VERIFICATION.json'), {'checks': rows, 'failed': failed})
    print(f'{len(rows) - len(failed)}/{len(rows)} checks passed')
    sys.exit(1 if failed else 0)


def choose(val_ap, options):
    """The scorer with the highest validation AP; ties go to the earlier name in `options`."""
    return max(options, key=lambda k: (val_ap[k], -options.index(k)))


def analyse(args):
    V = fb.load_json(os.path.join(OUT, 'VERIFICATION.json'))
    if V['failed']:
        raise SystemExit('verification has failed checks; fix them before reading results')
    Y = {b: fb.eval_rows(b)[1] for b in BANKS}
    NT = {b: fb.eval_rows(b)[2] for b in BANKS}
    YV = {b: fb.fold(b, 'validation')[1] for b in BANKS}
    EV, VA, INFO = {}, {}, {}
    for s in SEEDS:
        for b in BANKS:
            z = np.load(os.path.join(OUT, 'scores', f'b{b}__s{s}.npz'))
            EV[s, b] = {k: z[f'eval_{k}'] for k in ARMS}
            VA[s, b] = {k: z[f'val_{k}'] for k in ARMS}
            INFO[s, b] = fb.load_json(os.path.join(OUT, 'scores', f'b{b}__s{s}.json'))
    AP = average_precision_score

    def picks(s, b, vrows=None):
        """(personalised, better-of-two): the scorers a bank would choose on its validation fold."""
        y = YV[b] if vrows is None else YV[b][vrows]
        va = {k: float(AP(y, VA[s, b][k] if vrows is None else VA[s, b][k][vrows])) for k in CANDIDATES}
        return choose(va, list(CANDIDATES)), choose(va, ['fed', 'local'])

    PICK = {(s, b): picks(s, b) for s in SEEDS for b in BANKS}
    # sensitivity: one choice per bank from the mean validation AP over the confirmation seeds
    ONCE = {b: choose({k: float(np.mean([INFO[s, b]['validation_ap'][k] for s in SEEDS])) for k in CANDIDATES}, list(CANDIDATES)) for b in BANKS}

    def arm_scores(arm, s, b, pick=None):
        p = pick or PICK[s, b]
        name = {'personalised': p[0], 'better_of_two': p[1], 'personalised_once': ONCE[b]}.get(arm, arm)
        return EV[s, b][name]

    def ap(arm, s, b, rows=None, pick=None):
        sc = arm_scores(arm, s, b, pick)
        return float(AP(Y[b] if rows is None else Y[b][rows], sc if rows is None else sc[rows]))

    def contrast(a, c, banks, weighted=True, rows_of=None):
        w = {b: (int(Y[b].sum()) if rows_of is None else int(Y[b][rows_of[b]].sum())) if weighted else 1 for b in banks}
        d = [fb.weighted_gain({b: ap(a, s, b, None if rows_of is None else rows_of[b]) for b in banks},
                              {b: ap(c, s, b, None if rows_of is None else rows_of[b]) for b in banks}, w) for s in SEEDS]
        return {'per_seed': d, 'mean': float(np.mean(d)), 'wins': int(np.sum(np.array(d) > 0)),
                'losses': int(np.sum(np.array(d) < 0)), 'sign_flip_p': fb.sign_flip_p(d)}

    # PRIMARY: what the combination adds at the mid-sized small banks. The interval resamples evaluation rows
    # AND validation rows (the choice is redone inside every draw), nested over seeds.
    primary = contrast('personalised', 'better_of_two', MID)
    rng, boots = np.random.default_rng(20261223), []
    ev_strata = {b: [np.flatnonzero(Y[b] == c) for c in (0, 1)] for b in MID}
    va_strata = {b: [np.flatnonzero(YV[b] == c) for c in (0, 1)] for b in MID}
    wts = {b: int(Y[b].sum()) for b in MID}
    for _ in range(N_BOOT):
        seeds = rng.choice(SEEDS, len(SEEDS))
        er = {b: np.concatenate([rng.choice(ix, len(ix)) for ix in ev_strata[b]]) for b in MID}
        vr = {b: np.concatenate([rng.choice(ix, len(ix)) for ix in va_strata[b]]) for b in MID}
        vals = []
        for s in seeds:
            pk = {b: picks(s, b, vr[b]) for b in MID}
            vals.append(fb.weighted_gain({b: ap('personalised', s, b, er[b], pk[b]) for b in MID},
                                         {b: ap('better_of_two', s, b, er[b], pk[b]) for b in MID}, wts))
        boots.append(np.mean(vals))
    primary['bootstrap_ci95'] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    primary['pilot_signal'] = bool(primary['mean'] >= MIN_EFFECT and primary['sign_flip_p'] <= 0.05 and primary['bootstrap_ci95'][0] > 0)

    R = {'evaluation_frauds': {b: int(Y[b].sum()) for b in BANKS}, 'validation_frauds': {b: int(YV[b].sum()) for b in BANKS},
         'min_effect': MIN_EFFECT, 'primary_personalised_vs_better_of_two_banks_0_2': primary,
         'chosen_counts': {b: {k: sum(PICK[s, b][0] == k for s in SEEDS) for k in CANDIDATES} for b in BANKS},
         'chosen_once_per_bank': ONCE}
    arms = ARMS + ('personalised', 'better_of_two', 'personalised_once')
    d = {'mean_ap': {a: {b: float(np.mean([ap(a, s, b) for s in SEEDS])) for b in BANKS} for a in arms},
         'top2pct_frauds': {a: {b: float(np.mean([fb.top_frauds(Y[b], arm_scores(a, s, b)) for s in SEEDS])) for b in BANKS} for a in arms},
         'primary_contrast_per_bank': {b: contrast('personalised', 'better_of_two', (b,)) for b in BANKS},
         'primary_with_one_choice_per_bank': contrast('personalised_once', 'better_of_two', MID),
         'personalised_vs_local_small_banks': contrast('personalised', 'local', SMALL),
         'personalised_vs_local_banks_0_2': contrast('personalised', 'local', MID),
         'personalised_vs_fed_per_bank': {b: contrast('personalised', 'fed', (b,)) for b in BANKS},
         'personalised_vs_finetune_banks_0_2': contrast('personalised', 'finetune', MID),
         'finetune_vs_fed_per_bank': {b: contrast('finetune', 'fed', (b,)) for b in BANKS},
         'stack_vs_local_banks_0_2': contrast('stack', 'local', MID), 'blend_vs_local_banks_0_2': contrast('blend', 'local', MID),
         'primary_test_fold_only': contrast('personalised', 'better_of_two', MID, rows_of={b: np.arange(len(Y[b])) < NT[b] for b in BANKS}),
         'fed_ap_training_vs_validation_rows': {b: {'training': float(np.mean([INFO[s, b]['fed_ap_on_training_rows'] for s in SEEDS])),
                                                    'validation': float(np.mean([INFO[s, b]['validation_ap']['fed'] for s in SEEDS]))} for b in BANKS}}
    pairs = [(s, b) for s in SEEDS for b in BANKS]
    d['share_more_than_0.01_below_local'] = float(np.mean([ap('personalised', s, b) < ap('local', s, b) - 0.01 for s, b in pairs]))
    d['share_more_than_0.01_below_fed'] = float(np.mean([ap('personalised', s, b) < ap('fed', s, b) - 0.01 for s, b in pairs]))
    R['descriptive'] = d
    fb.save_json(os.path.join(OUT, 'results.json'), R)

    f4 = lambda x: f'{x:.4f}'
    c = lambda r: f"{r['mean']:+.4f} ({r['wins']} / {r['losses']}, p {r['sign_flip_p']:.4f})"
    m = d['mean_ap']
    L = ['# Federate privately, then personalise locally: pilot results (IEEE-CIS, previously read rows)', '',
         f"Seeds 3 to 12. Evaluation rows: each bank's test and calibration folds. {len(V['checks'])}/{len(V['checks'])} verification checks passed. "
         'A pilot: no result here is a confirmed finding.', '', '## Primary: what the combination adds at banks 0 and 2', '',
         '| Contrast | Mean AP gain | Wins / losses | Sign-flip p | 95% interval (evaluation and validation rows resampled) | Pilot signal |', '|---|---|---|---|---|---|',
         f"| Personalised minus the better of the federated and local models | {primary['mean']:+.4f} | {primary['wins']} / {primary['losses']} | "
         f"{primary['sign_flip_p']:.4f} | [{primary['bootstrap_ci95'][0]:+.4f}, {primary['bootstrap_ci95'][1]:+.4f}] | {'yes' if primary['pilot_signal'] else 'no'} |",
         '', f"A pilot signal needs a mean gain of at least {MIN_EFFECT}, p at most 0.05 and an interval above zero.", '',
         '## Mean AP per bank (descriptive)', '',
         '| Bank | Evaluation frauds | Federated (DP) | Local tree | Tree + federated score | Blend | Fine-tuned network | Personalised | Better of two | Chosen (fed / local / stack / blend) |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for b in BANKS:
        cc = R['chosen_counts'][b]
        L.append(f"| {b} | {R['evaluation_frauds'][b]} | {f4(m['fed'][b])} | {f4(m['local'][b])} | {f4(m['stack'][b])} | {f4(m['blend'][b])} | {f4(m['finetune'][b])} | "
                 f"{f4(m['personalised'][b])} | {f4(m['better_of_two'][b])} | {cc['fed']} / {cc['local']} / {cc['stack']} / {cc['blend']} |")
    L += ['', '## Descriptive contrasts (mean AP gain, wins / losses over 10 seeds, sign-flip p)', '',
          f"- Primary contrast per bank: " + '; '.join(f"bank {b} {c(d['primary_contrast_per_bank'][b])}" for b in BANKS) + '.',
          f"- Primary contrast with one choice per bank instead of one per seed: {c(d['primary_with_one_choice_per_bank'])}; choices {ONCE}.",
          f"- Primary contrast on the test fold only: {c(d['primary_test_fold_only'])}.",
          f"- Tree + federated score minus local tree, banks 0 and 2: {c(d['stack_vs_local_banks_0_2'])}. Blend minus local tree: {c(d['blend_vs_local_banks_0_2'])}.",
          f"- Personalised minus the bank's own tree: banks 0 and 2 {c(d['personalised_vs_local_banks_0_2'])}; all three small banks {c(d['personalised_vs_local_small_banks'])} (bank 3's gap was already known).",
          f"- Personalised minus the fine-tuned network, banks 0 and 2: {c(d['personalised_vs_finetune_banks_0_2'])}.",
          f"- Personalised minus the DP federated model used directly, per bank: " + '; '.join(f"bank {b} {d['personalised_vs_fed_per_bank'][b]['mean']:+.4f}" for b in BANKS)
          + '. The personalised model is non-private for the bank\'s own rows and is not released, so this is not a like-for-like comparison with a DP model.',
          f"- Share of bank-seed pairs where the personalised model is more than 0.01 AP below the local tree: {d['share_more_than_0.01_below_local']:.2f}; below the federated model: {d['share_more_than_0.01_below_fed']:.2f}.",
          f"- Federated AP on a bank's training rows against its validation rows: " + '; '.join(f"bank {b} {d['fed_ap_training_vs_validation_rows'][b]['training']:.3f} / {d['fed_ap_training_vs_validation_rows'][b]['validation']:.3f}" for b in BANKS) + '.',
          '', 'Frauds in the top 2% per bank and scorer are in `results.json`.']
    with open(os.path.join(OUT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument('command', choices=['fit', 'verify', 'analyse'])
    ap_.add_argument('--shard', default=None, help='k/n: run every n-th job starting at k')
    a = ap_.parse_args()
    torch.set_num_threads(1)
    try:
        from keep_awake import keep_awake
        keep_awake()                                    # no idle sleep while this process lives
    except Exception:
        pass
    {'fit': fit, 'verify': verify, 'analyse': analyse}[a.command](a)
