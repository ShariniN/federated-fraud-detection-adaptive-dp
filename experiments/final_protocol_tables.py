# -*- coding: utf-8 -*-
"""Tables for the final four-arm comparison (results/final/protocol_delta1e-7).

Run after the 12 runs, `verify_final_protocol.py runs` and
`FYP_RESULTS_ROOT=results/final/protocol_delta1e-7 python experiments/evaluate_federated.py --seeds 0 1 2`.
Writes RESULTS_TABLES.md next to PROTOCOL.md. The conclusions are written separately in FINAL_REPORT.md.
"""
import glob
import json
import os
from itertools import product

import numpy as np
import pandas as pd

PROTO = os.path.join('results', 'final', 'protocol_delta1e-7')
ARMS = ['baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system']
LABEL = {'baseline_dp_fedavg': 'A  DP-FedAvg', 'component1_only': 'B  adaptive clipping',
         'component2_only': 'C  uncertainty weighting', 'full_system': 'D  both components'}
ROLE = {'full_system': 'primary (confirmatory)', 'component1_only': 'secondary, RQ3 (confirmatory)',
        'component2_only': 'exploratory'}


def sign_flip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    return float(np.mean([abs(np.mean(d * np.array(s))) >= obs - 1e-12 for s in product((1, -1), repeat=len(d))]))


def table(rows, head):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def main():
    E = json.load(open(os.path.join(PROTO, 'evaluation', 'evaluation_summary.json')))
    V = json.load(open(os.path.join(PROTO, 'VERIFICATION.json')))
    P = json.load(open(os.path.join(PROTO, 'protocol.json')))
    ops = pd.read_csv(os.path.join(PROTO, 'evaluation', 'holdout_operating_points.csv'))
    ops = ops[ops.arm.isin(ARMS) & ops.seed.isin(P['seeds'])]
    assert (ops.alert_budget == P['alert_budget']).all(), 'alert budget must be exactly 1,181'
    L = [f"# Final comparison: result tables",
         '',
         f"Generated from `evaluation/` and `VERIFICATION.json` ({len(V['checks']) - len(V['failed'])}/{len(V['checks'])} "
         f"verification checks passed). Hold-out: {E['holdout_rows']:,} transactions, {E['holdout_frauds']:,} frauds; "
         f"alerts = top {P['alert_budget']:,} scores.", '']

    # per arm, mean +/- sd over seeds
    rows = []
    for a in ARMS:
        g = ops[ops.arm == a]
        f = lambda c, d=4: f"{g[c].mean():.{d}f} ± {g[c].std(ddof=1):.{d}f}"
        rows.append([LABEL[a], len(g), f('average_precision'), f('f1'), f('precision', 3), f('recall', 3),
                     f"{g.frauds_at_budget.mean():.1f} ± {g.frauds_at_budget.std(ddof=1):.1f}",
                     f"{g.false_alerts_at_budget.mean():.1f}"])
    L += ['## Hold-out results (mean ± sd over seeds 0-2)', '',
          table(rows, ['arm', 'seeds', 'average precision', 'F1 (validation-tuned)', 'precision', 'recall',
                       f"frauds in {P['alert_budget']:,} alerts", 'false alerts']), '']

    # per seed
    rows = []
    for s in P['seeds']:
        for a in ARMS:
            r = ops[(ops.arm == a) & (ops.seed == s)].iloc[0]
            rows.append([s, LABEL[a], f"{r.average_precision:.4f}", f"{r.f1:.4f}", f"{r.threshold:.5f}",
                         int(r.frauds_at_budget), int(r.false_alerts_at_budget)])
    L += ['## Per seed', '', table(rows, ['seed', 'arm', 'average precision', 'F1', 'validation threshold',
                                          'frauds in alerts', 'false alerts']), '']

    # paired differences vs A
    base = ops[ops.arm == ARMS[0]].set_index('seed')
    rows, fam = [], {}
    for a in ARMS[1:]:
        g = ops[ops.arm == a].set_index('seed')
        for metric, d in (('average_precision', 4), ('f1', 4), ('frauds_at_budget', 0)):
            diff = (g[metric] - base[metric]).loc[P['seeds']].astype(float).values
            p = sign_flip_p(diff)
            if metric == 'average_precision' and a in ('full_system', 'component1_only'):
                fam[a] = p
            rows.append([LABEL[a], ROLE[a], metric, ', '.join(f'{x:+.{d}f}' for x in diff), f'{diff.mean():+.{d}f}',
                         f'{diff.std(ddof=1):.{max(d, 1)}f}', f'{int((diff > 0).sum())}/{int((diff < 0).sum())}', f'{p:.2f}'])
    holm, running = {}, 0.0
    for i, (p, a) in enumerate(sorted((p, a) for a, p in fam.items())):
        running = max(running, min(1.0, (len(fam) - i) * p))
        holm[a] = running
    L += ['## Paired differences against A (same seed, same banks and folds)', '',
          table(rows, ['arm', 'role', 'metric', 'per-seed differences (seeds 0, 1, 2)', 'mean', 'sd of differences',
                       'wins/losses', 'sign-flip p']), '',
          'Holm-adjusted p for the confirmatory family (hold-out AP): '
          + ', '.join(f"{LABEL[a].split('  ')[0]} vs A = {holm[a]:.2f}" for a in holm)
          + '. With three seeds the smallest attainable two-sided p is 0.25.', '']
    dc = (ops[ops.arm == 'full_system'].set_index('seed').average_precision
          - ops[ops.arm == 'component2_only'].set_index('seed').average_precision).loc[P['seeds']]
    L += ['Exploratory: D − C hold-out AP per seed (seeds 0, 1, 2): ' + ', '.join(f'{x:+.4f}' for x in dc)
          + f'; mean {dc.mean():+.4f}.', '']
    bs = [[LABEL[a], f"[{r['average_precision']['bootstrap_ci95'][0]:+.4f}, {r['average_precision']['bootstrap_ci95'][1]:+.4f}]"]
          for a, r in E['paired_vs_reference'].items() if a in ARMS]
    L += ['Transaction-level bootstrap 95% interval for the seed-averaged AP difference (test-set sampling only; '
          'it ignores training-seed variance and is not a significance test):', '', table(bs, ['arm', 'interval']), '']

    # privacy per arm
    rows = []
    for a in ARMS:
        for s in P['seeds']:
            led = json.load(open(os.path.join(PROTO, 'federated', a, f'seed_{s}', 'privacy.json')))
            rows.append([LABEL[a], s, f"{led['training_transactions']['epsilon_max_over_banks']:.4f}",
                         f"{led['training_transactions']['delta']:g}", led['validation_transactions']['guarantee'],
                         f"{led['uncertainty_release_epsilon_total']:.2f}", led['federated_monitoring']])
    L += ['## Privacy ledgers', '', table(rows, ['arm', 'seed', 'training ε (max over banks)', 'δ',
                                                  'validation transactions', 'validation ε', 'monitoring']), '']

    # exploratory: bank weights and released uncertainty (history.json) against each bank's fraud (meta.json)
    meta = json.load(open(os.path.join(P['data_dir'], 'meta.json')))
    tf = {b['bank']: b['train'] for b in meta['banks']}
    total = sum(t['frauds'] for t in tf.values())
    W = []
    for a in ARMS:
        for s in P['seeds']:
            H = json.load(open(os.path.join(PROTO, 'federated', a, f'seed_{s}', 'history.json')))['history'][1:]
            for h in H:
                for i, c in enumerate(h['clients']):
                    W.append({'arm': a, 'seed': s, 'bank': c['client'], 'size_weight': h['size_weights'][i],
                              'weight': (h['weights'] or h['size_weights'])[i], 'u': c.get('uncertainty')})
    W = pd.DataFrame(W)
    rows = []
    for k in sorted(tf):
        g = W[W.bank == k]
        u = g[g.arm.isin(['component2_only', 'full_system'])].groupby('seed')['u'].mean()
        rows.append([k, f"{tf[k]['rows']:,}", f"{tf[k]['frauds']:,}", f"{tf[k]['frauds'] / tf[k]['rows']:.3f}",
                     f"{tf[k]['frauds'] / total:.3f}", f"{g[g.arm == 'baseline_dp_fedavg'].weight.mean():.3f}",
                     f"{g[g.arm == 'component2_only'].weight.mean():.3f}", f"{g[g.arm == 'full_system'].weight.mean():.3f}",
                     f"{u.min():.4f} to {u.max():.4f}"])
    L += ['## Exploratory: aggregation weight per bank', '',
          'Mean over rounds and seeds, from each run\'s `history.json`; training rows and frauds from '
          f"`{P['data_dir']}/meta.json`. Released u: the noised mean LAC statistic (arms C and D), range of per-seed means.", '',
          table(rows, ['bank', 'training rows', 'training frauds', 'fraud prevalence', 'share of all training frauds',
                       'weight A (size)', 'weight C', 'weight D', 'released u (C, D)']), '']

    # exploratory: bank-side clipping diagnostics (written locally, never transmitted)
    rows = []
    for a in ARMS:
        for s in P['seeds']:
            D = []
            for f in sorted(glob.glob(os.path.join(PROTO, 'federated', a, f'seed_{s}', 'bank_diagnostics', 'bank_*.jsonl'))):
                with open(f, encoding='utf-8') as fh:
                    D += [json.loads(line) for line in fh]
            D = pd.DataFrame(D)
            rows.append([LABEL[a], s, f'{D.fraud_row_share.mean():.4f}', f'{D.fraud_signal_share.mean():.4f}',
                         f'{D.fraud_signal_share_uniform.mean():.4f}', f'{D.adapt_affected_frac.mean():.4f}',
                         f'{D.clip_frac.mean():.4f}'])
    L += ['## Exploratory: adaptive-clipping diagnostics', '',
          'Means over banks and rounds of `bank_diagnostics/bank_*.jsonl` (bank-side logs, never sent to the server). '
          '"Uniform" is the fraud share the same batches would have had under uniform clipping at C.', '',
          table(rows, ['arm', 'seed', 'fraud share of rows', 'fraud share of clipped signal',
                       'same, uniform clipping', 'rows the adaptive bound changed', 'rows clipped']), '']

    # exploratory: EMA of global models (noise removal), pooled validation AP in the final round
    rows, better = [], {}
    for a in ARMS:
        for s in P['seeds']:
            h = json.load(open(os.path.join(PROTO, 'federated', a, f'seed_{s}', 'history.json')))['history'][-1]
            ema = h['ema_validation_auc_pr']
            for b, v in ema.items():
                better.setdefault(b, []).append(v > h['global']['auc_pr'])
            rows.append([LABEL[a], s, f"{h['global']['auc_pr']:.4f}"] + [f'{ema[b]:.4f}' for b in sorted(ema)])
    betas = sorted(better)
    L += ['## Exploratory: EMA of global models (validation only)', '',
          'Pooled validation AP after round 20, from `history.json`. EMA checkpoints (`ema_<β>.npz`) exist for every run; '
          'none has been scored on the hold-out. Runs where the EMA beats the last model: '
          + ', '.join(f'β = {b}: {sum(better[b])}/{len(better[b])}' for b in betas) + '.', '',
          table(rows, ['arm', 'seed', 'last model'] + [f'EMA β = {b}' for b in betas]), '']
    with open(os.path.join(PROTO, 'RESULTS_TABLES.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
