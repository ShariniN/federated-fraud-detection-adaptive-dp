# -*- coding: utf-8 -*-
"""Compile every finished final-phase experiment into results/final/RESULTS.md.

Safe to run at any time: sections whose inputs do not exist yet are listed as pending.

    python experiments/final_report.py
"""
import datetime
import glob
import json
import os

import numpy as np

from _common import RESULTS_ROOT, load_json, write_markdown_table, selected

FED = os.path.join(RESULTS_ROOT, 'federated')
SHORT = {'baseline_dp_fedavg': 'A: DP-FedAvg', 'component1_only': 'B: + adaptive clipping',
         'component2_only': 'C: + uncertainty weights (as proposed)', 'full_system': 'D: full system (as proposed)',
         'component2_benign': 'C2: + prevalence-neutral weights', 'full_system_benign': 'D2: full system, corrected',
         'fedavg_nonprivate': 'FedAvg without DP', 'fedprox_dp': 'FedProx with DP'}


def J(*parts):
    path = os.path.join(RESULTS_ROOT, *parts)
    return load_json(path) if os.path.exists(path) else None


def summaries(name, base=FED):
    return [load_json(p) for p in sorted(glob.glob(os.path.join(base, name, 'seed_*', 'summary.json')))]


def ms(values, d=4):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return '-'
    return f'{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}' if len(v) > 1 else f'{v.mean():.{d}f}'


def main():
    sel = selected()
    L = ['# Final results', '',
         f'Compiled {datetime.datetime.now():%d %b %Y %H:%M} from `results/final`. Mean ± sample standard deviation over seeds.',
         'Hold-out metrics (latest 10% of transactions, 59,054 rows) are computed for every run, but no selection '
         'step reads them; every choice was fixed on validation data. The confirmatory tests (D vs A, B vs A on '
         'hold-out AP, Holm-adjusted) were declared before any hold-out evaluation; all other comparisons are exploratory.', '']

    # ------------------------------------------------------------ selections
    L += ['## Decisions fixed on validation data', '']
    ev = sel.get('evidence', {})
    rows = []
    for step, label in (('dataset', 'feature representation'), ('clip', 'clipping bound C'), ('lambda', 'adaptation strength λ'),
                        ('system', 'full-system variant for the sweeps')):
        if step in ev:
            cands = '; '.join(f"{k}: {v['mean_validation_auc_pr']:.4f}" for k, v in ev[step]['candidates'].items())
            rows.append([label, str(ev[step]['choice']), ev[step]['rule'], cands])
    if 'ema_beta' in sel:
        rows.append(['EMA β (noise removal)', str(sel['ema_beta']), 'largest mean validation-AP gain over the last iterate',
                     '; '.join(f"β={b}: {v['mean_gain_vs_last_iterate']:+.4f}" for b, v in ev.get('system', {}).get('ema', {}).items())])
    L += [write_markdown_table(rows, ['decision', 'choice', 'rule', 'validation AP per candidate']) if rows else '_pending_', '']

    # ------------------------------------------------------------ federated hold-out
    E = J('evaluation', 'evaluation_summary.json')
    L += ['## Federated benchmark (Flower, ε = 3 per bank, δ = 1e-5, 20 rounds)', '']
    if E:
        rows = []
        for a, s in E['arms'].items():
            f = lambda m, d=4: f"{s[m]['mean']:.{d}f} ± {s[m]['sd']:.{d}f}"
            rows.append([SHORT.get(a, a), len(s['seeds']), f('average_precision'), f('auc_roc'), f('f1', 3),
                         f('recall_at_1pct_fpr', 3), f"{s['frauds_at_budget']['mean']:.1f}",
                         f"{100 * s['fraud_dollar_share_at_budget']['mean']:.1f}%",
                         f"{s['borderline_frauds_at_budget']['mean']:.1f}", f('borderline_recall', 3)])
        L += [write_markdown_table(rows, ['arm', 'seeds', 'AP', 'ROC-AUC', 'F1', 'recall @1% FPR', 'frauds in 2% alerts',
                                          'fraud $ in alerts', 'borderline frauds in alerts', 'borderline recall']), '',
              f"Alerts are the top {100 * E['alert_fraction']:.0f}% of hold-out transactions by score "
              f"({E['holdout_frauds']:,} frauds in total). Borderline rows: {E['borderline_rows']:,} transactions "
              f"({E['borderline_frauds']} frauds) that the reference DP-FedAvg model scores near its validation threshold.", '',
              '### Paired comparison with DP-FedAvg', '']
        rows = []
        for a, r in E['paired_vs_reference'].items():
            m = r['average_precision']
            rows.append([SHORT.get(a, a), r.get('role', 'exploratory'), len(r['seeds']), f"{m['mean_difference']:+.4f}",
                         f"{m['wins']}/{m['losses']}", f"{m['sign_flip_p']:.3f}",
                         f"{m['holm_p']:.3f}" if 'holm_p' in m else '-', f"{m['wilcoxon_p']:.3f}",
                         f"[{m['bootstrap_ci95'][0]:+.4f}, {m['bootstrap_ci95'][1]:+.4f}]",
                         f"{r['borderline_frauds_at_budget']['mean_difference']:+.2f}",
                         f"{r['fraud_dollar_share_at_budget']['mean_difference'] * 100:+.2f} pp"])
        L += [write_markdown_table(rows, ['arm', 'role', 'seeds', 'mean AP change', 'wins/losses', 'sign-flip p', 'Holm p',
                                          'Wilcoxon p', 'bootstrap 95% CI (AP)', 'borderline frauds change',
                                          'fraud $ change']), '']
    else:
        L += ['_pending: python experiments/evaluate_federated.py_', '']
    Ee = J('evaluation', 'evaluation_summary_ema.json')
    if E and Ee:
        rows = [[SHORT.get(a, a), f"{E['arms'][a]['average_precision']['mean']:.4f}",
                 f"{Ee['arms'][a]['average_precision']['mean']:.4f}",
                 f"{Ee['arms'][a]['average_precision']['mean'] - E['arms'][a]['average_precision']['mean']:+.4f}"]
                for a in E['arms'] if a in Ee['arms']]
        L += [f"### Noise removal by post-processing (EMA of the global model, β = {sel.get('ema_beta')})", '',
              write_markdown_table(rows, ['arm', 'last global model AP', 'EMA model AP', 'change']), '']

    # ------------------------------------------------------------ mechanism diagnostics
    meta_path = os.path.join(sel.get('data_dir', 'data/final/pca72'), 'meta.json')
    if os.path.exists(meta_path):
        meta = load_json(meta_path)
        tot = sum(b['train']['frauds'] for b in meta['banks'])
        rows = []
        for b in meta['banks']:
            row = [f"Bank {b['bank']}", f"{b['train']['rows']:,}", f"{100 * b['train']['frauds'] / b['train']['rows']:.1f}%",
                   f"{100 * b['train']['frauds'] / tot:.1f}%"]
            for arm in ('baseline_dp_fedavg', 'component2_only', 'component2_benign'):
                ws = []
                for p in glob.glob(os.path.join(FED, arm, 'seed_*', 'history.json')):
                    H = load_json(p)['history']
                    ws += [(h['weights'] or h['size_weights'])[b['bank']] for h in H[1:]]
                row.append(f'{np.mean(ws):.3f}' if ws else '-')
            rows.append(row)
        L += ['## Why the proposed uncertainty weighting loses accuracy', '',
              write_markdown_table(rows, ['bank', 'training rows', 'fraud rate', 'share of all fraud', 'weight A (size)',
                                          'weight C (marginal uncertainty)', 'weight C2 (legitimate-only uncertainty)']), '',
              'The proposed statistic is the mean LAC score over all validation rows. Frauds have high LAC scores, so the '
              'statistic grows with fraud prevalence and the bank holding the most fraud receives the least weight. '
              'The corrective variant C2 (declared before it was run) measures uncertainty on legitimate transactions only.', '']

    diag_rows = []
    for arm, lam in (('baseline_dp_fedavg', 0.0), ('lambda_0.25', 0.25), ('component1_only', 0.5), ('lambda_0.75', 0.75), ('lambda_1', 1.0)):
        vals = {}
        for f in glob.glob(os.path.join(FED, arm, 'seed_*', 'bank_diagnostics', 'bank_*.jsonl')):
            for line in open(f, encoding='utf-8'):
                r = json.loads(line)
                for k in ('fraud_row_share', 'fraud_signal_share', 'fraud_signal_share_uniform', 'clip_frac', 'adapt_affected_frac'):
                    if k in r:
                        vals.setdefault(k, []).append(r[k])
        if vals:
            diag_rows.append([lam] + [f"{np.mean(vals.get(k, [np.nan])):.3f}" for k in
                                      ('fraud_row_share', 'fraud_signal_share', 'fraud_signal_share_uniform', 'clip_frac', 'adapt_affected_frac')])
        s = summaries(arm)
        if s and diag_rows and diag_rows[-1][0] == lam:
            diag_rows[-1] += [ms([x['final_validation_auc_pr'] for x in s]), ms([x['auc_pr'] for x in s]), len(s)]
    if diag_rows:
        L += ['## Inside adaptive clipping (Component 1)', '',
              write_markdown_table(diag_rows, ['λ', 'fraud share of rows', 'fraud share of clipped gradient',
                                               'same under uniform clipping', 'rows clipped', 'rows the adaptive bound changed',
                                               'validation AP', 'hold-out AP', 'seeds']), '',
              'Bank-side diagnostics averaged over banks, rounds and seeds (never transmitted to the server).', '']

    # ------------------------------------------------------------ sweeps
    best = sel.get('best_system', 'full_system_benign')
    rows = []
    for label, suf in (('ε = 1', '_eps1'), ('ε = 3', ''), ('ε = 8', '_eps8'), ('α = 0.1', '_alpha0.1'), ('α = 0.5', ''), ('α = 5', '_alpha5')):
        a, b = summaries('baseline_dp_fedavg' + suf), summaries(best + suf)
        if a or b:
            rows.append([label, ms([x['auc_pr'] for x in a]), ms([x['auc_pr'] for x in b]), f'{len(a)}/{len(b)}'])
    if rows:
        L += ['## Privacy budget and heterogeneity sweeps', '',
              write_markdown_table(rows, ['setting', 'A: DP-FedAvg hold-out AP', f'{SHORT.get(best, best)} hold-out AP', 'seeds']), '']
    rows = []
    for name in ('fedavg_nonprivate', 'fedprox_dp', 'model_lr', 'model_resnet'):
        s = summaries(name)
        if s:
            rows.append([name, len(s), ms([x['auc_pr'] for x in s]), ms([x['epsilon_max'] for x in s], 3)])
    B = J('baselines', 'baselines.json')
    if B:
        for arm in sorted({r['arm'] for r in B['centralised']}):
            rs = [r for r in B['centralised'] if r['arm'] == arm]
            rows.append([arm, len(rs), ms([r['auc_pr'] for r in rs]), ms([r['epsilon'] for r in rs], 3)])
    if rows:
        L += ['## Reference systems', '', write_markdown_table(rows, ['system', 'seeds', 'hold-out AP', 'ε']), '']
    if B and B.get('local_only'):
        rows = []
        for arm in sorted({r['arm'] for r in B['local_only']}):
            for cid in sorted({r['client'] for r in B['local_only']}):
                rs = [r for r in B['local_only'] if r['arm'] == arm and r['client'] == cid]
                rows.append([arm, cid, ms([r['local_test']['auc_pr'] for r in rs]), ms([r['holdout']['auc_pr'] for r in rs])])
        L += ['### Each bank on its own (what federation must beat)', '',
              write_markdown_table(rows, ['training', 'bank', 'AP on own test fold', 'hold-out AP']), '']

    # ------------------------------------------------------------ robustness
    rows = []
    for rule in ('size', 'uncertainty', 'uncertainty_clipped', 'trimmed_mean', 'median'):
        r = [rule]
        for attack in ('clean', 'label_flip', 'model_replacement'):
            s = summaries(f'{attack}__{rule}', os.path.join(FED, 'robustness'))
            r.append(f"{s[0]['auc_pr']:.4f}" if s else '-')
        rows.append(r)
    if any(x != '-' for r in rows for x in r[1:]):
        L += ['## A malicious bank (10 rounds, seed 0)', '',
              write_markdown_table(rows, ['aggregation', 'clean', 'label flip', 'model replacement']), '']

    # ------------------------------------------------------------ privacy
    M, MF = J('attacks', 'mia_results.json'), J('attacks', 'mia_federated.json')
    if M:
        rows = [[n, f"{r['epsilon']:.3g}", f"{r['auc_pr']:.4f}", f"{r['yeom']['auc']:.4f}", f"{r['lira']['auc']:.4f}",
                 f"{r['lira']['tpr_at_fpr_0.001']:.4f}", f"{r['lira_fraud_only']['auc']:.4f}"] for n, r in M['results'].items()]
        L += ['## Empirical privacy', '', '### Membership inference on centralised targets', '',
              write_markdown_table(rows, ['target', 'ε', 'AP', 'loss-attack AUC', 'LiRA AUC', 'LiRA TPR @0.1% FPR',
                                          'LiRA AUC (frauds)']), '']
    if MF:
        rows = [[SHORT.get(a, a), len(rs), ms([r['yeom']['auc'] for r in rs]), ms([r['lira']['auc'] for r in rs]),
                 ms([r['lira']['tpr_at_fpr_0.001'] for r in rs]), ms([r['lira_fraud_only']['auc'] for r in rs])]
                for a, rs in MF.items()]
        L += ['### Membership inference on federated global models', '',
              write_markdown_table(rows, ['arm', 'seeds', 'loss-attack AUC', 'LiRA AUC', 'LiRA TPR @0.1% FPR', 'LiRA AUC (frauds)']), '']
    G = J('attacks', 'gradient_inversion.json')
    if G:
        rows = [[s['index'], f"{s['no_protection']['pearson_r']:.3f}", f"{s['clip_only']['pearson_r']:.3f}",
                 f"{s['clip_plus_noise']['pearson_r']:.3f}"] for s in G['samples']]
        L += ['### Gradient inversion (correlation between the real and reconstructed transaction)', '',
              write_markdown_table(rows, ['transaction', 'no protection', 'clipping only', f"clipping + noise (σ={G['sigma_used']:.2f})"]), '']

    # ------------------------------------------------------------ conformal
    R = J('conformal', 'conformal_results.json')
    if R:
        rows = []
        for name, res in R.items():
            for a in res['aggregate']:
                if a['mondrian'] and abs(a['alpha'] - 0.10) < 1e-9:
                    rows.append([SHORT.get(name, name), a['seeds'], f"{a['client_tests.coverage_fraud'][0]:.3f}",
                                 f"{a['holdout.coverage_fraud'][0]:.3f}", f"{a['holdout.coverage_benign'][0]:.3f}",
                                 f"{a['holdout.rate_auto_approve'][0]:.3f}", f"{a['holdout.rate_human_review'][0]:.3f}",
                                 f"{a['holdout.rate_auto_block'][0]:.3f}", f"{a['holdout.fraud_auto_approved_rate'][0]:.3f}"])
        L += ['## Conformal review tier (class-conditional, α = 0.10)', '',
              write_markdown_table(rows, ['arm', 'seeds', 'fraud coverage, same period', 'fraud coverage, hold-out',
                                          'legitimate coverage, hold-out', 'auto-approve', 'human review', 'auto-block',
                                          'frauds auto-approved']), '']

    # ------------------------------------------------------------ centralised + EDA
    cs = os.path.join(RESULTS_ROOT, 'central', 'CENTRAL_STUDIES.md')
    if os.path.exists(cs):
        L += [open(cs, encoding='utf-8').read().replace('# Centralised studies', '## Centralised studies'), '']
    fm = os.path.join(RESULTS_ROOT, 'eda', 'findings.md')
    if os.path.exists(fm):
        L += ['## Exploratory analysis: findings and decisions', '', open(fm, encoding='utf-8').read(), '']
    with open(os.path.join(RESULTS_ROOT, 'RESULTS.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
