"""Audit the revised benchmark artifacts and build the viva results summary.

LEGACY (revision stage, in-process engine). The final results come from experiments/run_all.py (Flower). To re-run this script against the archived revision results, set FYP_RESULTS_ROOT=results/revised."""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from _common import RESULTS_ROOT, write_markdown_table
from evaluate_ablation import ARMS
from feedback_study import RAW, jobs, job_id, split_frame
from src.utils import load_holdout


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_federated(root):
    fed = root / 'federated'
    _, y = load_holdout()
    require(len(y) == 59054 and y.sum() == 2213, 'Unexpected final cohort')
    lines = ['# IEEE-CIS verification', '',
             'The final chronological holdout contains 59,054 transactions and 2,213 frauds. '
             'Model selection and the pipeline comparison use earlier data.', '',
             '## Federated comparison', '']
    operating = pd.read_csv(fed / 'operating_points.csv')
    require(len(operating) == 4 * 3 * 6, 'Incomplete model, seed or bank results')
    require(not operating.duplicated(['arm','seed','period']).any(), 'Duplicate operating points')
    table = []
    for arm in ARMS:
        records = []
        for seed in (0, 1, 2):
            directory = fed / arm / f'seed_{seed}'
            history = read(directory / 'history.json')['history']
            require([h['round'] for h in history] == list(range(21)), f'Incomplete {directory}')
            private = read(directory / 'privacy.json')
            holdout = read(directory / 'holdout.json')
            conf = holdout['confusion']
            require(sum(conf.values()) == len(y) and conf['fn'] + conf['tp'] == y.sum(), 'Holdout counts')
            row = operating.query('arm == @arm and seed == @seed and period == "holdout"').iloc[0]
            require(abs(row.average_precision - holdout['auc_pr']) < 1e-7, 'Checkpoint AP mismatch')
            require(row.frauds_at_budget + row.false_alerts_at_budget == int(0.02 * len(y)), 'Alert count')
            require(row.borderline_frauds_at_budget <= min(row.borderline_frauds, row.frauds_at_budget),
                    'Inconsistent borderline count')
            require(len(private['per_client']) == 5, 'Missing bank ledger')
            for i, client in enumerate(private['per_client']):
                require(client['steps'] == 20 * int(np.ceil(client['n_train'] / client['batch'])), 'Step count')
                trajectory = [h['clients'][i]['epsilon'] for h in history[1:]]
                require(min(np.diff(trajectory)) >= 0 and 0 < trajectory[-1] <= 3.00001, 'Training budget')
            release = arm in ('component2_only', 'full_system')
            expected = {'client', 'round', 'n_train', 'epsilon'} | ({'uncertainty'} if release else set())
            require(all(set(m) == expected for h in history[1:] for m in h['clients']), 'Unexpected client payload')
            require(private['ledger']['uncertainty_release_epsilon_total'] == int(release), 'Validation ledger')
            records.append([holdout['auc_pr'], holdout['f1'], row.frauds_at_budget, row.borderline_frauds_at_budget,
                            row.borderline_recall,
                            row.fraud_coverage, row.review_rate])
        values = np.asarray(records)
        table.append([arm, *[f'{col.mean():.4f} ± {col.std(ddof=1):.4f}' for col in values.T]])
    lines.extend([write_markdown_table(table, ['Arm', 'Average precision', 'F1', 'Frauds at 2% alerts',
                                               'Borderline frauds at 2% alerts', 'Borderline recall at tuned threshold',
                                               'Fraud coverage', 'Review rate']), '',
                  'Values are mean ± sample standard deviation over three matched initialization seeds. '
                  'The uncertainty-weighted arms also spend 1.0 on validation statistics over 20 rounds. '
                  'Per-bank results and paired changes are in the federated CSVs.', ''])
    hold = operating[operating.period.eq('holdout')]
    caught = hold.groupby('arm').frauds_at_budget.mean()
    lines.extend([f'At 1,181 alerts, adaptive clipping alone caught {caught["component1_only"]:.1f} frauds '
                  f'on average, standard DP-FedAvg caught {caught["baseline_dp_fedavg"]:.1f}, and the full '
                  f'system caught {caught["full_system"]:.1f}. All three use the same final cohort. '
                  'The project used this period during the midpoint. Replication on a fresh later window '
                  'would strengthen any claim about future performance. The banks are simulated and the '
                  'accounted training guarantee is conditional on the shared fitted preprocessing.', ''])
    paired = pd.read_csv(fed / 'paired_differences.csv')
    primary = paired[paired.arm == 'full_system'].sort_values('seed')
    require(primary.seed.tolist() == [0, 1, 2], 'Missing paired full-system comparison')
    differences = primary.average_precision.to_numpy()
    null_means = [np.mean(differences * signs) for signs in product((-1, 1), repeat=3)]
    p = np.mean(np.abs(null_means) >= abs(differences.mean()) - 1e-12)
    lines.extend(['## Paired primary comparison', '',
                  write_markdown_table(primary[['seed', 'average_precision', 'frauds_at_budget',
                                                'borderline_frauds_at_budget', 'borderline_recall']].values.tolist(),
                                       ['Seed', 'AP change', 'Change in frauds at 2% alerts',
                                        'Change in borderline frauds at 2% alerts', 'Borderline recall change']), '',
                  f'Full system minus standard DP-FedAvg gives a mean AP difference of {differences.mean():+.4f}. '
                  f'The exact two-sided paired sign-flip test gives p = {p:.3f}. With three paired runs its '
                  'smallest possible two-sided p-value is 0.25. The comparison describes this particular '
                  'time window and simulated bank partition.', ''])

    return lines


def split_windows(root):
    keys = ['TransactionID', 'TransactionDT', 'isFraud']
    raw = pd.read_csv(Path(RAW) / 'train_transaction.csv', usecols=keys).sort_values(['TransactionDT', 'TransactionID'])
    identities = pd.read_csv(Path(RAW) / 'train_identity.csv', usecols=['TransactionID'])
    require(raw.TransactionID.is_unique and identities.TransactionID.is_unique and
            identities.TransactionID.isin(raw.TransactionID).all(), 'Ambiguous identity join')

    def describe(frame, labels):
        return dict(rows=len(frame), fraud_count=int(labels.sum()), prevalence=float(labels.mean()),
                    first_transaction_seconds=int(frame.TransactionDT.min()),
                    last_transaction_seconds=int(frame.TransactionDT.max()))

    cutoff = int(0.9 * len(raw))
    windows = dict(source_rows=len(raw), identity_rows=len(identities), unique_ids_verified=True,
                   development_pool=describe(raw.iloc[:cutoff], raw.isFraud.iloc[:cutoff]),
                   final_holdout=describe(raw.iloc[cutoff:], raw.isFraud.iloc[cutoff:]))
    for split in ('temporal', 'random', 'reverse'):
        train, y_train, evaluation, y_eval = split_frame(raw, split)
        windows[split] = dict(pool=describe(train, y_train), evaluation=describe(evaluation, y_eval))
    (root / 'split_windows.json').write_text(json.dumps(windows, indent=2), encoding='utf-8')
    return windows


def check_feedback(root):
    lines = []
    fb = root / 'feedback'
    expected_jobs = {job_id(j) for stream in ('A', 'B') for j in jobs(stream)}
    actual = {p.stem for p in (fb / 'runs').glob('*.json')}
    require(expected_jobs <= actual, f'Missing feedback runs: {sorted(expected_jobs - actual)}')
    data = pd.DataFrame([read(fb / 'runs' / (job + '.json')) for job in sorted(expected_jobs)])
    windows = split_windows(root)
    for row in data.itertuples(index=False):
        cm = np.asarray(row.confusion_matrix)
        require(cm.shape == (2, 2) and cm.sum() == 53149, f'Unexpected development cohort for {row.variant}')
        tn, fp, fn, tp = cm.ravel()
        split = {'split_random': 'random', 'split_reverse': 'reverse'}.get(row.variant, 'temporal')
        require(tp + fn == windows[split]['evaluation']['fraud_count'], 'Development fraud count')
        require(np.isclose(row.f1_calibrated, 2 * tp / max(1, 2 * tp + fp + fn)), 'Development F1 mismatch')
        require(np.isclose(row.recall_calibrated, tp / max(1, tp + fn)), 'Development recall mismatch')
        require(np.isfinite(row.auc_pr) and 0 <= row.auc_pr <= 1, 'Invalid average precision')
    matrix = data[data.private & data['resample'].eq('none') &
                  data.variant.isin(['base', 'pca_none', 'scale_std', 'combo_std_nopca'])]
    counts = matrix.groupby(['variant', 'model']).seed.nunique()
    require(len(counts) == 12 and (counts == 3).all(), 'Unbalanced model/pipeline comparison')
    lines.extend(['## Pipeline and model comparison', '',
                  'Mean development-window average precision over three seeds in pooled training. '
                  'These rows use the same training schedule and DP settings for all models. Equal settings '
                  'measure performance under one protocol. Model-specific tuning could change the rankings. '
                  'The pooled comparison fixes random seeds, including for training noise, to study utility. '
                  'The federated benchmark uses fresh draws for private sampling and noise.', '',
                  write_markdown_table([[v, *[g.loc[g.model.eq(m), 'auc_pr'].mean() for m in ('lr','mlp','resnet')]]
                                        for v, g in matrix.groupby('variant')],
                                       ['Pipeline', 'Logistic regression', 'FraudMLP', 'Tabular ResNet']), ''])
    ranked = matrix.groupby(['variant', 'model']).auc_pr.mean().unstack()
    for variant, scores in ranked.iterrows():
        model_name = {'lr': 'logistic regression', 'mlp': 'FraudMLP', 'resnet': 'Tabular ResNet'}[scores.idxmax()]
        lines.append(f'- On `{variant}`, {model_name} had the highest mean AP ({scores.max():.4f}).')
    lines.append('')
    mlp = data[data.private & data.model.eq('mlp') & data['resample'].eq('none')]
    comparison = mlp.groupby('variant').auc_pr.mean()
    alternatives = [
        ('Numerical imputation', 'impute_mean', 'Median reduces the influence of extreme amounts.'),
        ('Missing-value indicators', 'impute_noflags', 'Flags preserve the distinction between absent and imputed data.'),
        ('Categorical encoding', 'encode_label', 'Frequency avoids imposing a numeric order but merges equally frequent categories.'),
        ('Categorical encoding', 'encode_target', 'Out-of-fold target encoding uses labels and can be unstable for rare categories.'),
        ('Skew and scale', 'scale_std', 'Standardization controls scale. Yeo–Johnson additionally compresses skewed tails.'),
        ('Skew and scale', 'scale_minmax', 'Min–max scaling depends on observed extremes.'),
        ('Feature dimension', 'pca_32', 'More compression reduces parameters and may discard minority-class signal.'),
        ('Feature dimension', 'pca_128', 'Retaining more components increases the feature and first-layer dimensions.'),
        ('Feature dimension', 'pca_none', 'Unreduced features retain directions PCA may discard.'),
        ('Combined changes', 'combo_std_nopca', 'Tests whether power transformation and PCA work well together.'),
        ('Combined changes', 'combo_naive', 'Tests several simpler choices together. Their individual effects cannot be isolated here.'),
    ]
    lines.extend(['## Evidence for preprocessing choices', '',
                  'Differences below are development-window FraudMLP average precision minus the base pipeline, '
                  'averaged over the same three seeds. A single contrast describes these data and settings.', '',
                  write_markdown_table([[step, variant, f'{comparison[variant]:.4f}',
                                         f'{comparison[variant] - comparison["base"]:+.4f}', reason]
                                        for step, variant, reason in alternatives],
                                       ['Step', 'Alternative', 'AP', 'Change', 'Reason for testing']), '',
                  'Changing input scales changes the gradient norms that meet the clipping threshold. '
                  'Truncating PCA can discard fraud-relevant variation and changes the number of first-layer '
                  'weights. A linear classifier and a nonlinear network can therefore respond differently to '
                  'the same feature transformation.', ''])
    interaction = ((comparison['base'] - comparison['scale_std'])
                   - (comparison['pca_none'] - comparison['combo_std_nopca']))
    lines.extend([f'For FraudMLP the estimated effect of adding Yeo–Johnson with PCA minus its effect without '
                  f'PCA was {interaction:+.4f} AP. This is a descriptive interaction under this training schedule.', ''])
    balancing = data[data.private & data.model.eq('mlp') & data.variant.eq('base')]
    original_rows = int(balancing[balancing['resample'].eq('none')].n_train.iloc[0])
    require((balancing.loc[balancing['resample'].ne('none'), 'n_train'] > original_rows).all(),
            'Oversampling failed to add training rows')
    lines.extend(['## Class balancing', '',
                  write_markdown_table([[method, int(group.n_train.iloc[0]), group.auc_pr.mean(),
                                         group.recall_calibrated.mean(), group.precision_calibrated.mean()]
                                        for method, group in balancing.groupby('resample')],
                                       ['Training sample', 'Rows', 'Mean AP', 'Recall', 'Precision']), '',
                  'Every method scores the same unaltered evaluation rows. Oversampling can shift the '
                  'precision–recall tradeoff and adds optimizer steps at fixed epochs. The accountant treats '
                  'each synthetic row as one input. One original transaction can affect multiple synthetic '
                  'rows, so those runs do not establish a privacy bound for an original transaction.', ''])
    split_table = []
    for name, variant in [('temporal','base'), ('random','split_random'), ('reverse','split_reverse')]:
        window = windows[name]['evaluation']
        split_table.append([name, window['rows'], window['first_transaction_seconds'],
                            window['last_transaction_seconds'], f"{window['prevalence']:.2%}",
                            f'{comparison[variant]:.4f}'])
    lines.extend(['## Time and splitting', '', write_markdown_table(split_table,
                  ['Split', 'Evaluation rows', 'First second', 'Last second', 'Fraud prevalence', 'Mean AP']), '',
                  'The forward split evaluates future transactions using evidence available earlier. Random and '
                  'reverse splits evaluate different records, with different fraud prevalences. Their AP differences '
                  'include this change in case mix. The dataset supplies relative seconds. Fraud labels can '
                  'also arrive after the transaction, a delay this retrospective dataset does not model. '
                  '[Dal Pozzolo et al. on deployment conditions](https://dalpozz.github.io/static/pdf/TNNLS_2017.pdf)', ''])
    fc = read(fb / 'float_check.json')
    raw = fc['raw']
    precision = fc['pipeline']['runs']
    require(all([r['seed'] for r in precision[k]] == [0,1,2] for k in ('float32','float64')), 'Precision pairs')
    lines.extend(['## Storage precision', '',
                  f"{len(raw['columns_with_merged_values'])} of {raw['float_columns']} raw float columns lost "
                  f"distinct observed values. The largest transaction-amount rounding error was "
                  f"{raw['transaction_amt']['max_abs_err']:.9f}. Both model branches train in float32.", '',
                  write_markdown_table([[k, *[np.mean([r[m] for r in rs]) for m in
                                               ('auc_pr','recall','accuracy')]] for k, rs in precision.items()],
                                       ['Preprocessing precision', 'Average precision', 'Fraud recall', 'Accuracy']), '',
                  '## Literature support for FraudMLP', '',
                  'Hyphatia evaluated logistic regression and a nonlinear MLP head on IEEE-CIS with a '
                  'self-supervised representation. Saran and Görür used a compact MLP as the common model '
                  'for federated fraud experiments. These studies support testing an MLP. The specific widths, '
                  'input representation and optimizer in FraudMLP remain project choices. '
                  '[Hyphatia](https://doi.org/10.1109/OJCS.2025.3570600) · '
                  '[Saran and Görür](https://dergipark.org.tr/en/download/article-file/6007008)', '',
                  '## Gaussian noise in financial fraud research', '',
                  'Saran and Görür apply Gaussian DP-SGD to credit-card transactions, including an IEEE-CIS '
                  'replication. In this project the maximum clipping norm bounds each training contribution, '
                  'and the Gaussian noise scale is fixed at the noise multiplier times that norm. '
                  'This is evidence of research use in finance. [Financial-domain study](https://dergipark.org.tr/en/download/article-file/6007008)', '',
                  '## Published comparison', '',
                  'Saran and Görür report tuned F1 of 0.395 ± 0.047 for IEEE-CIS DP-FedAvg at reported '
                  'ε of 8.10 ± 5.30. The historical single-seed ε≈8 project baseline had F1 of 0.4023. '
                  'The revised table above targets training ε=3 on a temporal holdout. The published study '
                  'uses a stratified split and SMOTE. [Published Table 9](https://dergipark.org.tr/en/download/article-file/6007008)', ''])
    return lines, len(expected_jobs)


def main():
    root = Path(RESULTS_ROOT)
    lines = check_federated(root)
    feedback, count = check_feedback(root)
    lines.extend(feedback)
    (root / 'VERIFIED_RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Checked 12 federated runs and {count} feedback runs.')


if __name__ == '__main__':
    main()
