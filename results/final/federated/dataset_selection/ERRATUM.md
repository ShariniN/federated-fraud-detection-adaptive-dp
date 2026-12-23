# Erratum: representation-selection runs (24-25 Nov 2026)

Written 6 Dec 2026. The run folders in this directory are kept exactly as produced, so this
erratum can be checked against them. It corrects what those runs disclosed to the simulated
server and what their privacy ledgers say. It does not change any training result or the
representation choice, which used pooled validation average precision computed by the offline
evaluator.

## Affected runs

| Run | Validation fraud counts sent | Training diagnostics sent |
|---|---|---|
| `baseline_pca72/seed_0` | yes: 100 of 100 evaluation replies | yes: 13 fields per bank per round |
| `baseline_pca72/seed_1` | yes: 100 of 100 | no |
| `baseline_pca128/seed_0` | yes: 100 of 100 | yes: 13 fields per bank per round |
| `baseline_pca128/seed_1` | yes: 100 of 100 | no |
| `baseline_full/seed_0` | yes: 100 of 100 | no |
| `baseline_full/seed_1` | yes: 100 of 100 | no |

The later clipping-bound runs (`../clip_selection/`) sent no fraud counts (0 of 400 evaluation
replies) and no training diagnostics.

## What was disclosed

1. **Validation fraud counts.** In every round, each bank's federated-evaluation reply carried
   `frauds`, the number of frauds in its validation fold, alongside un-noised validation AP and
   ROC-AUC. Round 1 of `baseline_full/seed_0`, for example, reports 49, 863, 64, 9 and 860 frauds
   for banks 0-4. These values were neither noised nor accounted. They reveal each bank's
   validation fraud prevalence exactly.
2. **Training diagnostics (seed 0 of both PCA runs).** These two runs were produced before the
   training reply was restricted to an allow-list. Each training reply also carried:
   - `train_loss`;
   - the fraud share of the sampled rows (`fraud_row_share`) and of the clipped gradient signal
     (`fraud_signal_share`, `fraud_signal_share_uniform`);
   - clipping rates (`clip_frac`, `clip_frac_uniform`, `adapt_affected_frac`);
   - gradient norms overall and by class (`mean_grad_norm`, `mean_grad_norm_fraud`,
     `mean_grad_norm_benign`);
   - clipping scales (`mean_clip_scale`, `mean_scale_fraud`, `mean_scale_benign`).

   These are statistics of private training data outside the DP-SGD accountant.
3. **Un-noised validation AP and ROC-AUC** were sent by every bank in every round of all six runs
   (and of the four clipping-bound runs).

## What the ledgers got wrong

Each `privacy.json` in this directory:
- reports `per_transaction_epsilon: 2.997` and a `composition` sentence saying validation rows are
  covered only by the uncertainty release;
- has an `unaccounted` list that omits federated monitoring, the fraud counts and the diagnostics.

The correct reading of these runs:
- **Training transactions** are covered by DP-SGD at ε ≤ 3, δ = 10⁻⁵, per bank. Note that
  δ = 10⁻⁵ exceeds 1/n for bank 4 (n = 277,839); at δ = 1/(10n) its ε is 3.69.
- **Validation transactions** have no DP guarantee: their AP, ROC-AUC and fraud counts were
  released un-noised.
- **Seed 0 of the PCA runs:** the training diagnostics above were also released without a
  guarantee.

A re-run can provide clean evidence but cannot withdraw these releases. The final comparison is
therefore run under a new, separately stored protocol (`results/final/protocol_delta1e-7/`) with
federated monitoring disabled, an allow-listed training reply and δ = 10⁻⁷.

## How to verify

```python
import json, glob
for rd in sorted(glob.glob('results/final/federated/dataset_selection/*/seed_*')):
    H = json.load(open(rd + '/history.json'))['history']
    fe = [e for h in H[1:] for e in h.get('federated_eval') or []]
    keys = sorted({k for h in H[1:] for c in h['clients'] for k in c})
    print(rd, len(fe), sum('frauds' in e for e in fe), keys)
```
