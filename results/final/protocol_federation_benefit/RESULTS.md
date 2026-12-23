# Federation benefit: results

Confirmation seeds 3 to 12. Evaluation rows: each bank's test and calibration folds. 294/294 verification checks passed.

**Headline: null for the headline (H1 only).**

| Comparison (small banks, fraud-weighted) | Mean AP gain | Wins / losses | Sign-flip p | 95% row-level interval | Meets all three conditions |
|---|---|---|---|---|---|
| H2: federation minus alone, no privacy noise | -0.0245 | 1 / 9 | 0.0059 | [-0.0729, +0.0161] | no |
| H1: federation minus alone, same privacy budget | +0.1753 | 10 / 0 | 0.0020 | [+0.1291, +0.2145] | yes |

Minimum gain required: 0.03 AP.

## Selected configurations (validation only, seeds 0 to 2)

- local_np: `kind-np_tree_lr-0.05_leaves-15`
- local_dp: `kind-dp_model-fraud_mlp_batch-1024_epochs-20_lr-0.003`
- local_dp_same: `kind-dp_model-fraud_mlp_batch-1024_epochs-20_lr-0.001`

## Mean AP per bank (descriptive)

| Bank | Evaluation frauds | Federation | Alone, no noise | Alone, same schedule and budget | Alone, tuned private | Largest bank's private model |
|---|---|---|---|---|---|---|
| 0 | 56 | 0.3390 | 0.3929 | 0.1319 | 0.1704 | 0.3365 |
| 1 | 1872 | 0.6723 | 0.8095 | 0.6659 |  |  |
| 2 | 113 | 0.3319 | 0.3917 | 0.1420 | 0.1789 | 0.3337 |
| 3 | 19 | 0.3944 | 0.1226 | 0.0563 | 0.0667 | 0.3882 |
| 4 | 1630 | 0.3769 | 0.6023 | 0.3747 |  |  |

## Size sweep on bank 4 (descriptive)

Federation AP on bank 4's evaluation rows: 0.3769.

| Training rows used alone | Alone, no noise | Alone, tuned private | Alone, same schedule and budget |
|---|---|---|---|
| 10,000 | 0.3696 | 0.1499 | 0.0791 |
| 30,000 | 0.4587 | 0.2391 | 0.2131 |
| 100,000 | 0.5525 | 0.3115 | 0.3025 |
| all | 0.6023 |  | 0.3747 |

## Other secondary results (descriptive)

- Federation minus the largest bank's private model, small banks: +0.0003 (sign-flip p 0.9531).
- Federation minus alone at the same schedule and budget, small banks: +0.2100 (p 0.0020).
- Unweighted mean over all five banks, federation minus alone without noise: -0.0409.
- Test fold only: H2 -0.0409 (p 0.0020); H1 +0.1597 (p 0.0020).
- Rows of customers seen in no other bank's training fold: H2 +0.0035 (p 0.8008); H1 +0.2827 (p 0.0020); frauds left per small bank {0: 11, 2: 23, 3: 2}.

Per-bank differences with Holm-adjusted p-values and top-2% fraud counts are in `results.json`.
