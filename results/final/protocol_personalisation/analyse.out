# Federate privately, then personalise locally: pilot results (IEEE-CIS, previously read rows)

Seeds 3 to 12. Evaluation rows: each bank's test and calibration folds. 105/105 verification checks passed. A pilot: no result here is a confirmed finding.

## Primary: what the combination adds at banks 0 and 2

| Contrast | Mean AP gain | Wins / losses | Sign-flip p | 95% interval (evaluation and validation rows resampled) | Pilot signal |
|---|---|---|---|---|---|
| Personalised minus the better of the federated and local models | +0.0076 | 6 / 3 | 0.1797 | [-0.0114, +0.0452] | no |

A pilot signal needs a mean gain of at least 0.015, p at most 0.05 and an interval above zero.

## Mean AP per bank (descriptive)

| Bank | Evaluation frauds | Federated (DP) | Local tree | Tree + federated score | Blend | Fine-tuned network | Personalised | Better of two | Chosen (fed / local / stack / blend) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 56 | 0.3390 | 0.3929 | 0.4198 | 0.4060 | 0.3448 | 0.4036 | 0.3856 | 0 / 1 / 4 / 5 |
| 1 | 1872 | 0.6723 | 0.8095 | 0.8046 | 0.7687 | 0.7447 | 0.8095 | 0.8095 | 0 / 10 / 0 / 0 |
| 2 | 113 | 0.3319 | 0.3917 | 0.3923 | 0.4024 | 0.3286 | 0.3940 | 0.3917 | 0 / 4 / 2 / 4 |
| 3 | 19 | 0.3944 | 0.1226 | 0.2727 | 0.3608 | 0.3795 | 0.3127 | 0.2947 | 2 / 2 / 2 / 4 |
| 4 | 1630 | 0.3769 | 0.6023 | 0.5930 | 0.5168 | 0.5063 | 0.6023 | 0.6023 | 0 / 10 / 0 / 0 |

## Descriptive contrasts (mean AP gain, wins / losses over 10 seeds, sign-flip p)

- Primary contrast per bank: bank 0 +0.0180 (7 / 2, p 0.1016); bank 1 +0.0000 (0 / 0, p 1.0000); bank 2 +0.0024 (4 / 2, p 0.5938); bank 3 +0.0180 (2 / 4, p 0.7500); bank 4 +0.0000 (0 / 0, p 1.0000).
- Primary contrast with one choice per bank instead of one per seed: +0.0139 (7 / 3, p 0.0547); choices {0: 'blend', 1: 'local', 2: 'blend', 3: 'blend', 4: 'local'}.
- Primary contrast on the test fold only: +0.0062 (5 / 4, p 0.1875).
- Tree + federated score minus local tree, banks 0 and 2: +0.0094 (7 / 3, p 0.1250). Blend minus local tree: +0.0115 (7 / 3, p 0.0762).
- Personalised minus the bank's own tree: banks 0 and 2 +0.0051 (5 / 4, p 0.3164); all three small banks +0.0238 (8 / 2, p 0.0156) (bank 3's gap was already known).
- Personalised minus the fine-tuned network, banks 0 and 2: +0.0632 (10 / 0, p 0.0020).
- Personalised minus the DP federated model used directly, per bank: bank 0 +0.0646; bank 1 +0.1372; bank 2 +0.0621; bank 3 -0.0818; bank 4 +0.2255. The personalised model is non-private for the bank's own rows and is not released, so this is not a like-for-like comparison with a DP model.
- Share of bank-seed pairs where the personalised model is more than 0.01 AP below the local tree: 0.08; below the federated model: 0.16.
- Federated AP on a bank's training rows against its validation rows: bank 0 0.433 / 0.523; bank 1 0.657 / 0.628; bank 2 0.353 / 0.356; bank 3 0.274 / 0.192; bank 4 0.390 / 0.387.

Frauds in the top 2% per bank and scorer are in `results.json`.
