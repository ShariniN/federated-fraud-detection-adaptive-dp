# Final comparison: result tables

Generated from `evaluation/` and `VERIFICATION.json` (185/185 verification checks passed). Hold-out: 59,054 transactions, 2,213 frauds; alerts = top 1,181 scores.

## Hold-out results (mean ± sd over seeds 0-2)

| arm | seeds | average precision | F1 (validation-tuned) | precision | recall | frauds in 1,181 alerts | false alerts |
|---|---|---|---|---|---|---|---|
| A  DP-FedAvg | 3 | 0.4233 ± 0.0084 | 0.4313 ± 0.0125 | 0.562 ± 0.050 | 0.351 ± 0.011 | 728.7 ± 26.0 | 452.3 |
| B  adaptive clipping | 3 | 0.4229 ± 0.0063 | 0.4314 ± 0.0124 | 0.507 ± 0.028 | 0.376 ± 0.004 | 735.0 ± 4.4 | 446.0 |
| C  uncertainty weighting | 3 | 0.4160 ± 0.0124 | 0.4208 ± 0.0148 | 0.505 ± 0.025 | 0.361 ± 0.019 | 715.3 ± 22.2 | 465.7 |
| D  both components | 3 | 0.4269 ± 0.0080 | 0.4353 ± 0.0102 | 0.549 ± 0.022 | 0.361 ± 0.012 | 731.7 ± 20.5 | 449.3 |

## Per seed

| seed | arm | average precision | F1 | validation threshold | frauds in alerts | false alerts |
|---|---|---|---|---|---|---|
| 0 | A  DP-FedAvg | 0.4329 | 0.4435 | 0.01026 | 755 | 426 |
| 0 | B  adaptive clipping | 0.4163 | 0.4203 | 0.00763 | 730 | 451 |
| 0 | C  uncertainty weighting | 0.4302 | 0.4363 | 0.00697 | 739 | 442 |
| 0 | D  both components | 0.4327 | 0.4352 | 0.00678 | 744 | 437 |
| 1 | A  DP-FedAvg | 0.4175 | 0.4186 | 0.00827 | 703 | 478 |
| 1 | B  adaptive clipping | 0.4236 | 0.4448 | 0.00782 | 738 | 443 |
| 1 | C  uncertainty weighting | 0.4081 | 0.4068 | 0.00665 | 695 | 486 |
| 1 | D  both components | 0.4178 | 0.4251 | 0.00799 | 708 | 473 |
| 2 | A  DP-FedAvg | 0.4195 | 0.4317 | 0.01014 | 728 | 453 |
| 2 | B  adaptive clipping | 0.4288 | 0.4291 | 0.00789 | 737 | 444 |
| 2 | C  uncertainty weighting | 0.4097 | 0.4192 | 0.00672 | 712 | 469 |
| 2 | D  both components | 0.4303 | 0.4455 | 0.00717 | 743 | 438 |

## Paired differences against A (same seed, same banks and folds)

| arm | role | metric | per-seed differences (seeds 0, 1, 2) | mean | sd of differences | wins/losses | sign-flip p |
|---|---|---|---|---|---|---|---|
| B  adaptive clipping | secondary, RQ3 (confirmatory) | average_precision | -0.0167, +0.0061, +0.0093 | -0.0004 | 0.0141 | 2/1 | 1.00 |
| B  adaptive clipping | secondary, RQ3 (confirmatory) | f1 | -0.0232, +0.0262, -0.0025 | +0.0002 | 0.0248 | 1/2 | 1.00 |
| B  adaptive clipping | secondary, RQ3 (confirmatory) | frauds_at_budget | -25, +35, +9 | +6 | 30.1 | 2/1 | 0.75 |
| C  uncertainty weighting | exploratory | average_precision | -0.0027, -0.0094, -0.0099 | -0.0073 | 0.0040 | 0/3 | 0.25 |
| C  uncertainty weighting | exploratory | f1 | -0.0072, -0.0118, -0.0125 | -0.0105 | 0.0029 | 0/3 | 0.25 |
| C  uncertainty weighting | exploratory | frauds_at_budget | -16, -8, -16 | -13 | 4.6 | 0/3 | 0.25 |
| D  both components | primary (confirmatory) | average_precision | -0.0002, +0.0003, +0.0108 | +0.0036 | 0.0062 | 2/1 | 0.50 |
| D  both components | primary (confirmatory) | f1 | -0.0083, +0.0065, +0.0139 | +0.0040 | 0.0113 | 2/1 | 0.75 |
| D  both components | primary (confirmatory) | frauds_at_budget | -11, +5, +15 | +3 | 13.1 | 2/1 | 0.75 |

Holm-adjusted p for the confirmatory family (hold-out AP): D vs A = 1.00, B vs A = 1.00. With three seeds the smallest attainable two-sided p is 0.25.

Exploratory: D − C hold-out AP per seed (seeds 0, 1, 2): +0.0025, +0.0097, +0.0207; mean +0.0109.

Transaction-level bootstrap 95% interval for the seed-averaged AP difference (test-set sampling only; it ignores training-seed variance and is not a significance test):

| arm | interval |
|---|---|
| B  adaptive clipping | [-0.0055, +0.0045] |
| C  uncertainty weighting | [-0.0118, -0.0033] |
| D  both components | [-0.0003, +0.0076] |

## Privacy ledgers

| arm | seed | training ε (max over banks) | δ | validation transactions | validation ε | monitoring |
|---|---|---|---|---|---|---|
| A  DP-FedAvg | 0 | 2.9946 | 1e-07 | not released | 0.00 | disabled |
| A  DP-FedAvg | 1 | 2.9946 | 1e-07 | not released | 0.00 | disabled |
| A  DP-FedAvg | 2 | 2.9946 | 1e-07 | not released | 0.00 | disabled |
| B  adaptive clipping | 0 | 2.9946 | 1e-07 | not released | 0.00 | disabled |
| B  adaptive clipping | 1 | 2.9946 | 1e-07 | not released | 0.00 | disabled |
| B  adaptive clipping | 2 | 2.9946 | 1e-07 | not released | 0.00 | disabled |
| C  uncertainty weighting | 0 | 2.9946 | 1e-07 | pure epsilon-DP | 1.00 | disabled |
| C  uncertainty weighting | 1 | 2.9946 | 1e-07 | pure epsilon-DP | 1.00 | disabled |
| C  uncertainty weighting | 2 | 2.9946 | 1e-07 | pure epsilon-DP | 1.00 | disabled |
| D  both components | 0 | 2.9946 | 1e-07 | pure epsilon-DP | 1.00 | disabled |
| D  both components | 1 | 2.9946 | 1e-07 | pure epsilon-DP | 1.00 | disabled |
| D  both components | 2 | 2.9946 | 1e-07 | pure epsilon-DP | 1.00 | disabled |

## Exploratory: aggregation weight per bank

Mean over rounds and seeds, from each run's `history.json`; training rows and frauds from `data/final/full/meta.json`. Released u: the noised mean LAC statistic (arms C and D), range of per-seed means.

| bank | training rows | training frauds | fraud prevalence | share of all training frauds | weight A (size) | weight C | weight D | released u (C, D) |
|---|---|---|---|---|---|---|---|---|
| 0 | 11,048 | 256 | 0.023 | 0.020 | 0.030 | 0.029 | 0.029 | 0.0343 to 0.0416 |
| 1 | 43,314 | 6,329 | 0.146 | 0.490 | 0.116 | 0.052 | 0.051 | 0.1164 to 0.1189 |
| 2 | 29,444 | 473 | 0.016 | 0.037 | 0.079 | 0.088 | 0.088 | 0.0172 to 0.0220 |
| 3 | 10,395 | 76 | 0.007 | 0.006 | 0.028 | 0.034 | 0.034 | 0.0206 to 0.0304 |
| 4 | 277,839 | 5,781 | 0.021 | 0.448 | 0.747 | 0.798 | 0.797 | 0.0191 to 0.0195 |

## Exploratory: adaptive-clipping diagnostics

Means over banks and rounds of `bank_diagnostics/bank_*.jsonl` (bank-side logs, never sent to the server). "Uniform" is the fraud share the same batches would have had under uniform clipping at C.

| arm | seed | fraud share of rows | fraud share of clipped signal | same, uniform clipping | rows the adaptive bound changed | rows clipped |
|---|---|---|---|---|---|---|
| A  DP-FedAvg | 0 | 0.0426 | 0.3974 | 0.3974 | 0.0000 | 0.0765 |
| A  DP-FedAvg | 1 | 0.0427 | 0.3995 | 0.3995 | 0.0000 | 0.0812 |
| A  DP-FedAvg | 2 | 0.0425 | 0.3913 | 0.3913 | 0.0000 | 0.0729 |
| B  adaptive clipping | 0 | 0.0428 | 0.3985 | 0.3744 | 0.0945 | 0.0945 |
| B  adaptive clipping | 1 | 0.0427 | 0.3990 | 0.3804 | 0.0958 | 0.0958 |
| B  adaptive clipping | 2 | 0.0428 | 0.3979 | 0.3734 | 0.0917 | 0.0917 |
| C  uncertainty weighting | 0 | 0.0426 | 0.4222 | 0.4222 | 0.0000 | 0.0757 |
| C  uncertainty weighting | 1 | 0.0428 | 0.4272 | 0.4272 | 0.0000 | 0.0804 |
| C  uncertainty weighting | 2 | 0.0427 | 0.4196 | 0.4196 | 0.0000 | 0.0719 |
| D  both components | 0 | 0.0427 | 0.4227 | 0.4002 | 0.0907 | 0.0907 |
| D  both components | 1 | 0.0429 | 0.4252 | 0.4081 | 0.0925 | 0.0925 |
| D  both components | 2 | 0.0427 | 0.4211 | 0.3986 | 0.0878 | 0.0878 |

## Exploratory: EMA of global models (validation only)

Pooled validation AP after round 20, from `history.json`. EMA checkpoints (`ema_<β>.npz`) exist for every run; none has been scored on the hold-out. Runs where the EMA beats the last model: β = 0.5: 4/12, β = 0.8: 0/12, β = 0.9: 0/12.

| arm | seed | last model | EMA β = 0.5 | EMA β = 0.8 | EMA β = 0.9 |
|---|---|---|---|---|---|
| A  DP-FedAvg | 0 | 0.4378 | 0.4347 | 0.4271 | 0.4116 |
| A  DP-FedAvg | 1 | 0.4420 | 0.4414 | 0.4340 | 0.4178 |
| A  DP-FedAvg | 2 | 0.4453 | 0.4442 | 0.4383 | 0.4219 |
| B  adaptive clipping | 0 | 0.4306 | 0.4321 | 0.4246 | 0.4085 |
| B  adaptive clipping | 1 | 0.4426 | 0.4402 | 0.4327 | 0.4146 |
| B  adaptive clipping | 2 | 0.4400 | 0.4401 | 0.4334 | 0.4177 |
| C  uncertainty weighting | 0 | 0.4364 | 0.4359 | 0.4301 | 0.4146 |
| C  uncertainty weighting | 1 | 0.4315 | 0.4313 | 0.4259 | 0.4067 |
| C  uncertainty weighting | 2 | 0.4342 | 0.4329 | 0.4284 | 0.4173 |
| D  both components | 0 | 0.4284 | 0.4295 | 0.4252 | 0.4122 |
| D  both components | 1 | 0.4373 | 0.4340 | 0.4264 | 0.4084 |
| D  both components | 2 | 0.4345 | 0.4345 | 0.4285 | 0.4142 |

