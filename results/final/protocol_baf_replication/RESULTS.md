# Replication on data not previously scored (same generator as Base): results

Seeds 3 to 12, every setting frozen from the Base studies. Test windows: months 6 and 7 of Variants I and II, with every row whose model inputs duplicate a Base row removed. 109/109 verification checks passed. The variants come from the same generator as Base, so this shows whether the result survives a fresh sample, not whether it holds beyond this generator.

**Verdict: held on both variants.**

| Contrast | Mean pooled-AP gain | Minimum | Wins / losses | Sign-flip p | Holm p | 97.5% row-level interval | Guards | Reading |
|---|---|---|---|---|---|---|---|---|
| B1 variant I: binned federation minus benchmark | +0.0457 | 0.02 | 10 / 0 | 0.0020 | 0.0039 | [+0.0347, +0.0578] | all hold | positive |
| B1 variant II: binned federation minus benchmark | +0.0321 | 0.02 | 10 / 0 | 0.0020 | 0.0039 | [+0.0226, +0.0421] | all hold | positive |

## Variant I (descriptive)

Test rows 181,807, frauds 2,419; the top 2% is 3,636 alerts.

| One shared model for all banks | Privacy | Pooled AP | Frauds in the top 2% |
|---|---|---|---|
| Benchmark DP-FedAvg | ε ≤ 3 | 0.1014 | 547.5 |
| Logistic regression, unbinned, same schedule | ε ≤ 3 | 0.1034 | 563.2 |
| Merged DP-EBM | ε = 3 | 0.1082 | 525.2 |
| **Binned federation** | ε ≤ 3 | 0.1471 | 663.4 |
| Pooled trees (ceiling) | none | 0.1622 | 700.7 |

| Bank | Test frauds | Benchmark | Binned federation | Own trees, no noise | Own binned model, no noise | Pooled trees |
|---|---|---|---|---|---|---|
| 0 | 398 | 0.0469 | 0.0728 | 0.0635 | 0.0706 | 0.0758 |
| 1 small | 215 | 0.1361 | 0.2116 | 0.1615 | 0.1592 | 0.2122 |
| 2 | 501 | 0.0603 | 0.0846 | 0.0797 | 0.0850 | 0.0933 |
| 3 | 1292 | 0.1700 | 0.2241 | 0.2402 | 0.2352 | 0.2460 |
| 4 small | 13 | 0.0926 | 0.1236 | 0.0736 | 0.0872 | 0.1039 |

| Arm | Pooled validation AP, variant month 5 | Pooled validation AP, Base month 5 |
|---|---|---|
| fed_eps3 | 0.1136 | 0.1246 |
| fedbin_eps3 | 0.1572 | 0.1675 |
| fedlr_raw_eps3 | 0.1119 | 0.1265 |

- Second benchmark (descriptive, same interval): binned minus unbinned logistic regression at the same schedule, pooled +0.0437 (10 / 0, p 0.0020), 97.5% interval [+0.0334, +0.0543]. Binned minus merged DP-EBM: +0.0389 (10 / 0, p 0.0020). Pooled trees minus binned: +0.0150 (10 / 0, p 0.0020).
- Binned minus benchmark, per bank: bank 0 +0.0259 (10 / 0, p 0.0020); bank 1 +0.0755 (10 / 0, p 0.0020); bank 2 +0.0243 (10 / 0, p 0.0020); bank 3 +0.0541 (10 / 0, p 0.0020); bank 4 +0.0310 (9 / 1, p 0.0039).
- Bank 1: binned federation minus own trees +0.0501 (10 / 0, p 0.0020); minus own binned model +0.0524 (10 / 0, p 0.0020).

### Privacy and accuracy, Variant I, seeds 3 to 7 (descriptive; no trend is interpreted: the schedules were tuned at ε = 3 and differ in rounds)

| ε | Benchmark pooled AP | Unbinned LR pooled AP | Binned pooled AP | Binned minus benchmark (wins / losses) | Frauds in top 2%: benchmark / unbinned / binned |
|---|---|---|---|---|---|
| 1 | 0.0864 | 0.0986 | 0.1417 | +0.0553 (5 / 0) | 483.2 / 545.6 / 654.8 |
| 3 | 0.0998 | 0.1040 | 0.1468 | +0.0470 (5 / 0) | 542.8 / 566.2 / 659.2 |
| 8 | 0.1082 | 0.1065 | 0.1494 | +0.0412 (5 / 0) | 568.0 / 575.2 / 681.4 |

## Variant II (descriptive)

Test rows 181,696, frauds 2,448; the top 2% is 3,633 alerts.

| One shared model for all banks | Privacy | Pooled AP | Frauds in the top 2% |
|---|---|---|---|
| Benchmark DP-FedAvg | ε ≤ 3 | 0.1392 | 659.9 |
| Logistic regression, unbinned, same schedule | ε ≤ 3 | 0.1436 | 658.4 |
| Merged DP-EBM | ε = 3 | 0.1284 | 607.7 |
| **Binned federation** | ε ≤ 3 | 0.1713 | 724.4 |
| Pooled trees (ceiling) | none | 0.1909 | 758.8 |

| Bank | Test frauds | Benchmark | Binned federation | Own trees, no noise | Own binned model, no noise | Pooled trees |
|---|---|---|---|---|---|---|
| 0 | 397 | 0.0699 | 0.0888 | 0.0825 | 0.0878 | 0.0934 |
| 1 small | 146 | 0.1236 | 0.1672 | 0.1475 | 0.1399 | 0.1853 |
| 2 | 330 | 0.0621 | 0.0759 | 0.0758 | 0.0825 | 0.0956 |
| 3 | 1560 | 0.2080 | 0.2453 | 0.2588 | 0.2583 | 0.2632 |
| 4 small | 15 | 0.1246 | 0.1605 | 0.1545 | 0.2142 | 0.2213 |

| Arm | Pooled validation AP, variant month 5 | Pooled validation AP, Base month 5 |
|---|---|---|
| fed_eps3 | 0.1308 | 0.1246 |
| fedbin_eps3 | 0.1578 | 0.1675 |
| fedlr_raw_eps3 | 0.1285 | 0.1265 |

- Second benchmark (descriptive, same interval): binned minus unbinned logistic regression at the same schedule, pooled +0.0277 (10 / 0, p 0.0020), 97.5% interval [+0.0177, +0.0378]. Binned minus merged DP-EBM: +0.0430 (10 / 0, p 0.0020). Pooled trees minus binned: +0.0196 (10 / 0, p 0.0020).
- Binned minus benchmark, per bank: bank 0 +0.0189 (10 / 0, p 0.0020); bank 1 +0.0435 (10 / 0, p 0.0020); bank 2 +0.0138 (10 / 0, p 0.0020); bank 3 +0.0373 (10 / 0, p 0.0020); bank 4 +0.0359 (9 / 1, p 0.0039).
- Bank 1: binned federation minus own trees +0.0197 (10 / 0, p 0.0020); minus own binned model +0.0273 (10 / 0, p 0.0020).
