# Binned private federation on the Bank Account Fraud banks: results

Confirmation seeds 3 to 12. Test window: months 6 and 7. 91/91 verification checks passed. Selected: 32 bins, batch 1024, learning rate 0.003, 20 rounds. Benchmark as selected in the benchmark study: fed_fraud_mlp_b1024_lr0.003_r40.

| Contrast | Mean AP gain | Minimum | Wins / losses | Sign-flip p | Holm p (six contrasts) | 99.17% row-level interval | Guards | Reading |
|---|---|---|---|---|---|---|---|---|
| B1: binned federation minus the benchmark DP-FedAvg, all test rows pooled, same privacy budget | +0.0462 | 0.02 | 10 / 0 | 0.0020 | 0.0117 | [+0.0344, +0.0587] | all hold | positive |
| B2: binned federation minus the bank's own non-private model, bank 1 | +0.0374 | 0.015 | 10 / 0 | 0.0020 | 0.0117 | [+0.0006, +0.0773] | all hold | positive |
| B3: own model blended with the binned federation, minus own model, bank 1 | +0.0280 | 0.015 | 10 / 0 | 0.0020 | 0.0117 | [+0.0089, +0.0492] | not all hold | inconclusive |

Positive: mean gain at least the minimum, p at most 0.05 after Holm adjustment over the six confirmatory contrasts that share this test window (three here, three in the benchmark study), interval above zero, and every guard holds. No gain: the interval's upper end is below the minimum. Otherwise inconclusive.

Guards: B1 above logistic regression on unbinned inputs same schedule: yes; B1 fraud weighted per bank gain at least minimum: yes; B2 above the banks own binned model: yes; B3 above binned federation alone: no; B3 above blend of the banks two own models: yes.

The benchmark study's three contrasts under the same six-way adjustment: P1 Holm p 0.1445; P3 Holm p 0.0117; P4 Holm p 0.0117.

## One shared private model for all banks, all test rows pooled (descriptive)

| Model | Privacy | AP | Frauds in the top 2% of all test rows |
|---|---|---|---|
| Benchmark DP-FedAvg (as selected) | ε ≤ 3 | 0.1212 | 701.7 |
| Logistic regression on the 51 unbinned inputs, FedBin's schedule | ε ≤ 3 | 0.1235 | 710.5 |
| Merged DP-EBM | ε = 3 | 0.1203 | 691.8 |
| **Binned federation (FedBin)** | ε ≤ 3 | 0.1674 | 834.6 |
| Binned federation without privacy | none | 0.1536 | 802.8 |
| Pooled trees without privacy | none | 0.1790 | 884.0 |

The top 2% is 4,100 alerts; the test window has 2,878 frauds. Binned minus unbinned at the same schedule: +0.0439 (10 / 0, p 0.0020). Binned minus merged DP-EBM: +0.0471 (10 / 0, p 0.0020). Fraud-weighted mean per-bank gain over the benchmark: +0.0464.

## Mean AP per bank (descriptive)

| Bank | Test frauds | Benchmark | Unbinned, same schedule | Merged DP-EBM | Binned federation | Binned, no privacy | Own model, no noise | Own binned model, no noise | Own model + binned federation | Own two models blended | Pooled trees, no privacy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (linux) | 481 | 0.0760 | 0.0765 | 0.0746 | 0.1243 | 0.0971 | 0.1086 | 0.1246 | 0.1258 | 0.1241 | 0.1271 |
| 1 (macintosh) small | 208 | 0.1198 | 0.1257 | 0.1384 | 0.1940 | 0.1733 | 0.1565 | 0.1835 | 0.1846 | 0.1795 | 0.2005 |
| 2 (other) | 568 | 0.0708 | 0.0686 | 0.0611 | 0.0820 | 0.0751 | 0.0809 | 0.0818 | 0.0869 | 0.0850 | 0.0899 |
| 3 (windows) | 1602 | 0.1911 | 0.1988 | 0.1853 | 0.2450 | 0.2345 | 0.2458 | 0.2558 | 0.2534 | 0.2570 | 0.2548 |
| 4 (x11) small | 19 | 0.1135 | 0.1081 | 0.1058 | 0.2219 | 0.1537 | 0.1122 | 0.1439 | 0.2019 | 0.1596 | 0.2036 |

## Descriptive contrasts per bank (mean AP gain, wins / losses over 10 seeds, sign-flip p)

- Binned federation minus benchmark: bank 0 +0.0483 (10 / 0, p 0.0020); bank 1 +0.0742 (10 / 0, p 0.0020); bank 2 +0.0112 (10 / 0, p 0.0020); bank 3 +0.0539 (10 / 0, p 0.0020); bank 4 +0.1084 (10 / 0, p 0.0020).
- Binned federation minus the bank's own model: bank 0 +0.0158 (10 / 0, p 0.0020); bank 1 +0.0374 (10 / 0, p 0.0020); bank 2 +0.0011 (6 / 4, p 0.3633); bank 3 -0.0008 (4 / 6, p 0.6230); bank 4 +0.1097 (10 / 0, p 0.0020).
- Binned federation minus the bank's own binned model (does federation add over binning alone?): bank 0 -0.0003 (5 / 5, p 0.7891); bank 1 +0.0105 (9 / 1, p 0.0059); bank 2 +0.0002 (6 / 4, p 0.6543); bank 3 -0.0107 (0 / 10, p 0.0020); bank 4 +0.0780 (10 / 0, p 0.0020).
- Own model blended with the binned federation, minus own model: bank 0 +0.0172 (10 / 0, p 0.0020); bank 1 +0.0280 (10 / 0, p 0.0020); bank 2 +0.0060 (10 / 0, p 0.0020); bank 3 +0.0075 (10 / 0, p 0.0020); bank 4 +0.0897 (10 / 0, p 0.0020).
- Blend with the binned federation minus the blend of the bank's two own models: bank 0 +0.0017 (8 / 2, p 0.0430); bank 1 +0.0051 (10 / 0, p 0.0020); bank 2 +0.0019 (10 / 0, p 0.0020); bank 3 -0.0036 (0 / 10, p 0.0020); bank 4 +0.0423 (10 / 0, p 0.0020).
- Blend with the binned federation minus blend with the benchmark: bank 0 +0.0230 (10 / 0, p 0.0020); bank 1 +0.0327 (10 / 0, p 0.0020); bank 2 +0.0052 (10 / 0, p 0.0020); bank 3 +0.0192 (10 / 0, p 0.0020); bank 4 +0.0570 (10 / 0, p 0.0020).
- Binned federation without privacy minus with privacy (one untuned schedule): bank 0 -0.0272 (0 / 10, p 0.0020); bank 1 -0.0207 (0 / 10, p 0.0020); bank 2 -0.0070 (0 / 10, p 0.0020); bank 3 -0.0106 (1 / 9, p 0.0039); bank 4 -0.0682 (0 / 10, p 0.0020).
- Pooled trees without privacy minus the binned federation: bank 0 +0.0028 (7 / 3, p 0.1113); bank 1 +0.0065 (9 / 1, p 0.0547); bank 2 +0.0079 (10 / 0, p 0.0020); bank 3 +0.0098 (10 / 0, p 0.0020); bank 4 -0.0183 (1 / 9, p 0.0371).
- Binned federation minus the bank alone with the same private binned model: bank 1 +0.0746 (10 / 0, p 0.0020); bank 4 +0.1959 (10 / 0, p 0.0020).

Frauds in the top 2% per bank, true-positive rates at a 5% false-positive rate and standard deviations are in `results.json`.
