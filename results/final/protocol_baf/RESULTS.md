# Bank Account Fraud study: results

Confirmation seeds 3 to 12. Test window: months 6 and 7. 169/169 verification checks passed. Confirmatory contrasts are computed at bank 1 (macintosh, 208 test frauds).

**The method (P1): no gain.** Personalisation rule chosen on validation: `blend`.

| Contrast at bank 1 | Mean AP gain | Minimum | Wins / losses | Sign-flip p | Holm p | 98.3% row-level interval | Reading |
|---|---|---|---|---|---|---|---|
| P1: personalised minus the bank's own model (no privacy noise) | -0.0047 | 0.015 | 3 / 7 | 0.1445 | 0.1445 | [-0.0252, +0.0139] | no gain |
| P3: DP federated model minus training alone under the same privacy budget | +0.0298 | 0.03 | 10 / 0 | 0.0020 | 0.0059 | [+0.0057, +0.0545] | inconclusive |
| P4: second model family (DP-EBM): five banks merged minus the bank alone, same budget | +0.0220 | 0.01 | 10 / 0 | 0.0020 | 0.0059 | [+0.0013, +0.0468] | positive |

Positive: mean gain at least the minimum, Holm-adjusted p at most 0.05, interval above zero (P1 also needs the personalised model above the bank's own tree and above the federated model). No gain: the interval's upper end is below the minimum. Otherwise inconclusive.

## Mean AP per bank (descriptive)

| Bank | Test frauds | Federated (DP) | Own model, no noise | Own tree | Tree + federated score | Blend | Fine-tuned network | Alone, same schedule and budget | Alone, tuned private | DP-EBM alone | DP-EBM merged | Pooled tree, no privacy | Federated, no privacy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (linux) | 481 | 0.0760 | 0.1086 | 0.1086 | 0.0968 | 0.1028 | 0.0786 | 0.0531 |  | 0.0766 | 0.0746 | 0.1271 | 0.0942 |
| 1 (macintosh) small | 208 | 0.1198 | 0.1565 | 0.1565 | 0.1581 | 0.1518 | 0.1245 | 0.0803 | 0.0900 | 0.1164 | 0.1384 | 0.2005 | 0.1472 |
| 2 (other) | 568 | 0.0708 | 0.0809 | 0.0809 | 0.0748 | 0.0817 | 0.0722 | 0.0535 |  | 0.0507 | 0.0611 | 0.0899 | 0.0818 |
| 3 (windows) | 1602 | 0.1911 | 0.2458 | 0.2458 | 0.2379 | 0.2341 | 0.2113 | 0.1914 |  | 0.1899 | 0.1853 | 0.2548 | 0.2220 |
| 4 (x11) small | 19 | 0.1135 | 0.1122 | 0.1122 | 0.1589 | 0.1449 | 0.1220 | 0.0207 | 0.0176 | 0.0340 | 0.1058 | 0.2036 | 0.1506 |

## Frauds found in the top 2% of each bank's test rows (descriptive, mean over seeds)

| Bank | Test frauds | Federated (DP) | Own model, no noise | Personalised | Alone, tuned private | Pooled tree, no privacy |
|---|---|---|---|---|---|---|
| 0 (linux) | 481 | 129.5 | 151.5 | 149.4 |  | 162.6 |
| 1 (macintosh) | 208 | 40.1 | 44.9 | 46.3 | 29.8 | 53.8 |
| 2 (other) | 568 | 143.4 | 167.8 | 163.0 |  | 177.3 |
| 3 (windows) | 1602 | 291.6 | 362.4 | 340.5 |  | 374.4 |
| 4 (x11) | 19 | 3.7 | 4.0 | 5.1 | 0.1 | 6.5 |

## Other descriptive contrasts (mean AP gain, wins / losses over 10 seeds, sign-flip p)

- Personalised minus own model, per bank: bank 0 -0.0058 (1 / 9, p 0.0039); bank 1 -0.0047 (3 / 7, p 0.1445); bank 2 +0.0008 (6 / 4, p 0.3398); bank 3 -0.0117 (0 / 10, p 0.0020); bank 4 +0.0328 (10 / 0, p 0.0020).
- Personalised minus federated, per bank (not a like-for-like comparison: the personalised model is not private for the bank's own rows): bank 0 +0.0268 (10 / 0, p 0.0020); bank 1 +0.0321 (10 / 0, p 0.0020); bank 2 +0.0109 (10 / 0, p 0.0020); bank 3 +0.0430 (10 / 0, p 0.0020); bank 4 +0.0314 (10 / 0, p 0.0020).
- Federated minus own model, per bank: bank 0 -0.0326 (0 / 10, p 0.0020); bank 1 -0.0368 (0 / 10, p 0.0020); bank 2 -0.0101 (0 / 10, p 0.0020); bank 3 -0.0547 (0 / 10, p 0.0020); bank 4 +0.0013 (5 / 5, p 0.8301).
- Federated minus training privately alone, per small bank: bank 1 +0.0298 (10 / 0, p 0.0020); bank 4 +0.0959 (10 / 0, p 0.0020).
- DP-EBM merged minus alone, per bank: bank 0 -0.0020 (3 / 7, p 0.0391); bank 1 +0.0220 (10 / 0, p 0.0020); bank 2 +0.0104 (10 / 0, p 0.0020); bank 3 -0.0046 (0 / 10, p 0.0020); bank 4 +0.0717 (10 / 0, p 0.0020).
- DP-EBM merged minus the DP federated model, per bank: bank 0 -0.0014 (4 / 6, p 0.4082); bank 1 +0.0186 (10 / 0, p 0.0020); bank 2 -0.0097 (0 / 10, p 0.0020); bank 3 -0.0058 (2 / 8, p 0.0137); bank 4 -0.0077 (3 / 7, p 0.1543).
- Bank 1: personalised minus own tree -0.0047 (3 / 7, p 0.1445); minus the fine-tuned network +0.0274 (10 / 0, p 0.0020); tree + federated score minus own model +0.0016 (7 / 3, p 0.7734); blend minus own model -0.0047 (3 / 7, p 0.1445).
- Bank 1: federated minus the largest bank's private model +0.0231 (10 / 0, p 0.0020); federated minus alone at the same schedule and budget +0.0394 (10 / 0, p 0.0020).
- Does the federation add over one donor? At bank 1, own model blended with one other bank's private model, mean AP: bank 0 0.1394; bank 2 0.1411; bank 3 0.1528; bank 4 0.0663. Blend with the federated model minus blend with the best single donor (bank 3, chosen on the test window, which favours the donor): -0.0010 (3 / 7, p 0.5000).
- Ceiling, pooled tree without privacy minus own model, per bank: bank 0 +0.0185 (10 / 0, p 0.0020); bank 1 +0.0440 (10 / 0, p 0.0020); bank 2 +0.0090 (10 / 0, p 0.0020); bank 3 +0.0090 (10 / 0, p 0.0020); bank 4 +0.0914 (10 / 0, p 0.0020).
- Cost of privacy, federated without privacy minus federated, per bank: bank 0 +0.0183 (10 / 0, p 0.0020); bank 1 +0.0275 (10 / 0, p 0.0020); bank 2 +0.0109 (10 / 0, p 0.0020); bank 3 +0.0308 (10 / 0, p 0.0020); bank 4 +0.0371 (8 / 2, p 0.0078).
- All five banks, fraud-weighted: personalised minus own model -0.0075 (0 / 10, p 0.0020).

True-positive rates at a 5% false-positive rate and standard deviations are in `results.json`.
