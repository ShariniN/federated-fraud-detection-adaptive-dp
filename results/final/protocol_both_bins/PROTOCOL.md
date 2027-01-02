# Plain inputs next to their bins: a safer version?

Written and published on 2 January 2027, before any run of this protocol and before stage 1 of
[`protocol_when_bins`](../protocol_when_bins/PROTOCOL.md) was read. Exploratory.

## Question

Bins raised a private federated logistic regression's average precision (AP) on Bank Account Fraud (BAF) and lowered it clearly on the European
Credit Card data. **If the model gets the plain inputs as well as their 32 bins, does that limit the loss where bins hurt, and how much of the gain does it keep
where they help?**

A bank could also train both models and keep the one with the better validation score. In these studies that choice, like the choice of learning rate, is made with labels
and is outside the privacy accounting. The results therefore show, next to "both", the model such a choice would pick. "Both" is only worth having if it removes the need
for that choice.

**Hypothesis:** it limits the loss and gives up some of the gain. It is not expected to beat the better of the two models everywhere.

## Seen before this plan was fixed

A calculation on made-up inputs, with no training: 12 normal inputs, five banks of 44,000 rows, ε = 3. All of it, AP:

| Pattern | Frauds per bank | No bins | Bins | Both |
|---|---|---|---|---|
| Straight | 76 | 0.577 | 0.058 | 0.553 |
| Straight | 300 | 0.595 | 0.198 | 0.591 |
| Half straight, half curved | 76 | 0.214 | 0.038 | 0.203 |
| Half straight, half curved | 300 | 0.231 | 0.130 | 0.236 |
| Curved | 76 | 0.018 | 0.031 | 0.019 |
| Curved | 300 | 0.017 | 0.097 | 0.049 |

With 76 frauds "both" was no better than no bins on any pattern, and on curved patterns it lost most of what bins gain. Halving the bins' scale was also tried
and is not used, because a scale would be one more setting to tune. The results of the three studies before this one (BAF, European card, IEEE-CIS) were known.

An independent review of the first draft repeated the calculation with the 29 inputs of the straight cells below. Log ratio to no bins:

| | SH1300 | SL1300 | SH76 | SL76 |
|---|---|---|---|---|
| Both | −0.001 | −0.005 | −0.13 | −0.14 |
| No bins with half of the privacy budget | 0.00 | 0.00 | −0.06 | −0.06 |

So the calculation expects "both" to **miss** the limit set below with 76 frauds and to meet it with 1,300. It ignores how the optimiser reacts to noise, so the size is
uncertain. The limit was not changed after seeing this. The review's other points are in this version: the guard against "nothing to limit", the two realistic cells in the
limit, the flags condition, the frozen rate, and the row for picking by score.

## Design

- **Model "both":** for every continuous input, its 32 equal-width one-hot bins and the input itself, both at their usual scale, next to the other inputs. The same
  logistic regression, DP-FedAvg, clipping bound and ε ≤ 3 per bank. Each row's gradient is clipped as a whole, so the guarantee is the same as for the other models.
  The price is that one clipping bound now covers a longer row. δ = 1e-7, and the unit is one transaction. Learning-rate choice, preprocessing and bank sizes are outside
  the accounting, as in the other studies.
- **Cells, rows, seeds, learning rates, scoring and intervals:** those of `protocol_when_bins`, stage 1: R1, R3, R4 (real BAF labels), B1300, B76 (made labels, as
  curved as BAF), SH1300, SH76, SL1300, SL76 (straight patterns, heavy and light tails). Ten seeds. Its runs of no bins, bins and flags are reused, and "both" is
  trained on the same rows from the same seeds.
- **Learning rate:** the same five rates and the same cross-fitted choice for every model. If "both" picks 0.1 more than half of the time in a cell, 0.3 is added there
  for every model in this study only, so its numbers for no bins and bins can differ there from the ones published for stage 1.
- **Also shown:** the same comparison at the frozen rate 0.003; the model picked by score between no bins and bins, rate and encoding chosen together on the other seeds and the
  other half of the scoring rows; stage 1's result for 8 bins; both models without privacy; the largest ε, recomputed.
- **Starting weights** come from the same seed but are smaller for a model with more inputs, so no bins starts with a little more random score. This may slightly favour
  "both" at low rates.
- Nothing is tuned on "both" beyond that, and no other version of it is tried in this study.

## Readings, fixed now

- **Limits the loss:** on SH1300, SH76, SL1300, SL76, R4 and B76, the log ratio of "both" to no bins is at least −0.05 (about 5% of AP), and the lower end of its 95%
  interval is at least −0.10. A cell is left out if no bins scores below 1.5 times the fraud rate. A straight cell is also left out if bins do not lose there, because then
  there is no loss to limit. If SH76 or SL76 is left out, this cannot be read.
- **Keeps the gain:** on R3, "both" beats no bins (interval above zero) and keeps at least half of the gain that bins have there. The share is reported with its interval.
  If bins do not win on R3, this cannot be read.
- **Beats flags:** on R3, "both" beats no bins plus flags for the most common values (interval above zero). Flags matched bins on IEEE-CIS.

"Both" goes forward to the test on unused data (stage 3 of `protocol_when_bins`) as a **candidate for the recommended method** only if all three hold at the chosen rates,
and it also limits the loss at the frozen rate. Otherwise each reading is reported as it is, with the share of the bins' loss that "both" avoids on the straight cells, and
"both" may be included in stage 3 as a comparison but not as a candidate. R1, B1300 and the other numbers are reported beside these and change nothing.

Whatever the result, stage 3's plan must also consider the simplest private alternative: train each model on half of the budget and choose between them privately.

`PREDICTIONS.json` will hold the same calculation for these cells. It is written and published before the first run of this protocol. `CODE.json` records the code of the first
run, and the script stops if the code has changed.

## What must not be claimed

- That this confirms anything: the cells are the ones that shaped the question. The test that can fail is stage 3.
- That "both" picks the better model, or never loses.
- That joining plain and transformed inputs is new, also under privacy. Elkabbash et al. (2026, Future Internet 18(10):564) train a private linear layer on raw inputs next to
  random features, and compare it with each alone. Kalinin et al. (2024, arXiv:2407.12569) train private networks whose units are a smooth base plus a spline. Scaling groups
  of inputs differently under clipping is also published (McMahan et al. 2018, arXiv:1812.06210).
- That it is a recommended method, for anything but the 32-bin version tested here.

## Stop

With everything else, on 9 January 2027.
