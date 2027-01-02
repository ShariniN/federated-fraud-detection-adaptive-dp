# When is binning worth it in private federated fraud detection?

Written and published on 2 January 2027, before any run of this protocol (first version at midday; changed the same afternoon, still before any
run, by adding explanation C and its control after the IEEE-CIS study was read). Codes such as F-0024 point to the project's research
notes, which are not in this repository.

## Question

With every setting frozen, 32 bins per input raised a private federated logistic regression's average precision (AP) by
0.03 to 0.04 on Bank Account Fraud (BAF) and lowered it by 0.19 on the European Credit Card data. **What decides the sign?**

Three explanations are tested. More than one can hold, and all can be wrong.

- **A. Too few frauds under noise.** A bin's weight learns only from the rows in that bin, while a straight-line weight pools every
  row. Each weight gets the same noise either way, so bins have less signal for it. Bins should win with many frauds per
  bank and lose with few, on the same inputs.
- **B. The pattern is already straight.** If fraud rises steadily along an input, a straight line captures it and bins can only lose. Bins
  should then lose on straight patterns at any number of frauds, and the number of frauds should not flip the sign on BAF's inputs.
- **C. Bins only pick out special values.** Many inputs have one very common value, such as a filled-in blank. A bin can single it out and a
  straight line cannot. A flag for that value would then give the same gain without any bins. On IEEE-CIS it did: bins gained 0.034 over no bins
  and −0.001 over no bins plus flags (`../protocol_real_data/ieee/RESULTS.md`, exploratory). BAF's inputs already come with flags for missing
  values, but one value still holds over half of the rows in 4 of its 18 binned inputs, and the flag control was never run there.

**Status of the evidence.** Stages 1 and 2 are exploratory. They use month 5 of BAF Base, which also chose FedBin's settings, and
the European result prompted the question. **The European card rows are not used anywhere here**, and nothing here can show why
that result happened; it can only show conditions under which bins win or lose.

## Seen before this plan was fixed

All on BAF Base, trained on months 0 to 4 and scored on month 5, except the last:

- The fast training code against the stored Flower runs, same seeds: bins 0.1702 against 0.1687 and no bins 0.1264 against 0.1246 (seeds 3
  to 6); bins at rate 0.01, 0.1541 against 0.1479 (seeds 0 to 2). The gain from bins is 0.044 on both. One of these 11 runs differs by
  +0.018 (bins, rate 0.01, seed 1); the other ten by at most 0.006.
- A reviewer's fits without privacy: 0.1437 without bins and 0.1771 with 32 bins, a log ratio of +0.21.
- A sketch of the calculation described below, and the calculation itself (`PREDICTIONS.json`). Neither trains a model.
- The IEEE-CIS result above, and how often each BAF input takes its most common value (no labels used).
- Three-fold cross-validated AP without privacy on months 0 to 4: 0.118 without bins, 0.144 with.

An independent review of the first draft found that its go rule could pass without any change of sign, that two made-label cells could not
fail, and that one cell needed more rows than exist. Those parts were replaced.

## Data

- **Pool:** BAF Base, months 0 to 4, the five banks' training folds together: 675,666 rows and 6,740 frauds; 18 continuous
  inputs, which are the ones binned, and 33 others. **Scoring rows:** month 5, 119,323 rows and 1,411 frauds. No test window.
- **Banks:** five equal random banks drawn from the pool, so bank differences play no part. Frauds and other rows are
  drawn separately, which sets the number of each. A new draw for every seed, shared by every model, encoding and rate.
  At 1,300 frauds per bank a draw uses 96% of the pool's frauds, so intervals there leave out most of the variation between training samples.
- **Made labels on BAF's inputs (B cells).** Fraud follows a known rule: a straight score (the linear fit to the real labels) mixed with a
  curved one (a cubic-spline fit with its straight part removed, knots one standard deviation apart, so it does not line up with the
  bins). The mix is set so that the shape is worth what it is worth on real BAF: the true rule beats the straight score by a log ratio of 0.21.
  The true rule scores AP 0.30 on month 5. New labels for every seed.
- **Made-up inputs (S cells).** 29 uncorrelated inputs, limited to ±5 as the project's inputs are. The fraud score is the plain sum of ten of them, so
  the pattern is exactly straight; the true rule scores AP 0.75 at a 1% fraud rate. SH has heavy tails (Student t, 3 degrees of
  freedom), SL light ones (30). These settings were fixed once and will not be tuned to imitate any result.

Facts about the made labels are in `MADE_LABELS.json`.

## Training

The project's DP-FedAvg: batch 1024, 20 rounds, one local epoch, C = 1, size weights, ε = 3 at δ = 10⁻⁷ per bank, Poisson sampling,
RDP accounting. Logistic regression only, on `experiments/fast_dp_logreg.py`, which computes the clipped sum without storing per-row
gradients. Given the same random numbers it matches the project's own weights to within 2e-5 (`tests/test_fast_dp_logreg.py`). Every comparison
here uses this one engine.

**Learning rate.** Every model gets 0.001, 0.003, 0.01, 0.03 and 0.1. Month 5 is split at random into two halves. For each seed, the rate
is the best on one half over the *other* seeds, and is scored on the other half; then the other way round, and the two are averaged.
This **tuned AP** is the measure. If a model picks 0.1 more than half of the time in a cell, 0.3 is added there for both models.
Tuning is outside ε for both. The frozen rate, 0.003, is reported beside it.

**Without privacy.** A logistic regression with a ridge penalty chosen by 3-fold cross-validation on the same training rows. It shows whether
there are enough frauds to learn the bins at all.

## Measures

For each cell, over seeds: **gain** = tuned AP with bins minus tuned AP without, and **log ratio** = ln(AP with bins / AP without). 95%
intervals resample scoring rows (200 shared draws) and seeds, at the chosen rates. They are not corrected for the number of cells. "Bins win"
or "bins lose" means the interval of the gain is above or below zero; anything else is "unclear". A cell where the AP without bins is under 1.5 times the
fraud rate is "uninformative", because both models are close to guessing. If R3 or R4 is uninformative, there is no main reading.

## Stage 1 (10 seeds)

| Cell | Labels | Rows per bank | Frauds per bank | Purpose |
|---|---|---|---|---|
| R1, R2 | real | 133,000 | 1,300 and 76 | BAF's size; the same with few frauds |
| R3, R4 | real | 44,000 | 1,300 and 76 | a smaller bank; the European card's size |
| C1 | real | 133,000, batch 3,094 | 1,300 | more rows than R3 with the same sampling rate, steps and noise |
| C2 | real | 44,000 | 430 | fewer frauds than C1 at the same share of frauds, steps and noise |
| B1300, B76 | made, as curved as BAF | 44,000 | 1,300 and 76 | do made labels behave like real ones? |
| SH1300, SH76 | made, straight, heavy tails | 44,000 | 1,300 and 76 | explanation B |
| SL1300, SL76 | made, straight, light tails | 44,000 | 1,300 and 76 | explanation B |

On R4, SH76 and SL76 there are also 8 equal-width bins, 32 equal-frequency bins (edges from the training rows, so for utility only and not
private), and training with clipping but no noise (not private). On R1, R3 and R4 there is also **no bins plus flags**: one extra input per
continuous input that says whether it equals its most common training value. The values come from the training rows, so this is a control and not a
private method.

### Readings, fixed now

**Main reading**, from R3 and R4, 32 equal-width bins:

| Reading | Condition | What it means | Stage 2 then maps |
|---|---|---|---|
| Crossover | bins win on R3 and lose on R4 | explanation A holds on BAF's inputs | frauds, ε and bins first, then shape |
| Shrinks without crossover | bins win on R3, do not lose on R4, and the difference in log ratio is above zero | few frauds weaken bins but do not flip the sign | shape, signal strength and tails first |
| No change shown | bins win on R3, do not lose on R4, and that difference is not above zero | explanation A has no support here | shape, signal strength and tails only |
| Not reproduced | bins do not win on R3 | the setting does not show BAF's gain | stop and find out why |

**Other readings.**
- **Explanation B** is supported if bins lose at both fraud counts for a tail, and contradicted if they do not lose at either.
- **Explanation C** is supported on BAF if bins do not beat the flags on R3 (the interval of bins minus flags is not above zero), and contradicted if they
  do. If both flags and bins beat no bins, and bins also beat flags, the gain is split between the two and both parts are reported.
- **Rows or frauds:** C1 against R3 (more rows, same steps and noise) and C2 against C1 (fewer frauds, same share, steps and noise), by the interval of
  the difference in log ratio.
- **Bin placement matters** if equal-frequency or 8-bin models differ from 32 equal-width bins by an interval that leaves out zero.
- **Why bins lose**, wherever they do:
  - *Too few frauds to learn separate bins*, if they also lose without privacy.
  - *Random noise in the weights*, if averaging ten noise draws removes the loss. The draws share the rows and starting weights, and use the rate each model
    chose most often (R4, SH76 and SL76; three draws of the rows).
  - *Learning slowed by noise*, if averaging does not remove the loss but training without noise does. Noise shrinks every step of the
    optimiser (Adam), so clipping without noise cannot by itself separate this from random noise.
  - *Clipping or training length*, if bins also lose with clipping alone and win without privacy.
  - Where several hold, all are named; where none does, the cause is reported as unknown.

### Predictions, written before running

`PREDICTIONS.json` holds a calculation made without training. It treats the trained weights as rounds × frauds per bank × *w* plus noise, where *w* is the
mean clipped gradient of a fraud minus the balance of the other rows, and the noise follows from σ, the steps and the number of banks. It
leaves out Adam and training to convergence, so only its direction and order are used. It needs labels, so it is an offline tool.

| Cell | Calculated log ratio, 32 equal-width bins |
|---|---|
| R1, R3, C1, C2 | +0.12 |
| R2 | −0.11 |
| R4 | −0.05 (8 bins +0.11; equal frequency −0.01) |
| B1300, B76 | −0.04, −0.21 |
| SH1300, SH76 | −2.13, −3.78 |
| SL1300, SL76 | −1.07, −3.37 |
| Flags instead of bins, on R1, R3 and R4 | +0.01 each |

So: bins win with many frauds on BAF, the sign at 76 frauds is close to a tie, 8 bins do better than 32 there, bins lose clearly on straight
patterns, and flags add almost nothing on BAF, which speaks against explanation C there. The calculation is scored by its signs and its rank correlation with the measured log ratios, next to four simple rules: always
bin, never bin, bin above 300 frauds per bank, and copy the sign found without privacy. The cells are related, so this is a description, not a test.

## Stage 2: the map

Its dials: frauds per bank, what the shape is worth, signal strength, tails, ε (1, 3, 8), bins (4 to 64), bin placement, useless inputs, number of banks and
clipping bound. The order follows the main reading. The exact cells are added here, dated and published, before any of them runs. IEEE-CIS training folds,
scored on its validation folds, may be added after the separate IEEE-CIS study has been read.

**Output:** a numeric rule that predicts the sign of the gain. What the shape is worth cannot be measured on private data for free, so the rule is an
offline guide unless that is solved. It is not a private selection method.

## Stage 3: the test that can fail

On data never used in this project, under its own plan, published first: one predicted sign per dataset, with cases on **both** sides, scored against the
four simple rules. Three correct signs happen by luck one time in eight, and thinned copies of one dataset are not separate tests. The user must
approve the datasets. **Without stage 3, the result is reported as an exploratory map, not as a tested rule.**

## What must not be claimed

- That stages 1 and 2 confirm anything, or explain the European result.
- That anything here holds for neural networks or trees, for real banks, or outside the ranges tried.
- A private way to choose.
- That the principle is new. Under privacy, extra complexity pays only when it is worth more than its noise (Bao, Bauer and Bindschaedler, 2022,
  arXiv:2205.06720), and the best number of bins depends on the privacy level (Ganev and others, 2025, arXiv:2504.06923, for synthetic data).

## Stop

All experiments end on 9 January 2027, finished or not, so that the thesis can be written. What has not run by then is listed as
not run.
