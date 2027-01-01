# FedBin on two real fraud datasets: European Credit Card and IEEE-CIS

Written 1 January 2027, **before any run of this protocol**. Revised the same day after an
independent critique, still before any run (see "Amendments before the first run"). Codes such as D-0006 or L-0001
point to the project's research notes, which are not in this repository.

## Question

On Bank Account Fraud (BAF), which is synthetic, replacing each continuous input with 32 fixed bins raised the pooled
average precision (AP) of a private federated logistic regression by 0.028 to 0.044, and put it 0.032 to 0.046 above
the DP-FedAvg neural network benchmark, at ε ≤ 3. **Does either gain appear on real card transactions, with every
setting frozen from BAF?** The result is reported whichever way it goes.

## Data and roles

| | European Credit Card (ULB, 2013) | IEEE-CIS (Vesta, 2019) |
|---|---|---|
| Status here | Never used: no model in this project was fitted to or scored on it | Used in every earlier stage of the project. FedBin was never run on it |
| Strength of the result | **Confirmatory, with low power** | **Exploratory: estimates only, no verdict** |
| Rows used | 284,807, minus rows that repeat an earlier row's 29 inputs (9,144) | The five banks' training folds (372,040) and validation folds (53,149; 1,845 frauds) |
| Never opened | – | The chronological hold-out, and the banks' test and calibration folds |
| Scoring rows | 5-fold cross-validation, stratified by class: every row is scored once by models that never saw it | The validation folds |
| Banks | Five equal random banks, stratified by class (the file has no bank column) | The project's five existing banks |
| Inputs | V1–V28 and Amount. `Time` is not an input | The project's 480 inputs |

**What the IEEE-CIS part can and cannot show.** FedBin and its settings were never chosen on the validation folds, while
the neural network benchmark and the 480-input set were, which can only favour the benchmark. The project's decision
D-0006 allows this check as a look at whether the method works on 480 inputs, "without being evidence of a gain", and it
is reported that way. A private additive model was already scored on these rows (F-0009). Training and validation rows
cover the same period, and 81% of the validation frauds share an approximate customer key with a training row (L-0001).
That may flatter flexible encodings, and the row-level interval ignores it. Nothing here touches the frozen hold-out (D-0002,
R-0004) or the spent test and calibration folds (L-0008). R-0006 rejected replacing the private network with a private
additive model on all 480 inputs; FedBin is a related idea, so this part may not be used to reopen it.

**Sealing.** For both datasets the scoring rows' labels go to a separate folder that only the analysis opens, once,
after every score is stored. The federation sees training rows only. The engine needs a non-empty monitoring fold, so
it gets a copy of up to 400 training rows per bank, always with both classes. The AP printed from that copy is a figure
on training rows without noise. It has no role in any choice, is not part of any release, and is outside ε. Under cross-validation a row
sealed in one fold is a training row in the other four, which is normal; nothing is chosen from any result.

**Preprocessing.**
- European card: Yeo-Johnson, standardisation and clipping to [−5, 5], as on BAF, refitted on each split's training rows.
- IEEE-CIS: the project's stored inputs, clipped to [−5, 5] in FEDBIN, LR, LR-SPIKE and MLP, so these arms start from
  the same values and differ in the encoding. (Bins discard detail within a bin.) Stored values reach −609.
- Both fits use pooled training rows and sit outside every privacy guarantee, as in all earlier studies. The European
  file was also put through PCA by its publisher, on all rows.

**Which inputs are binned,** fixed now, without labels. European card: all 29. IEEE-CIS: the 64 inputs with more than
100 distinct values over the pooled training rows; the other 416 stay as they are. This is not BAF's rule, which also
binned inputs with 3 to 12 distinct values. Binning all 321 inputs with more than two values needs over 10,000 model
inputs with fixed public bins; dropping the bins that are empty in training would shrink that, but the encoding would
then depend on the data.

**Missing values on IEEE-CIS.** On BAF both arms had a flag for every missing value. Here only 4 of the 64 binned inputs
have one, and in 59 of the 64 a single value holds over 30% of the rows. Many of those are filled-in missing values (some
may be real zeros). A bin can pick such a value out and a single weight cannot, so a gain could come from spotting
missing values and not from binning. LR-SPIKE controls for this: a gain is put down to binning only if FEDBIN is also
above LR-SPIKE.

## Privacy

Every private arm gives each transaction (ε ≤ 3, δ = 10⁻⁷) at its bank, under adding or removing one row, with Poisson
sampling, per-row clipping at C = 1, Gaussian noise and RDP accounting. **This holds for each run on its own.** The study
trains many models on the same rows (in cross-validation each row trains four of the five fold models, over several seeds
and arms), so the whole set of models is not ε ≤ 3. Only a single released model would be. Outside the accounting, as in the
earlier studies (L-0002, L-0012): the fitted preprocessing, the stratified folds and banks, the banks' sizes, the count of
distinct values behind the 64-input rule and the most common values behind LR-SPIKE. The guarantee is per transaction,
not per customer (L-0001).

## Arms

All federated arms: five banks, DP-FedAvg, one local epoch a round, batch 1024, C = 1, ε ≤ 3 per bank at δ = 10⁻⁷,
secure aggregation, size weighting. Frozen from BAF unless stated.

| Arm | Model and inputs | Learning rate, rounds | Seeds |
|---|---|---|---|
| **FEDBIN** | Logistic regression, 32 bins | 0.003, 20 | Primary |
| **LR** | Logistic regression, unbinned | 0.003, 20 | Primary |
| **MLP** | FraudMLP, unbinned (the BAF benchmark) | 0.003, 40 | Primary |
| **LR-SPIKE** (IEEE-CIS only) | LR plus 64 flags, "equals the most common training value", one per binned input | 0.003, 20 | Primary |
| **IEEE-BENCH** (IEEE-CIS only) | FraudMLP on the stored, unclipped inputs: this project's own benchmark setting there | 0.001, 20 | Primary |
| Unbinned alternatives | Both datasets: LR at (0.003, 40), (0.01, 20) and (0.003, 40 with batch 4096, BAF's best unbinned LR on validation). European card: MLP at (0.003, 20), (0.01, 20), (0.01, 40). IEEE-CIS: unclipped LR (0.003, 20) and unclipped MLP (0.003, 40) | as listed | 3, 4, 5 |
| FedBin alternatives (European card only, descriptive) | FEDBIN at (0.003, 40) and (0.01, 20) | as listed | 3, 4, 5 |
| Without privacy | FEDBIN and LR, same schedule | as above | 3, 4 |
| Ceiling | Gradient-boosted trees on the pooled training rows, no privacy, BAF's frozen tree settings | – | 1 |

Primary seeds: 3–12 on the European card (each seed is five runs, one per fold), 3–7 on IEEE-CIS. Folds and banks are the
same for every seed.

FedBin is judged at its frozen setting only. The unbinned models also get alternatives, and FEDBIN must be above every one
of them *on the scoring rows*, on the same seeds, before a gain is claimed. That guard favours the unbinned models on
purpose. The two FedBin alternatives carry no claim; they only help to explain a loss.

## Outcomes

### European card (confirmatory)

AP at ε = 3 over all banks' rows, computed in each fold and averaged over the five folds, paired by seed.

1. **Binning effect:** FEDBIN − LR.
2. **Against the benchmark:** FEDBIN − MLP.

A contrast **passes** if all three hold: mean gain at least 0.02; exact two-sided sign-flip p ≤ 0.025 over the 10 seeds; and a
97.5% bootstrap interval above zero (1,000 draws of rows within fold and class, nested over seeds).

The reading is the **first** row that applies:

| | Reading | Condition |
|---|---|---|
| 1 | Gain over the unbinned model and over the benchmark network | Both contrasts pass, and FEDBIN is above every unbinned alternative |
| 2 | Binning helps, but the benchmark network is not beaten | Contrast 1 passes and FEDBIN is above every LR alternative |
| 3 | Only the benchmark network is beaten, and the bins are not shown to be the reason | Contrast 2 passes and FEDBIN is above every MLP alternative |
| 4 | Binning helps at the frozen schedule only | Contrast 1 passes |
| 5 | Binning hurts | Contrast 1's interval lies entirely below zero |
| 6 | No gain of 0.02 from binning | Contrast 1's interval has its upper end below 0.02 |
| 7 | Inconclusive | Anything else |

**Why 0.02 here.** Not because BAF used it. The simulation below puts the 97.5% half-width between 0.004 and 0.025, so a
smaller minimum could not be told from zero in the worse cases, and a larger one would ignore gains that matter: with 473
frauds, 0.02 of AP is worth roughly nine frauds ranked clear of the legitimate rows. A true gain of exactly 0.02 would
pass at most about half the time, so "inconclusive" is a likely outcome and does not mean "no effect". A pass means a gain
estimated at 0.02 or more, with zero ruled out.

### IEEE-CIS (exploratory)

AP over the five validation folds pooled: FEDBIN minus LR, LR-SPIKE, MLP and IEEE-BENCH, each with its mean, per-seed values
and the same bootstrap interval (rows within bank and class). **No test, no pass or fail, and no reading from the table
above.** The two datasets are never pooled.

**Descriptive, reported whatever happens:** every alternative; the share of the gap between LR and the tree ceiling that FEDBIN closes; the
two arms without privacy (is a loss caused by the
bins or by the noise?); the tree ceiling; frauds found in the top 0.2% and top 2% of scores; ROC-AUC; AP per bank on
IEEE-CIS; and on the European card a **time check**: train on the first day, score the second, three primary arms,
seeds 3–7. If that check's FEDBIN − LR has the opposite sign to contrast 1, the headline says so.

**What the European card can detect.** It has 473 frauds after repeated rows are removed. In a simulation with
made-up scores, 473 frauds give a 97.5% half-width of 0.004 to 0.025 in AP, depending on how alike the two models' scores
are; 200 frauds, as a split by day would give, about 0.006 to 0.046. That is why cross-validation is primary and the
time check is descriptive.

## Predictions, written before running

- **European card:** small or no gain. Its inputs are principal components in which fraud is already close to linearly
  separable, and each bank holds under 80 training frauds.
- **IEEE-CIS:** FEDBIN above LR, by less over LR-SPIKE, and not above IEEE-BENCH. A private additive model already scored below the private
  network on these inputs (F-0009), and the noise is spread over 2,464 inputs against 609 on BAF.

## Checks before results are read

Script, training code and folds unchanged since the first run; frozen settings equal the BAF selections; no scoring row
in its own training fold, and no repeated input row across the European folds; federation folders hold no test or
calibration rows and no hold-out file; every encoding equals its fixed transform, with one bin per binned input; for every
private run ε recomputed at most 3 at every bank, C = 1, the stated rounds, secure aggregation on with no value clipped;
every run complete; scores stored before any label is opened; labels opened by the analysis only; the analysis refuses to
run twice. The whole pipeline is first tested end to end on made-up data.

## Cost

305 short runs on the European card and 44 on IEEE-CIS, one at a time, on mains: at least nine to ten hours together, and
probably more, since practice runs on much smaller banks already took one to two minutes each.

## Threats to validity

- **Simulated banks.** Equal random banks on the European card are the easiest case for a federation.
- **European card:** two days of 2013 data, anonymised components, few frauds. Cross-validation folds share training
  rows, so fold results are not independent. The interval resamples rows and seeds, not training sets, and the sign-flip
  p covers training randomness on these fixed folds and banks, not new data.
- **IEEE-CIS:** validation rows were read by earlier studies and share customers with training; 64 of 480 inputs are
  binned, by a rule that is not BAF's; the spike control covers one value per input, not every missing-value pattern.
- **Frozen settings** may suit neither dataset. The alternatives cover the unbinned models only, so a FedBin loss could
  partly reflect lack of tuning. The two FedBin alternatives show how much, and FedBin will not be tuned on these rows
  afterwards.

## What must not be claimed, whatever the result

That FedBin works on real data in general; any pooled or averaged figure over the datasets; that the IEEE-CIS result is
evidence of a gain or a confirmation; that all the trained models together are ε ≤ 3; anything about the IEEE-CIS hold-out; novelty; any trend from the descriptive rows.

## What will not be done after results are seen

No change to arms, settings, bins, folds, contrasts, minimum gain or tests. No further method is tested on the European
card's rows or chosen on them.

## Amendments before the first run

Made on 1 January 2027 after an independent critique, before any run on real data.

- **Readings** put in a fixed order with no overlap, the guard against unbinned alternatives made part of every gain
  reading and computed on shared seeds (three, up from two), and a reading added for "only the network is beaten".
- **IEEE-CIS** relabelled from "supporting" to exploratory, without a verdict; shared customers and F-0009 disclosed; seeds
  reduced from seven to five, since no test rests on them.
- **LR-SPIKE** added, because bins could win there by spotting filled-in missing values.
- **The 0.02 minimum** given its own reason for this dataset. The project's own dataset notes had rated
  the European card as having too few positives to confirm anything. Cross-validation scores all 473 frauds, and the low power is stated.
- **Privacy section** added; sign-flip threshold tightened to 0.025 to match the interval; BAF's best unbinned LR setting
  added to the alternatives; two FedBin alternatives added, descriptive only; the reason for the 64-input rule corrected.

**Seen before the first run:** row counts, fraud totals per dataset, repeated rows, distinct-value counts and most common
values. No relation between any input and the label was looked at on the European card. A practice run of every stage used made-up data only.
