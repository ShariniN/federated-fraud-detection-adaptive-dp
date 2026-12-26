# Binned private federation (FedBin): protocol

Recorded 26 Dec 2026, **before any run of this protocol and before the Bank Account Fraud test
window (months 6–7) was opened by anything**, and revised the same day after an independent
critique and a prior-art check (both before any run). It is a second pre-registered analysis of
that window, next to `../protocol_baf/PROTOCOL.md`, whose banks, folds, seeds and stored scores
it reuses.

**Relation to the first protocol.** The first protocol said its test window would be read once
and that no arm would be added. This protocol was written after that one was frozen and before
any label of the window was read. It adds a method, so six confirmatory contrasts now share the
window: three there and three here. This is disclosed in both files; the Holm adjustment in this
protocol's results is taken over all six; and a check confirms that every score of this study
was stored before either study read a label. The order of the two analyses is fixed: the first
protocol's, then this one's, with nothing run in between.

## Idea and question

Exploratory runs on the training and validation months (listed below) suggested two things. At
this data size the privacy noise costs a federated linear model little: the same schedule
without clipping or noise scored about the same. And the gap between the private shared model
and a bank's own trees is the model class: a linear model on standardised inputs cannot
represent the shapes that trees learn.

**The method (FED-BIN).** Each continuous input has already been transformed and clipped to
[−5, 5] by the shared preprocessing. It is cut into equal-width bins over that range and one-hot
encoded; the bin edges are fixed constants. A logistic regression on these indicators is an
additive model (one step function per input). It is trained with exactly the benchmark's
machinery: DP-FedAvg in Flower with per-sample clipping C = 1, Gaussian noise, ε ≤ 3 at
δ = 10⁻⁷ per bank, and pairwise-masking secure aggregation. Only the input representation
changes.

**Question.** At the same privacy budget, does this private federation beat the benchmark
DP-FedAvg, and does it give a small bank a better detector than the bank can build alone?

## Data, banks, roles

As in `../protocol_baf/PROTOCOL.md`: BAF Base, five banks by `device_os`, months 0–4 training,
month 5 validation, months 6–7 sealed. Bank 1 is the small bank for per-bank contrasts.

## Arms

| Arm | What it is | Source |
|---|---|---|
| FED | The benchmark: DP-FedAvg on the 51 standardised inputs, FraudMLP or logistic regression, as selected on a 24-point grid | stored scores of `../protocol_baf` |
| **FED-BIN** | The method above | this protocol |
| FED-LR-RAW (control) | Logistic regression on the 51 unbinned inputs with FED-BIN's selected schedule, so that binning is the only difference | this protocol |
| LOCAL-NP | The bank's own model without noise (tuned trees or network) | stored scores of `../protocol_baf` |
| LOCAL-BIN (control) | The bank's **own** non-private logistic regression on the same bins, L2 strength ∈ {0.01, 0.1, 1, 10} chosen on its validation month. It separates what binning gives from what federation gives | this protocol |
| BLEND-BIN | The mean of FED-BIN's and LOCAL-NP's logits (fixed rule, no choice) | computed |
| OWN-BLEND (control) | The mean of LOCAL-BIN's and LOCAL-NP's logits: what the bank gets by blending its own two models, without any federation | computed |
| LOCAL-BIN-DP (descriptive) | The small bank alone with DP-SGD on the binned inputs, FED-BIN's schedule and budget | this protocol |
| EBM-merged (descriptive) | The published kind of private additive model, merged over the five banks, ε = 3 | stored scores of `../protocol_baf` |
| Ceilings (descriptive) | FED-BIN's schedule without clipping or noise; pooled trees without privacy | this protocol; `../protocol_baf` |

**Grid for FED-BIN, fixed now (12 points, half the benchmark's 24):** bins ∈ {16, 32, 64} ×
learning rate ∈ {3×10⁻³, 10⁻²} × rounds ∈ {20, 40}; batch 1024; logistic regression only.

**Selection, seeds 0–2, validation month only:** the grid point with the highest fraud-weighted
mean validation AP over the small banks, the rule used for every arm of the benchmark study.
Fixed for seeds 3–12.

## Outcomes

**Primary, confirmatory, seeds 3–12:**

| | Contrast | Minimum gain | Guards (all must hold) | What it tests |
|---|---|---|---|---|
| B1 | FED-BIN − FED, AP over all five banks' test rows pooled | 0.02 AP | FED-BIN's pooled AP is above FED-LR-RAW's; the fraud-weighted mean of the per-bank gains is also at least 0.02 | Does the method beat the benchmark at the same privacy budget, and is it the binning that does it? |
| B2 | FED-BIN − LOCAL-NP, AP at bank 1 | 0.015 AP | FED-BIN is above LOCAL-BIN at bank 1 | Does the private federation beat the small bank's own non-private model, beyond what binning alone gives the bank? |
| B3 | BLEND-BIN − LOCAL-NP, AP at bank 1 | 0.015 AP | BLEND-BIN is above FED-BIN and above OWN-BLEND at bank 1 | Does a small bank that joins and personalises beat what it can do alone? |

Readings, fixed now. **Positive:** mean gain at least the minimum; exact two-sided paired
sign-flip test over the 10 seeds with p ≤ 0.05 after Holm adjustment over the **six**
confirmatory contrasts that share the window; a 99.17% bootstrap interval over test rows
(1 − 0.05/6; stratified by bank and class, nested over seeds, 2,000 draws) above zero; and every
guard holds. **No gain:** the interval's upper end is below the minimum. **Inconclusive:**
anything else.

**What the tests can show.** For B1 both models vary with the seed and the rows are all five
banks'. For B2 and B3 the bank's own model changes little with the seed, so the row-level
interval is the binding condition, and bank 1 has about 150 test frauds: a dry run on the
validation month gave intervals of about ±0.03 to ±0.05 AP, so a true gain smaller than about
0.04 is expected to read **inconclusive**. The claim, if any, is about one bank.

**Secondary, descriptive, reported whatever happens:** every arm's AP at each bank; the
contrasts at every bank; frauds found in the top 2% of test rows, pooled and per bank; the
true-positive rate at a 5% false-positive rate; FED-BIN against EBM-merged and against
FED-LR-RAW; FED-BIN against LOCAL-BIN at every bank; BLEND-BIN against the blend with the
benchmark; the cost of privacy (FED-BIN without privacy minus FED-BIN, one untuned schedule);
pooled trees without privacy minus FED-BIN.

**Predictions, written before running:** B1 positive (pilot: pooled validation AP 0.155 against
0.12 to 0.13 for the benchmark's pilot runs; the minimum of 0.02 was set knowing this). B2
inconclusive: the pilot gap at bank 1 was +0.014. B3 uncertain. At bank 3, which has most of the
frauds, the bank's own trees are expected to stay ahead of FED-BIN. LOCAL-BIN at bank 1 has not
been fitted in any pilot; whether FED-BIN is above it is unknown.

## Privacy

FED-BIN has the benchmark's guarantee, unchanged: (ε ≤ 3, δ = 10⁻⁷) per training application,
add/remove adjacency, Poisson sampling, RDP accounting, per-sample clipping at C = 1. The binning
is a deterministic function of a row's own inputs with fixed edges, applied row by row before
clipping, so it changes neither the sensitivity nor the accounting; the accounting depends only
on the noise multiplier, the sampling rate and the number of steps. The model has more
parameters (18 × bins + 33 inputs), and the noise grows with them; that is part of what the test
measures.

The bins are fixed in the transformed space only. The transformation (Yeo-Johnson and
standardisation) is fitted centrally on pooled training rows, outside every privacy guarantee,
as for the benchmark; in the original units the bin edges therefore depend on that fit. Trees
are unaffected by a monotone transformation and a binned linear model is not, so this limitation
bears more on FED-BIN than on the banks' own trees, and it favours FED-BIN in B2.

LOCAL-BIN, OWN-BLEND and BLEND-BIN are the bank's in-house models and are not private for the
bank's own rows. LOCAL-BIN-DP is (ε ≤ 3, δ = 10⁻⁷) by the same accounting.

## Verification before results are read

1. Fold hash, this script, `baf_study.py` and the training code unchanged since the first run.
2. The binned folds hold the same rows and labels as the benchmark folds; every binned input row
   equals the fixed-bin transform of the benchmark row, with exactly one bin per continuous
   column. The binned folds are built by this script.
3. Every FED-BIN and FED-LR-RAW run: ε recomputed at most 3 at every bank; C = 1; the selected
   rounds; secure aggregation on in every round with no value clipped; no test-period file
   written. The bank-alone private runs within ε 3.
4. The benchmark study passed its own verification, and its scores exist for every seed and bank.
5. The sealed labels are reachable from this script's analysis function only, and every score of
   this study was stored before either study read a sealed label.

## What was looked at before this protocol (exploratory, months 0–5 only, seed 100)

- Everything listed in `../protocol_baf/PROTOCOL.md`.
- Without privacy, pooled training rows, validation AP per bank: linear model on the 51 inputs
  0.067, 0.166, 0.090, 0.208, 0.258; on 32 bins 0.101, 0.239, 0.091, 0.246, 0.288 (8 and 16 bins
  at bank 1: 0.173, 0.216); pooled trees 0.084, 0.244, 0.086, 0.235, 0.257; bank 1's own trees
  0.212.
- FED-BIN with privacy and secure aggregation, 32 bins, validation AP per bank:
  learning rate 0.01, 20 rounds: 0.078, 0.226, 0.081, 0.223, 0.252 (pooled 0.155);
  learning rate 0.03, 20 rounds: 0.070, 0.193, 0.049, 0.176, 0.246 (pooled 0.114);
  batch 4096, learning rate 0.03, 40 rounds: 0.082, 0.173, 0.072, 0.204, 0.303 (pooled 0.136).
  A fourth run (learning rate 0.01, 40 rounds) was stopped at round 7.
- A dry run of every stage with the validation month standing in for the test window.
- These set the grid (the learning rates were moved down after the 0.03 runs) and the minimum
  gains. They are not evidence for any result.

## Prior art, and what may be claimed

A literature check on 26 Dec 2026 found the pieces published and did not find them together:
data-independent uniform bins with public feature bounds in federated, differentially private
boosted trees with secure aggregation (Maddock et al., CCS 2022, the closest work); additive
models on bins under differential privacy (Nori et al., ICML 2021); linear models on
data-independent features beating end-to-end networks under differential privacy, on images
(Tramèr and Boneh, ICLR 2021). Binning with logistic regression is the classic credit-scorecard
construction. One earlier work trains a differentially private federated network on this dataset
with the same five-bank split (Lima, 2023). What this protocol can support, if positive, is that
this specific combination works on this dataset at this budget, and the measured reason why. It
cannot support a claim that the construction is new.

## Threats to validity

- **One dataset, simulated banks, one small bank**, as in the benchmark study.
- **Few inputs.** BAF has 51 inputs. The number of parameters, and with it the noise, grows with
  inputs × bins; on a dataset with hundreds of inputs (IEEE-CIS has 480) the method may not help.
  Nothing here is evidence about IEEE-CIS or about real banks.
- **Synthetic data** may have simpler relations between columns than real applications, which
  would favour an additive model.
- **An additive model has no interactions.** Where trees gain from interactions, FED-BIN cannot.
- **The idea was formed after seeing validation results** of the benchmark study's pilots, and
  the bins and learning rates were set after pilots. The test window was not involved.
- **The benchmark and FED-BIN are tuned on grids of different shape.** The benchmark's is larger
  and includes logistic regression; FED-LR-RAW isolates the binning.
- **Interpretability is not measured.** An additive model can be plotted input by input; nothing
  here tests whether that helps anyone.
- **Second analysis of one window.** Six contrasts share it; the adjustment covers all six.

## What will not be done after results are seen

No change to the grid, the bins, the contrasts, the guards, the minimum gains or the tests. No
further method is tested on this test window.
