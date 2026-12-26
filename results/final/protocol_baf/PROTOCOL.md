# Bank Account Fraud study: protocol

Recorded 26 Dec 2026, **before any run of this protocol**, and revised the same day after an
independent critique and a privacy audit (both before any run). The protocol is frozen once its
first run starts. Exploratory pilots are listed under "What was looked at before this protocol";
nothing in them touched the test window.

## Question

The IEEE-CIS studies found that a small bank gains from the private federation compared with
training privately alone, that the federation does not beat the bank's own non-private model,
and that combining the two adds nothing reliable. All of that rests on one dataset and on banks
that differ only in size and fraud rate. Do those results hold on a second dataset, on data
never scored before, with banks whose customers differ?

## Data

Bank Account Fraud (BAF), Base file: 1,000,000 account applications, 8 months, 30 columns, about
1% fraud; synthetic data generated from a real application dataset. One row is one application;
there is no customer identifier. No model in this project was fitted to or scored on this file
before 26 Dec 2026.

**Banks.** One bank per value of `device_os`. The key was chosen after inspecting group sizes
and fraud counts of five candidate columns on months 0–5, and before any model was fitted. The
requirements were five groups (the federation and its secure aggregation are built for five
banks), at least two large banks, and at least two banks with under 10% of the rows; `device_os`
is the only column that meets them. No second key is run, so the results are specific to this
split. The column is the bank's identity and is not a model input; all outcomes are per bank,
and a per-bank score is unaffected by a per-bank constant. Measured on the training months:

| Bank | `device_os` | Training rows | Share | Training frauds | Fraud rate | Validation frauds |
|---|---|---|---|---|---|---|
| 0 | linux | 232,252 | 34.4% | 1,010 | 0.43% | 224 |
| 1 | macintosh | 35,809 | 5.3% | 431 | 1.20% | 113 |
| 2 | other | 220,215 | 32.6% | 1,150 | 0.52% | 256 |
| 3 | windows | 182,429 | 27.0% | 4,096 | 2.25% | 809 |
| 4 | x11 | 4,961 | 0.7% | 53 | 1.07% | 9 |

**Small banks**, fixed by size: banks 1 and 4 (each under 10% of the training rows).
**The confirmatory contrasts are computed at bank 1 only.** Bank 4 has 53 training frauds and 9
validation frauds; its metrics are too unstable to carry a conclusion, and with fraud weighting
it could push a two-bank contrast past the minimum on its own. Bank 4 is reported descriptively.
Every claim from this protocol is therefore a claim about one small bank.

**Roles, by month.**

| Months | Role |
|---|---|
| 0–4 | Training |
| 5 | Validation: grid selection and the choice of combination rule. No model is early-stopped on it |
| 6–7 | **Test window, sealed.** Features and labels are stored apart from the training folders. Features are opened once to store scores; labels are opened by the analysis only |

The sealing is procedural: the original file, with every label, stays on the same disk. No
script other than the data preparation reads it.

Preprocessing (median imputation with missing indicators, Yeo-Johnson and standardisation,
clipping to ±5, one-hot categories) is fitted on the pooled training rows of all banks, as in
the IEEE-CIS pipeline, and is outside every privacy guarantee. 51 model inputs.

## Arms

A seed fixes the initial weights of every neural model. All models are scored per bank.

| Arm | What it is |
|---|---|
| FED | The benchmark method: DP-FedAvg in Flower with secure aggregation, C = 1, ε ≤ 3 at δ = 10⁻⁷ per bank, one local epoch per round |
| LOCAL-NP | The bank's own model, no clipping and no noise: the better, on validation, of a tuned FraudMLP and gradient-boosted trees |
| TREE | The bank's own gradient-boosted trees (equal to LOCAL-NP if trees are selected) |
| STACK | TREE with FED's logit as one extra input |
| BLEND | The mean of FED's and LOCAL-NP's logits |
| **PERS** | "Federate privately, then personalise locally": **one** of STACK and BLEND, chosen once for all banks on validation |
| FINETUNE | FED's model fine-tuned without noise on the bank's own rows; a comparator, reported only |
| LOCAL-DP | The bank alone with DP-SGD at ε = 3, δ = 10⁻⁷, C = 1, tuned (FraudMLP or logistic regression). Small banks |
| LOCAL-DP-same | The bank alone with FED's exact model and schedule. Each bank's model is also scored at the small banks, as a single donor |
| EBM-alone | A second model family: the bank alone with a differentially private explainable boosting machine (`interpret-core` 0.7.8, ε = 3, δ = 10⁻⁷, every column declared continuous with fixed public bounds, otherwise library defaults) |
| EBM-merged | The five banks' EBM-alone models averaged on the logit scale with weights proportional to the public training-row counts |
| Ceilings (descriptive) | Gradient-boosted trees on the pooled training rows of all banks without privacy; FED's schedule without clipping or noise |

**Grids, fixed now.**

- **FED:** model ∈ {FraudMLP, logistic regression} × batch ∈ {1024, 4096} × learning rate ∈
  {3×10⁻³, 10⁻², 3×10⁻²} × rounds ∈ {20, 40}; the noise multiplier is solved for ε = 3 at each
  schedule.
- **LOCAL-NP, FraudMLP:** batch ∈ {64, 256, 1024} × learning rate ∈ {10⁻³, 3×10⁻³} × weight decay
  ∈ {0, 10⁻⁴} × class weighting ∈ {off, on}; up to 60 epochs, stopping when AP on a held-out 15%
  of the training fold has not improved for 5 epochs.
- **Trees:** scikit-learn `HistGradientBoostingClassifier` with early stopping on an internal
  split of the training fold; learning rate ∈ {0.1, 0.05, 0.02} × leaves ∈ {7, 15, 31} × minimum
  leaf size ∈ {20, 100}.
- **LOCAL-DP:** model ∈ {FraudMLP, logistic regression} × batch ∈ {256, 1024} × epochs ∈
  {5, 10, 20} × learning rate ∈ {10⁻³, 3×10⁻³}; the noise multiplier is re-solved for ε = 3.
- **EBM arms:** no tuning; both arms share the same settings.

**Selection, seeds 0–2, validation month only.** One rule for every arm: the highest
fraud-weighted mean validation AP over the small banks (bank 1 carries 113 of the 122 frauds).

1. FED: one grid point, scored after its last round.
2. LOCAL-NP, TREE, LOCAL-DP: one configuration per arm, used at every bank.
3. PERS: STACK or BLEND, using the selected FED and local configurations.

Everything selected is then fixed for seeds 3–12.

## Outcomes

**Measure.** Average precision (AP) on bank 1's test-window rows. A contrast is the difference in
AP between two arms, per seed.

**Primary, confirmatory (three contrasts, Holm-adjusted together):**

| | Contrast at bank 1 | Minimum gain | What it tests |
|---|---|---|---|
| P1 | PERS − LOCAL-NP | 0.015 AP | Does a small bank that joins and personalises beat its own model? **The method.** |
| P3 | FED − LOCAL-DP | 0.03 AP | Does the private federation beat training privately alone? (replicates the IEEE-CIS result) |
| P4 | EBM-merged − EBM-alone | 0.01 AP | Does P3 hold for a second model family? |

Each contrast gets one of three readings, fixed now:

- **Positive:** the mean over seeds 3–12 is at least the minimum gain; the exact two-sided
  paired sign-flip test over the 10 seeds, Holm-adjusted over the three contrasts, gives p ≤
  0.05; and a 98.3% bootstrap interval over test rows (stratified by class, nested over seeds;
  the level is 1 − 0.05/3) lies above zero. P1 must also have PERS's mean AP above TREE's and
  above FED's.
- **No gain:** the interval's upper end is below the minimum gain.
- **Inconclusive:** anything else.

**What each test can and cannot show.** Seeds change the federated model fully but change the
trees only through their internal split, and the test rows are the same for every seed. For P1
the seed test is therefore weak evidence on its own; the row-level interval is the binding
condition. Both condition on one training sample and one bank.

**Secondary, descriptive, reported whatever happens:**

- every arm's AP at each of the five banks, with frauds found in the top 2% of test rows and the
  true-positive rate at a 5% false-positive rate;
- the three contrasts at bank 4 and at the other banks;
- **PERS − FED.** Reported, not tested: the bank's own tree is expected to beat FED, so this
  contrast is close to guaranteed, and the two models are not like for like (PERS is not private
  for the bank's own rows);
- FED − LOCAL-NP; FED − LOCAL-DP-same; FED − the largest bank's private model; PERS − FINETUNE;
  PERS − TREE; STACK and BLEND separately; EBM-merged − FED;
- **Does the federation add over one donor?** The bank's own model blended with each single
  bank's private model, against the blend with FED;
- **Ceilings:** the pooled non-private tree model against the bank's own model (what pooling
  could give without privacy), and FED without privacy against FED (the cost of the noise).

**Predictions, written before running** (from the pilots below):

- P3 positive. P4 positive but small, and it may fall short of its minimum.
- **P1: no gain or inconclusive.** In the pilot the blend matched the bank's own tree at bank 1
  and STACK was below it; the pooled non-private tree beat the bank's own tree by only about 0.03
  AP, which bounds what any private method could add.
- At the large banks the bank's own tree is expected to beat FED.

## Differences from the IEEE-CIS protocols this study replicates

- The personalisation pilot compared the personalised model with the better of the federated and
  local models, with a per-bank choice among four scorers, at banks 0 and 2. Here the rule is one
  combination for all banks (per-bank choice on few frauds hurt in the pilot), compared with the
  bank's own model, with guards against the tree and FED; the minimum gain of 0.015 is kept.
- The federation-benefit study weighted three small banks by fraud count and required 0.03 AP.
  Here there is one usable small bank; the 0.03 minimum is kept for P3.
- FED is tuned on a wider grid than on IEEE-CIS and is selected by the same rule as the local
  arms.
- The non-private network stops on a split of the training fold, not on the validation month.
- The EBM arms and the ceilings are new.
- A differentially private boosting machine was rejected as a replacement for the network on
  IEEE-CIS's 480 features (knowledge base R-0006). It is used here only as a second model family
  for P4, on 51 inputs; nothing in this protocol proposes it as the project's model.

## Privacy

- **FED, LOCAL-DP, LOCAL-DP-same:** (ε ≤ 3, δ = 10⁻⁷) per training application, add/remove
  adjacency, Poisson sampling, RDP accounting. In FED each bank's update is also hidden from the
  server by pairwise masking (honest-but-curious server, no dropout recovery); the DP guarantee
  does not rely on it.
- **EBM-alone:** (ε = 3, δ = 10⁻⁷) per training application for everything one fit releases,
  add/remove adjacency with the bank's training-row count public (about ε = 5.7 under
  replace-one). Mechanism: Gaussian-noised per-feature histograms (ε 0.3), then Gaussian-noised
  leaf sums of log-loss gradients over 300 cyclic rounds with random splits (ε 2.7), composed by
  Gaussian DP. The library's accounting was audited against its source on 26 Dec 2026. The audit
  found that, called with defaults, the library bins 0/1 columns from the values present without
  noise, which voids the guarantee; every column is therefore declared continuous with fixed
  public bounds, and a test checks it.
- **EBM-merged:** a size-weighted average of the five released models, so post-processing: each
  application is protected by its own bank's (3, 10⁻⁷) release, and banks compose in parallel
  (disjoint rows, independent noise per bank, public bank sizes).
- **Seeded noise.** Every private arm here draws its noise from a seeded generator so that runs
  can be reproduced. A seeded run is a utility simulation; a real release must use secret
  randomness.
- **LOCAL-NP, TREE, STACK, BLEND, PERS, FINETUNE:** the bank's own non-private model, kept
  in-house and never released. They use FED only as a released model, so they add nothing to
  FED's privacy cost. A PERS model is not private for the bank's own rows and must not be shared.
- **Ceilings:** no privacy; they are reference points, not methods.
- Selection on the validation month and the central preprocessing fit are outside every
  accountant, in every arm.

## Verification before results are read

1. Fold hash, study script, helper scripts and training code unchanged since the first run.
2. Every FED run: ε recomputed from (σ, sampling rate, steps) at most 3 at every bank; C = 1;
   the selected number of rounds; secure aggregation on in every round with no value clipped; no
   test-period file written.
3. Every private local run: ε recomputed at most 3; steps as planned (Opacus draws int(1/q)
   batches per epoch, and the accountant counts the steps actually taken); runs of FED's model
   class start from the same initial weights as the FED run of that seed.
4. The federation's data folder holds no test or calibration rows.
5. The sealed labels are reachable from the analysis function only (checked on the script's
   syntax tree), and no analysis result exists before verification. Every read of the sealed
   labels is logged with its time.
6. Every arm, bank and confirmation seed is complete.

## Cost

72 federated runs for the grid, 20 for confirmation, a few hundred local fits; about 5 to 6
hours of wall time on the laptop.

## What was looked at before this protocol (exploratory, seed 100, months 0–5 only)

- Row counts for all months; fraud counts and candidate bank keys for months 0–5 only.
- One FED run at five settings (FraudMLP, 20 rounds): pooled validation AP 0.098 to 0.122.
- Each bank's own trees and the combinations with the best pilot FED model, validation AP at
  bank 1: FED 0.147, own tree 0.212, STACK 0.193, BLEND 0.210. Bank 4 (9 frauds): 0.174, 0.310,
  0.363, 0.413.
- Bank 1 alone with DP-SGD: FraudMLP 0.039, logistic regression 0.102.
- DP-EBM as corrected by the audit, validation AP: bank 1 alone 0.119, merged 0.137; bank 4
  alone 0.136, merged 0.142. A pooled non-private tree model scored 0.244 at bank 1.
- A dry run of every stage with the validation month standing in for the test window (seeds 100
  and 101, cut-down grids). In it a federated logistic regression scored 0.132 pooled validation AP
  against 0.116 for the network, the same schedule without privacy scored 0.135, and at bank 1 the
  blend scored 0.203 against 0.184 for the bank's own tree, on the same rows that chose the blend.
  That last figure is optimistic by construction and does not change the prediction above.
- These pilots set the grids and the minimum gains. They are not evidence for any result. The
  files are in the private research environment (`research/scratch/baf-2026-12-26/`).

## Threats to validity

- **The banks are simulated**, and the split was chosen after looking at group sizes. A split by
  `device_os` gives banks that differ in customers, size and fraud rate, but it is not a split
  by institution. Another key could give another result.
- **One small bank.** Every confirmatory claim is about bank 1.
- **A positive P1 could not be attributed to federation alone.** The single-donor blends speak to
  it, descriptively.
- **A null P1 has a low ceiling.** If pooling without privacy adds little over the bank's own
  model, no private method can add much; the ceilings are reported so that a null can be read.
- **Synthetic data.** BAF was generated from real applications with a generative model and added
  noise; relations between columns may be simpler than in real data.
- **Central preprocessing** favours the local arms slightly (a bank alone would fit its own).
- **Later data.** The test window follows the training months, so the results include whatever
  drift the dataset has; all arms face the same drift.
- **Validation reuse.** Month 5 serves grid selection and the choice of combination rule.
  Nothing is selected on the test window.
- **Licence.** BAF is released for non-commercial use; the data are not redistributed here.

## What will not be done after results are seen

No change to the banks, the primary bank, the grids, the minimum gains, the test window or the
tests. No extra arm added to rescue a result. No second read of the test window for a new
method: after this analysis the BAF test window is spent.

## Amendment, 26 Dec 2026 (before any label of the test window was read)

Nothing above was changed. While this protocol's selection stage was running, a second protocol
was recorded for the same test window: `../protocol_baf_binned/PROTOCOL.md`. It adds a method and
three confirmatory contrasts, which the last section above said would not happen. The window was
still sealed when it was written, and a check in that protocol confirms that its scores were
stored before any label was read. Six confirmatory contrasts therefore share this window. This
protocol's results report the Holm adjustment over its own three, as declared; the second
protocol's results report the adjustment over all six, for both sets, and that is the one to
quote. The two analyses are run one after the other, this one first.
